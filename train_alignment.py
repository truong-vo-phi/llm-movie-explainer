"""
Stage 4.2: Alignment Training Loop (Vòng lặp huấn luyện Alignment).
Mô-đun thực hiện quy trình huấn luyện tinh chỉnh (Fine-tuning) để căn chỉnh (align)
embeddings của Collaborative Filtering với không gian ngôn ngữ của LLM.
Phiên bản này được tối ưu cho GPU High-End (nhiều VRAM).
"""

import math
import logging
import os
from dataclasses import dataclass, field
from typing import Optional, List, Any
from pathlib import Path

import torch
import bitsandbytes as bnb
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

# Cố gắng import các module dự án, có fallback để đảm bảo code an toàn
try:
    from collaborative_llm import CollaborativeLLM, ModelConfiguration
    from config_lora import get_lora_model
    from mapping import run_data_loading_process
except ImportError:
    # Dummy classes nếu import thất bại (chỉ dùng để type check không bị lỗiIDE)
    class CollaborativeLLM: pass
    ModelConfiguration = type('ModelConfiguration', (), {'model_name': "meta-llama/Llama-3.2-3B"})

# Import Dataset
try:
    from data_prep import AlignmentDataset, collate_fn
except ImportError:
    logging.warning("Module 'data_prep' không tìm thấy. Sử dụng Dataset giả lập.")
    AlignmentDataset = list
    collate_fn = lambda x: x


try:
    from logger import setup_logger
    logger = setup_logger()
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfiguration:
    """
    Cấu hình chi tiết cho quá trình huấn luyện Alignment.
    Phiên bản High-Performance (Batch size lớn, học nhanh hơn).
    """
    # Các tham số siêu hình (Hyperparameters)
    # Tăng Batch Size lên 8 hoặc 16 tùy thuộc vào VRAM (Ví dụ RTX 3090/4090 24GB có thể chạy 16-32)
    batch_size: int = 16              
    
    # Gradient Accumulation: Giảm xuống 1 bước nếu Batch Size thật đã đủ lớn
    # Điều này giúp cập nhật trọng số thường xuyên hơn, hội tụ nhanh hơn.
    gradient_accumulation_steps: int = 1
    
    total_epochs: int = 100
    learning_rate: float = 2e-4
    max_sequence_length: int = 256
    
    # Cấu hình lưu trữ
    checkpoint_directory: str = "./checkpoints"
    
    # Cấu hình Early Stopping (Dừng sớm)
    patience_threshold: int = 10            # Số epoch đợi nếu loss không giảm
    min_delta: float = 0.001                # Mức giảm tối thiểu để tính là cải thiện
    
    # Cấu hình dữ liệu training
    sample_rate: float = 1.0                # GPU mạnh có thể train 100% dữ liệu, không cần sample 0.3

    @property
    def model_save_path(self) -> Path:
        return Path(self.checkpoint_directory)


class AlignmentTrainer:
    """
    Lớp quản lý toàn bộ quy trình huấn luyện Alignment.
    """
    
    def __init__(self, config: TrainingConfiguration = TrainingConfiguration()):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Biến theo dõi trạng thái training
        self.best_loss = float('inf')
        self.patience_counter = 0

        # Đảm bảo thư mục lưu trữ tồn tại
        if not os.path.exists(self.config.checkpoint_directory):
            os.makedirs(self.config.checkpoint_directory)

    def initialize_components(self):
        """Khởi tạo Model, Tokenizer và các thành phần cốt lõi."""
        logger.info("🚀 Đang khởi tạo hệ thống huấn luyện (High Performance Mode)...")
        
        # 1. Load Data Embeddings
        data_node = run_data_loading_process()
        if not data_node:
            raise RuntimeError("Không thể tải dữ liệu embeddings từ mapping.py")
        
        # 2. Khởi tạo Base Model (CF + LLM)
        logger.info("Khởi tạo Collaborative LLM base model...")
        model_config = ModelConfiguration() 
        base_model = CollaborativeLLM(
            cf_user_embeddings=data_node.user_embedding_matrix,
            cf_item_embeddings=data_node.item_embedding_matrix,
            config=model_config
        )
        
        # 3. Áp dụng LoRA
        logger.info("Áp dụng cấu hình LoRA để tối ưu training...")
        self.model = get_lora_model(base_model)
        self.model.to(self.device)
        
        # 4. Tắt Gradient Checkpointing (Do sequence ngắn và VRAM đủ)
        self.model.config.use_cache = False
        if hasattr(self.model.llm, "gradient_checkpointing_disable"):
            self.model.llm.gradient_checkpointing_disable()
            
        # 5. Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_config.model_name)
        self.tokenizer.model_max_length = self.config.max_sequence_length
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            
        return data_node

    def prepare_dataloader(self):
        """Chuẩn bị DataLoader cho training."""
        logger.info("Đang chuẩn bị Dataset và DataLoader...")
        dataset = AlignmentDataset(
            'explanations_local.jsonl',
            self.tokenizer,
            max_length=self.config.max_sequence_length,
            sample_rate=self.config.sample_rate
        )
        
        # Tăng num_workers để load dữ liệu nhanh hơn trên máy mạnh
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=4,  # Tận dụng CPU đa nhân
            pin_memory=True # Tăng tốc chuyển dữ liệu lên GPU
        )

    def configure_optimizer(self):
        """Cấu hình Optimizer Paged AdamW 32bit."""
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        logger.info(f"Tổng số tham số sẽ được cập nhật (Trainable): {sum(p.numel() for p in trainable_params):,}")
        
        return bnb.optim.AdamW32bit(
            trainable_params, 
            lr=self.config.learning_rate, 
            is_paged=True
        )

    def train(self):
        """Vòng lặp Training chính."""
        self.initialize_components()
        train_dataloader = self.prepare_dataloader()
        optimizer = self.configure_optimizer()
        
        self.model.train()
        logger.info("🔥 Bắt đầu quá trình Training...")

        for epoch in range(self.config.total_epochs):
            total_loss = 0.0
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{self.config.total_epochs}")
            
            optimizer.zero_grad()

            for step, batch in enumerate(progress_bar):
                # 1. Chuyển dữ liệu sang Device (GPU)
                user_indices = batch['user_indices'].to(self.device, non_blocking=True)
                item_indices = batch['item_indices'].to(self.device, non_blocking=True)
                tokens_part_a = batch['tokens_a'].to(self.device, non_blocking=True) 
                tokens_part_b = batch['tokens_b'].to(self.device, non_blocking=True)

                # 2. Xử lý logic Forward Pass
                current_user_embedding = self.model.user_embedding_tensor[user_indices]
                current_item_embedding = self.model.item_embedding_tensor[item_indices]
                target_dtype = self.model.llm.dtype
                
                # Chiếu qua Projector
                user_projected = self.model.projector(current_user_embedding).view(
                    len(user_indices), 1, -1).to(target_dtype)
                item_projected = self.model.projector(current_item_embedding).view(
                    len(item_indices), 1, -1).to(target_dtype)

                # Token Embeddings cho text
                embedding_layer = self.model.llm.get_input_embeddings()
                embeddings_part_a = embedding_layer(tokens_part_a)
                embeddings_part_b = embedding_layer(tokens_part_b)

                # Ghép chuỗi đầu vào hoàn chỉnh
                model_inputs_embeds = torch.cat(
                    [user_projected, embeddings_part_a, item_projected, embeddings_part_b], 
                    dim=1
                )

                # Tạo nhãn (Labels)
                ignore_token_tensor = torch.full(
                    (len(user_indices), 1), -100, dtype=torch.long
                ).to(self.device)
                
                loss_labels = torch.cat(
                    [ignore_token_tensor, tokens_part_a, ignore_token_tensor, tokens_part_b], 
                    dim=1
                )

                # 3. Tính toán Loss
                outputs = self.model.llm(
                    inputs_embeds=model_inputs_embeds, 
                    labels=loss_labels
                )
                
                loss = outputs.loss / self.config.gradient_accumulation_steps
                loss.backward()

                # 4. Cập nhật Weights
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    # Trên GPU mạnh, có thể không cần empty_cache thường xuyên để tăng tốc
                    # torch.cuda.empty_cache() 

                # 5. Logging
                current_step_loss = loss.item() * self.config.gradient_accumulation_steps
                total_loss += current_step_loss
                progress_bar.set_postfix({'loss': f"{current_step_loss:.4f}"})

            # --- Kết thúc Epoch ---
            average_epoch_loss = total_loss / len(train_dataloader)
            logger.info(f"✅ Kết thúc Epoch {epoch + 1}. Loss trung bình: {average_epoch_loss:.4f}")

            # Kiểm tra Early Stopping
            if self.check_early_stopping(average_epoch_loss):
                logger.info("🛑 Dừng sớm (Early Stopping) do Loss không cải thiện.")
                break

    def check_early_stopping(self, current_loss: float) -> bool:
        """Kiểm tra và xử lý Early Stopping."""
        is_improvement = current_loss < (self.best_loss - self.config.min_delta)
        
        if is_improvement:
            self.best_loss = current_loss
            self.patience_counter = 0
            
            projector_save_path = self.config.model_save_path / "projector_best.pth"
            torch.save(self.model.projector.state_dict(), projector_save_path)
            
            lora_save_path = self.config.model_save_path / "lora_best"
            self.model.llm.save_pretrained(lora_save_path)
            
            logger.info(f"--> Đã lưu Best Model mới (Loss: {self.best_loss:.4f})")
            return False
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.config.patience_threshold:
                return True
            return False


def run_training_pipeline():
    """Hàm chính thực thi pipeline."""
    config = TrainingConfiguration()
    trainer = AlignmentTrainer(config)
    trainer.train()

if __name__ == "__main__":
    run_training_pipeline()
