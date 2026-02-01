"""
Stage 3.2: Collaborative LLM Model Definition (Định nghĩa mô hình Collaborative LLM)
Mô-đun này định nghĩa kiến trúc mạng nơ-ron kết hợp giữa Collaborative Filtering (CF) và Large Language Model (LLM).
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedTokenizer

try:
    from logger import setup_logger
    logger = setup_logger()
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

# Import dữ liệu từ module mapping (đã được refactor)
# Sử dụng cơ chế try-except để đảm bảo import đúng cách
try:
    from mapping import run_data_loading_process, CollaborativeDataNode
    
    # Tải dữ liệu một cách chủ động
    data_node: Optional[CollaborativeDataNode] = run_data_loading_process()
    
    if data_node:
        train_data_samples = data_node.training_samples
        id_mapping = data_node.id_mapping_dictionary
        user_embedding_matrix_raw = data_node.user_embedding_matrix
        item_embedding_matrix_raw = data_node.item_embedding_matrix
    else:
        # Fallback hoặc raise error nếu không load được
        logger.warning("Không thể tải dữ liệu từ mapping. Sử dụng dữ liệu giả lập hoặc rỗng.")
        train_data_samples = []
        id_mapping = {}
        user_embedding_matrix_raw = np.zeros((1, 256))
        item_embedding_matrix_raw = np.zeros((1, 256))

except ImportError:
    # Fallback cho trường hợp chạy độc lập hoặc refactor chưa đồng bộ
    logger.warning("Module mapping chưa sẵn sàng. Đang chạy ở chế độ Dummy/Test.")
    train_data_samples = []
    id_mapping = {}
    user_embedding_matrix_raw = np.zeros((1, 256))
    item_embedding_matrix_raw = np.zeros((1, 256))


@dataclass(frozen=True)
class ModelConfiguration:
    """
    Cấu hình cho mô hình Collaborative LLM.
    """
    model_name: str = "meta-llama/Llama-3.2-3B"
    embedding_dimension: int = 256 # Kích thước vector CF đầu vào
    projection_hidden_dimension: int = 512 # Kích thước lớp ẩn của Projector
    max_sequence_length: int = 512
    device_map: str = "auto"
    use_4bit_quantization: bool = True
    

class UserItemProjector(nn.Module):
    """
    Mạng nơ-ron chịu trách nhiệm chiếu (project) vector đặc trưng của User/Item 
    từ không gian Collaborative Filtering (CF) sang không gian vector của LLM.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),        # Tăng dần kích thước hoặc chuyển đổi trung gian
            nn.GELU(),                               # Hàm kích hoạt phi tuyến tính hiện đại
            nn.Linear(hidden_dim, output_dim)        # Chiếu ra không gian chiều của LLM
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CollaborativeLLM(nn.Module):
    """
    Mô hình chính kết hợp Projector va Local LLM.
    """
    
    def __init__(self, 
                 cf_user_embeddings: np.ndarray, 
                 cf_item_embeddings: np.ndarray, 
                 config: ModelConfiguration):
        super().__init__()
        self.config_params = config
        
        # 1. Cấu hình Quantization (Nén mô hình 4-bit) để chạy trên GPU hạn chế
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=self.config_params.use_4bit_quantization,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )

        logger.info(f"Đang tải pretrained model: {self.config_params.model_name}...")
        self.llm = AutoModelForCausalLM.from_pretrained(
            self.config_params.model_name,
            quantization_config=quantization_config,
            device_map=self.config_params.device_map,
            low_cpu_mem_usage=True
        )

        # Lấy kích thước hidden size của LLM (ví dụ: 2048, 4096...)
        self.llm_hidden_size = self.llm.config.hidden_size
        logger.info(f"LLM Hidden Size: {self.llm_hidden_size}")

        # Đóng băng toàn bộ LLM để chỉ train Projector (Parameter Efficient Fine-Tuning)
        for param in self.llm.parameters():
            param.requires_grad = False

        # 2. Lưu trữ Embedding CF cố định (Fixed Embeddings)
        # Chuyển đổi sang Tensor và đưa lên thiết bị của model
        self.user_embedding_tensor = torch.tensor(
            cf_user_embeddings, dtype=torch.float32).to(self.llm.device)
        self.item_embedding_tensor = torch.tensor(
            cf_item_embeddings, dtype=torch.float32).to(self.llm.device)

        # 3. Khởi tạo Projector để nối không gian
        self.projector = UserItemProjector(
            input_dim=self.config_params.embedding_dimension,
            output_dim=self.llm_hidden_size,
            hidden_dim=self.config_params.projection_hidden_dimension
        ).to(self.llm.device)
        
        logger.info("Đã khởi tạo CollaborativeLLM thành công.")

    def forward(self, 
                user_indices: torch.Tensor, 
                item_indices: torch.Tensor, 
                input_ids: torch.Tensor, 
                attention_mask: torch.Tensor, 
                labels: Optional[torch.Tensor] = None):
        """
        Lan truyền tiến (Forward pass).
        Logic: 
          [User Vector] -> Projector -> [Soft Token]
          [Input Text] -> Embeddings -> [Hard Tokens]
          Kết hợp: [Soft Token] + [Hard Tokens] -> LLM
        """
        
        # B1: Lấy vector User và Item tương ứng theo batch
        batch_user_emb = self.user_embedding_tensor[user_indices]  # shape: (batch_size, emb_dim)
        # Trong phiên bản đơn giản này, ta có thể chưa sử dụng item_emb trực tiếp trong prompt
        # batch_item_emb = self.item_embedding_tensor[item_indices] 

        # B2: Chiếu qua Projector để tạo Soft Prompt (Token ảo đại diện cho User)
        # Unsqueeze để thêm chiều sequence_length = 1
        user_soft_prompt = self.projector(batch_user_emb).unsqueeze(1) # shape: (batch_size, 1, llm_hidden)

        # B3: Nhúng text prompt (Hard Tokens) sử dụng embedding layer gốc của LLM
        # input_ids: (batch_size, seq_len)
        text_embeddings = self.llm.model.embed_tokens(input_ids) # shape: (batch_size, seq_len, llm_hidden)

        # B4: Ghép nối (Concatenate) chuỗi token
        # Đặt User Soft Prompt lên đầu câu
        combined_embeddings = torch.cat([user_soft_prompt, text_embeddings], dim=1)

        # Cập nhật Attention Mask
        # Vì thêm 1 token user vào đầu, mask cũng cần thêm 1 cột số 1 vào đầu
        if attention_mask is not None:
            prefix_mask = torch.ones((attention_mask.shape[0], 1)).to(attention_mask.device)
            extended_attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        else:
            extended_attention_mask = None

        # Chỉnh sửa labels nếu cần (thường labels cần dịch chuyển tương ứng hoặc padding -100)
        # Trong simple case, ta để LLM tự handle việc shift labels nội bộ hoặc giữ nguyên nếu seq_len khớp
        # Tuy nhiên, nếu shape inputs khác shape labels, models HF thường sẽ lỗi hoặc tính sai. 
        # Tạm thời để labels=None hoặc labels gốc để testing, thực tế cần xử lý kỹ hơn.
        
        # B5: Đưa vào LLM để tính toán
        outputs = self.llm(
            inputs_embeds=combined_embeddings,
            attention_mask=extended_attention_mask,
            labels=labels
        )

        return outputs


class ExplanationDataset(Dataset):
    """
    Dataset tùy chỉnh để xử lý dữ liệu giải thích phim.
    Chuẩn bị dữ liệu đầu vào cho model gồm: User Index, Item Index, và Text Prompt.
    """
    
    def __init__(self, 
                 data_samples: List[Dict[str, Any]], 
                 id_mapping: Dict[int, int], 
                 tokenizer: PreTrainedTokenizer, 
                 max_length: int = 512):
        self.data_samples = data_samples
        self.id_mapping = id_mapping
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.data_samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.data_samples[idx]

        # 1. Xử lý User Index
        # Giả định user_id trong file bắt đầu từ 1, cần chuyển về 0-indexed
        user_idx = int(sample['user_id']) - 1

        # 2. Xử lý Item Index
        original_item_id = sample.get('target_id')
        # Lấy index trong ma trận embedding, mặc định là 0 nếu không tìm thấy
        item_idx = self.id_mapping.get(original_item_id, 0)

        # 3. Tạo nội dung Prompt
        # Kết hợp các thông tin thành một chuỗi văn bản
        prompt_content = (
            f"History: {sample.get('input_prompt', '')}\n"
            f"Target Movie: {sample.get('target_title', 'Unknown')}\n"
            f"Explanation: {sample.get('output_explanation', '')}"
        )

        # 4. Tokenize văn bản
        encodings = self.tokenizer(
            prompt_content,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        input_ids = encodings['input_ids'].squeeze(0)
        attention_mask = encodings['attention_mask'].squeeze(0)
        
        # Labels dùng cho training (Next Token Prediction)
        # Thông thường gán bằng input_ids
        labels = input_ids.clone()

        return {
            "user_indices": torch.tensor(user_idx, dtype=torch.long),
            "item_indices": torch.tensor(item_idx, dtype=torch.long),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


def initialize_model_and_dataset():
    """Hàm khởi tạo và kiểm tra nhanh mô hình (cho mục đích test/debug)."""
    model_config = ModelConfiguration()
    
    # Khởi tạo mô hình
    if 'user_embedding_matrix_raw' in globals() and 'item_embedding_matrix_raw' in globals():
        collaborative_model = CollaborativeLLM(
            cf_user_embeddings=user_embedding_matrix_raw, 
            cf_item_embeddings=item_embedding_matrix_raw,
            config=model_config
        )
        logger.info("✅ Khởi tạo CollaborativeLLM thành công.")
    else:
        logger.warning("⚠️ Không có dữ liệu embedding để khởi tạo model.")
        return

    # Khởi tạo Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_config.model_name)
    tokenizer.pad_token = tokenizer.eos_token  # Khắc phục vấn đề pad token của Llama
    
    # Khởi tạo và kiểm tra Dataset
    if train_data_samples:
        dataset = ExplanationDataset(
            data_samples=train_data_samples, 
            id_mapping=id_mapping, 
            tokenizer=tokenizer,
            max_length=model_config.max_sequence_length
        )
        
        sample_item = dataset[0]
        logger.info(f"Test Dataset Shape - Input IDs: {sample_item['input_ids'].shape}")
        logger.info(f"Test Dataset - User Index: {sample_item['user_indices']}")
    else:
        logger.warning("⚠️ Không có dữ liệu training mẫu để kiểm tra dataset.")

if __name__ == "__main__":
    initialize_model_and_dataset()
