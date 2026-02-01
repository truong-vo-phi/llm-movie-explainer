"""
Stage 5.1: Inference (Chạy suy luận/Sinh văn bản).
Mô-đun này tải mô hình đã huấn luyện (Base + Projector + LoRA) và thực hiện sinh lời giải thích
cho các cặp (User, Movie) từ tập dữ liệu kiểm thử.
"""

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizer
from peft import PeftModel

# Import các module custom (Ensure refactored modules are available)
try:
    from collaborative_llm import CollaborativeLLM, ModelConfiguration
    from mapping import run_data_loading_process, CollaborativeDataNode
except ImportError:
    # Fallback cho IDE hoặc môi trường test thiếu file
    class CollaborativeLLM: pass
    class ModelConfiguration: 
        model_name = "meta-llama/Llama-3.2-3B"
    def run_data_loading_process(): return None

# Thiết lập Logger
try:
    from logger import setup_logger
    logger = setup_logger()
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceConfiguration:
    """
    Cấu hình cho quá trình suy luận (Inference).
    """
    # Đường dẫn dữ liệu
    input_test_file: Path = Path('explanations_local.jsonl')
    output_result_file: Path = Path('generated_evaluations.jsonl')
    checkpoint_directory: Path = Path("./checkpoints")
    
    # Checkpoint cụ thể cần load (Ví dụ: projector_best.pth)
    # Nếu để None, code sẽ tự tìm file best hoặc mới nhất
    projector_checkpoint_name: str = "projector_best.pth"
    lora_checkpoint_name: str = "lora_best"

    # Tham số sinh văn bản (Generation Config)
    max_new_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    
    # Số lượng mẫu test (None = chạy hết)
    num_test_samples: Optional[int] = 50 


class InferenceEngine:
    """
    Công cụ quản lý việc tải model và sinh văn bản.
    """
    def __init__(self, config: InferenceConfiguration = InferenceConfiguration()):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.data_node: Optional[CollaborativeDataNode] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        self.model: Optional[torch.nn.Module] = None
        self.base_model_wrapper: Optional[CollaborativeLLM] = None

    def initialize(self):
        """Khởi tạo toàn bộ tài nguyên cần thiết: Data, Model, Tokenizer."""
        logger.info("--> Bắt đầu khởi tạo Inference Engine...")
        
        # 1. Load Data (Mapping, Embeddings)
        self.data_node = run_data_loading_process()
        if not self.data_node:
            raise RuntimeError("Không thể tải dữ liệu từ mapping.py")

        # 2. Khởi tạo Tokenizer
        logger.info("Đang tải Tokenizer...")
        model_config = ModelConfiguration()
        self.tokenizer = AutoTokenizer.from_pretrained(model_config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 3. Load Base Model Wrapper (Chứa Projector + LLM gốc)
        logger.info("Đang khởi tạo Base CollaborativeLLM...")
        self.base_model_wrapper = CollaborativeLLM(
            cf_user_embeddings=self.data_node.user_embedding_matrix,
            cf_item_embeddings=self.data_node.item_embedding_matrix,
            config=model_config
        )

        # 4. Load Trained Weights
        self._load_checkpoints()

        # Chuyển model sang chế độ Eval và đưa lên GPU
        self.model.eval()
        self.model.to(self.device)
        self.base_model_wrapper.projector.to(self.device) # Đảm bảo projector cũng ở trên device
        
        logger.info("✅ Khởi tạo thành công!")

    def _load_checkpoints(self):
        """Tải trọng số Projector và LoRA từ disk."""
        # 4.1 Load Projector
        proj_path = self.config.checkpoint_directory / self.config.projector_checkpoint_name
        if not proj_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint Projector: {proj_path}")
        
        logger.info(f"Loading Projector weights from {proj_path}...")
        self.base_model_wrapper.projector.load_state_dict(torch.load(proj_path, map_location=self.device))

        # 4.2 Load LoRA Adapters
        lora_path = self.config.checkpoint_directory / self.config.lora_checkpoint_name
        if not lora_path.exists():
             raise FileNotFoundError(f"Không tìm thấy checkpoint LoRA: {lora_path}")

        logger.info(f"Loading LoRA weights from {lora_path}...")
        # PeftModel.from_pretrained wrap lấy LLM backbone
        self.model = PeftModel.from_pretrained(self.base_model_wrapper.llm, str(lora_path))

    def generate_explanation(self, user_id: int, target_tmdb_id: float, 
                             history_text: str, target_title: str) -> str:
        """
        Sinh lời giải thích cho một cặp User-Item cụ thể.
        """
        if not self.data_node or not self.tokenizer or not self.model:
            raise RuntimeError("Engine chưa được khởi tạo!")

        # 1. Chuẩn bị Index
        # Giả sử User ID bắt đầu từ 1
        user_idx = int(user_id) - 1 
        item_idx = self.data_node.id_mapping_dictionary.get(target_tmdb_id, 0)

        # 2. Xây dựng Prompt Text (Phần input cho LLM)
        # Logic: History + Target Info -> Model sinh Explanation
        # Lưu ý: Cấu trúc prompt phải khớp với lúc train (nhưng cắt bỏ phần Explanation đích)
        text_part_a = f"{history_text}\nTarget Movie: "
        text_part_b = f" {target_title}.\nExplanation:"

        # 3. Tokenize Text
        token_args = {'return_tensors': 'pt', 'add_special_tokens': False}
        tokens_a = self.tokenizer(text_part_a, **token_args)['input_ids'].to(self.device)
        tokens_b = self.tokenizer(text_part_b, **token_args)['input_ids'].to(self.device)

        # 4. Forward Pass & Generation
        with torch.no_grad():
            # Lấy vector CF
            u_emb = self.base_model_wrapper.user_embedding_tensor[torch.tensor([user_idx]).to(self.device)]
            i_emb = self.base_model_wrapper.item_embedding_tensor[torch.tensor([item_idx]).to(self.device)]

            # Chiếu vector (Projector) -> Soft Tokens
            # Model LoRA (self.model) bao bọc LLM, nhưng projector nằm ở base wrapper
            target_dtype = self.model.dtype # dtype của LLM (thường là float16)
            
            u_proj = self.base_model_wrapper.projector(u_emb).view(1, 1, -1).to(target_dtype)
            i_proj = self.base_model_wrapper.projector(i_emb).view(1, 1, -1).to(target_dtype)

            # Embeddings cho Text -> Hard Tokens
            embedding_layer = self.model.get_input_embeddings()
            emb_a = embedding_layer(tokens_a)
            emb_b = embedding_layer(tokens_b)

            # Ghép chuỗi Input: [User] + [Prompt A] + [Item] + [Prompt B]
            inputs_embeds = torch.cat([u_proj, emb_a, i_proj, emb_b], dim=1)

            # Gọi hàm Generate của LLM
            outputs = self.model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.do_sample,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

            # Decode kết quả
            # Lưu ý: Khi dùng inputs_embeds, model thường trả về cả prompt hoặc chỉ phần mới tùy config
            # Với mô hình CausalLM chuẩn, generate thường trả về sequence token tiếp theo.
            response_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return response_text

    def run_batch_inference(self):
        """Chạy vòng lặp test trên file dữ liệu và lưu kết quả."""
        self.initialize()
        
        if not self.config.input_test_file.exists():
            logger.error(f"Không tìm thấy file: {self.config.input_test_file}")
            return

        logger.info("--> Đang đọc dữ liệu test...")
        with open(self.config.input_test_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        if self.config.num_test_samples:
            lines = lines[:self.config.num_test_samples]
            logger.info(f"Chạy test trên {len(lines)} mẫu đầu tiên.")

        results = []
        # Tạo metadata lookup để lấy title phim từ ID
        # Lưu ý: self.data_node chứa metadata nhưng mapping.py hiện tại chỉ public dict ID->Index
        # Để lấy Title từ ID gốc, ta cần load lại file csv hoặc cải tiến mapping.py.
        # Ở đây ta load tạm file csv item_metadata.csv
        meta_df = pd.read_csv(self.config.checkpoint_directory.parent / "saved_vectors/item_metadata.csv")
        
        logger.info("--> Bắt đầu sinh văn bản...")
        for line in tqdm(lines, desc="Inference"):
            item = json.loads(line)
            target_id = item['target_id']
            
            # Tra cứu title
            # Tìm dòng có original_id khớp
            row = meta_df[meta_df['original_id'] == target_id]
            target_title = row.iloc[0]['title'] if not row.empty else "Unknown Movie"

            try:
                gen_text = self.generate_explanation(
                    user_id=item['user_id'],
                    target_tmdb_id=target_id,
                    history_text=item['input_prompt'],
                    target_title=target_title
                )

                results.append({
                    "user_id": item['user_id'],
                    "target_id": target_id,
                    "target_title": target_title,
                    "ground_truth": item['output_explanation'],
                    "generated_model": gen_text.strip()
                })
            except Exception as e:
                logger.error(f"Lỗi khi xử lý User {item['user_id']}: {e}")

        # Lưu kết quả
        with open(self.config.output_result_file, 'w', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        logger.info(f"✅ Hoàn tất! Kết quả được lưu tại: {self.config.output_result_file}")


def run_inference_pipeline():
    """Hàm main entry point."""
    # Cấu hình mặc định (có thể override nếu cần)
    config = InferenceConfiguration() 
    engine = InferenceEngine(config)
    engine.run_batch_inference()


if __name__ == "__main__":
    run_inference_pipeline()
