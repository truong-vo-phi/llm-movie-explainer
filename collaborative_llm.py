"""Stage 3.2: Collaborative LLM Model Definition"""
import torch.nn as nn
import numpy as np
import pandas as pd
import json
from logger import setup_logger
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
from torch.utils.data import Dataset, DataLoader
from mapping import train_data, id_to_index, user_emb_matrix, item_emb_matrix
from huggingface_hub import login


# Cấu hình Model
MODEL_NAME = "meta-llama/Llama-3.2-3B"
EMBEDDING_DIM = 256  # Kích thước vector CF của bạn (từ file npy)

logger = setup_logger()


class RecProjector(nn.Module):
    """Mạng chuyển đổi vector CF sang không gian LLM"""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),         # Tăng dần kích thước
            nn.GELU(),                         # Hàm kích hoạt phi tuyến tính
            nn.Linear(512, output_dim)         # Chiếu ra kích thước của LLM
        )

    def forward(self, x):
        return self.net(x)


class CollaborativeLLM(nn.Module):
    def __init__(self, cf_user_emb, cf_item_emb):
        super().__init__()
        # 1. Load LLM nền tảng (TinyLlama)
        # load_in_4bit=True nếu bạn dùng GPU yếu (cần thư viện bitsandbytes)
        # --- CẤU HÌNH 4-BIT (QUAN TRỌNG NHẤT) ---
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )

        self.llm = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,  # Kích hoạt nén,
            # torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True
        )

        self.config = self.llm.config

        # Đóng băng LLM (Chỉ train Projector để tiết kiệm tài nguyên)
        # Nếu máy mạnh, có thể mở băng một vài lớp cuối (LoRA)
        for param in self.llm.parameters():
            param.requires_grad = False

        # 2. Embedding CF cố định (từ Giai đoạn 1)
        # Chuyển numpy sang tensor và đưa vào GPU
        self.user_emb_matrix = torch.tensor(
            cf_user_emb, dtype=torch.float32).to(self.llm.device)
        self.item_emb_matrix = torch.tensor(
            cf_item_emb, dtype=torch.float32).to(self.llm.device)

        # 3. Khởi tạo Projector
        llm_hidden_size = self.llm.config.hidden_size  # Với TinyLlama là 2048
        self.projector = RecProjector(
            EMBEDDING_DIM, llm_hidden_size).to(self.llm.device)

    def forward(self, user_indices, item_indices, input_ids, attention_mask, labels=None):
        """
        user_indices: index của user trong batch
        item_indices: index của item trong batch
        input_ids: token ids của câu prompt (dạng text)
        """
        # B1: Lấy vector CF tương ứng
        u_emb = self.user_emb_matrix[user_indices]  # shape: (batch, 64)
        i_emb = self.item_emb_matrix[item_indices]  # shape: (batch, 64)

        # B2: Chiếu qua Projector -> Soft Tokens
        u_emb_proj = self.projector(u_emb).unsqueeze(
            1)  # shape: (batch, 1, 2048)
        i_emb_proj = self.projector(i_emb).unsqueeze(
            1)  # shape: (batch, 1, 2048)

        # B3: Nhúng text prompt (input_ids) thành vector
        # inputs_embeds là cách can thiệp sâu vào LLM
        inputs_embeds = self.llm.model.embed_tokens(input_ids)

        # B4: Ghép nối (Concatenate)
        # Cấu trúc mong muốn: [User_Vector] + [Prompt Text] + [Item_Vector] + [Explanation]
        # Ở đây làm đơn giản: Thay thế token giữ chỗ (placeholder) bằng vector.
        # Để đơn giản cho sinh viên, ta thường nối chuỗi:
        # Final_Embeds = [User_Proj] + [Text_Embeds] (Text chứa cả item info và explanation)

        # Chèn User Vector vào đầu câu
        inputs_embeds = torch.cat([u_emb_proj, inputs_embeds], dim=1)

        # Cập nhật Attention Mask (thêm 1 vì ta vừa chèn 1 token user)
        if attention_mask is not None:
            prefix_mask = torch.ones((attention_mask.shape[0], 1)).to(
                attention_mask.device)
            attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)

        # B5: Đưa vào LLM
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels  # Dùng để tính loss khi training
        )

        return outputs


# Khởi tạo mô hình
model = CollaborativeLLM(user_emb_matrix, item_emb_matrix)
logger.info("Đã khởi tạo Collaborative LLM thành công!")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token  # Fix lỗi padding của Llama


class ExplanationDataset(Dataset):
    def __init__(self, data, id_map, tokenizer, max_length=512):
        self.data = data
        self.id_map = id_map
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 1. Lấy Index cho Embedding
        # Lưu ý: user_id trong jsonl thường là 1, 2... cần trừ 1 để ra index 0, 1... (nếu file npy đánh số từ 0)
        u_idx = int(item['user_id']) - 1

        # Lấy item index từ map
        original_tmdb_id = item['target_id']  # ID trong jsonl
        # Nếu không tìm thấy ID phim, trả về 0 (xử lý lỗi cơ bản)
        i_idx = self.id_map.get(original_tmdb_id, 0)

        # 2. Tạo Prompt Text
        # Prompt này sẽ đi sau User Vector
        prompt_text = f"""History: {item['input_prompt']}
Target Movie: {item.get('target_title', 'Unknown')}
Explanation: {item['output_explanation']}"""

        # 3. Tokenize
        encodings = self.tokenizer(
            prompt_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        input_ids = encodings['input_ids'].squeeze(0)
        attention_mask = encodings['attention_mask'].squeeze(0)

        # Labels để tính Loss (LLM học sinh từ tiếp theo)
        labels = input_ids.clone()

        return {
            "user_indices": torch.tensor(u_idx, dtype=torch.long),
            "item_indices": torch.tensor(i_idx, dtype=torch.long),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


# Test Dataset
dataset = ExplanationDataset(train_data, id_to_index, tokenizer)
sample = dataset[0]
logger.info(f"Shape input_ids: {sample['input_ids'].shape}")

logger.info(f"User Index: {sample['user_indices']}")
