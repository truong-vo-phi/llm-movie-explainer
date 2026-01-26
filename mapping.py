"""Stage 3.1: Load Embeddings and Mapping from Giai đoạn 1"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import json
from logger import setup_logger

logger = setup_logger()

# 1. Load các file Embeddings (Kết quả Giai đoạn 1)
# User Embedding shape: (610, 64) - giả sử có 610 user
user_emb_matrix = np.load('saved_vectors/user_embeddings_matrix.npy')
# Item Embedding shape: (9725, 64) - giả sử có 9725 phim
item_emb_matrix = np.load('saved_vectors/item_embeddings.npy')

logger.info(f"User Emb Shape: {user_emb_matrix.shape}")
logger.info(f"Item Emb Shape: {item_emb_matrix.shape}")

# 2. Load Metadata để mapping ID (Quan trọng)
# item_metadata.csv giúp map từ ID gốc (trong file jsonl) sang index của matrix
item_meta = pd.read_csv('saved_vectors/item_metadata.csv')

# Tạo dictionary để tra cứu nhanh: Original ID -> Matrix Index (token_id)
# Lưu ý: Bạn cần kiểm tra xem token_id trong file bắt đầu từ 0 hay 1.
# Giả sử trong code này token_id khớp với index của mảng numpy.
id_to_index = dict(zip(item_meta['original_id'], item_meta['token_id']))

# 3. Load dữ liệu giải thích (Kết quả Giai đoạn 2)
train_data = []
with open('explanations_local.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        train_data.append(json.loads(line))

logger.info(f"Số lượng mẫu huấn luyện: {len(train_data)}")
logger.info("Ví dụ mẫu đầu tiên:", train_data[0])
