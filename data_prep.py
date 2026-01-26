# """Stage 4.2: Dataset Preparation (Optimized for Llama 3 & 16GB VRAM)"""
# import json
# import torch
# import random # <--- Import thêm
# from torch.utils.data import Dataset
# import pandas as pd

# # Load metadata để map ID
# from mapping import id_to_index, item_meta

# # --- TỐI ƯU HÓA: Chuyển Metadata sang Dict để tra cứu nhanh hơn ---
# # Giả sử item_meta là DataFrame, ta chuyển nó thành Dict: {tmdb_id: title}
# # Nếu item_meta đã là dict rồi thì bỏ qua bước này
# if isinstance(item_meta, pd.DataFrame):
#     meta_dict = pd.Series(item_meta.title.values,
#                           index=item_meta.original_id).to_dict()
# else:
#     meta_dict = item_meta


# class AlignmentDataset(Dataset):
#     def __init__(self, jsonl_file, tokenizer, max_length=256):
#         self.data = []
#         with open(jsonl_file, 'r', encoding='utf-8') as f:
#             for line in f:
#                 self.data.append(json.loads(line))

#         self.tokenizer = tokenizer
#         # Giới hạn mỗi phần (Prompt và Explanation) chỉ dài tối đa 256 token
#         # Tổng cộng input vào model sẽ khoảng 512 token -> An toàn cho GPU 16GB
#         self.max_length = max_length

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         item = self.data[idx]

#         # 1. Lấy Index Embeddings
#         # user_id trong jsonl thường string "1", cần int(1) - 1 -> index 0
#         try:
#             u_idx = int(item['user_id']) - 1
#         except:
#             u_idx = 0  # Fallback nếu lỗi data

#         # Target Item ID
#         tmdb_id = item['target_id']
#         # 0 là index mặc định nếu không tìm thấy
#         i_idx = id_to_index.get(tmdb_id, 0)

#         # Lấy tên phim target từ Dict đã tối ưu
#         target_title = meta_dict.get(tmdb_id, "Unknown Movie")

#         # 2. Xây dựng Prompt Văn bản
#         history_text = item['input_prompt']
#         explanation_text = item['output_explanation']

#         # Phần A: Trước khi chèn Item Embedding
#         # Ví dụ: "History: Iron Man, Hulk. Target Movie: "
#         text_part_a = f"User History: {history_text}\nTarget Movie: "

#         # Phần B: Sau khi chèn Item Embedding (Gồm tên phim và lời giải thích)
#         # Ví dụ: "Captain America. Explanation: Because you like action..."
#         text_part_b = f" {target_title}.\nExplanation: {explanation_text}"

#         # 3. Tokenize & Fix OOM (QUAN TRỌNG NHẤT)
#         # Bắt buộc phải có truncation=True và padding='max_length'

#         # Tokenize phần A
#         tokenized_a = self.tokenizer(
#             text_part_a,
#             truncation=True,
#             max_length=self.max_length,  # Cắt nếu quá dài
#             padding="max_length",       # Đệm nếu quá ngắn
#             add_special_tokens=False,   # Không thêm BOS/EOS tự động để ta tự kiểm soát
#             return_tensors='pt',
#             # truncation=True,    # <--- BẮT BUỘC
#             # max_length=512      # <--- BẮT BUỘC (Giới hạn 512 token thôi)
#         )
#         tokens_a = tokenized_a['input_ids'].squeeze(0)

#         # Tokenize phần B
#         tokenized_b = self.tokenizer(
#             text_part_b,
#             truncation=True,
#             max_length=self.max_length,
#             padding="max_length",
#             add_special_tokens=False,
#             return_tensors='pt'
#         )
#         tokens_b = tokenized_b['input_ids'].squeeze(0)

#         return {
#             "user_indices": torch.tensor(u_idx, dtype=torch.long),
#             "item_indices": torch.tensor(i_idx, dtype=torch.long),
#             "tokens_a": tokens_a,
#             "tokens_b": tokens_b
#         }

# # --- HÀM GOM BATCH (Fix lỗi TypeError) ---


# def collate_fn(batch):
#     """
#     Chuyển list các mẫu đơn lẻ thành một batch dictionary chứa Tensor.
#     """
#     # Gom User Index và Item Index
#     user_indices = torch.tensor([item['user_indices']
#                                 for item in batch], dtype=torch.long)
#     item_indices = torch.tensor([item['item_indices']
#                                 for item in batch], dtype=torch.long)

#     # Gom Tokens (Dùng stack vì các token đã được pad cùng độ dài 256 ở trên)
#     tokens_a = torch.stack([item['tokens_a'] for item in batch])
#     tokens_b = torch.stack([item['tokens_b'] for item in batch])

#     return {
#         'user_indices': user_indices,
#         'item_indices': item_indices,
#         'tokens_a': tokens_a,
#         'tokens_b': tokens_b
#     }

"""Stage 4.2: Dataset Preparation (Optimized for Llama 3 & 16GB VRAM)"""
import json
import torch
import random
import pandas as pd
from torch.utils.data import Dataset

# --- IMPORT DỮ LIỆU TỪ MAPPING ---
try:
    from mapping import id_to_index, item_meta
except ImportError:
    # Fallback nếu test độc lập không có file mapping
    print("Cảnh báo: Không tìm thấy file 'mapping.py'. Dùng dữ liệu giả lập.")
    id_to_index = {}
    item_meta = {}

# --- TỐI ƯU HÓA: PRE-CALCULATE METADATA ---
# Chuyển DataFrame sang Dict ngay khi import file để tra cứu O(1)
# Biến meta_dict này sẽ được dùng chung bởi class Dataset
meta_dict = {}

if isinstance(item_meta, pd.DataFrame):
    # Kiểm tra xem có cột 'title' và 'original_id' không
    if 'title' in item_meta.columns and 'original_id' in item_meta.columns:
        meta_dict = pd.Series(
            item_meta.title.values,
            index=item_meta.original_id
        ).to_dict()
elif isinstance(item_meta, dict):
    meta_dict = item_meta


class AlignmentDataset(Dataset):
    def __init__(self, jsonl_file, tokenizer, max_length=256, sample_rate=1.0):
        """
        Args:
            jsonl_file: Đường dẫn file dữ liệu
            tokenizer: HuggingFace Tokenizer
            max_length: Độ dài tối đa cho mỗi phần (History/Explanation)
            sample_rate: Tỷ lệ lấy mẫu (0.0 - 1.0) dùng để test nhanh
        """
        self.data = []
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            all_lines = f.readlines()

        # Sampling (Lấy mẫu ngẫu nhiên nếu cần)
        if sample_rate < 1.0:
            num_samples = int(len(all_lines) * sample_rate)
            sampled_lines = random.sample(all_lines, num_samples)
            print(
                f"--> [Dataset] Đã lấy mẫu: {len(sampled_lines)}/{len(all_lines)} dòng ({sample_rate*100}%)")
        else:
            sampled_lines = all_lines

        for line in sampled_lines:
            self.data.append(json.loads(line))

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.meta_dict = meta_dict  # Tham chiếu đến biến toàn cục đã xử lý ở trên

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 1. Lấy Index User
        try:
            u_idx = int(item['user_id']) - 1
        except (ValueError, KeyError):
            u_idx = 0

        # 2. Lấy Index Item
        tmdb_id = item['target_id']
        i_idx = id_to_index.get(tmdb_id, 0)

        # Lấy tên phim từ Dict (Tra cứu cực nhanh)
        target_title = self.meta_dict.get(tmdb_id, "Unknown Movie")

        # 3. Xây dựng Prompt
        history_text = item.get('input_prompt', "")
        explanation_text = item.get('output_explanation', "")

        text_part_a = f"User History: {history_text}\nTarget Movie: "
        text_part_b = f" {target_title}.\nExplanation: {explanation_text}"

        # 4. Tokenize
        # Sử dụng padding="max_length" để đảm bảo output có kích thước cố định
        # Điều này giúp collate_fn dùng torch.stack được (nhanh hơn pad dynamic)

        tokenized_a = self.tokenizer(
            text_part_a,
            truncation=True,        # Cắt nếu dài hơn max_length
            max_length=self.max_length,
            padding="max_length",   # Đệm nếu ngắn hơn max_length
            add_special_tokens=False,
            return_tensors='pt'
        )

        tokenized_b = self.tokenizer(
            text_part_b,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            add_special_tokens=False,
            return_tensors='pt'
        )

        # squeeze(0) để loại bỏ chiều batch (1, seq_len) -> (seq_len)
        return {
            "user_indices": torch.tensor(u_idx, dtype=torch.long),
            "item_indices": torch.tensor(i_idx, dtype=torch.long),
            "tokens_a": tokenized_a['input_ids'].squeeze(0),
            "tokens_b": tokenized_b['input_ids'].squeeze(0)
        }

# --- HÀM GOM BATCH ---


def collate_fn(batch):
    """
    Chuyển list các mẫu đơn lẻ thành một batch Tensor.
    """
    # Gom User Index và Item Index
    user_indices = torch.tensor([item['user_indices']
                                for item in batch], dtype=torch.long)
    item_indices = torch.tensor([item['item_indices']
                                for item in batch], dtype=torch.long)

    # Gom Tokens
    # Dùng torch.stack vì tất cả token đã được pad về cùng độ dài (self.max_length)
    tokens_a = torch.stack([item['tokens_a'] for item in batch])
    tokens_b = torch.stack([item['tokens_b'] for item in batch])

    return {
        'user_indices': user_indices,
        'item_indices': item_indices,
        'tokens_a': tokens_a,
        'tokens_b': tokens_b
    }
