"""Stage 5.1: Inference"""
import torch
from transformers import AutoTokenizer
from peft import PeftModel
import json
from tqdm import tqdm
import pandas as pd

# Import các module cũ
from mapping import user_emb_matrix, item_emb_matrix, id_to_index, item_meta
from collaborative_llm import CollaborativeLLM, MODEL_NAME, EMBEDDING_DIM
from data_prep import AlignmentDataset  # Dùng lại logic xử lý text
from logger import setup_logger

logger = setup_logger()

# Cấu hình
TEST_FILE = 'explanations_local.jsonl'  # File chứa dữ liệu test (Ground Truth)
OUTPUT_FILE = 'generated_evaluations.jsonl'
MAX_NEW_TOKENS = 100  # Độ dài lời giải thích model sinh ra
NUM_SAMPLES = 50  # Số lượng mẫu để test (chạy hết thì để None)

# 1. Load Model Gốc & Projector
logger.info("--> Đang tải Model nền...")
base_model = CollaborativeLLM(user_emb_matrix, item_emb_matrix)

# 2. Load Trọng số đã Train (LoRA + Projector)
logger.info("--> Đang tải Checkpoint đã train...")
# Đường dẫn đến checkpoint tốt nhất bạn đã lưu ở Giai đoạn 4
CHECKPOINT_DIR = "./checkpoints"
# Lưu ý: Bạn cần xác định epoch nào tốt nhất, ví dụ epoch 3
EPOCH_BEST = 3

# Load Projector weights
projector_path = f"{CHECKPOINT_DIR}/projector_llama3_ep{EPOCH_BEST}.pth"
base_model.projector.load_state_dict(torch.load(projector_path))

# Load LoRA weights
lora_path = f"{CHECKPOINT_DIR}/lora_llama3_ep{EPOCH_BEST}"
model = PeftModel.from_pretrained(base_model.llm, lora_path)

# Chuyển sang chế độ đánh giá (Eval)
model.eval()
device = base_model.llm.device
# 3. Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 4. Hàm sinh văn bản (Inference)


def generate_explanation(user_id, target_tmdb_id, history_text, target_title):
    # Lấy index
    u_idx = int(user_id) - 1
    i_idx = id_to_index.get(target_tmdb_id, 0)

    # Tạo Prompt Text (Giống hệt lúc train nhưng BỎ phần Explanation phía sau đi)
    # Cấu trúc: [User_Emb] + History... + [Item_Emb] + [Title] + "Explanation:"

    text_part_a = f"{history_text}\nTarget Movie: "
    # Dừng ở đây để model viết tiếp
    text_part_b = f" {target_title}.\nExplanation:"

    # Tokenize
    tokens_a = tokenizer(text_part_a, return_tensors='pt',
                         add_special_tokens=False)['input_ids'].to(device)
    tokens_b = tokenizer(text_part_b, return_tensors='pt',
                         add_special_tokens=False)['input_ids'].to(device)

    # Embeddings
    with torch.no_grad():
        u_emb = base_model.user_emb_matrix[torch.tensor([u_idx]).to(device)]
        i_emb = base_model.item_emb_matrix[torch.tensor([i_idx]).to(device)]

        target_dtype = model.dtype

        u_proj = base_model.projector(u_emb).view(1, 1, -1).to(target_dtype)
        i_proj = base_model.projector(i_emb).view(1, 1, -1).to(target_dtype)

        embedding_layer = model.get_input_embeddings()
        emb_a = embedding_layer(tokens_a)
        emb_b = embedding_layer(tokens_b)

        # Ghép chuỗi input cho hàm generate
        inputs_embeds = torch.cat([u_proj, emb_a, i_proj, emb_b], dim=1)

        # Gọi hàm generate
        outputs = model.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,  # Lấy mẫu ngẫu nhiên để văn bản tự nhiên hơn
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

        # Decode kết quả
        # outputs trả về token ids, ta cần decode
        # Lưu ý: outputs của generate khi dùng inputs_embeds sẽ CHỈ chứa các token MỚI sinh ra
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return generated_text


# 5. Chạy vòng lặp test
logger.info("--> Bắt đầu sinh giải thích...")
results = []

# Load dữ liệu test
with open(TEST_FILE, 'r', encoding='utf-8') as f:
    lines = f.readlines()
    if NUM_SAMPLES:
        lines = lines[:NUM_SAMPLES]  # Chỉ chạy thử 50 mẫu

for line in tqdm(lines):
    item = json.loads(line)

    # Lấy title phim mục tiêu
    t_id = item['target_id']
    t_row = item_meta[item_meta['original_id'] == t_id]
    target_title = t_row.iloc[0]['title'] if not t_row.empty else "Unknown"

    try:
        gen_text = generate_explanation(
            item['user_id'],
            item['target_id'],
            item['input_prompt'],
            target_title
        )

        results.append({
            "user_id": item['user_id'],
            "target_id": item['target_id'],
            "target_title": target_title,
            "ground_truth": item['output_explanation'],
            "generated": gen_text.strip()
        })
    except Exception as e:
        logger.error(f"Lỗi mẫu {item['user_id']}: {e}")

# Lưu kết quả
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

logger.info(f"Đã lưu kết quả sinh văn bản vào {OUTPUT_FILE}")
