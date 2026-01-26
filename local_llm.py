"""Stage 2.3: Data Generation using Local LLM (Ollama/LM Studio)"""
import json
import pandas as pd
from tqdm import tqdm
from logger import setup_logger
from openai import OpenAI
from prompting import create_prompt  # File chứa hàm create_prompt của bạn

# --- CẤU HÌNH LOCAL LLM ---
logger = setup_logger()

# CẤU HÌNH CHO OLLAMA:
BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"  # Ollama không cần key, điền gì cũng được
MODEL_NAME = "llama3.1"  # Tên model bạn đã pull về

# HOẶC CẤU HÌNH CHO LM STUDIO (Nếu dùng thì bỏ comment dòng dưới):
# BASE_URL = "http://localhost:1234/v1"
# API_KEY = "lm-studio"
# MODEL_NAME = "local-model" # LM Studio thường tự nhận model đang load

# Khởi tạo Client
client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY
)

# --- CHUẨN BỊ DỮ LIỆU ---
# (Giữ nguyên logic chuẩn bị samples như bước trước để đảm bảo đúng định dạng)
logger.info("Đang đọc dữ liệu...")
try:
    meta_df = pd.read_csv("movie_metadata_rich.csv")
    ratings_df = pd.read_csv("ml-latest-small/ratings.csv")
    links_df = pd.read_csv("ml-latest-small/links.csv")

    # Gộp dữ liệu
    merged = pd.merge(
        ratings_df, links_df[['movieId', 'tmdbId']], on='movieId')
    full_data = pd.merge(merged, meta_df, on='tmdbId')
    full_data = full_data.sort_values(['userId', 'timestamp'])

    samples = []
    # Lấy 50 user để test trước
    unique_users = full_data['userId'].unique()

    for uid in unique_users:
        user_rows = full_data[full_data['userId'] == uid]
        if len(user_rows) >= 3:
            target = user_rows.iloc[-1].to_dict()
            history = user_rows.iloc[-6:-1].to_dict('records')
            samples.append({
                "user_id": int(uid),
                "history": history,
                "target": target
            })

    logger.info(f"Sẵn sàng chạy {len(samples)} mẫu trên Local LLM.")

except Exception as e:
    logger.error(f"Lỗi chuẩn bị dữ liệu: {e}")
    samples = []

# --- VÒNG LẶP SINH DỮ LIỆU ---
training_data = []
output_filename = "explanations_local.jsonl"

logger.info(f"Đang chạy model {MODEL_NAME} trên máy cá nhân...")

for sample in tqdm(samples):
    # 1. Tạo prompt
    try:
        prompt_content = create_prompt(sample['history'], sample['target'])
    except Exception as e:
        logger.error(f"Lỗi tạo prompt: {e}")
        continue

    try:
        # 2. Gọi Local API (Ollama/LM Studio)
        # Local LLM không có giới hạn 429, nên không cần sleep quá lâu
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "Bạn là chuyên gia điện ảnh, giải thích ngắn gọn bằng tiếng Việt."},
                {"role": "user", "content": prompt_content}
            ],
            temperature=0.7,
            max_tokens=300  # Giới hạn độ dài để chạy nhanh hơn
        )

        explanation = response.choices[0].message.content

        if explanation:
            # 3. Lưu kết quả
            entry = {
                "user_id": sample['user_id'],
                "target_id": sample['target'].get('tmdbId'),
                "input_prompt": prompt_content,
                "output_explanation": explanation.strip()
            }
            training_data.append(entry)

            # Lưu liên tục (Append mode)
            with open(output_filename, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    except Exception as e:
        logger.error(f"Lỗi khi chạy User {sample['user_id']}: {e}")
        # Mẹo: Kiểm tra xem Ollama/LM Studio có đang bật không

logger.info(f"Hoàn tất! Kiểm tra file {output_filename}")
