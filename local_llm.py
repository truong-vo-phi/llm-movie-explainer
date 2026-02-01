"""
Stage 2.3: Data Generation using Local LLM (Ollama/LM Studio).
Mô-đun này thực hiện việc sinh dữ liệu giải thích tự động sử dụng mô hình ngôn ngữ chạy cục bộ (như Llama 3 via Ollama).
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from prompting import create_explanation_prompt

# Thiết lập Logger
try:
    from logger import setup_logger
    logger = setup_logger()
except ImportError:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)


@dataclass
class LLMConfiguration:
    """
    Cấu hình kết nối tới Local LLM (Ollama hoặc LM Studio).
    """
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"  # Ollama không yêu cầu key cụ thể
    model_name: str = "llama3.1"
    
    # Các tham số sinh văn bản (Inference parameters)
    temperature: float = 0.7
    max_tokens: int = 300
    
    # Đường dẫn file kết quả
    output_file_path: Path = Path("explanations_local.jsonl")


@dataclass
class TrainingSample:
    """
    Đại diện cho một mẫu dữ liệu huấn luyện.
    Bao gồm thông tin user, lịch sử xem và phim mục tiêu.
    """
    user_id: int
    history_items: List[Dict[str, Any]]
    target_item: Dict[str, Any]


class DataGenerator:
    """
    Lớp quản lý quy trình chuẩn bị dữ liệu và sinh nội dung từ LLM.
    """
    
    def __init__(self, config: LLMConfiguration):
        self.config = config
        self.client = OpenAI(
            base_url=self.config.base_url,
            api_key=self.config.api_key
        )
        logger.info(f"Đã khởi tạo LLM Client tại {self.config.base_url}, Model: {self.config.model_name}")

    def load_and_prepare_data(self) -> List[TrainingSample]:
        """
        Đọc dữ liệu từ các file CSV, ghép bảng và tạo các mẫu (samples) cho quá trình sinh dữ liệu.
        
        Trả về:
            Danh sách các đối tượng TrainingSample.
        """
        logger.info("Đang tiến hành đọc và xử lý dữ liệu nguồn...")
        try:
            # Kiểm tra sự tồn tại của các file cẩn thiết
            required_files = ["movie_metadata_rich.csv", "ml-latest-small/ratings.csv", "ml-latest-small/links.csv"]
            for f in required_files:
                if not os.path.exists(f):
                    raise FileNotFoundError(f"Không tìm thấy file: {f}")

            # Đọc dữ liệu
            metadata_df = pd.read_csv("movie_metadata_rich.csv")
            ratings_df = pd.read_csv("ml-latest-small/ratings.csv")
            links_df = pd.read_csv("ml-latest-small/links.csv")

            # Ghép (Merge) dữ liệu để có thông tin TMDB ID
            ratings_with_tmdb = pd.merge(
                ratings_df, 
                links_df[['movieId', 'tmdbId']], 
                on='movieId'
            )
            
            # Ghép với metadata chi tiết
            full_dataset = pd.merge(ratings_with_tmdb, metadata_df, on='tmdbId')
            
            # Sắp xếp theo User và Thời gian để đảm bảo thứ tự lịch sử
            full_dataset = full_dataset.sort_values(['userId', 'timestamp'])

            samples: List[TrainingSample] = []
            
            # Lấy danh sách user duy nhất
            unique_user_ids = full_dataset['userId'].unique()

            # Logic tạo mẫu: Với mỗi user, lấy phim cuối cùng làm target, 5 phim trước đó làm lịch sử
            for user_id in unique_user_ids:
                user_history_rows = full_dataset[full_dataset['userId'] == user_id]
                
                # Yêu cầu tối thiểu 3 phim để có context (dù logic cũ lấy -6:-1, ta giữ nguyên logic này)
                if len(user_history_rows) >= 3:
                    target_movie = user_history_rows.iloc[-1].to_dict()
                    
                    # Lấy tối đa 5 phim trước phim cuối cùng
                    history_movies = user_history_rows.iloc[-6:-1].to_dict('records')
                    
                    samples.append(TrainingSample(
                        user_id=int(user_id),
                        history_items=history_movies,
                        target_item=target_movie
                    ))

            logger.info(f"Đã chuẩn bị xong {len(samples)} mẫu dữ liệu để xử lý.")
            return samples

        except Exception as e:
            logger.exception(f"Gặp lỗi nghiêm trọng khi chuẩn bị dữ liệu: {e}")
            return []

    def generate_explanations(self, samples: List[TrainingSample]) -> None:
        """
        Chạy vòng lặp gửi prompt tới LLM và lưu kết quả.
        
        Tham số:
            samples: Danh sách các mẫu dữ liệu cần sinh giải thích.
        """
        if not samples:
            logger.warning("Danh sách mẫu trống. Dừng quy trình.")
            return

        logger.info(f"Bắt đầu quy trình sinh dữ liệu với model {self.config.model_name}...")
        
        # Đảm bảo file được tạo mới hoặc ghi nối tiếp đúng cách (ở đây dùng append)
        # Nếu muốn reset file mỗi lần chạy, có thể thêm logic xóa file ở đây
        
        progress_bar = tqdm(samples, desc="Generating Explanations")
        for sample in progress_bar:
            try:
                # 1. Tạo Prompt sử dụng module prompting
                prompt_content = create_explanation_prompt(
                    user_history_movies=sample.history_items, 
                    target_movie_info=sample.target_item
                )
            except Exception as e:
                logger.error(f"Lỗi khi tạo prompt cho User {sample.user_id}: {e}")
                continue

            try:
                # 2. Gửi yêu cầu tới LLM
                response = self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=[
                        {
                            "role": "system", 
                            "content": "Bạn là chuyên gia điện ảnh, giải thích ngắn gọn bằng tiếng Việt."
                        },
                        {"role": "user", "content": prompt_content}
                    ],
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens
                )

                explanation_text = response.choices[0].message.content

                if explanation_text:
                    # 3. Đóng gói kết quả
                    result_entry = {
                        "user_id": sample.user_id,
                        "target_id": sample.target_item.get('tmdbId'),
                        "input_prompt": prompt_content,
                        "output_explanation": explanation_text.strip()
                    }

                    # 4. Ghi trực tiếp xuống file (Streaming write) để tránh mất dữ liệu nếu crash
                    with open(self.config.output_file_path, "a", encoding="utf-8") as file_handle:
                        file_handle.write(json.dumps(result_entry, ensure_ascii=False) + "\n")
            
            except Exception as api_error:
                logger.error(f"Lỗi API khi xử lý User {sample.user_id}: {api_error}")
                # Kiểm tra kết nối tới Local Server
                # Có thể thêm logic break nếu lỗi kết nối liên tục

        logger.info(f"✅ Hoàn tất! Vui lòng kiểm tra kết quả tại: {self.config.output_file_path}")


def run_generation_pipeline():
    """Hàm chính để thực thi pipeline."""
    # Khởi tạo cấu hình (Có thể thay đổi tham số tại đây hoặc load từ env)
    config = LLMConfiguration()
    
    generator = DataGenerator(config)
    
    # Bước 1: Chuẩn bị dữ liệu
    training_samples = generator.load_and_prepare_data()
    
    # Bước 2: Sinh nội dung
    generator.generate_explanations(training_samples)


if __name__ == "__main__":
    run_generation_pipeline()
