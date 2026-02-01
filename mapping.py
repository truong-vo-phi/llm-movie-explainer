"""
Stage 3.1: Load Embeddings and Mapping (Tải Embeddings và Mapping từ Giai đoạn 1)
Script này chịu trách nhiệm tải các vector embeddings đã được huấn luyện (user/item),
metadata ánh xạ ID và dữ liệu giải thích từ giai đoạn sinh dữ liệu (LLM).
"""

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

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


@dataclass(frozen=True)
class DataLoadingConfiguration:
    """
    Cấu hình đường dẫn đến các tập tin dữ liệu cần thiết.
    Sử dụng frozen=True để đảm bảo tính bất biến của cấu hình.
    """
    # Đường dẫn thư mục chứa vectors
    vectors_directory: Path = Path("saved_vectors")
    
    # Tên các tập tin cụ thể
    user_embeddings_filename: str = "user_embeddings_matrix.npy"
    item_embeddings_filename: str = "item_embeddings.npy"
    item_metadata_filename: str = "item_metadata.csv"
    explanations_filename: str = "explanations_local.jsonl"

    @property
    def user_embeddings_path(self) -> Path:
        return self.vectors_directory / self.user_embeddings_filename

    @property
    def item_embeddings_path(self) -> Path:
        return self.vectors_directory / self.item_embeddings_filename

    @property
    def item_metadata_path(self) -> Path:
        return self.vectors_directory / self.item_metadata_filename
    
    @property
    def explanations_path(self) -> Path:
        return Path(self.explanations_filename)


@dataclass
class CollaborativeDataNode:
    """
    Lớp chứa dữ liệu đã được tải vào bộ nhớ.
    Đóng gói tất cả các thành phần dữ liệu liên quan để dễ dàng truy cập.
    """
    user_embedding_matrix: np.ndarray
    item_embedding_matrix: np.ndarray
    id_mapping_dictionary: Dict[int, int]  # Mapping: Original ID -> Matrix Index
    training_samples: List[Dict[str, Any]]

    def log_statistics(self):
        """Ghi log thống kê cơ bản về dữ liệu đã tải."""
        logger.info(f"Kích thước User Embedding Matrix: {self.user_embedding_matrix.shape}")
        logger.info(f"Kích thước Item Embedding Matrix: {self.item_embedding_matrix.shape}")
        logger.info(f"Kích thước từ điển Mapping: {len(self.id_mapping_dictionary)} items")
        logger.info(f"Số lượng mẫu huấn luyện (explanations): {len(self.training_samples)}")
        if self.training_samples:
            logger.info(f"Ví dụ mẫu đầu tiên: {self.training_samples[0]}")


class DataLoaderService:
    """
    Dịch vụ chịu trách nhiệm tải và kiểm tra tính toàn vẹn của dữ liệu đầu vào.
    """
    
    def __init__(self, config: DataLoadingConfiguration):
        self.config = config

    def load_user_embeddings(self) -> np.ndarray:
        """Tải ma trận embedding của người dùng."""
        if not self.config.user_embeddings_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {self.config.user_embeddings_path}")
        return np.load(str(self.config.user_embeddings_path))

    def load_item_embeddings(self) -> np.ndarray:
        """Tải ma trận embedding của sản phẩm (phim)."""
        if not self.config.item_embeddings_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {self.config.item_embeddings_path}")
        return np.load(str(self.config.item_embeddings_path))

    def create_id_mapping(self) -> Dict[int, int]:
        """
        Tạo từ điển ánh xạ từ ID gốc sang ID chỉ mục (Index) trong ma trận embedding.
        Đọc từ file metadata CSV.
        """
        if not self.config.item_metadata_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file metadata: {self.config.item_metadata_path}")
            
        item_metadata_dataframe = pd.read_csv(self.config.item_metadata_path)
        
        # Tạo mapping: Original ID (cột original_id) -> Matrix Index (cột token_id)
        # Giả định: token_id trong file khớp với index của mảng numpy
        mapping = dict(zip(item_metadata_dataframe['original_id'], item_metadata_dataframe['token_id']))
        return mapping

    def load_explanation_data(self) -> List[Dict[str, Any]]:
        """Tải dữ liệu giải thích từ file JSON Lines."""
        if not self.config.explanations_path.exists():
            logger.warning(f"File giải thích chưa tồn tại: {self.config.explanations_path}. Trả về list rỗng.")
            return []

        data_list = []
        with open(self.config.explanations_path, 'r', encoding='utf-8') as file_handle:
            for line in file_handle:
                if line.strip():
                    data_list.append(json.loads(line))
        return data_list

    def load_all_data(self) -> CollaborativeDataNode:
        """Quy trình tải toàn bộ dữ liệu cần thiết."""
        logger.info("Bắt đầu tải dữ liệu embeddings và mapping...")
        
        user_emb = self.load_user_embeddings()
        item_emb = self.load_item_embeddings()
        mapping_dict = self.create_id_mapping()
        explanations = self.load_explanation_data()

        data_node = CollaborativeDataNode(
            user_embedding_matrix=user_emb,
            item_embedding_matrix=item_emb,
            id_mapping_dictionary=mapping_dict,
            training_samples=explanations
        )
        
        data_node.log_statistics()
        logger.info("✅ Tải dữ liệu thành công.")
        
        return data_node


def run_data_loading_process():
    """Hàm chính để kiểm tra quy trình load dữ liệu."""
    try:
        config = DataLoadingConfiguration()
        loader = DataLoaderService(config)
        data_node = loader.load_all_data()
        
        # Trả về data_node để các module khác có thể import và sử dụng hàm này
        return data_node
    except Exception as e:
        logger.error(f"Lỗi trong quá trình tải dữ liệu: {e}")
        return None


if __name__ == "__main__":
    run_data_loading_process()
