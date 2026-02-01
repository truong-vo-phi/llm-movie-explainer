"""
Stage 1: Script để huấn luyện mô hình SASRec trên dữ liệu MovieLens và trích xuất User & Item Embeddings.
Script này tối ưu hóa việc chuẩn bị dữ liệu, huấn luyện mô hình Sequential Recommendation
và trích xuất vector đặc trưng để sử dụng cho các stages sau.
"""

import os
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any, Optional

import pandas as pd
import torch
import numpy as np
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed, get_model, get_trainer

from path import Path
from logger import setup_logger

# Khởi tạo logger
logger = setup_logger()


@dataclass
class ModelConfig:
    """Cấu hình cho mô hình SASRec và quy trình huấn luyện."""
    # Môi trường
    gpu_id: int = 0
    use_gpu: bool = True
    seed: int = 2024
    state: str = 'INFO'
    reproducibility: bool = True

    # Cấu hình Dữ liệu
    data_path: str = 'dataset/'
    dataset_name: str = 'custom_data'
    load_columns: Dict[str, List[str]] = field(
        default_factory=lambda: {'inter': ['user_id', 'item_id', 'rating', 'timestamp']}
    )
    user_id_field: str = 'user_id'
    item_id_field: str = 'item_id'
    time_field: str = 'timestamp'

    # Tiền xử lý
    min_user_interactions: int = 5
    min_item_interactions: int = 5
    max_item_list_length: int = 50

    # Chiến lược đánh giá
    evaluation_args: Dict[str, Any] = field(
        default_factory=lambda: {
            'split': {'LS': 'valid_and_test'},
            'group_by': 'user',
            'order': 'TO',
            'mode': 'full'
        }
    )

    # Siêu tham số Mô hình
    model_name: str = 'SASRec'
    num_layers: int = 2
    num_heads: int = 2
    hidden_size: int = 256
    inner_size: int = 512
    dropout_prob: float = 0.1

    # Vòng lặp Huấn luyện
    epochs: int = 20
    train_batch_size: int = 2048
    learning_rate: float = 0.001
    loss_type: str = 'CE'
    early_stopping_step: int = 10

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi cấu hình sang dictionary form mà RecBole yêu cầu."""
        return {
            'gpu_id': self.gpu_id,
            'use_gpu': self.use_gpu,
            'seed': self.seed,
            'state': self.state,
            'reproducibility': self.reproducibility,
            'data_path': self.data_path,
            'dataset': self.dataset_name,
            'load_col': self.load_columns,
            'USER_ID_FIELD': self.user_id_field,
            'ITEM_ID_FIELD': self.item_id_field,
            'TIME_FIELD': self.time_field,
            'min_user_inter_num': self.min_user_interactions,
            'min_item_inter_num': self.min_item_interactions,
            'MAX_ITEM_LIST_LENGTH': self.max_item_list_length,
            'eval_args': self.evaluation_args,
            'model': self.model_name,
            'n_layers': self.num_layers,
            'n_heads': self.num_heads,
            'hidden_size': self.hidden_size,
            'inner_size': self.inner_size,
            'dropout_prob': self.dropout_prob,
            'epochs': self.epochs,
            'train_batch_size': self.train_batch_size,
            'learning_rate': self.learning_rate,
            'loss_type': self.loss_type,
            'early_stopping_step': self.early_stopping_step,
            # Các giá trị mặc định None cho RecBole
            'train_neg_sample_args': None,
            'eval_neg_sample_args': None,
        }


def patch_libraries():
    """
    Vá các lỗi tương thích giữa RecBole và các phiên bản mới của PyTorch/NumPy.
    RecBole cũ có thể gặp lỗi với Weights Only trong torch.load và các kiểu dữ liệu float_/int_ trong NumPy 2.0.
    """
    # 1. Patch PyTorch: Mặc định weights_only=False để tránh lỗi pickle
    try:
        _original_load = torch.load

        def safe_load(*args, **kwargs):
            if 'weights_only' not in kwargs:
                kwargs['weights_only'] = False
            return _original_load(*args, **kwargs)

        torch.load = safe_load
        logger.info("Đã vá lỗi tương thích torch.load (weights_only=False) thành công!")
    except Exception as e:
        logger.error(f"Lỗi patch Torch: {e}")

    # 2. Patch NumPy 2.0: Khôi phục các kiểu dữ liệu đã bị deprecated/removed
    print(f"NumPy Version: {np.__version__}")
    try:
        if not hasattr(np, 'float_'):
            np.float_ = np.float64
        if not hasattr(np, 'int_'):
            np.int_ = np.int64
        if not hasattr(np, 'bool_'):
            np.bool_ = bool
        if not hasattr(np, 'object_'):
            np.object_ = object
        if not hasattr(np, 'complex_'):
            np.complex_ = np.complex128
        if not hasattr(np, 'unicode_'):
            np.unicode_ = np.str_
        logger.info("Đã vá lỗi tương thích NumPy 2.0 thành công!")
    except Exception as e:
        logger.warning(f"Cảnh báo patch NumPy: {e}")


def prepare_data() -> Dict[str, str]:
    """
    Chuyển đổi dữ liệu gốc (ratings.csv, movies.csv) sang định dạng tương thích RecBole (.inter).
    Đồng thời tạo mapping giữa MovieID và Title.

    Returns:
        Dict[str, str]: Dictionary ánh xạ từ Original Movie ID sang Movie Title.
    """
    logger.info("Đang chuẩn bị dữ liệu...")

    if not os.path.exists(Path.ratings):
        logger.error(f"Không tìm thấy file {Path.ratings}. Vui lòng upload file này!")
        raise FileNotFoundError(f"{Path.ratings} not found.")

    # 1. Đọc file ratings.csv
    logger.info("Đọc file ratings.csv...")
    ratings_dataframe = pd.read_csv(Path.ratings)
    ratings_dataframe['movieId'] = ratings_dataframe['movieId'].astype(str)
    ratings_dataframe['userId'] = ratings_dataframe['userId'].astype(str)

    # Đổi tên cột theo chuẩn RecBole: user_id:token, item_id:token, rating:float
    interaction_dataframe = ratings_dataframe.rename(columns={
        'userId': 'user_id:token',
        'movieId': 'item_id:token',
        'rating': 'rating:float',
        'timestamp': 'timestamp:float'
    })

    # 2. Tạo thư mục output nếu chưa tồn tại
    if not os.path.exists(Path.output_dir):
        os.makedirs(Path.output_dir)
        logger.info(f"Tạo thư mục {Path.output_dir} để lưu dữ liệu.")

    # 3. Lưu file .inter (Tên file phải trùng tên datasetName trong config)
    inter_file_path = os.path.join(Path.output_dir, 'custom_data.inter')
    interaction_dataframe.to_csv(inter_file_path, index=False, sep='\t')
    logger.info(f"Dữ liệu đã được lưu vào {inter_file_path}")

    # 4. Xử lý Movie Map (Để sau này biết vector nào tương ứng phim gì)
    logger.info(f"Đang đọc {Path.movies} để tạo ID-Title map...")
    movies_dataframe = pd.read_csv(Path.movies)
    movies_dataframe['movieId'] = movies_dataframe['movieId'].astype(str)

    # Tạo từ điển {movieID: "Title (Year)"}
    movie_title_map = dict(zip(movies_dataframe['movieId'], movies_dataframe['title']))

    return movie_title_map


def train_sasrec_model() -> Tuple[Any, Any, Any, Config]:
    """
    Cấu hình và huấn luyện mô hình SASRec (Self-Attentive Sequential Recommendation).
    
    Returns:
        Tuple chứa:
        - model: Mô hình đã được huấn luyện.
        - dataset: Object dataset của RecBole.
        - test_data: Dataloader cho tập test.
        - config: Cấu hình RecBole đã sử dụng.
    """
    logger.info("Bắt đầu cấu hình và huấn luyện mô hình SASRec...")
    
    # Khởi tạo dataclass cấu hình
    model_config = ModelConfig()
    
    # Chuyển đổi sang dictionary cho RecBole
    config_dict = model_config.to_dict()

    # Khởi tạo RecBole Config & Dataset
    recbole_config = Config(model=model_config.model_name, dataset=model_config.dataset_name, 
                           config_dict=config_dict)
    
    # Thiết lập seed để đảm bảo kết quả tái lập được
    init_seed(recbole_config['seed'], recbole_config['reproducibility'])

    dataset = create_dataset(recbole_config)
    logger.info(f"Thống kê dữ liệu: {dataset}")

    # Chia dữ liệu Train/Valid/Test
    logger.info("Đang phân chia dữ liệu (Data Splitting)...")
    train_data, valid_data, test_data = data_preparation(recbole_config, dataset)

    # Khởi tạo Model
    logger.info("Khởi tạo Model từ cấu hình...")
    model = get_model(recbole_config['model'])(
        recbole_config, train_data.dataset).to(recbole_config['device'])

    # Bắt đầu quá trình huấn luyện
    logger.info("Bắt đầu huấn luyện (Training)...")
    trainer = get_trainer(recbole_config['MODEL_TYPE'], recbole_config['model'])(recbole_config, model)
    trainer.fit(train_data, valid_data, show_progress=True)

    # Đánh giá trên tập Test
    logger.info("Bắt đầu đánh giá (Testing)...")
    test_result = trainer.evaluate(test_data, show_progress=True)
    logger.info("\nKết quả Test (Độ chính xác của Teacher Model):")
    logger.info(test_result)

    return model, dataset, test_data, recbole_config


def extract_and_save_embeddings(model: Any, dataset: Any, test_data: Any, 
                              config: Config, movie_map: Dict[str, str]):
    """
    Trích xuất Embedding của User và Item từ mô hình đã huấn luyện và lưu xuống đĩa.

    Args:
        model: Mô hình SASRec đã huấn luyện.
        dataset: Dataset RecBole.
        test_data: Dataloader tập Test (dùng để trích xuất User Vector dựa trên lịch sử đầy đủ).
        config: RecBole Config.
        movie_map: Dictionary mapping từ Original ID sang Title.
    """
    logger.info("Bắt đầu trích xuất embeddings...")
    model.eval()

    # ---------------------------------------------------------
    # 1. Xuất Item Embeddings (Ei) - Đặc trưng tĩnh của phim
    # ---------------------------------------------------------
    item_embedding_matrix = model.item_embedding.weight.detach().cpu().numpy()

    # RecBole sử dụng token ID nội bộ (0, 1, 2...), cần map ngược lại ID gốc
    # Map: Original ID -> Token
    token_to_id = dataset.field2token_id['item_id']
    # Map: Token -> Original ID
    id_to_token = {v: k for k, v in token_to_id.items()}

    item_metadata_list = []
    
    # Duyệt qua từng token để map thông tin
    for token_idx in range(len(item_embedding_matrix)):
        if token_idx == 0:
            continue  # Token 0 thường là padding, bỏ qua
            
        original_id = id_to_token.get(token_idx, "Unknown")
        title = movie_map.get(str(original_id), f"Movie_{original_id}")
        
        item_metadata_list.append({
            'token_id': token_idx,
            'original_id': original_id,
            'title': title,
            'embedding': item_embedding_matrix[token_idx]
        })

    # ---------------------------------------------------------
    # 2. Xuất User Embeddings (Eu) - Đặc trưng người dùng (Dynamic)
    # ---------------------------------------------------------
    # Trong SASRec, User Embedding chính là 'Last Hidden State' của chuỗi item đã xem
    user_embeddings_dict = {}

    logger.info("Đang tính toán User Vector từ lịch sử xem (Inference trên tập Test)...")
    
    with torch.no_grad():
        for batch_index, batched_data in enumerate(test_data):
            interaction = batched_data[0].to(config['device'])

            # Lấy sequence item đầu vào và độ dài
            item_sequence = interaction[model.ITEM_SEQ]
            item_sequence_length = interaction[model.ITEM_SEQ_LEN]
            
            # Forward pass lấy output sequence
            sequence_output = model.forward(item_sequence, item_sequence_length)

            # Xử lý output để lấy last hidden state (trạng thái cuối cùng)
            # Output có thể là 2D [Batch, Hidden] hoặc 3D [Batch, Length, Hidden]
            if sequence_output.dim() == 2:
                # Model đã tự pooling hoặc lấy phần tử cuối
                last_hidden_state = sequence_output
            else:
                # Lấy phần tử tại vị trí cuối cùng thực tế (dựa vào length)
                last_position_index = item_sequence_length - 1
                batch_indices = torch.arange(sequence_output.shape[0], device=sequence_output.device)
                last_hidden_state = sequence_output[batch_indices, last_position_index, :]

            user_ids = interaction['user_id'].cpu().numpy()
            vectors = last_hidden_state.cpu().numpy()

            for user_id, vector in zip(user_ids, vectors):
                user_embeddings_dict[user_id] = vector

    logger.info(f"Hoàn thành! Đã trích xuất {len(item_metadata_list)} items và {len(user_embeddings_dict)} users.")

    # ---------------------------------------------------------
    # 3. Lưu trữ kết quả
    # ---------------------------------------------------------
    if not os.path.exists('saved_vectors'):
        os.makedirs('saved_vectors')
        logger.info("Đã tạo thư mục 'saved_vectors' để lưu embeddings.")

    # Lưu Item Embeddings Matrix (.npy)
    np.save('saved_vectors/item_embeddings.npy', item_embedding_matrix)
    
    # Lưu Metadata Items (.csv) để dễ dàng kiểm tra
    pd.DataFrame(item_metadata_list).drop(columns=['embedding']).to_csv(
        'saved_vectors/item_metadata.csv', index=False)
    
    # Lưu User Embeddings Matrix (.npy)
    # Lưu ý: Chuyển dict values thành list -> array. Thứ tự phụ thuộc vào việc sort keys hay không?
    # Để an toàn nhất, nên lưu dict hoặc đảm bảo index user khớp với matrix row.
    # Ở phiên bản gốc, code lưu list(values), ta giữ nguyên logic này nhưng clear hơn.
    np.save('saved_vectors/user_embeddings_matrix.npy',
            np.array(list(user_embeddings_dict.values())))

    logger.info("Dữ liệu vector đã được lưu thành công trong folder 'saved_vectors/'")


if __name__ == '__main__':
    # 0. Vá lỗi thư viện (Patching)
    patch_libraries()

    try:
        # 1. Chuẩn bị dữ liệu
        movie_title_map = prepare_data()

        # 2. Huấn luyện Model
        trained_model, rec_dataset, test_data_loader, configuration = train_sasrec_model()

        # 3. Trích xuất và lưu Embeddings
        extract_and_save_embeddings(trained_model, rec_dataset,
                                  test_data_loader, configuration, movie_title_map)

    except FileNotFoundError as error:
        logger.error("Lỗi File Không Tìm Thấy: Bạn cần upload file ratings.csv và movies.csv cùng cấp với script này!")
        logger.error(f"Chi tiết: {error}")
    except Exception as error:
        logger.error(f"Đã xảy ra lỗi không mong muốn: {error}")
