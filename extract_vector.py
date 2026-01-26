"""
Stage 1: Script để huấn luyện mô hình SASRec trên dữ liệu MovieLens và trích xuất User & Item Embeddings.
"""
import os
import pickle
import pandas as pd
import torch
import numpy as np
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed, get_model, get_trainer
from path import Path
from logger import setup_logger

logger = setup_logger()

# Nguyên nhân: PyTorch mới mặc định weights_only=True làm lỗi RecBole
try:
    _original_load = torch.load
    """Patch torch.load để weights_only=False theo mặc định."""
    def safe_load(*args, **kwargs):
        # Ép buộc weights_only=False nếu không được chỉ định
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)

    torch.load = safe_load
    logger.info(
        "Đã vá lỗi tương thích torch.load (weights_only=False) thành công!")
except Exception as e:
    logger.error("Lỗi patch Torch: %s", e)

# RecBole sử dụng các thuộc tính cũ (float_, int_) đã bị xóa trong NumPy 2.0
# Chúng ta gán lại thủ công các thuộc tính này để RecBole hoạt động bình thường
print(f"NumPy Version: {np.__version__}")
try:
    if not hasattr(np, 'float_'):
        np.float_ = np.float64
    if not hasattr(np, 'int_'):
        np.int_ = np.int64
    if not hasattr(np, 'bool_'):
        np.bool_ = bool  # np.bool cũng bị xóa, dùng bool của Python hoặc np.bool8
    if not hasattr(np, 'object_'):
        np.object_ = object
    if not hasattr(np, 'complex_'):
        np.complex_ = np.complex128
    if not hasattr(np, 'unicode_'):
        np.unicode_ = np.str_
    logger.info("Đã vá lỗi tương thích NumPy 2.0 thành công!")
except Exception as e:
    logger.warning("Cảnh báo patch NumPy: %s", e)


def prepare_data() -> dict[int, str]:
    """Chuyển đổi ratings.csv và movies.csv sang định dạng RecBole"""
    logger.info("Preparing data...")

    if not os.path.exists(Path.ratings):
        logger.error(
            "Không tìm thấy file %s. Vui lòng upload file này!", Path.ratings)
        raise FileNotFoundError(f"{Path.ratings} not found.")

    # 1. Read ratings.csv
    logger.info("Đọc file ratings.csv...")
    ratings_df = pd.read_csv(Path.ratings)
    ratings_df['movieId'] = ratings_df['movieId'].astype(
        str)  # Ép kiểu tương tự
    ratings_df['userId'] = ratings_df['userId'].astype(str)

    # Đổi tên cột theo chuẩn RecBole
    # RecBole cần: user_id: token, item_id: token, rating: float
    inter_df = ratings_df.rename(columns={
        'userId': 'user_id:token',
        'movieId': 'item_id:token',
        'rating': 'rating:float',
        'timestamp': 'timestamp:float'
    })

    # 2. Create output directory
    if not os.path.exists(Path.output_dir):
        os.makedirs(Path.output_dir)
        logger.info("Tạo thư mục %s để lưu dữ liệu.", Path.output_dir)

    # 3. Lưu file .inter (Tên file phải trùng tên dataset trong config)
    inter_file = os.path.join(Path.output_dir, 'custom_data.inter')
    inter_df.to_csv(inter_file, index=False, sep='\t')
    logger.info("Dữ liệu đã được lưu vào %s", inter_file)

    # 4. Xử lý Movie Map (Để sau này biết vector nào là phim gì)
    logger.info("Đang đọc %s để tạo ID-Title map...", Path.movies)
    movies_df = pd.read_csv(Path.movies)
    movies_df['movieId'] = movies_df['movieId'].astype(str)

    # Tạo từ điển {movieID: "Title (Year)"}
    movie_map = dict(zip(movies_df['movieId'], movies_df['title']))

    return movie_map


def train_sasrec() -> tuple[torch.nn.Module, any, any, Config]:
    """Huấn luyện mô hình SASRec trên dataset đã chuẩn bị."""
    logger.info("Bắt đầu huấn luyện mô hình SASRec...")
    # Cấu hình tham số cho mô hình
    config_dict = {
        # Environment
        'gpu_id': 0,
        'use_gpu': True,
        'seed': 2024,
        'state': 'INFO',
        'reproducibility': True,

        # Data Loading
        'data_path': 'dataset/',
        'dataset': 'custom_data',
        'load_col': {'inter': ['user_id', 'item_id', 'rating', 'timestamp']},
        'USER_ID_FIELD': 'user_id',
        'ITEM_ID_FIELD': 'item_id',
        'TIME_FIELD': 'timestamp',

        # Tiền xử lý: Lọc user/item ít tương tác để giảm nhiễu
        'min_user_inter_num': 5,
        'min_item_inter_num': 5,

        # Sequence Settings (Quan trọng cho SASRec)
        'MAX_ITEM_LIST_LENGTH': 50,  # Chỉ nhìn lại 50 phim gần nhất

        # Chiến lược chia tập Train/Test: Leave-One-Out theo thời gian
        'eval_args': {
            'split': {'LS': 'valid_and_test'},
            'group_by': 'user',
            'order': 'TO',
            'mode': 'full'
        },

        # Model Hyperparameters
        'model': 'SASRec',
        'n_layers': 2,           # Model nhẹ, 2 lớp transformer
        'n_heads': 2,
        'hidden_size': 256,       # Kích thước vector embedding (Eu, Ei)
        'inner_size': 512,
        'dropout_prob': 0.1,

        # Training loop
        'epochs': 20,
        'train_batch_size': 2048,
        'learning_rate': 0.001,
        'loss_type': 'CE',
        'train_neg_sample_args': None,
        'eval_neg_sample_args': None,

        'early_stopping_step': 10
    }

    # Khởi tạo Config & Dataset
    config = Config(model='SASRec', dataset='custom_data',
                    config_dict=config_dict)
    init_seed(config['seed'], config['reproducibility'])

    dataset = create_dataset(config)
    logger.info("Thống kê dữ liệu: %s", dataset)

    # Chia dữ liệu
    logger.info("Chia dữ liệu...")
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # Khởi tạo Model
    logger.info("Khởi tạo Model...")
    model = get_model(config['model'])(
        config, train_data.dataset).to(config['device'])

    # Train
    logger.info("Bắt đầu huấn luyện...")
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)
    trainer.fit(train_data, valid_data, show_progress=True)

    # Test
    logger.info("Bắt đầu test...")
    test_result = trainer.evaluate(test_data, show_progress=True)
    logger.info("\nKết quả Test (Accuracy của Teacher Model):")
    logger.info(test_result)

    return model, dataset, test_data, config


def extract_embeddings(model, dataset, test_data, config, movie_map):
    logger.info("Bắt đầu trích xuất embeddings...")
    model.eval()

    # 1. Xuất Item Embeddings (Ei). Đây là đặc trưng tĩnh của phim
    item_emb_matrix = model.item_embedding.weight.detach().cpu().numpy()

    # Mapping lại: RecBole ID (0,1,2...) -> Original Movie ID (1, 29, 300...) -> Movie Title
    # RecBole dùng token encoding nội bộ, cần map ngược lại
    # Map: Original ID -> Token
    token_to_id = dataset.field2token_id['item_id']
    # Map: Token -> Original ID
    id_to_token = {v: k for k, v in token_to_id.items()}

    item_data = []
    for token_idx in range(len(item_emb_matrix)):
        if token_idx == 0:
            continue  # Token 0 thường là padding
        orig_id = id_to_token.get(token_idx, "Unknown")
        title = movie_map.get(str(orig_id), f"Movie_{orig_id}")
        item_data.append({
            'token_id': token_idx,
            'original_id': orig_id,
            'title': title,
            'embedding': item_emb_matrix[token_idx]
        })

    # 2. Xuất User Embeddings (Eu)
    # Eu trong SASRec = Vector trạng thái tại bước thời gian cuối cùng (Last Hidden State)
    user_embeddings = {}

    logger.info("Đang tính toán User Vector từ lịch sử xem...")
    # Chúng ta chạy batch qua tập Test (nơi chứa lịch sử đầy đủ nhất)
    with torch.no_grad():
        for batch_idx, batched_data in enumerate(test_data):
            interaction = batched_data[0].to(config['device'])

            # Forward pass
            item_seq = interaction[model.ITEM_SEQ]
            item_seq_len = interaction[model.ITEM_SEQ_LEN]
            seq_output = model.forward(item_seq, item_seq_len)

            # --- [FIX LỖI INDEX ERROR] ---
            # Kiểm tra xem output là 2D hay 3D để xử lý
            if seq_output.dim() == 2:
                # Trường hợp đặc biệt: Output có shape [Batch, Hidden]
                # Có nghĩa là model đã tự lấy phần tử cuối hoặc chuỗi bị nén
                logger.info("Dimension 2D: ")
                last_hidden_state = seq_output
            else:
                # Trường hợp chuẩn: Output có shape [Batch, Length, Hidden]
                logger.info("Dimension 3D: ")
                last_pos = item_seq_len - 1
                batch_indices = torch.arange(
                    seq_output.shape[0], device=seq_output.device)
                last_hidden_state = seq_output[batch_indices, last_pos, :]
            # -----------------------------

            uids = interaction['user_id'].cpu().numpy()
            vecs = last_hidden_state.cpu().numpy()

            for uid, vec in zip(uids, vecs):
                user_embeddings[uid] = vec

    logger.info(
        f"Hoàn thành! Đã trích xuất {len(item_data)} phim và {len(user_embeddings)} người dùng.")
    # Lưu ra file để dùng cho Giai đoạn 2 & 3
    if not os.path.exists('saved_vectors'):
        os.makedirs('saved_vectors')
        logger.info("Đã tạo thư mục saved_vectors để lưu embeddings.")

    np.save('saved_vectors/item_embeddings.npy', item_emb_matrix)
    # Lưu metadata phim để dễ debug
    pd.DataFrame(item_data).drop(columns=['embedding']).to_csv(
        'saved_vectors/item_metadata.csv', index=False)
    # Lưu user embeddings (Dict không save trực tiếp npy được, dùng pickle hoặc save matrix nếu sort theo ID)
    np.save('saved_vectors/user_embeddings_matrix.npy',
            np.array(list(user_embeddings.values())))

    logger.info("Dữ liệu vector đã được lưu trong folder 'saved_vectors/'")


if __name__ == '__main__':
    # 1. Chuẩn bị data
    try:
        movie_mapping = prepare_data()

        # 2. Train
        trained_model, rec_dataset, test_data_loader, cfg = train_sasrec()

        # 3. Export
        extract_embeddings(trained_model, rec_dataset,
                           test_data_loader, cfg, movie_mapping)

    except FileNotFoundError as e:
        logger.error(
            "Bạn cần upload file ratings.csv cùng cấp với script này!")
