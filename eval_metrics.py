"""
Stage 5.2: Evaluation Metrics (Tính toán chỉ số đánh giá).
Mô-đun này so sánh văn bản sinh ra bởi mô hình với văn bản mẫu (ground truth)
sử dụng các độ đo tự động như BLEU, ROUGE.
Đồng thời, nó cũng đánh giá chất lượng của Vector Embeddings thông qua các chỉ số Ranking (NDCG, Recall...).
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from tqdm import tqdm

# Import dữ liệu Vector từ mapping.py để đánh giá Ranking
try:
    from mapping import run_data_loading_process, CollaborativeDataNode
except ImportError:
    # Fallback cho IDE hoặc môi trường test thiếu file
    run_data_loading_process = lambda: None
    CollaborativeDataNode = Any

try:
    from logger import setup_logger
    logger = setup_logger()
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluationConfig:
    """
    Cấu hình các tham số đánh giá.
    """
    input_file_path: Path = Path('generated_evaluations.jsonl')
    
    # Các trường trong metadata để kiểm tra text coverage
    feature_fields: List[str] = field(default_factory=lambda: ['genres', 'director'])
    
    # Top-K cho các chỉ số Ranking (Ví dụ đánh giá Top-10)
    top_k: int = 10


class RetrievalMetricService:
    """
    Dịch vụ tính toán các chỉ số Ranking/Retrieval (NDCG, Recall, Precision, Hit Rate).
    Logic: Sử dụng User Embeddings và Item Embeddings từ Stage 1 để kiểm tra xem
    Item mục tiêu (Ground Truth) có nằm trong Top-K gợi ý của Vector Space hay không.
    Điều này đánh giá chất lượng của mô hình Collaborative Filtering nền tảng.
    """
    
    def __init__(self, data_node: Optional[Any], top_k: int = 10):
        self.data_node = data_node
        self.top_k = top_k
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def calculate_ranking_metrics(self, evaluation_samples: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Tính toán các chỉ số NDCG@K, Recall@K, Precision@K, HitRate@K.
        """
        if not self.data_node:
            logger.warning("⚠️ Không có dữ liệu Embeddings. Bỏ qua đánh giá Ranking (Retrieval Metrics).")
            return {}

        logger.info(f"--> Đang tính toán chỉ số Ranking (Top-{self.top_k} Retrieval)...")
        
        # 1. Chuẩn bị Matrix Tensor (Chuyển lên GPU để tính toán nhanh)
        try:
            user_matrix = torch.tensor(self.data_node.user_embedding_matrix, dtype=torch.float32).to(self.device)
            item_matrix = torch.tensor(self.data_node.item_embedding_matrix, dtype=torch.float32).to(self.device)
        except Exception as e:
            logger.error(f"Lỗi chuyển đổi Tensor: {e}")
            return {}

        # Danh sách lưu kết quả từng sample
        hits = []
        ndcgs = []
        recalls = []
        precisions = []

        # 2. Duyệt qua từng mẫu test để Ranking
        # Lưu ý: Mỗi mẫu là 1 cặp (User, TargetItem). Ta coi đây là bài toán "Next Item Prediction".
        # Ta sẽ rank TOÀN BỘ items cho user này và xem target item đứng thứ mấy.
        
        for sample in tqdm(evaluation_samples, desc="Ranking Eval"):
            user_id_raw = sample.get('user_id')
            target_id_raw = sample.get('target_id')
            
            # Map User ID (Giả định ID trong file là 1-based string, ma trận là 0-based index)
            try:
                u_idx = int(user_id_raw) - 1
            except (ValueError, TypeError):
                continue

            if u_idx < 0 or u_idx >= user_matrix.shape[0]:
                continue
                
            # Map Item ID (Từ TMDB ID gốc sang Index ma trận)
            i_idx = self.data_node.id_mapping_dictionary.get(target_id_raw)
            if i_idx is None:
                continue

            # Tính Score: UserVector [1, D] x ItemMatrix.T [D, N] = Scores [1, N]
            # Score ở đây là Dot Product (tương đương Cosine Similarity nếu vectors đã chuẩn hóa)
            u_vec = user_matrix[u_idx].unsqueeze(0) 
            scores = torch.matmul(u_vec, item_matrix.t()).squeeze(0)

            # Lấy Top-K items có điểm cao nhất
            # torch.topk trả về (values, indices)
            _, top_indices = torch.topk(scores, k=self.top_k)
            top_indices_list = top_indices.cpu().numpy().tolist()

            # Kiểm tra xem Target Item (i_idx) có nằm trong Top-K không
            is_hit = False
            rank_position = -1 # 0-indexed
            
            if i_idx in top_indices_list:
                is_hit = True
                rank_position = top_indices_list.index(i_idx) 

            # --- TÍNH TOÁN METRICS ---
            
            # 1. Hit Rate (HR@K) / Recall@K (Với 1 item target thì HR = Recall)
            hits.append(1.0 if is_hit else 0.0)
            recalls.append(1.0 if is_hit else 0.0)
            
            # 2. NDCG@K
            # Công thức simple: IDCG=1. DCG = 1/log2(rank+2) nếu hit.
            if is_hit:
                ndcg_val = 1.0 / np.log2(rank_position + 2)
            else:
                ndcg_val = 0.0
            ndcgs.append(ndcg_val)
            
            # 3. Precision@K
            # TP / K. TP là 1 (nếu hit) hoặc 0.
            precisions.append(1.0 / self.top_k if is_hit else 0.0)

        # Tổng hợp kết quả trung bình (Mean)
        metrics = {
            f"HR@{self.top_k}": np.mean(hits) if hits else 0.0,
            f"NDCG@{self.top_k}": np.mean(ndcgs) if ndcgs else 0.0,
            f"Recall@{self.top_k}": np.mean(recalls) if recalls else 0.0,
            f"Precision@{self.top_k}": np.mean(precisions) if precisions else 0.0
        }
        
        return metrics


class TextMetricService:
    """
    Dịch vụ tính toán các chỉ số đánh giá văn bản (Text Generation).
    """
    
    def __init__(self, item_metadata: Optional[pd.DataFrame]):
        self.item_metadata = item_metadata
        self.scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        self.smoothing_function = SmoothingFunction().method1

    def calculate_text_metrics(self, evaluation_samples: List[Dict[str, Any]]) -> Dict[str, float]:
        """Tính BLEU, ROUGE, Feature Coverage."""
        logger.info("--> Đang tính toán chỉ số Text Generation (BLEU, ROUGE)...")
        
        bleu_scores = []
        rouge1_scores = []
        rougeL_scores = []
        feature_coverage_scores = []

        for item in evaluation_samples:
            reference_text = item.get('ground_truth', '')
            generated_text = item.get('generated_model', item.get('generated', ''))

            # BLEU
            ref_tokens = reference_text.lower().split()
            gen_tokens = generated_text.lower().split()
            if not gen_tokens: gen_tokens = [""]

            bleu_scores.append(sentence_bleu(
                [ref_tokens], gen_tokens,
                smoothing_function=self.smoothing_function
            ))

            # ROUGE
            rouge_output = self.scorer.score(reference_text, generated_text)
            rouge1_scores.append(rouge_output['rouge1'].fmeasure)
            rougeL_scores.append(rouge_output['rougeL'].fmeasure)

            # Feature Coverage
            feature_coverage_scores.append(self._calculate_feature_coverage(
                item.get('target_id'), generated_text
            ))

        return {
            "BLEU-4": np.mean(bleu_scores) if bleu_scores else 0.0,
            "ROUGE-1": np.mean(rouge1_scores) if rouge1_scores else 0.0,
            "ROUGE-L": np.mean(rougeL_scores) if rougeL_scores else 0.0,
            "Feature Coverage": np.mean(feature_coverage_scores) if feature_coverage_scores else 0.0
        }

    def _calculate_feature_coverage(self, target_id: Any, generated_text: str) -> int:
        """Kiểm tra độ phủ thông tin (Genre/Director)."""
        if self.item_metadata is None: return 0
        try:
            target_id_float = float(target_id)
            meta_row = self.item_metadata[self.item_metadata['original_id'] == target_id_float]
        except (ValueError, KeyError, TypeError):
            return 0

        if meta_row.empty: return 0

        row_data = meta_row.iloc[0]
        text_lower = generated_text.lower()
        
        # Check Genre
        genres_str = str(row_data.get('genres', ''))
        for genre in [g.strip().lower() for g in genres_str.split(',') if g.strip()]:
            if genre in text_lower: return 1
            
        # Check Director
        director = str(row_data.get('director', '')).lower()
        if director and director not in ['unknown', 'nan'] and director in text_lower:
            return 1
            
        return 0


class Evaluator:
    """Class chính điều phối quy trình đánh giá."""
    
    def __init__(self, config: EvaluationConfig = EvaluationConfig()):
        self.config = config
        self.data_node = run_data_loading_process()
        self.item_metadata = self._load_metadata_csv()

        self.retrieval_service = RetrievalMetricService(self.data_node, top_k=self.config.top_k)
        self.text_service = TextMetricService(self.item_metadata)

    def _load_metadata_csv(self) -> Optional[pd.DataFrame]:
        """Helper load metadata csv."""
        paths = [Path("movie_metadata_rich.csv"), Path("saved_vectors/item_metadata.csv")]
        for p in paths:
            if p.exists():
                df = pd.read_csv(p)
                if 'original_id' not in df.columns and 'tmdbId' in df.columns:
                    df['original_id'] = df['tmdbId']
                return df
        return None

    def evaluate(self):
        """Chạy đánh giá và in báo cáo."""
        if not self.config.input_file_path.exists():
            logger.error(f"File không tồn tại: {self.config.input_file_path}")
            return

        try:
            with open(self.config.input_file_path, 'r', encoding='utf-8') as f:
                samples = [json.loads(line) for line in f]
        except Exception:
            samples = []

        if not samples:
            logger.warning("Không có dữ liệu mẫu để đánh giá.")
            return

        # 1. Tính Text Metrics
        text_metrics = self.text_service.calculate_text_metrics(samples)
        
        # 2. Tính Ranking Metrics (Retrieval)
        rank_metrics = self.retrieval_service.calculate_ranking_metrics(samples)

        # 3. In Báo Cáo
        self._print_report(text_metrics, rank_metrics)

    def _print_report(self, text_metrics: Dict, rank_metrics: Dict):
        print("\n" + "="*50)
        print("       BÁO CÁO ĐÁNH GIÁ (EVALUATION REPORT)")
        print("="*50)
        
        print("\n--- A. CHẤT LƯỢNG VĂN BẢN (TEXT GENERATION) ---")
        for k, v in text_metrics.items():
            print(f"{k:<20}: {v:.4f}")
            
        print("\n--- B. CHẤT LƯỢNG GỢI Ý (RETRIEVAL RANKING) ---")
        if rank_metrics:
            for k, v in rank_metrics.items():
                print(f"{k:<20}: {v:.6f}")
        else:
            print("(Không thể tính toán do thiếu dữ liệu Embeddings)")
            
        print("-" * 50)
        print("Lưu ý:")
        print(f" - Ranking Metrics (NDCG, Recall, HitRate, Precision) tính toán độ chính xác")
        print(f"   của việc gợi ý phim trong danh sách Top-{self.config.top_k}.")
        print("="*50 + "\n")


if __name__ == "__main__":
    evaluator = Evaluator()
    evaluator.evaluate()
