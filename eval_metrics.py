"""Stage 5.2: Evaluation Metrics"""
import json
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import pandas as pd

# Load Metadata để lấy features (Genre, Director) cho Feature Coverage
from mapping import item_meta

INPUT_FILE = 'generated_evaluations.jsonl'


def calculate_metrics(file_path):
    print("--> Đang tính toán các chỉ số...")

    bleu_scores = []
    rouge1_scores = []
    rougeL_scores = []
    feature_coverage_scores = []

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    smoothie = SmoothingFunction().method1  # Làm mượt BLEU để tránh điểm 0

    # Load kết quả sinh
    with open(file_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]

    for item in data:
        ref = item['ground_truth']
        hyp = item['generated']

        # 1. Tính BLEU (So khớp từ)
        # Cần token list cho nltk
        ref_tokens = ref.lower().split()
        hyp_tokens = hyp.lower().split()
        if len(hyp_tokens) == 0:
            hyp_tokens = [""]  # Xử lý trường hợp sinh rỗng

        bleu = sentence_bleu([ref_tokens], hyp_tokens,
                             smoothing_function=smoothie)
        bleu_scores.append(bleu)

        # 2. Tính ROUGE (Độ bao phủ)
        scores = scorer.score(ref, hyp)
        rouge1_scores.append(scores['rouge1'].fmeasure)
        rougeL_scores.append(scores['rougeL'].fmeasure)

        # 3. Feature Coverage (Độ bao phủ thông tin phim)
        # Kiểm tra xem lời giải thích có nhắc đến Genre hoặc Đạo diễn của phim Target không
        target_id = item['target_id']
        meta_row = item_meta[item_meta['original_id'] == target_id]

        hit_feature = 0
        if not meta_row.empty:
            # Lấy Genre và Director
            genres = str(meta_row.iloc[0].get(
                'genres', '')).lower().split(', ')
            director = str(meta_row.iloc[0].get('director', '')).lower()

            hyp_lower = hyp.lower()

            # Check genres
            for g in genres:
                if g in hyp_lower:
                    hit_feature = 1
                    break

            # Check director (nếu chưa hit genre)
            if hit_feature == 0 and director in hyp_lower and director != 'unknown':
                hit_feature = 1

        feature_coverage_scores.append(hit_feature)

    # Tổng hợp kết quả
    metrics = {
        "BLEU-4": np.mean(bleu_scores),
        "ROUGE-1": np.mean(rouge1_scores),
        "ROUGE-L": np.mean(rougeL_scores),
        # Tỷ lệ % phim có feature được nhắc đến
        "Feature Coverage": np.mean(feature_coverage_scores)
    }

    return metrics


if __name__ == "__main__":
    try:
        results = calculate_metrics(INPUT_FILE)
        print("\n=== KẾT QUẢ ĐÁNH GIÁ (EVALUATION REPORT) ===")
        print(f"1. BLEU-4 Score:      {results['BLEU-4']:.4f}")
        print(f"2. ROUGE-1 Score:     {results['ROUGE-1']:.4f}")
        print(f"3. ROUGE-L Score:     {results['ROUGE-L']:.4f}")
        print(f"4. Feature Coverage:  {results['Feature Coverage']:.2%}")
        print("==============================================")
        print("Giải thích:")
        print("- BLEU/ROUGE càng cao càng tốt (thường > 0.1 - 0.2 cho bài toán sinh text khó này).")
        print("- Feature Coverage thể hiện model có thực sự 'nhìn' vào thông tin phim để giải thích hay không.")
    except FileNotFoundError:
        print(
            f"Lỗi: Không tìm thấy file {INPUT_FILE}. Hãy chạy run_inference.py trước.")
