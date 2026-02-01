# Báo Cáo Kỹ Thuật: Inference & Evaluation (Giai đoạn Suy luận & Đánh giá)

Báo cáo này cung cấp thông tin chi tiết về hai module cuối cùng trong pipeline của dự án: `run_inference.py` (Sinh văn bản) và `eval_metrics.py` (Đánh giá chất lượng toàn diện).

---

## 1. Module `run_inference.py` - Hệ Thống Suy Luận (Inference Engine)

### Mục Đích
Module này sử dụng mô hình Collaborative LLM đã được huấn luyện (bao gồm Base LLM + LoRA Adapters + Projector) để sinh ra lời giải thích tự động cho các cặp Người dùng - Phim mục tiêu. Đây là bước ứng dụng thực tế của mô hình.

### Yêu Cầu File Đầu Vào
Để chạy được suy luận, hệ thống cần tập hợp đầy đủ các tài nguyên từ tất cả các giai đoạn trước:
1.  **Model Checkpoints (Từ Stage 4)**:
    *   `checkpoints/projector_best.pth`: Trọng số của mạng chiếu (Projector).
    *   `checkpoints/lora_best/`: Thư mục chứa cấu hình và trọng số LoRA.
2.  **Vector Data (Từ Stage 1)**:
    *   Thông qua `mapping.py`, script tạil: `user_embeddings_matrix.npy`, `item_embeddings.npy`.
3.  **Test Data (Từ Stage 2)**:
    *   `explanations_local.jsonl`: File chứa dữ liệu kiểm thử (Input prompt và Ground Truth explanation).

### Các Tham Số Cấu Hình Quan Trọng
*   **`max_new_tokens` (100)**: Độ dài tối đa của lời giải thích được sinh ra.
*   **`temperature` (0.7)**: Độ sáng tạo của model. Giá trị 0.7 giúp tạo văn bản tự nhiên nhưng không quá bay bổng xa rời thực tế.
*   **`num_test_samples` (50)**: Số lượng mẫu chạy thử nghiệm (để kiểm tra nhanh trước khi chạy toàn bộ).
*   **`do_sample` (True)**: Bật chế độ lấy mẫu ngẫu nhiên (Sampling) thay vì tham lam (Greedy Search) để văn bản đa dạng hơn.

### Kết Quả Output
*   **File**: `generated_evaluations.jsonl`
*   **Nội dung**: File JSON Lines chứa các trường:
    *   `user_id`, `target_id`: Định danh.
    *   `target_title`: Tên phim.
    *   `ground_truth`: Lời giải thích mẫu (do Local LLM tạo ở Stage 2).
    *   `generated_model`: Lời giải thích thực tế do Collaborative LLM sinh ra.

---

## 2. Module `eval_metrics.py` - Hệ Thống Đánh Giá (Evaluation Service)

### Mục Đích
Đánh giá định lượng chất lượng của hệ thống trên hai khía cạnh:
1.  **Chất lượng Văn Bản (Text Generation)**: So sánh lời giải thích sinh ra với mẫu.
2.  **Chất lượng Gợi Ý (Retrieval/Ranking)**: Đánh giá khả năng dự đoán đúng phim mục tiêu dựa trên Vector Space của mô hình Collaborative Filtering gốc.

### Các Chỉ Số Đánh Giá (Metrics)

#### A. Chỉ Số Văn Bản (Text Generation)

| Chỉ Số | Ý Nghĩa | Thang Điểm |
| :--- | :--- | :--- |
| **BLEU-4** | Đo độ trùng khớp chính xác của các cụm từ (n-grams) giữa văn bản sinh và văn bản mẫu. | 0.0 - 1.0 |
| **ROUGE-1** | Đo độ bao phủ (Recall) của các từ đơn. Đánh giá mức độ model "nhớ" thông tin. | 0.0 - 1.0 |
| **ROUGE-L** | Đo chuỗi con chung dài nhất. Đánh giá cấu trúc câu. | 0.0 - 1.0 |
| **Feature Coverage** | Tỷ lệ % model nhắc đúng **Thể loại (Genre)** hoặc **Đạo diễn** của phim trong lời giải thích (Chứng minh model hiểu metadata phim). | 0% - 100% |

#### B. Chỉ Số Ranking (Retrieval Metrics) - MỚI CẬP NHẬT

Hệ thống giả lập việc xếp hạng **Top-10** phim cho mỗi người dùng dựa trên độ tương đồng Vector (Dot Product).

| Chỉ Số | Ý Nghĩa | Thang Điểm |
| :--- | :--- | :--- |
| **HR@10 (Hit Rate)** | Tỷ lệ phim mục tiêu xuất hiện trong Top 10 gợi ý. | 0 - 1 |
| **Recall@10** | Tương tự HR trong bài toán đề xuất đơn lẻ. Đo độ phủ tìm kiếm. | 0 - 1 |
| **NDCG@10** | Normalized Discounted Cumulative Gain. Đo chất lượng xếp hạng: Phim đúng càng ở top đầu điểm càng cao. | 0 - 1 |
| **Precision@10** | Tỷ lệ các gợi ý đúng trong Top 10 (TP / 10). | 0 - 1 |

### Kết Quả Output (Mẫu)
Script in trực tiếp báo cáo chi tiết ra màn hình Console:

```text
       BÁO CÁO ĐÁNH GIÁ (EVALUATION REPORT)
==================================================

--- A. CHẤT LƯỢNG VĂN BẢN (TEXT GENERATION) ---
BLEU-4              : 0.1523
ROUGE-1             : 0.3412
ROUGE-L             : 0.2890
Feature Coverage    : 0.8500

--- B. CHẤT LƯỢNG GỢI Ý (RETRIEVAL RANKING) ---
HR@10               : 0.420000
NDCG@10             : 0.285400
Recall@10           : 0.420000
Precision@10        : 0.042000
--------------------------------------------------
```

### Cách Đọc Kết Quả
*   **Văn bản**: BLEU > 0.15 và Feature Coverage > 70% là dấu hiệu tốt cho thấy model hiểu phim.
*   **Ranking**: NDCG và HR càng cao chứng tỏ Vector Embeddings (Stage 1) chất lượng tốt, mô hình CF gợi ý chính xác sở thích người dùng.
