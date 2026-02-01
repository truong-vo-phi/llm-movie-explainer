# LLM Movie Explainer: Hệ Thống Gợi Ý & Giải Thích Phim Bằng AI

## 1. Lý Do & Mục Đích (Context & Goal)

### Lý do (Why)
*   **Vấn đề của Hệ thống Gợi ý (RecSys) truyền thống**: Các thuật toán lọc cộng tác (Collaborative Filtering - CF) như Matrix Factorization rất giỏi trong việc dự đoán *bạn thích gì* (độ chính xác cao), nhưng lại hoạt động như một "hộp đen", không thể giải thích *tại sao* lại đưa ra gợi ý đó.
*   **Vấn đề của LLM thuần túy**: Các mô hình ngôn ngữ lớn (như GPT, Llama) rất giỏi giao tiếp và giải thích, nhưng lại kém trong việc nắm bắt sở thích cá nhân hóa sâu sắc từ các ma trận hành vi người dùng (User-Item Matrix) vốn rất thưa thớt.

### Mục đích (Goal)
Dự án này xây dựng một **Kiến trúc Lai (Hybrid Architecture)** nhằm kết hợp sức mạnh của cả hai:
1.  Nắm bắt sở thích người dùng chính xác bằng **Vectors** (từ CF).
2.  Cung cấp lời giải thích tự nhiên, thuyết phục bằng **LLM**.

Kết quả là một hệ thống không chỉ gợi ý đúng phim bạn cần, mà còn nói cho bạn biết lý do (ví dụ: *"Vì bạn thích phim hành động đen tối của Christopher Nolan..."*).

---

## 2. Logic Hoạt Động (System Architecture)

Hệ thống hoạt động theo luồng xử lý 5 giai đoạn (Pipeline):

### Giai đoạn 1: Representation Learning (Tạo Vector)
*   Huấn luyện mô hình Matrix Factorization trên bộ dữ liệu MovieLens.
*   **Kết quả**: Mỗi User và mỗi Movie được đại diện bởi một vector số thực (Embedding) kích thước cố định (ví dụ: 256 chiều).

### Giai đoạn 2: Data Enrichment & Ground Truth (Chuẩn bị dữ liệu)
*   Sử dụng **TMDB API** để làm giàu thông tin phim (Đạo diễn, Diễn viên, Cốt truyện).
*   Dùng **Local LLM** (thông qua Ollama/OpenAI API) để sinh ra hàng ngàn lời giải thích mẫu dựa trên lịch sử xem thực tế. Đây là dữ liệu nhãn (Ground Truth) để dạy mô hình chính.

### Giai đoạn 3: Feature Projection (Ánh xạ không gian)
*   Vấn đề: LLM không hiểu Vector số học của CF.
*   Giải pháp: Xây dựng mạng nơ-ron **Projector** (MLP) để "chiếu" vector CF sang không gian vector ngôn ngữ của LLM. Biến User/Item Vector thành các "Soft Tokens" (Token ảo) mà LLM có thể đọc hiểu.

### Giai đoạn 4: Alignment Training (Huấn luyện Căn chỉnh)
*   Sử dụng kỹ thuật **LoRA (Low-Rank Adaptation)** để tinh chỉnh Llama-3 một cách hiệu quả.
*   Mô hình học cách nhận đầu vào là `[User Vector] + [Item Vector]` và sinh ra output là lời giải thích khớp với mẫu.

### Giai đoạn 5: Inference & Evaluation (Suy luận & Đánh giá)
*   Sinh lời giải thích cho dữ liệu kiểm thử.
*   Đánh giá bằng các chỉ số ngôn ngữ (BLEU, ROUGE) và chỉ số xếp hạng (NDCG, Hit Rate).

---

## 3. Điều Kiện Cần (Prerequisites)

### Phần Cứng
*   **GPU**: Bắt buộc có NVIDIA GPU hỗ trợ CUDA.
    *   *Tối thiểu*: VRAM 12GB (cho bản Lite/Quantized).
    *   *Khuyến nghị*: VRAM 24GB+ (RTX 3090/4090) để chạy cấu hình High-End.
*   **RAM**: 16GB trở lên.

### Môi Trường & Thư Viện
*   **Python**: Phiên bản 3.10 trở lên.
*   **Core Libraries**:
    *   `torch` (Pytorch)
    *   `transformers` (Hugging Face)
    *   `peft` (LoRA/Parameter-Efficient Fine-Tuning)
    *   `bitsandbytes` (4-bit Quantization)
    *   `pandas`, `numpy`, `scikit-learn`

---

## 4. Cấu Trúc File & Hướng Dẫn Chạy

Dự án được tổ chức theo tiêu chuẩn Python Senior (Modular, @dataclass).

1.  **`data_enrichment.py`**:
    *   *Nhiệm vụ*: Tải dữ liệu metadata từ TMDB.
    *   *Output*: `movie_metadata_rich.csv`.

2.  **`local_llm.py`**:
    *   *Nhiệm vụ*: Sinh dữ liệu huấn luyện mẫu (Teacher forcing).
    *   *Output*: `explanations_local.jsonl`.

3.  **`mapping.py`**:
    *   *Nhiệm vụ*: Quản lý việc ánh xạ ID và load các file `.npy` vector.

4.  **`config_lora.py`**:
    *   *Nhiệm vụ*: Chứa cấu hình LoRA (Lite/High-End).

5.  **`collaborative_llm.py`**:
    *   *Nhiệm vụ*: Định nghĩa kiến trúc Model (Base LLM + Projector).

6.  **`train_alignment.py`**:
    *   *Nhiệm vụ*: Script huấn luyện chính.
    *   *Output*: Lưu checkpoints vào thư mục `./checkpoints`.

7.  **`run_inference.py`**:
    *   *Nhiệm vụ*: Chạy model đã train để sinh lời giải thích cho tập test.
    *   *Output*: `generated_evaluations.jsonl`.

8.  **`eval_metrics.py`**:
    *   *Nhiệm vụ*: Tính điểm hệ thống (BLEU, ROUGE, NDCG, Recall).

---

## 5. Kết Quả & Suy Luận (Insights)

### Cơ chế Suy luận (Inference Logic)
Khi hệ thống gợi ý một phim cho người dùng:
1.  Hệ thống lấy Vector của User và Vector của Phim đó.
2.  Projector biến đổi 2 vector này thành chuỗi Input Embeddings.
3.  LLM nhận chuỗi này kèm theo prompt văn bản (ví dụ: *"Explain why..."*).
4.  LLM tự động điền tiếp đoạn văn bản giải thích dựa trên "cảm nhận" về sự tương đồng giữa User và Item trong không gian vector đã học được.

### Tiêu Chí Đánh Giá
Một mô hình tốt cần đạt được sự cân bằng:
*   **Ranking Metrics (NDCG, Recall)**: Đảm bảo phim được giải thích thực sự là phim phù hợp với người dùng.
*   **Text Metrics (BLEU, Feature Coverage)**: Đảm bảo lời giải thích nhắc đúng tên diễn viên, thể loại và nghe lọt tai, không bị ảo giác (hallucination).
