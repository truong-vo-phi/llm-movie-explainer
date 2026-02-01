# Báo Cáo Kỹ Thuật: Cấu Hình High-Performance LoRA & Alignment Training

Báo cáo này cung cấp thông tin chi tiết về hai module chính: `config_lora.py` và `train_alignment.py`. Phiên bản này đã được tối ưu hóa cho các hệ thống phần cứng mạnh (GPU High-End như series RTX 3090/4090 hoặc A100/H100).

---

## 1. Module `config_lora.py` - Cấu Hình LoRA (High-Performance)

### Mục Đích
Thiết lập cấu hình cho kỹ thuật **LoRA (Low-Rank Adaptation)** nhằm tinh chỉnh mô hình ngôn ngữ lớn (LLM). Phiên bản này tập trung vào hiệu năng tối đa, cho phép mô hình học sâu hơn các đặc trưng phức tạp bằng cách can thiệp vào nhiều thành phần mạng hơn.

### Cấu Hình & Tham Số Chính
*   **Rank Dimension (`r` = 16)**: Kích thước ma trận cập nhật. `16` là mức đủ lớn để tạo ra không gian biểu diễn phong phú cho các tác vụ phức tạp.
*   **LoRA Alpha (`lora_alpha` = 32)**: Hệ số scaling. Thường đặt bằng `2 * r`.
*   **Dropout (`lora_dropout` = 0.05)**: Giảm thiểu overfitting.
*   **Target Modules (Quan Trọng)**:
    *   **Tất cả các lớp Linear**: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
    *   **Ý nghĩa**: Khác với bản *Lite* (chỉ target Q và V), bản này cho phép huấn luyện lại trọng số của toàn bộ các phép chiếu trong Attention và Feed-Forward Network. Điều này giúp LLM align (căn chỉnh) tốt hơn nhiều với dữ liệu Collaborative Filtering.
*   **Projector**: Luôn **Unfrozen (Mở khóa)** để học toàn bộ cách chuyển đổi vector người dùng sang vector ngôn ngữ.

### Kết Quả Output
*   Mô hình Collaborative LLM với khả năng thích ứng cao.
*   Số lượng tham số train tăng lên so với bản Lite, nhưng vẫn nhỏ hơn nhiều so với Full Fine-tuning (thường chiếm <1% - 5% tổng tham số).

---

## 2. Module `train_alignment.py` - Alignment Training (High-End GPU Mode)

### Mục Đích
Script này thực hiện quá trình huấn luyện dạy LLM hiểu và giải thích các vector sở thích. Phiên bản này được tối ưu để chạy nhanh, song song hóa cao trên GPU có dung lượng VRAM lớn (24GB+).

### Yêu Cầu File Đầu Vào
Hệ thống yêu cầu các file dữ liệu từ các bước trước:
1.  **Embeddings Vector** (từ `mapping.py`):
    *   `user_embeddings_matrix.npy` (User Vectors)
    *   `item_embeddings.npy` (Movie Vectors)
2.  **Mapping Data**:
    *   `item_metadata.csv` (Ánh xạ ID Gốc <-> ID Ma trận)
3.  **Training Data**:
    *   `explanations_local.jsonl` (Dữ liệu huấn luyện gồm Prompt và Lời giải thích)

### Các Tham Số Training (Tối Ưu Hóa)
*   **Batch Size (`batch_size` = 16)**: Tận dụng VRAM lớn để xử lý nhiều mẫu cùng lúc, giúp gradient ổn định hơn.
*   **Gradient Accumulation (`steps` = 1)**: Cập nhật trọng số ngay lập tức sau mỗi batch, giúp mô hình hội tụ nhanh hơn.
*   **Sample Rate (`sample_rate` = 1.0)**: Sử dụng **100%** dữ liệu huấn luyện thay vì lấy mẫu nhỏ, đảm bảo mô hình học được toàn bộ phân phối dữ liệu.
*   **Data Loading**:
    *   `num_workers = 4`: Sử dụng 4 luồng CPU để load dữ liệu song song.
    *   `pin_memory = True`: Tăng tốc độ copy dữ liệu từ RAM -> VRAM.
    *   `non_blocking = True`: Async data transfer.

### Cấu Trúc Model Input (Forward Pass)
Mô hình nhận vào một chuỗi lai ghép (Hybrid Sequence):
`[User Vector Proj] -> [Prompt Part A] -> [Item Vector Proj] -> [Prompt Part B]`
*LLM sẽ học cách dự đoán `Prompt Part B` (lời giải thích) dựa trên các thành phần trước đó.*

### Kết Quả Output
File trọng số mô hình được lưu tại `./checkpoints/`:
*   `projector_best.pth`: Core component giúp "dịch" vector sang ngôn ngữ.
*   `lora_best/`: Cấu hình LoRA đã được tinh chỉnh.

---

## Tóm Tắt Khác Biệt: Lite vs High-End

| Đặc Điểm | Config Lite (Cũ) | Config High-End (Mới) | Lý Do Nâng Cấp |
| :--- | :--- | :--- | :--- |
| **GPU Target** | RTX 3060/4060 (12-16GB) | RTX 3090/4090/A100 (24GB+) | Tận dụng phần cứng mạnh |
| **LoRA Targets** | `q_proj`, `v_proj` | **All Linear Layers** | Tăng khả năng học sâu |
| **Batch Size** | 4 | **16** | Tăng tốc độ & Ổn định |
| **Grad Accum** | 2 | **1** | Cập nhật nhanh hơn |
| **Data Usage** | 30% (Sampled) | **100% (Full)** | Học toàn diện |

Báo cáo này xác nhận hệ thống đã sẵn sàng để khai thác tối đa sức mạnh phần cứng của bạn để đạt chất lượng mô hình tốt nhất.
