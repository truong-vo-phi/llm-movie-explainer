"""
Stage 4.1: LoRA Configuration for Collaborative LLM (Cấu hình LoRA cho Collaborative LLM).
Mô-đun này chịu trách nhiệm cấu hình kỹ thuật LoRA (Low-Rank Adaptation) để tinh chỉnh mô hình.
Phiên bản này được tối ưu cho GPU mạnh hơn bằng cách target vào nhiều module hơn.
"""

import logging
from dataclasses import dataclass, field
from typing import List

import torch
from peft import get_peft_model, LoraConfig, TaskType

# Thử import từ collaborative_llm, nếu không được thì xử lý gracefully
try:
    from collaborative_llm import ModelConfiguration, CollaborativeLLM
except ImportError:
    # Dummy class để type hinting hoạt động
    class CollaborativeLLM: pass

try:
    from logger import setup_logger
    logger = setup_logger()
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoraConfiguration:
    """
    Cấu hình chi tiết cho kỹ thuật LoRA (Low-Rank Adaptation).
    Phiên bản High-Performance cho GPU mạnh.
    """
    # Kích thước rank (r) của ma trận cập nhật. 
    # Tăng lên 16 để mô hình học được nhiều pattern phức tạp hơn.
    rank_dimension: int = 16\
    
    # Hệ số scaling cho LoRA (thường chọn alpha = 2 * r).
    lora_alpha: int = 32
    
    # Tỷ lệ dropout để tránh overfitting.
    lora_dropout: float = 0.05
    
    # Danh sách các module trong mạng transformer cần áp dụng LoRA.
    # Với GPU mạnh, ta target TẤT CẢ các lớp Linear để đạt hiệu quả cao nhất.
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", 
        "gate_proj", "up_proj", "down_proj"
    ])
    
    # Chế độ inference (False khi training).
    inference_mode: bool = False
    
    # Loại tác vụ (Causal Language Modeling).
    task_type: TaskType = TaskType.CAUSAL_LM


class LoraModelAdapter:
    """
    Adapter chịu trách nhiệm áp dụng cấu hình LoRA vào mô hình CollaborativeLLM.
    """
    
    def __init__(self, config: LoraConfiguration = LoraConfiguration()):
        self.config = config

    def apply_lora_to_model(self, model: CollaborativeLLM) -> CollaborativeLLM:
        """
        Áp dụng cấu hình PEFT/LoRA vào thành phần LLM của mô hình CollaborativeLLM.
        Đồng thời đảm bảo module Projector được mở khóa (unfreeze) để training.
        """
        logger.info(f"--> Đang tiến hành cấu hình LoRA (High Performance) cho mô hình...")

        peft_config = LoraConfig(
            task_type=self.config.task_type,
            inference_mode=self.config.inference_mode,
            r=self.config.rank_dimension,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules
        )

        # 1. Áp dụng LoRA vào LLM backbone
        # model.llm lúc này sẽ được bao bọc bởi PeftModel
        model.llm = get_peft_model(model.llm, peft_config)
        
        # 2. Quản lý Projector (Thành phần quan trọng nối CF và LLM)
        # Projector lưu trữ tri thức chuyển đổi, nên bắt buộc phải train 100%
        logger.info("Đang mở khóa (Unfreezing) cho Projector Network...")
        for param in model.projector.parameters():
            param.requires_grad = True

        # 3. Ghi log thống kê tham số
        self._log_trainable_parameters(model)
        
        return model

    def _log_trainable_parameters(self, model: CollaborativeLLM):
        """Hàm helper để in thống kê số lượng tham số train được."""
        try:
            trainable_params, all_params = model.llm.get_nb_trainable_parameters()
            
            # Lưu ý: get_nb_trainable_parameters chỉ tính cho phần PEFT của LLM.
            # Chúng ta cần cộng thêm tham số của Projector để có cái nhìn toàn diện.
            # Kiểm tra xem projector có tồn tại không trước khi truy cập
            if hasattr(model, 'projector'):
                projector_params = sum(p.numel() for p in model.projector.parameters() if p.requires_grad)
                total_trainable = trainable_params + projector_params
                
                logger.info(
                    f"Thống kê tham số (Bao gồm Projector):\n"
                    f" - LLM Trainable (LoRA): {trainable_params:,d}\n"
                    f" - Projector Trainable: {projector_params:,d}\n"
                    f" - Tổng cộng Trainable: {total_trainable:,d} / {all_params:,d} "
                    f"({100 * total_trainable / all_params:.4f}%)"
                )
            else:
                 logger.info(
                    f"Thống kê tham số (Chỉ LLM):\n"
                    f" - LLM Trainable (LoRA): {trainable_params:,d} / {all_params:,d}"
                )

        except AttributeError:
            logger.warning("Không thể lấy thống kê tham số chi tiết (có thể do cấu trúc model khác biệt).")

# Hàm tiện ích (Utility function) để giữ tương thích với code cũ
def get_lora_model(model: CollaborativeLLM) -> CollaborativeLLM:
    """
    Wrapper function: Khởi tạo adapter mặc định và áp dụng LoRA.
    """
    adapter = LoraModelAdapter()
    return adapter.apply_lora_to_model(model)