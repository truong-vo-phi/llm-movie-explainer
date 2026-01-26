# """Stage 4.1: LoRA Configuration for Collaborative LLM"""
# import torch
# from peft import get_peft_model, LoraConfig, TaskType
# from collaborative_llm import CollaborativeLLM, MODEL_NAME
# from logger import setup_logger

# logger = setup_logger()

# def get_lora_model(model):
#     logger.info(f"--> Đang cấu hình LoRA cho {MODEL_NAME}...")

#     peft_config = LoraConfig(
#         task_type=TaskType.CAUSAL_LM,
#         inference_mode=False,
#         r=16,
#         lora_alpha=32,
#         lora_dropout=0.05,

#         # --- CẤU HÌNH CHO LLAMA 3 ---
#         # Llama 3 học tốt nhất khi target tất cả các lớp Linear
#         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
#     )

#     model.llm = get_peft_model(model.llm, peft_config)

#     # Mở khóa Projector để train
#     for param in model.projector.parameters():
#         param.requires_grad = True

#     model.llm.print_trainable_parameters()
#     return model

"""Stage 4.1: LoRA Configuration for Collaborative LLM (Lite Version)"""
import torch
from peft import get_peft_model, LoraConfig, TaskType
from collaborative_llm import CollaborativeLLM, MODEL_NAME
from logger import setup_logger

logger = setup_logger()


def get_lora_model(model):
    logger.info(f"--> Đang cấu hình LoRA (Lite Version) cho {MODEL_NAME}...")

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,

        # --- 1. GIẢM RANK (r) ---
        # Giảm từ 16 xuống 8.
        # r càng nhỏ -> ma trận càng nhẹ -> ít tham số hơn.
        r=8,

        # Alpha thường = 2 * r (để ổn định training)
        lora_alpha=16,

        lora_dropout=0.05,

        # --- 2. GIẢM SỐ MODULE (TARGET MODULES) ---
        # Thay vì target tất cả (rất nặng), ta chỉ target lớp Attention (Query & Value).
        # Đây là chiến lược tiết kiệm nhất mà vẫn hiệu quả.
        target_modules=["q_proj", "v_proj"]
    )

    # Áp dụng cấu hình LoRA vào LLM
    model.llm = get_peft_model(model.llm, peft_config)

    # --- 3. QUẢN LÝ PROJECTOR ---
    # Projector bắt buộc phải được mở khóa (unfreeze) để training 100%
    # Vì đây là "cây cầu" nối giữa User Vector và LLM
    for param in model.projector.parameters():
        param.requires_grad = True

    # In ra số lượng tham số để kiểm tra
    # Bạn sẽ thấy con số này giảm từ ~40M xuống còn ~3-4M
    trainable_params, all_params = model.llm.get_nb_trainable_parameters()
    logger.info(
        f"Trainable params: {trainable_params:,d} || All params: {all_params:,d} || Trainable%: {100 * trainable_params / all_params:.4f}")

    return model
