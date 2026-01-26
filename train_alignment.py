import torch
import torch.nn as nn
import bitsandbytes as bnb
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import math

# Import các module của bạn
from mapping import user_emb_matrix, item_emb_matrix
from collaborative_llm import CollaborativeLLM, MODEL_NAME
from config_lora import get_lora_model
from data_prep import AlignmentDataset, collate_fn
from transformers import AutoTokenizer

# --- CẤU HÌNH CHO RTX 4060 Ti 16GB ---
BATCH_SIZE = 4          # Tăng lên 4 vì VRAM bạn dư sức (Total ~10GB VRAM)
GRAD_ACCUMULATION = 2   # Giảm xuống 2 (Tổng batch size thực = 8)
EPOCHS = 100
LR = 2e-4
SAVE_DIR = "./checkpoints"
MAX_SEQ_LEN = 256       # Độ dài tối ưu

# Early Stopping
PATIENCE = 10
best_loss = float('inf')
patience_counter = 0

# 1. Khởi tạo Model
print("🚀 Khởi tạo Llama 3 (4-bit QLoRA)...")
base_model = CollaborativeLLM(user_emb_matrix, item_emb_matrix)
model = get_lora_model(base_model)
device = model.llm.device

# --- QUAN TRỌNG: TẮT CHECKPOINTING ĐỂ TRÁNH LỖI MmBackward0 ---
# Với 16GB VRAM và Length 256, bạn KHÔNG CẦN checkpointing.
model.config.use_cache = False
if hasattr(model.llm, "gradient_checkpointing_disable"):
    model.llm.gradient_checkpointing_disable()

# 2. Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.model_max_length = MAX_SEQ_LEN
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

# 3. Data
# Lưu ý: Đảm bảo dataset_prep.py của bạn cũng đã set max_length=256
dataset = AlignmentDataset('explanations_local.jsonl',
                           tokenizer, max_length=MAX_SEQ_LEN, sample_rate=0.3)
train_loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                          shuffle=True, collate_fn=collate_fn)

# 4. Optimizer (Paged AdamW - Tận dụng 32GB RAM hệ thống nếu cần)
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = bnb.optim.AdamW32bit(trainable_params, lr=LR, is_paged=True)

# 5. Training Loop
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)
model.train()

print(
    f"🔥 Bắt đầu Training (Params: {sum(p.numel() for p in trainable_params):,})...")

for epoch in range(EPOCHS):
    total_loss = 0
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
    optimizer.zero_grad()

    for step, batch in enumerate(progress_bar):
        # Lấy dữ liệu
        u_idx = batch['user_indices'].to(device)
        i_idx = batch['item_indices'].to(device)
        tokens_a = batch['tokens_a'].to(device)
        tokens_b = batch['tokens_b'].to(device)

        # --- Forward Pass ---
        u_emb = model.user_emb_matrix[u_idx]
        i_emb = model.item_emb_matrix[i_idx]
        target_dtype = model.llm.dtype

        # Projector
        u_proj = model.projector(u_emb).view(
            len(u_idx), 1, -1).to(target_dtype)
        i_proj = model.projector(i_emb).view(
            len(i_idx), 1, -1).to(target_dtype)

        embedding_layer = model.llm.get_input_embeddings()
        emb_a = embedding_layer(tokens_a)
        emb_b = embedding_layer(tokens_b)

        # Ghép chuỗi
        inputs_embeds = torch.cat([u_proj, emb_a, i_proj, emb_b], dim=1)

        # Labels
        ignore_token = torch.full(
            (len(u_idx), 1), -100, dtype=torch.long).to(device)
        labels = torch.cat(
            [ignore_token, tokens_a, ignore_token, tokens_b], dim=1)

        # Forward
        outputs = model.llm(inputs_embeds=inputs_embeds, labels=labels)
        loss = outputs.loss / GRAD_ACCUMULATION

        loss.backward()

        # Update weights
        if (step + 1) % GRAD_ACCUMULATION == 0:
            optimizer.step()
            optimizer.zero_grad()
            # Dọn dẹp bộ nhớ định kỳ
            torch.cuda.empty_cache()

        # Logging
        current_loss = loss.item() * GRAD_ACCUMULATION
        total_loss += current_loss
        progress_bar.set_postfix({'loss': f"{current_loss:.4f}"})

    # Tổng kết Epoch
    avg_train_loss = total_loss / len(train_loader)
    print(f"\n✅ Epoch {epoch+1} Done. Avg Loss: {avg_train_loss:.4f}")

    # Check Early Stopping & Save
    if avg_train_loss < (best_loss - 0.001):
        best_loss = avg_train_loss
        patience_counter = 0
        torch.save(model.projector.state_dict(),
                   f"{SAVE_DIR}/projector_best.pth")
        model.llm.save_pretrained(f"{SAVE_DIR}/lora_best")
        print(f"--> Saved Best Model (Loss: {best_loss:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print("🛑 STOPPING EARLY.")
            break
