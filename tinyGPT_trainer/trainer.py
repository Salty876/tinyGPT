import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


VOCAB_SIZE = 128
BLOCK_SIZE = 128
N_EMBD     = 128
N_LAYER    = 4
N_HEAD     = 4
DROPOUT    = 0.1

BATCH_SIZE    = 64
MAX_ITERS     = 6000
EVAL_INTERVAL = 500
EVAL_ITERS    = 50
MAX_LR        = 1e-3
MIN_LR        = 1e-4
WARMUP_ITERS  = 300
WEIGHT_DECAY  = 0.1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

# with open("materials/input.txt", "r", encoding="utf-8") as file:
#     text = file.read()


# print(len(text))
# print(text[:100])

# data_arr:list = []
# for c in range(len(text)):
#     data_arr.append(min(ord(text[c]), 127))
# data = torch.tensor(data_arr, dtype=torch.long)



class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, head_size):
        super().__init__()
        # bias=False keeps our future ESP32-S3 C matmul super clean
        self.key   = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        # Fixed constant matrix (not a trainable weight) -> register_buffer
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        return F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=DROPOUT if self.training else 0.0,
            is_causal=True,
        )

class AttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.sa_head = Head(N_EMBD)  # 1 head using all 64 channels
        self.lm_head = nn.Linear(N_EMBD, VOCAB_SIZE, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))        
        x = tok_emb + pos_emb
        x = self.sa_head(x)
        logits = self.lm_head(x)

        if targets == None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD, bias=False)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim = -1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd, bias=False), nn.ReLU(), nn.Linear(4 * n_embd, n_embd, bias=False), nn.Dropout(DROPOUT))
        
    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head  # 64 // 4 = 16
        self.ln1  = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_head, head_size)
        self.ln2  = nn.LayerNorm(n_embd)
        self.mlp  = FeedForward(n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte     = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.wpe     = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks  = nn.Sequential(*[Block(N_EMBD, n_head=N_HEAD) for _ in range(N_LAYER)])
        self.ln_f    = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, VOCAB_SIZE, bias=False)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb =  self.wte(idx)
        pos_emb = self.wpe(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.drop(tok_emb + pos_emb)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T), ignore_index=-100)
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

        return logits, loss


train_data = np.memmap("materials/train.bin", dtype=np.uint8, mode="r")
val_data   = np.memmap("materials/val.bin",   dtype=np.uint8, mode="r")

def get_batch(split, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(src[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(src[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    if DEVICE == "cuda":
        return x.pin_memory().to(DEVICE, non_blocking=True), y.pin_memory().to(DEVICE, non_blocking=True)
    return x.to(DEVICE), y.to(DEVICE)

def get_lr(step):
    if step < WARMUP_ITERS:
        return MAX_LR * (step + 1) / WARMUP_ITERS
    if step >= MAX_ITERS:
        return MIN_LR
    ratio = (step - WARMUP_ITERS) / (MAX_ITERS - WARMUP_ITERS)
    return MIN_LR + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (MAX_LR - MIN_LR)

@torch.no_grad()
def estimate_loss(model, eval_iters=EVAL_ITERS):
    out = {}
    model.eval()  # Critical once Dropout is active!
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

def generate(model, prompt="\n", max_new_tokens=200, temperature=0.8, top_k=20):
    model.eval()
    idx = torch.tensor([[min(ord(c), 127) for c in prompt]], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
    return "".join(chr(c) for c in idx[0].tolist())

import time

if __name__ == "__main__":
    model = TinyGPT().to(DEVICE)
    print(
        f"Device: {DEVICE} | Threads: {torch.get_num_threads()} "
        f"| Params: {sum(p.numel() for p in model.parameters()):,}"
    )

    decay   = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=MAX_LR, betas=(0.9, 0.95),
    )

    best_val = float("inf")
    t_start = time.perf_counter()

    try:
        for step in range(MAX_ITERS):
            lr = get_lr(step)
            for g in optimizer.param_groups:
                g["lr"] = lr

            xb, yb = get_batch("train")
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step == 20 or (step > 0 and step % 100 == 0):
                elapsed = time.perf_counter() - t_start
                sec_per_step = elapsed / (step + 1)
                eta_s = sec_per_step * (MAX_ITERS - step - 1)
                print(
                    f"  step {step:5d}/{MAX_ITERS} | loss {loss.item():.4f} "
                    f"| {sec_per_step*1000:.0f} ms/step "
                    f"| ETA {int(eta_s//60)}m {int(eta_s%60):02d}s"
                )

            if step % EVAL_INTERVAL == 0 or step == MAX_ITERS - 1:
                losses = estimate_loss(model)
                print(f"EVAL {step:5d} | lr {lr:.2e} | train {losses['train']:.4f} | val {losses['val']:.4f}")
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    torch.save(model.state_dict(), "tinygpt_base.pt")
                    print("  -> saved tinygpt_base.pt")
    except KeyboardInterrupt:
        print(f"\nStopped early. Best val loss saved to tinygpt_base.pt: {best_val:.4f}")

    model.load_state_dict(torch.load("tinygpt_base.pt", map_location=DEVICE))
    print("\n--- Stage 1 Sample ---")
    print(generate(model, prompt="Once upon a time, ", max_new_tokens=200))