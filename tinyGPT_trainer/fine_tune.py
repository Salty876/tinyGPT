import json
import os
import random
import numpy as np
import torch
import math
from trainer import TinyGPT, BLOCK_SIZE, DEVICE, generate

random.seed(42)
torch.manual_seed(42)

# Optional TinyStories replay (auto-finds train.bin here or one folder up)
replay_data = None
for cand in ("materials/train.bin", os.path.join("..", "materials/train.bin")):
    if os.path.exists(cand):
        replay_data = np.memmap(cand, dtype=np.uint8, mode="r")
        print(f"Replay enabled: {cand} ({len(replay_data):,} B)")
        break
if replay_data is None:
    print("Replay off (train.bin not found in . or ..)")

raw_pairs = []
with open("qa.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        prefix = f"User: {row['user'].strip()}\nBot:"
        reply = f" {row['bot'].strip()}\n\n"
        if len(prefix + reply) <= BLOCK_SIZE + 1:
            raw_pairs.append((prefix, reply))

print(f"Loaded {len(raw_pairs)} Q&A pairs fitting BLOCK_SIZE={BLOCK_SIZE}")

def encode_shifted(prefix, reply, block_size=BLOCK_SIZE):
    ids = [min(ord(c), 127) for c in (prefix + reply)]
    slack = (block_size + 1) - len(ids)
    # 25% at pos 0 (matches inference), 75% shifted to break length memorization
    k = 0 if (slack <= 0 or random.random() < 0.50) else random.randint(0, slack)
    padded = [10] * k + ids + [10] * (slack - k)
    x = torch.tensor(padded[:block_size], dtype=torch.long)
    y = torch.tensor(padded[1 : block_size + 1], dtype=torch.long)
    y[: k + len(prefix) - 1] = -100   # mask left padding + User/Bot prompt
    y[k + len(ids) - 1 :] = -100      # mask right padding (keep final \n\n)
    return x, y

def get_qa_batch(batch_size):
    xs, ys = zip(*(encode_shifted(*random.choice(raw_pairs)) for _ in range(batch_size)))
    return torch.stack(xs).to(DEVICE), torch.stack(ys).to(DEVICE)

def get_replay_batch(batch_size):
    ix = torch.randint(len(replay_data) - BLOCK_SIZE - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(replay_data[i : i + BLOCK_SIZE].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(replay_data[i + 1 : i + 1 + BLOCK_SIZE].astype(np.int64)) for i in ix])
    return x.to(DEVICE), y.to(DEVICE)

def probe(model):
    tests = [
        "hi",
        "Who are you?",
        "What color is the grass?",
        "Tell me a dog story",
        "Can you fly?",
        "What is 2+2?",
    ]
    for q in tests:
        out = generate(model, f"User: {q}\nBot:", max_new_tokens=60, temperature=0.3)
        ans = out.split("Bot:", 1)[1].split("\n\n")[0].strip()
        print(f"  > {q} -> {ans}")
    model.train()

model = TinyGPT().to(DEVICE)
model.load_state_dict(torch.load("tinygpt_base.pt", map_location=DEVICE))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)

BATCH = 16
STEPS = 1200
MAX_LR, MIN_LR = 2.5e-4, 2e-5

for step in range(STEPS):
    lr = MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * step / STEPS))
    for g in optimizer.param_groups:
        g["lr"] = lr
    use_replay = replay_data is not None and (step % 4 == 3)  # 25% TinyStories replay
    xb, yb = get_replay_batch(BATCH) if use_replay else get_qa_batch(BATCH)
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 150 == 0 or step == STEPS - 1:
        tag = "replay" if use_replay else "qa    "
        print(f"\nStep {step:4d} [{tag}] | loss {loss.item():.4f}")
        probe(model)
        torch.save(model.state_dict(), "tinygpt_qa.pt")