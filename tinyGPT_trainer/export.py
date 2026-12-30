import os
import struct
import torch
import torch.nn.functional as F

PT_PATH  = "tinygpt_qa.pt"
BIN_PATH = "model.bin"


def write_tensor(f, t):
    """Write a tensor as flat little-endian float32 (no numpy required)."""
    flat = t.detach().cpu().contiguous().to(torch.float32).view(-1).tolist()
    f.write(struct.pack(f"<{len(flat)}f", *flat))
    return len(flat)


def export_bin(sd, out_path):
    vocab_size, n_embd = sd["wte.weight"].shape
    block_size = sd["wpe.weight"].shape[0]
    n_layer = sum(1 for k in sd if k.endswith(".ln1.weight"))
    n_head = sum(
        1 for k in sd
        if k.startswith("blocks.0.attn.heads.") and k.endswith(".key.weight")
    )

    total_floats = 0
    with open(out_path, "wb") as f:
        # 20-byte header: 5 little-endian int32 values
        f.write(struct.pack("<5i", vocab_size, block_size, n_embd, n_head, n_layer))

        # Embeddings
        total_floats += write_tensor(f, sd["wte.weight"])
        total_floats += write_tensor(f, sd["wpe.weight"])

        # Transformer blocks (matches C struct order 1-to-1)
        for i in range(n_layer):
            p = f"blocks.{i}"
            total_floats += write_tensor(f, sd[f"{p}.ln1.weight"])
            total_floats += write_tensor(f, sd[f"{p}.ln1.bias"])

            # Stack 4 heads (32, 128) -> one (128, 128) matrix for Q, K, V
            wq = torch.cat([sd[f"{p}.attn.heads.{h}.query.weight"] for h in range(n_head)], dim=0)
            wk = torch.cat([sd[f"{p}.attn.heads.{h}.key.weight"]   for h in range(n_head)], dim=0)
            wv = torch.cat([sd[f"{p}.attn.heads.{h}.value.weight"] for h in range(n_head)], dim=0)
            wo = sd[f"{p}.attn.proj.weight"]

            total_floats += write_tensor(f, wq)
            total_floats += write_tensor(f, wk)
            total_floats += write_tensor(f, wv)
            total_floats += write_tensor(f, wo)

            total_floats += write_tensor(f, sd[f"{p}.ln2.weight"])
            total_floats += write_tensor(f, sd[f"{p}.ln2.bias"])
            total_floats += write_tensor(f, sd[f"{p}.mlp.net.0.weight"])
            total_floats += write_tensor(f, sd[f"{p}.mlp.net.2.weight"])

        # Final LayerNorm + output head
        total_floats += write_tensor(f, sd["ln_f.weight"])
        total_floats += write_tensor(f, sd["ln_f.bias"])
        total_floats += write_tensor(f, sd["lm_head.weight"])

    size_bytes = os.path.getsize(out_path)
    expected = 20 + total_floats * 4
    assert size_bytes == expected, f"Size mismatch: {size_bytes} != {expected}"

    print(f"Exported {out_path}")
    print(f"Config: vocab={vocab_size}, block={block_size}, embd={n_embd}, head={n_head}, layer={n_layer}")
    print(f"Floats: {total_floats} | Bytes: {size_bytes} ({size_bytes / 1024:.2f} KiB)")
    return vocab_size, block_size, n_embd, n_head, n_layer


@torch.no_grad()
def golden_check(sd, cfg, prompt="YORK:\n"):
    """Run the exact fused math our C engine will run, to verify logits later."""
    vocab_size, block_size, n_embd, n_head, n_layer = cfg
    head_size = n_embd // n_head
    idx = [ord(c) for c in prompt]
    T = len(idx)

    x = sd["wte.weight"][idx] + sd["wpe.weight"][:T]
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))

    for i in range(n_layer):
        p = f"blocks.{i}"
        xn = F.layer_norm(x, (n_embd,), sd[f"{p}.ln1.weight"], sd[f"{p}.ln1.bias"], eps=1e-5)

        wq = torch.cat([sd[f"{p}.attn.heads.{h}.query.weight"] for h in range(n_head)], dim=0)
        wk = torch.cat([sd[f"{p}.attn.heads.{h}.key.weight"]   for h in range(n_head)], dim=0)
        wv = torch.cat([sd[f"{p}.attn.heads.{h}.value.weight"] for h in range(n_head)], dim=0)
        wo = sd[f"{p}.attn.proj.weight"]

        q, k, v = xn @ wq.T, xn @ wk.T, xn @ wv.T
        heads = []
        for h in range(n_head):
            s, e = h * head_size, (h + 1) * head_size
            wei = (q[:, s:e] @ k[:, s:e].T) * (head_size ** -0.5)
            wei = wei.masked_fill(~mask, float("-inf"))
            wei = F.softmax(wei, dim=-1)
            heads.append(wei @ v[:, s:e])
        x = x + (torch.cat(heads, dim=-1) @ wo.T)

        xn2 = F.layer_norm(x, (n_embd,), sd[f"{p}.ln2.weight"], sd[f"{p}.ln2.bias"], eps=1e-5)
        h_mlp = F.relu(xn2 @ sd[f"{p}.mlp.net.0.weight"].T)
        x = x + (h_mlp @ sd[f"{p}.mlp.net.2.weight"].T)

    x = F.layer_norm(x, (n_embd,), sd["ln_f.weight"], sd["ln_f.bias"], eps=1e-5)
    logits = x @ sd["lm_head.weight"].T
    last = logits[-1]

    print(f"\nGolden check for prompt {prompt!r}:")
    print("First 5 logits:", [round(v, 5) for v in last[:5].tolist()])
    print("Logits [65..69] ('A'..'E'):", [round(v, 5) for v in last[65:70].tolist()])
    top_id = int(torch.argmax(last).item())
    print(f"Argmax token: {top_id} ({chr(top_id)!r}) | logit: {last[top_id].item():.5f}")


if __name__ == "__main__":
    sd = torch.load(PT_PATH, map_location="cpu", weights_only=True)
    cfg = export_bin(sd, BIN_PATH)
golden_check(sd, cfg, prompt="User: Hi\nBot:")