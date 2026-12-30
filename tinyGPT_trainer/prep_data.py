from datasets import load_dataset
import numpy as np

REPLACEMENTS = str.maketrans({
    "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-",
    "\u2026": "...",
})

def clean_chunk(text: str) -> np.ndarray:
    text = text.translate(REPLACEMENTS)
    raw = text.encode("ascii", errors="ignore")
    arr = np.frombuffer(raw, dtype=np.uint8)
    # Keep only newline (10) and printable ASCII (32..126)
    mask = (arr == 10) | ((arr >= 32) & (arr <= 126))
    return arr[mask]

def build_from_hf(
    train_out="train.bin",
    val_out="val.bin",
    max_bytes=60_000_000,
    val_frac=0.05,
):
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    chunks, total = [], 0
    next_report = 5_000_000

    for row in ds:
        text = row.get("text") or ""
        if not text:
            continue
        arr = clean_chunk(text + "\n\n")
        chunks.append(arr)
        total += len(arr)

        if total >= next_report:
            print(f"Collected {total / 1_000_000:.1f} / {max_bytes / 1_000_000:.1f} MB...")
            next_report += 5_000_000
        if total >= max_bytes:
            break

    data = np.concatenate(chunks)[:max_bytes]
    split = int((1.0 - val_frac) * len(data))
    data[:split].tofile(train_out)
    data[split:].tofile(val_out)

    print(f"Saved {train_out} ({split:,} B) | {val_out} ({len(data) - split:,} B)")
    print(f"Byte range: min={data.min()}, max={data.max()}")
    print("Sample:\n" + data[:200].tobytes().decode("ascii"))

if __name__ == "__main__":
    build_from_hf()