# TinyGPT (ESP32-S3)

> **Work in progress.** This is `v1.0`—a first working build proving an offline, from-scratch Transformer can take questions and stream replies over Serial on an ESP32-S3. The answers suck still. Using it to learn how LLMs are built and mess with a microcontroller.

A character-level GPT model trained in PyTorch on TinyStories + a small Q&A dataset, exported to raw FP32 weights, and run locally in C with a KV cache (no Wi-Fi, no cloud).

## Specs & Stats

|                    | Details                                                                                 |
| ------------------ | --------------------------------------------------------------------------------------- |
| **Board**          | ESP32-S3 (N16R8) — Dual-core Xtensa LX7 (240 MHz)                                       |
| **Memory**         | 16 MB Flash · 8 MB Octal PSRAM                                                          |
| **Partitioning**   | 8 MiB `model` data partition at `0x110000`                                              |
| **Model**          | 837,888 params · `L=4, H=4, C=128, B=128` · ASCII vocab (`128`)                         |
| **Model Size**     | `3,351,572` bytes (~3.20 MiB, FP32 + 20-byte header)                                    |
| **Training**       | 6,000 steps TinyStories (CPU, ~48 min, val loss `1.0302`) + Q&A fine-tune (`208` pairs) |
| **Speed (`v1.0`)** | **~7.2 chars/s** (single-core scalar FP32, `temp=0.40`, `top_k=10`)                     |

## Repo Layout

```text
tinyGPT/
├── tinyGPT_trainer/   # PyTorch data prep, pretraining, Q&A fine-tuning, export
└── tinyGPT_esp/       # ESP-IDF firmware (KV-cached C inference + Serial Q&A loop)
```

Large binaries (`model.bin`, `.pt` checkpoints, and the 60 MB TinyStories slice) are gitignored. Grab `model.bin` from Releases if you just want to flash without training.

## How to Reproduce

### 1. Train & Export (Python)

```powershell
cd tinyGPT_trainer
pip install -r requirements.txt

python prep_data.py    # Downloads 60 MB of TinyStories (train.bin / val.bin)
python trainer.py      # Stage 1 pretraining -> tinygpt_base.pt
python build_qa.py     # Builds starter Q&A set -> qa.jsonl
python fine_tune.py    # Stage 2 fine-tuning -> tinygpt_qa.pt
python export.py       # Packs weights -> model.bin (3.20 MiB)
```

### 2. Build & Flash (ESP-IDF Terminal)

Replace `COM3` with your board's serial port. `partitions.csv` already allocates `0x800000` (8 MiB) at `0x110000` for the model—make sure your ESP-IDF flash size is set to **16 MB** and PSRAM is enabled.

```powershell
cd tinyGPT_esp
idf.py -p COM3 flash
esptool -p COM3 write-flash 0x110000 ..\tinyGPT_trainer\model.bin
idf.py -p COM3 monitor
```

_(Note: on older `esptool` versions use `write_flash` instead of `write-flash`. Press `Ctrl+]` to exit the monitor.)_

Type a message at `You>` and press Enter (max 90 chars).

## Planned Next Steps

- Scale up the model with **more parameters**
- Speed up inference by **fully utilizing both ESP32-S3 cores** (currently single-core)
- Improve answer quality with a larger, more varied Q&A dataset
