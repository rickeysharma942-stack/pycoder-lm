# 🐍 PyCoder

**A Python code-generation LLM, trained from scratch — tokenizer to deployment.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Built for Kaggle T4](https://img.shields.io/badge/compute-Kaggle%20T4-20BEFF.svg)](https://www.kaggle.com/)
[![Status](https://img.shields.io/badge/status-work%20in%20progress-orange.svg)]()

PyCoder is an end-to-end pipeline for building a Python-focused language
model on a single free-tier GPU: a code-aware tokenizer, a ~342M parameter
decoder-only transformer, resumable pretraining on public Python source, and
instruction fine-tuning on your own curated dataset — with functional
(pass@1) evaluation at every stage, not just loss curves.

---

## ✨ Highlights

- 🧩 **Code-aware tokenizer** — byte-level BPE trained on real Python source, so
  indentation and identifiers aren't shredded into one token per character
  the way a general-text tokenizer does.
- 🏗️ **~342M param transformer** — RoPE, SwiGLU, RMSNorm, pre-norm, tied
  embeddings. Sized to train on a single 16GB T4.
- ⏯️ **Resumable by design** — checkpointing built around Kaggle's 12-hour
  session limit; every script picks up exactly where it left off.
- ✅ **Functional evaluation** — generated code is actually executed against
  test cases in a sandboxed subprocess, so regressions in correctness are
  caught, not just regressions in loss.
- 🎯 **Instruction fine-tuning** — masked-loss SFT on your own curated
  dataset, with the reserved `<|instruction|>` / `<|response|>` tokens baked
  into the tokenizer from the start.

---

## 🏗️ Architecture

| | |
|---|---|
| Parameters | ~342M (tied embedding/head) |
| Layers | 24 |
| Hidden size | 1024 |
| Attention heads | 16 |
| FFN (SwiGLU) | 2816 |
| Vocab size | 32,768 |
| Context length | 1024 |
| Position encoding | RoPE (interleaved) |
| Normalization | RMSNorm (pre-norm) |

---

## 🔁 Pipeline

```mermaid
flowchart LR
    A[Raw Python source] -->|train_tokenizer.py| B[tokenizer.json]
    B --> C[data_prepare.py]
    C -->|packed .bin shards| D[train.py<br/>pretraining]
    D --> E[eval.py<br/>loss + pass@1]
    E -->|looks good| F[prepare_sft_data.py]
    F --> G[train_sft.py<br/>instruction tuning]
    G --> H[sample.py / app.py<br/>generation]
    E -.->|regression found| D
```

---

## 🚀 Quickstart

```bash
pip install tokenizers datasets torch numpy --break-system-packages

# 1. Train a code-aware tokenizer on real Python source
python tokenizer/train_tokenizer.py \
    --input_glob "raw_python/*.py" --out tokenizer.json --vocab_size 32768

# 2. Stream, filter and pack a public Python corpus
python data/data_prepare.py \
    --source github-code --tokenizer tokenizer.json \
    --out_dir data/packed_train --block_size 1024

# 3. Pretrain (resumable across Kaggle sessions)
python train/train.py \
    --data_dir data/packed_train --out_dir out/pretrain \
    --micro_batch 4 --grad_accum 32 --max_steps 20000
#   every subsequent session:
python train/train.py --data_dir data/packed_train --out_dir out/pretrain --resume

# 4. Evaluate — loss AND whether the generated code actually runs
python eval/eval.py --ckpt out/pretrain/latest.pt --tokenizer tokenizer.json

# 5. Fine-tune on your curated instruction set
python sft/prepare_sft_data.py --input_jsonl your_data.jsonl --tokenizer tokenizer.json --out_dir data/sft
python sft/train_sft.py --pretrained_ckpt out/pretrain/latest.pt --sft_dir data/sft --out_dir out/sft

# 6. Try it
python generate/sample.py --ckpt out/sft/sft_latest.pt --tokenizer tokenizer.json \
    --prompt "def quicksort(arr):\n    "
```

Or launch the local Streamlit UI (`app.py`) for interactive testing with
generation-parameter sliders and a built-in untrained-weights sanity check.

---

## 📁 Repo structure

```
pycoder/
├── tokenizer/    train_tokenizer.py      code-aware BPE tokenizer
├── data/         data_prepare.py         stream, filter, pack public Python code
├── model/        model.py                342M param architecture
├── train/        train.py                resumable pretraining loop
├── eval/         eval.py                 val loss + functional pass@1
├── sft/          prepare_sft_data.py     instruction-format data prep
│                 train_sft.py            masked-loss fine-tuning
├── generate/     sample.py               inference / sampling
└── app.py        Streamlit UI for local testing
```

---

## 📊 Results

> _Fill in once a training run completes — pass@1 should be measured on a
> held-out problem set, never on prompts seen during fine-tuning._

| Checkpoint | Val loss | Perplexity | pass@1 |
|---|---|---|---|
| pretrain, step N | — | — | — |
| sft, epoch N | — | — | — |

---

## 🧭 Roadmap

- [ ] Full pretraining run to convergence on the public Python corpus
- [ ] SFT on the curated instruction set
- [ ] Expand the functional eval set beyond the 5 starter problems
- [ ] Held-out validation split to catch overfitting during SFT
- [ ] Optional: export to a standard HF `LlamaForCausalLM` checkpoint for
      easier downstream use

## ⚠️ Known limitations

A from-scratch model at this scale, trained on a modest token budget, will
handle common patterns (sorting, parsing, basic data structures) reasonably
but will not match the reasoning or API breadth of large open-weights code
models. Watch for overfitting if the SFT dataset is small or narrow — a
training loss near 0 after only a few epochs is a signal to check held-out
performance before trusting generated output.

## 🤝 Contributing

Issues and PRs welcome — especially additional functional eval problems and
reports of training-run results at different scales/token budgets.

## 📜 License

MIT — see [LICENSE](LICENSE).
