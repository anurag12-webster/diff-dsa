# Diff-DSA + JumpCast

Amortized sparse KV indexing and training-free MoE forecasting for discrete block-diffusion LLMs, demonstrated on [`google/diffusiongemma-26B-A4B-it`](https://huggingface.co/google/diffusiongemma-26B-A4B-it) with zero retraining of the 26B base weights.

- **Weights (6.25 MB BF16 / 3.13 MB FP8):** [`edwixx/diff-dsa-diffusiongemma-26b-a4b`](https://huggingface.co/edwixx/diff-dsa-diffusiongemma-26b-a4b)
- **License:** Apache-2.0

![Diff-DSA + JumpCast Summary](figures/fig_minimal_comparison.png)

## Live Side-by-Side Trace (17.4K Context)

![Base vs. Ours Terminal Demo](figures/demo_minimal_terminal.gif)

---

## Method

### 1. Diff-DSA (Amortized GQA Lightning Page Indexer)
Discrete block-diffusion models denoise a 256-token canvas across many steps against a **frozen past KV cache**. On `DiffusionGemma-26B-A4B-it`'s 5 global `D=512` full-attention layers (`[5, 11, 17, 23, 29]`), we measured **87.5%–95.6% Jaccard overlap** in the top-10% 64-token KV pages across 6–12 consecutive denoising steps (`94.3%–99.1%` at lag-1).

`Diff-DSA` attaches 5 lightweight post-RoPE GQA-native (`16 Q : 2 KV`, `d_idx=64`, 64-token page) ReLU indexers (**`3.28M` params total — `0.013%` of the 26B model**) directly inside the attention backend:
- Refreshes the top-10% page selection once every `K = 6` denoising steps.
- Supports **CPU-offloaded paged KV** (`OffloadedPagedKVCache`): keeps 90% of global `D=512` pages in pinned CPU RAM and only a `2.5 MB` page index + active pages in GPU VRAM (**9.9× less global KV VRAM at 128K**).
- Outputs sorted 64-token logical page IDs compatible with the amortized block-sparse kernel contract in [`vllm#72415`](https://github.com/vllm-project/vllm/issues/72415) and [`sglang#55951`](https://github.com/sgl-project/sglang/issues/55951).

### 2. JumpCast (Training-Free MoE Forecasting)
On a 256-token diffusion canvas, `DiffusionGemma`'s router activates `~75–128` of its `128` experts on every step. Because its **Shared Dense MLP (`self.mlp`)** runs in parallel with the routed MoE (`self.experts`), `JumpCast` keeps Attention and Shared MLP exact on every step while first-order Taylor-forecasting the routed expert residual on alternate steps — requiring **zero training**.

---

## Benchmarks (`google/diffusiongemma-26B-A4B-it`, NVIDIA H200)

### 128K Global Attention Latency & KV VRAM (5 Global Layers × 48 Steps)

| Context | Base Dense GPU | Diff-DSA GPU | Diff-DSA CPU-Offload | Base KV VRAM | Diff-DSA KV VRAM | VRAM Saved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | `125.7 ms` | `34.5 ms` (`3.65×`) | `61.1 ms` (`2.06×`) | `80.0 MB` | `10.08 MB` | `7.94×` |
| **16K** | `471.7 ms` | `64.2 ms` (`7.34×`) | `114.4 ms` (`4.12×`) | `320.0 MB` | `32.81 MB` | `9.75×` |
| **32K** | `959.0 ms` | `110.6 ms` (`8.67×`) | `182.3 ms` (`5.26×`) | `640.0 MB` | `65.62 MB` | `9.75×` |
| **64K** | `1,905.8 ms` | `202.9 ms` (`9.39×`) | `435.6 ms` (`4.38×`) | `1,280.0 MB` | `130.00 MB` | `9.85×` |
| **128K** | `3,799.9 ms` | **`389.2 ms` (`9.76×`)** | **`953.4 ms` (`3.99×`)** | `2,560.0 MB` | **`258.75 MB`** (`2.50 MB` index) | **`9.89×`** |

### End-to-End Quality

| Evaluation | Base Dense | Ours |
| :--- | :---: | :---: |
| **4K–32K NIAH (12 tasks, 90% sparse `K=6`)** | `6 / 12` (`50.0%`) | **`7 / 12` (`58.3%`)** (matches Oracle `7/12`) |
| **Live CPU-Offload NIAH (`v1`, 8K–32K, 90% KV in RAM)** | `2 / 4` | **`3 / 4`** |
| **GSM8K-20 (`JumpCast` 1:1 / 1:2 / U-Shaped)** | `17 / 20` (`85%`) | **`17 / 20` (`85%`) / `18 / 20` (`90%`) / `19 / 20` (`95%`)** |
| **Python `exec()` Unit Tests (`JumpCast` 1:1 / U-Shaped)** | `8 / 8` (`100%`) | `7 / 8` (`87.5%`) |
| **Active MoE Experts & FLOPs (`JumpCast` 1:1 / 1:2)** | `74.8 / 128` (`100%`) | **`47.1` (`63.9%`) / `33.4` (`44.7%`)** |

---

## Quick Start

```bash
git clone https://github.com/anurag12-webster/diff-dsa.git
cd diff-dsa
pip install -e .

# Runs DiffusionGemma-26B-A4B with the 6.25 MB adapter pulled directly from Hugging Face
python scripts/run_gpu_poor_local.py \
  --adapter-dir edwixx/diff-dsa-diffusiongemma-26b-a4b \
  --cpu-offload-kv --jumpcast \
  --prompt "Summarize why amortized sparse KV indexing fits block-diffusion LLMs."
```

Or use directly in Python:

```python
import torch
from transformers import DiffusionGemmaForBlockDiffusion
from diff_dsa import DiffDSABank, register_diff_dsa_backend

model = DiffusionGemmaForBlockDiffusion.from_pretrained(
    "google/diffusiongemma-26B-A4B-it", dtype=torch.bfloat16, device_map="auto"
)
bank = DiffDSABank.from_pretrained(
    "edwixx/diff-dsa-diffusiongemma-26b-a4b", device="cuda"
).to(dtype=torch.bfloat16)

state = register_diff_dsa_backend(model)
state.bank = bank
state.mode = "diff_dsa_cpu_offload"  # or "diff_dsa" for GPU-resident sparse
state.keep_ratio = 0.10
state.refresh_interval = 6
```

---

## Reproducing Benchmarks

```bash
# 1. Measure cross-step page stability on global D=512 layers
python scripts/01_profile_global_attn.py --context-tokens 8192

# 2. Distill the 5 GQA Lightning Page Indexers (frozen 26B backbone, ~8 min on 1x H200)
python scripts/07_train_release_and_e2e_offload.py --num-prompts 350 --out-dir checkpoints/diff_dsa_gemma26b_v1

# 3. 5-layer 4K-128K latency/VRAM + 12-task NIAH suite
python scripts/04_eval_paper_suite.py --adapter-dir edwixx/diff-dsa-diffusiongemma-26b-a4b

# 4. Training-free JumpCast GSM8K-20 + Python exec() evaluation
python scripts/06_eval_jumpcast_ushape.py --num-gsm8k 20
```

## Limitations & Quantization Note

- **`--load-4bit` (`bitsandbytes`):** `DiffusionGemma` stores its 128 routed experts (~22B params) as fused 3D `nn.Parameter` tensors rather than `nn.Linear`, so Hugging Face `bitsandbytes` NF4 only quantizes the ~2B dense linear layers (`48.66 GB` peak VRAM in our live H200 test). To fit the full 26B model inside 16–24 GB consumer VRAM, pair `Diff-DSA` + `JumpCast` with pre-quantized 4-bit weights (GGUF Q4 in [`llama.cpp#24423`](https://github.com/ggml-org/llama.cpp/pull/24423), Unsloth Q4, or NVIDIA NVFP4).
- **Transferability:** Both methods are architecture-agnostic — `Diff-DSA` transfers to any block-diffusion LLM with global attention (via a ~8-minute frozen-backbone distillation), and `JumpCast` applies training-free to any MoE diffusion LLM with a parallel dense path.
