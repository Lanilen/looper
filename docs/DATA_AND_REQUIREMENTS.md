# Data, Decontamination & System Requirements

This document specifies everything needed to reproduce `looper` from scratch — software/hardware requirements, benchmark decontamination rules, exact data sources, **why Looper needs far less external data than Pantheon**, and **how Looper training data differed between `Qwen3.5-9B` and `Qwen3.5-0.8B`**.

For exact per-model recipes, see the **[docs/models/](models/README.md)** directory (`qwen35-9b.md`, `qwen35-08b.md`, `qwen4-4b.md`).

---

## 1. Software & Hardware Requirements

### Python Environment
- **Python:** `>= 3.11` (verified on `3.12`)
- **PyTorch:** `>= 2.4` (verified on ROCm `torch 2.15.0+rocm7.14` on `1920X + R9700` and CUDA 12.x on `14600KF + RTX 4070 Ti`)
- **Core Python packages (`requirements.txt` / `pyproject.toml`):** `transformers>=4.49`, `safetensors>=0.4`, `tokenizers>=0.20`, `pyarrow>=15.0`, `numpy>=1.26`, `sympy>=1.12`
- **Optional GDN acceleration:** `flash-linear-attention` (`fla`) + `causal-conv1d` (speeds up PyTorch Qwen3.5 GDN training; CPU unit tests run without them via PyTorch fallback).
- **ROCm flag requirement:** Keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` **OFF** on ROCm.

### `llama.cpp` Vulkan Inference Environment (Optional, for `Q4_K_XL` Production Serving)
- `llama.cpp` branch with `qwen35loop` + Pantheon sidecar support (`llama-loop-9b-v2` / `llama-loop-pantheon-preview`), built with a modern `glslc` (Vulkan SDK / conda `glslc`, not distro `/bin/glslc`) and Mesa RADV `>= 26.2` on AMD RDNA4 (`R9700`).

### Minimum Hardware Budgets
| Workload | `Qwen3.5-0.8B` | `Qwen3.5-9B` |
|---|---|---|
| **Stage-1 Mixed Training (BF16)** | `~6.5 GiB` VRAM (12 GB GPU) | `~28.5 GiB` VRAM (32 GB GPU, `L=4096, T=4`, two-stage backward) |
| **Stage-2 Dr.GRPO v2 RLVR (BF16)** | `~8.2 GiB` VRAM (12 GB GPU) | `~24.5 GiB` VRAM (32 GB GPU, chunked LM-head + CPU stem cache) |
| **Inference (`Q4_K_XL` + sidecars, `f16` KV)** | `~1.8 GiB` VRAM (BF16 base) | **`~5.7 GiB` weights** (`+` KV cache; fits 8 GB GPU at moderate ctx, 32 GB GPU up to 128K+ ctx) |

---

## 2. Looper vs. Pantheon Data Footprint (Summary)

Looper requires **dramatically less external data** than Pantheon because Looper only teaches *how to iterate a frozen core*, driven mostly by procedural zero-download synthetic latent tasks plus a compact set of thinking traces, whereas Pantheon trains 12 domain-specialized contradiction and routing heads across broad prompt distributions:

| Component | Synthetic / Procedural Data (Zero Download) | External Prompt / Trace Data | Role |
|---|---|---|---|
| **Looper Stage 1 (9B)** | **60%** `v3+rg_chain` (`chain_sum`, `machine_v2`, `pointer`, `py_trace`) | **40%** self-distilled on-policy 9B traces (`1,913` traces from `pool9b.jsonl`) | Opens recurrent gates, teaches anytime settling + easy-token skip-dropout |
| **Looper Stage 1 (0.8B)** | **45%** `v3+rg_chain` (`chain_sum`, `machine_v2`, `pointer`, `py_trace`) | **55%** curated `<2K` traces (`11,604` traces, `loop_train_traces.jsonl`) | Needed because stock 0.8B cannot self-distill (`0.97%` solve rate) |
| **Looper Stage 2 (Dr.GRPO v2)** | None | **`hendrycks_math` train only** (Levels 1–3 on 9B; 1–4 on 0.8B; ~80–120 prompts actually sampled across 40–60 steps!) | Outcome-only binary `0/1` verifiable reward for concise reasoning |
| **Looper Stage 2b (`--skip-only`)** | None | Reuses Stage-1 traces (`traces9b.jsonl`) | 15-min frozen `SkipGateHead` re-fit |
| **Pantheon (separate repo)** | None | 12-domain prompt pool (`5,200` prompts across Dolci v2 / Nemotron / SmolTalk2 / Tulu3 + code-aug docstring/bugfix prompts for router) | Domain routing, contradiction rewind, Delphi convergence |

---

## 3. Strict Benchmark Decontamination Protocol (`looper.prep9b`)

Every external prompt pool built by [looper/prep9b.py](../looper/prep9b.py) is filtered against an in-memory **exact-hash + 13-word shingle + distinctive function entry-point** index covering **all 11 evaluation benchmarks** (`15,810+` indexed items, including quarantined GPQA hashed in memory only — never logged or serialized):

- **Math:** `MATH-500` (500), `GSM8K test` (1,319), `AIME 2024` (30), `AIME 2025` (30), `AIME 2026` (unseen)
- **Code:** `HumanEval+` (164), `HumanEvalPack / HumanEvalFix` (164), `MBPP+` (378), `LiveCodeBench v6` (175)
- **Reasoning / Knowledge:** `MMLU-Pro` (12,102), `BBH` (750), `GPQA Diamond` (198, quarantined)

Verified `surviving_eval_overlaps: 0` in `pool9b.jsonl.audit.json` (and `0` overlap in `bicameral-data/dodekatheon_v1/audit.json`).

---

## 4. Exact Datasets & How to Obtain Them

### A. Zero-Download Procedural Latent Tasks (Built Into `looper/tasks.py`)
No download required — generated deterministically on the fly via `--mix-source "v3+rg_chain"`:
- `chain_sum` (multi-term signed arithmetic chains, 2% random floor)
- `machine_v2` (mod-7 register machine state tracking)
- `pointer` (multi-hop pointer chasing)
- `py_trace` (multi-step Python variable trace)

### B. 9B Self-Distillation & RLVR Corpora (`pool9b.jsonl` — `5,737` prompts)
Download from Hugging Face (with standard `huggingface_hub` / `datasets`) into your local raw data directory, then run `python -m looper.prep9b --out pool9b.jsonl`:

| Domain | Source Corpus | HF / Dataset Origin | Kept in `pool9b.jsonl` | Used For |
|---|---|---|---:|---|
| **Math** | `hendrycks_math` (train split) | `EleutherAI/hendrycks_math` | 1,500 | Self-distill (`traces9b`) + **Dr.GRPO v2 RLVR** (L1–3 on 9B, L1–4 on 0.8B) |
| **Math** | `numina_math_15` | `AI-MO/NuminaMath-1.5` | 1,000 | Self-distill (`traces9b`) |
| **Math** | `gsm8k_train` (train split only) | `openai/gsm8k` (`train`) | 500 | Self-distill (`traces9b`); **not** used in 9B Pantheon v2 traces |
| **Code** | `acecode_87k` | `TIGER-Lab/AceCode-87K` | 1,200 | Self-distill (`traces9b`, `python_assert` verified) + Pantheon v2.1 docstring/bugfix router aug |
| **Code** | `taco_verified` | `likaixin/TACO-verified` | 937 | Self-distill (`traces9b`, `taco_io` verified) |
| **Science MCQ** | `ai2_arc` (`ARC-Challenge`) | `allenai/ai2_arc` | 600 | Self-distill (`traces9b`) |

Self-distillation step (`looper.distill9b`): run stock `Qwen3.5-9B` on `pool9b.jsonl`, keep only machine-verified correct traces under `4,096` tokens → yields **`1,913` clean on-policy traces (`traces9b.jsonl`)**.

### C. 0.8B Curated Trace Corpus (`loop_train_traces.jsonl` — `11,604` traces)
Because stock `Qwen3.5-0.8B` could not self-distill (`0.97%` solve rate at 4K cap), 0.8B Looper Stage 1 used curated `<2K` traces — `9,124` think and `2,480` direct across 12 domains, strictly disjoint from both the 5,200-prompt Pantheon pool and all eval suites — drawn from:
- `allenai/Dolci-Think-SFT` / `Dolci v2` (Math, Python Algorithms, Nemotron Code, STEM, SYNTHETIC-2, TableGPT, Precise IF, Wildchat, Aya, CoCoNot/WildGuard)
- `nvidia/Llama-Nemotron-Post-Training-Dataset` (`math_v1.1`, `code_v1.1`, `science`)
- `HuggingFaceTB/smoltalk2` (think tool-calling, table_gpt, system chats)
- `allenai/tulu-3-sft-mixture` (`flan_v2_converted`)

See **[docs/models/README.md](models/README.md)** for the side-by-side per-model breakdown.
