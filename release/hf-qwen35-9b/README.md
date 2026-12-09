---
language:
  - en
  - multilingual
license: mit
base_model:
  - Qwen/Qwen3.5-9B
base_model_relation: adapter
library_name: gguf
tags:
  - bicameral
  - looped-transformer
  - recurrent-depth
  - adaptive-compute
  - early-exit
  - pantheon
  - delphi
  - qwen3_5
  - gguf
  - llama-cpp
  - reasoning
  - rlvr
  - dr-grpo
pipeline_tag: text-generation
---

<p align="center">
  <img src="assets/qwen_bicameral.png" alt="qwen-3.5-9B-Bicameral" width="320" />
</p>

# qwen-3.5-9B-Bicameral

**Lightweight recurrent-depth (`0.19%` params) + metacognitive supervision sidecars for a 100% frozen `Qwen/Qwen3.5-9B` backbone — native `llama.cpp` GGUF v3 & PyTorch.**

This repository contains **only the sidecar adapters** (no base model weights are redistributed). Attached to a frozen `Qwen/Qwen3.5-9B` (including 4-bit `Q4_K_XL` at `5.6 GiB`), the full sidecar stack adds **~69 MiB at runtime** (`34 MiB` FP16 loop sidecar in VRAM + `35 MiB` L3-cache-resident CPU Pantheon sidecar) and delivers:

- **Higher accuracy than stock `Q4_K_XL` at official HF thinking settings** (`92.25%` vs. `91.25%` macro across 400 reserved reasoning/code problems; `+6.0 pp` on `MBPP+`),
- **45.0% fewer generated tokens** (`3,194` vs. `5,806` mean tokens; `2.2×` shorter median on `MATH-500`, `5.2×` shorter median on `MBPP+`),
- **+41.25 pp higher accuracy under a 2K token budget** (`73.0%` vs. `31.75%`) and **+27.50 pp under a 4K budget** (`83.5%` vs. `56.0%`),
- **15.1% faster end-to-end wall-clock time than stock `Q4_K_XL`** (`409.9m` vs. `482.8m` across all 400 problems on `1920X + R9700`), even while running `~2.15` adaptive recurrent passes + Pantheon + Delphi per token at **50–58 tok/s**.

![Final-400 Budget Curves & Token Reduction](assets/final400_budget_curves.png)

---

## What's Included

| File | Format | Size | Role |
|---|---|---:|---|
| `gguf/qwen35-9b-loop-drgrpo-v2.gguf` | GGUF v3 | `68 MiB` (`34 MiB` FP16 VRAM) | Looper recurrent core `[12, 20)`, `coda_lora` `[20, 24)`, `SkipGateHead`, `HaltingHead` (Stage-1 `--shared-gdn` + Dr.GRPO v2 + frozen `--skip-only` re-fit) |
| `gguf/qwen35-9b-pantheon-v2_1.gguf` | GGUF v3 | `35 MiB` (CPU L3) | Pantheon v2.1 (`Olympus` + 12-expert `Dodekatheon` + `Delphi` convergence oracle; `anchor_L=11`, `monitor_L=19`, `gdn_dim=96`, 8/12 active specialists, `95.56%` 12-domain router) |
| `pytorch/loop/adapter.safetensors` + `adapter.json` | Safetensors | `68 MiB` | PyTorch BF16 Looper weights (bit-exact source of the GGUF sidecar) |
| `pytorch/pantheon_v2_1/` | Safetensors + JSON | `~35 MiB` | PyTorch Pantheon v2.1 bundle (`strict_pre/`, `onset/`, `delphi.safetensors`, summaries) |
| `manifest.json` | JSON | `<4 KiB` | SHA-256 checksums, source git commits, and locked inference parameters |

> **Base model required (downloaded separately):** [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) (BF16 for PyTorch, or `Qwen3.5-9B-UD-Q4_K_XL.gguf` for `llama.cpp`). Base weights remain **100% frozen**.

---

## Architecture Overview

![Looper Two-Tier Adaptive Recurrent Depth & Single Committed GDN State](assets/architecture_flow.png)

1. **Micro Adaptive Compute (`Looper` — 17.80M params, `0.19%` of 9B):**
   - **Macro-block-aligned core `[12, 20)`** (2 full `3×GDN + 1×FullAttn` blocks) loops `1..4` passes per token via zero-init `WorkspaceEntry`, per-layer `Mixer`, and pass-invariant `--no-rem` `LoRALinear` (`lora_rank=12, entry/mix=96`), with aligned `coda_lora` on `[20, 24)`.
   - **Single Committed GDN State (`--shared-gdn`):** All passes for token $t$ read from one pre-step snapshot $S_{t-1}$ and commit $S_t^{(p^*)}$ once on exit — 4× smaller GDN cache and bit-exact `B=1` vs. batched parity.
   - **Gamma-Law Two-Tier Early Exit:** Empirical settling-depth audits across `130,564` 9B tokens show token settling follows a **Discretized Gamma** distribution (`−8,331 BIC` vs. memoryless Geometric on high-entropy decision tokens, with a sharp `T=2` mode at `61.6%` while `84.0%` of low-entropy boilerplate settles at `T=1`).
     - **Tier 1 (`SkipGateHead`, `AUROC = 0.890`):** Skips `39–61%` of boilerplate tokens at `T=1` with zero extra core layers (keeping `coda_lora=True`).
     - **Tier 2 (`HaltingHead`, `AUROC = 0.810` at `T=2`):** Exits settled tokens at `T=2/3` (`halt_thr=0.98`) and applies `<think>`-gated `LoopCD` ($\omega = 0.15$) to the clean exit step.
2. **Macro Metacognitive Control (`Pantheon v2.1 + Delphi` — CPU L3-resident):**
   - **12-Domain Prompt Router (`95.56%` held-out top-1):** Trained on 3,600 prefill-only anchors spanning prose reasoning, Python algorithms, docstring completion, bare `def`+docstring stubs, buggy-code repair, and concise math (`hephaestus 100%`, `artemis 98.2%`, `apollo 96.7%`).
   - **Code-Aware Structural BoundaryStack v2 + Deferred Code-Block Splice:** Zero mid-code checkpoints inside open code blocks; atomic `code_entry` / `code_exit` boundaries; splices revised Draft v2 cleanly in place over Draft v1 (`--code-splice-only --code-strict-guard`).
   - **2+ Rewind Heat Gradient + Cooloff:** Keeps `rw=0..1` completely deterministic (`temp=0.0`), stepping `0.1 → 0.2 → 0.4` only on `2+` repeated rewinds and cooling back to `0.0` after `1.5×` max rewind length and on `</think>`.
   - **Delphi Convergence Oracle (`AUROC = 0.9916`):** Detects internal reasoning convergence inside `<think>` and closes cleanly with `</think>\n\n` at natural paragraph boundaries (`effort = low / medium / high`).

![Discretized Gamma Settling Law & Adaptive Compute](assets/gamma_settling_law.png)

---

## Benchmark Results (`Qwen3.5-9B-UD-Q4_K_XL`, `1920X + R9700`, `f16` KV)

### Reserved 400-Problem Suite (`MATH-500 [0:100]`, `GSM8K [0:100]`, `BBH [64:164]`, `MBPP+ [104:204]`, 32K cap)

| Suite (`n=100`) | Stock HF Baseline (`Q4_K_XL`) | Full-Kit v2 (`Q4_K_XL`, `t=0`) | **Full-Kit v2.1 (`Q4_K_XL`)** |
|---|---:|---:|---:|
| **`MATH-500`** | 88.0% (`9,405` tok, `196.8m`) | 88.0% (`6,226` tok, `208.0m`) | `[PENDING FINAL v2.1]` |
| **`GSM8K`** | 96.0% (`3,983` tok, `81.7m`) | 94.0% (`2,450` tok, `77.4m`) | `[PENDING FINAL v2.1]` |
| **`BBH`** | 100.0% (`2,946` tok, `59.5m`) | 100.0% (`1,409` tok, `40.4m`) | `[PENDING FINAL v2.1]` |
| **`MBPP+`** | 81.0% (`6,892` tok, `144.8m`) | 87.0% (`2,692` tok, `84.1m`) | `[PENDING FINAL v2.1]` |
| **MACRO (`400`)** | **91.25%** (`5,806` tok, `482.8m`) | **92.25%** (`3,194` tok, `409.9m`) | `[PENDING FINAL v2.1]` |

### Token Budget Cutoffs & Length-Bucket Breakdown (`n = 400`, Full-Kit v2 vs. Stock HF)

| Budget Cutoff | Stock HF Baseline | Full-Kit v2 | Delta |
|---|---:|---:|---:|
| **`<= 2,048`** | 31.75% | **73.00%** | **+41.25 pp** |
| **`<= 4,096`** | 56.00% | **83.50%** | **+27.50 pp** |
| **`<= 8,192`** | 80.75% | **87.75%** | **+7.00 pp** |
| **`<= 16,384`** | 88.75% | **91.75%** | **+3.00 pp** |
| **`<= 32,768`** | 91.25% | **92.25%** | **+1.00 pp** |

- **BF16 ↔ `Q4_K_XL` parity (`GSM8K-32`, 2K cap):** PyTorch BF16 `26/32 = 81.2%` (`fin_ok=26/26`, `24` Delphi, `6.6 tok/s`) vs. `llama.cpp` `Q4_K_XL` `26/32 = 81.2%` (`22.8 tok/s`) → optimized `llama-loop-9b-v2` **`28/32 = 87.5%` (`52.5 tok/s`)**.
- **Matched-control causal proof (Looper standalone, BF16):** Data-matched 1-pass LoRA control (`ctrl_T1L_mixed`, lower static CE `0.1893`) scored `+0.0 pp` over stock on both `GSM8K-48` (`60.4%`) and `MATH-500-32` (`40.6%`), while Stage-1 Looper (`lora_logit_share = 10.8%`) jumped `+14.6 pp` on `GSM8K-48` (`75.0%`) and `+12.5 pp` on `MATH-500-32` (`53.1%`).

![Outcome by Output Length & Throughput Ladder](assets/length_bucket_and_throughput.png)

---

## Quickstart (`llama.cpp` Vulkan — Recommended)

Requires a `llama.cpp` build with `qwen35loop` + Pantheon v2.1 support (`llama-loop-9b-v2` / Polaris Anniversary Fork `loop-pantheon-preview` >= `4b76cd682`):

```bash
# Optimal AMD RDNA4 (R9700) Vulkan env — do NOT set RADV_PERFTEST=transfer_queue
export GGML_VK_SPIN_WAIT=2000
export GGML_VK_FLOPS_PER_SUBMIT=100000000
export GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296

llama-pantheon-eval \
  -m Qwen3.5-9B-UD-Q4_K_XL.gguf \
  -ngl 99 -c 34816 -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -t 4 \
  --loop-adapter gguf/qwen35-9b-loop-drgrpo-v2.gguf \
  --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
  --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
  --pantheon gguf/qwen35-9b-pantheon-v2_1.gguf \
  --pantheon-effort medium --temp 0 \
  --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 \
  --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
  --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
  --prompts prompts.jsonl --out out.jsonl
```

### Recommended Length Caps by Domain
- **General / Code / Logic / Arithmetic (`BBH`, `GSM8K`, `MBPP+`, `HumanEval+`):** `8K–16K` (virtually all valid answers complete by `8K`; rollouts past `16K` are predominantly loops).
- **Competition Math (`MATH-500`, `AIME`):** `16K–32K` (`9B` still solves `15/17` in `8K–16K` and `2/2` in `16K–32K`).

---

## Training & Decontamination Summary

All training pools were filtered against an in-memory **exact-hash + 13-word shingle + distinctive function entry-point** index covering all 11 evaluation benchmarks (`MATH-500`, `GSM8K test`, `AIME 24/25`, `HumanEval+`, `HumanEvalPack`, `MBPP+`, `LiveCodeBench v6`, `MMLU-Pro`, `BBH`, `GPQA Diamond`) with **`surviving_eval_overlaps: 0`**:

- **Looper Stage 1:** `60%` procedural zero-download latent tasks (`v3+rg_chain`) + `40%` self-distilled verified `<4K` 9B traces (`1,913` traces from `pool9b.jsonl`) + `25%` KL retention, `--shared-gdn` with easy-token-only skip-dropout (`CE_0 < 0.25`, `</think>` excluded), 150-step LoRA freeze, `15:1` gate:LoRA LR.
- **Looper Stage 2 (Dr.GRPO v2):** `40` steps on strictly disjoint `hendrycks_math` train Levels 1–3, pure binary `0/1` symbolic reward, Schulman KL `beta=0.05`, followed by a 200-step frozen `--skip-only` `SkipGateHead` re-fit.
- **Pantheon v2.1:** `374` internal-state traces across 12 domains (`artemis=88` & `hephaestus=64` with `CodeBlockTracker`-aware boundaries, `apollo=70` math, zero `MBPP+`, zero `HumanEval`) + 3,600 prefill-only 12-domain router anchors including decontaminated docstring-completion, bare stubs, assert-TDD, buggy-function-fix, and concise math prompts.

---

## Limitations & Scope

- **Sidecars only:** Requires `Qwen/Qwen3.5-9B` (or a compatible quant such as `UD-Q4_K_XL`). Sidecars are coupled to the frozen `Qwen3.5-9B` representation space and do not transfer directly to other base checkpoints.
- **Sampling recommendations:** Designed for `temp=0, presence_penalty=0` baseline decoding with targeted `2+`-rewind temperature escalation (`--rw-temp-mode step`). High global `presence_penalty` (`1.5`) hurts bounded-budget reasoning on looped models.
- **Long-context (`64K–128K`) greedy tails:** On `LongBench-v2 medium-32`, `temp=0` still produced cap cuts at `32K`; enabling the `2+` rewind heat gradient is recommended for very long contexts.

---

## License & Attribution

- Sidecar weights and training code: **MIT License** (`Copyright (c) 2026 Lanilen`).
- Base model [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B): **Apache-2.0** (not redistributed here; users remain subject to the base model's license).
- Looped-core recipe adapted from [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT).
