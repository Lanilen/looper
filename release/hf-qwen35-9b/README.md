---
language:
  - en
  - multilingual
license: mit
base_model:
  - Qwen/Qwen3.5-9B
base_model_relation: adapter
library_name: gguf
pipeline_tag: text-generation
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
  - sidecar
  - kv-compression
  - reasoning
  - rlvr
  - dr-grpo
datasets:
  - allenai/Dolci-Think-SFT-Clean-v2
  - nvidia/Llama-Nemotron-Post-Training-Dataset
  - HuggingFaceTB/smoltalk2
  - EleutherAI/hendrycks_math
  - AI-MO/NuminaMath-1.5
  - openai/gsm8k
  - TIGER-Lab/AceCode-87K
  - likaixin/TACO-verified
  - allenai/ai2_arc
---

<p align="center">
  <img src="assets/qwen_bicameral.png" alt="qwen-3.5-9B-Bicameral" width="320" />
</p>

# qwen-3.5-9B-Bicameral

> *"She stood behind Peleus' son and caught him by his golden hair, to him only visible, and of the rest no man beheld her. Then Achilles marvelled, and turned him about, and straightway knew Pallas Athene; and terribly shone her eyes."*
> — Homer, *The Iliad*, Book I (trans. Andrew Lang, Walter Leaf, and Ernest Myers, 1883)

The name **Bicameral** nods to Julian Jaynes's *The Origin of Consciousness in the Breakdown of the Bicameral Mind* — a split cognitive architecture where one chamber acts while a second, quieter chamber ("the gods" — hence **Pantheon**, **Olympus**, the **Dodekatheon**, and **Delphi**) watches for trouble and intervenes at decisive moments. If that sounds too abstract, think of the **Driver / Navigator** model from Extreme Programming pair programming: the frozen base LLM is the **Driver**, focused tactically on generating the next token and working through the immediate step, while Pantheon is the **Navigator** overseeing the broader trajectory — catching dead ends and loops early, steering back from off-track branches before they pollute the context, and calling time once the solution has converged.

> **Qwen3.5-Bicameral Family:** `qwen-3.5-0.8B-Bicameral` *(0.8B sister release)* · `qwen-3.5-9B-Bicameral` *(this repository)*
>
> **[PRE-RELEASE DRAFT]** Final `Full-Kit v2.1` reserved-400 verification numbers are pending completion before upload.

---

## Introduction

**`qwen-3.5-9B-Bicameral`** is a pair of lightweight plug-in sidecar adapters (`~69 MiB` total at runtime — `0.19%` of the backbone's parameters for the loop core plus an L3-cache-resident CPU supervisor) built for an untouched, **100% frozen [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B)** backbone. No base weights are modified or redistributed here; you load a stock `Qwen3.5-9B` checkpoint (such as 4-bit `Q4_K_XL` at `5.6 GiB`) and attach the sidecars at inference time.

This project was kickstarted by Jason Titus's [**`loopedqwen`**](https://github.com/jasontitus/loopedqwen) work on recurrent-depth looping for frozen Qwen models — full credit to him for the looped-core foundation that got this whole exploration off the ground. Building on top of that recurrent-depth core, we add macro-block shared-GDN adaptive early exit (`SkipGateHead` + `HaltingHead`) and pair it with an external metacognitive supervisor (**Pantheon** + **Delphi**).

Unlike `0.8B`, `Qwen3.5-9B` already possesses strong mathematical, logical, and coding knowledge — its bottleneck in thinking mode is **verbosity and compute efficiency**. Stock `9B` routinely burns `6,000–10,000` thinking tokens on problems it could resolve in a fraction of that budget, collapsing sharply when constrained to `2K` or `4K` tokens.

The Bicameral stack solves this without touching a single base weight by pairing a **micro recurrent-depth adapter (`Looper`)** with a **macro metacognitive supervisor (`Pantheon v2.1` + `Delphi`)**. Across our reserved 400-problem `32K` suite on `Q4_K_XL` (`1920X + R9700`), the full sidecar stack beats stock `Q4_K_XL` at official HF thinking settings (**`92.25%` vs. `91.25%`**, including `+6.0 pp` on `MBPP+`) while cutting generated tokens by **`45.0%`** (`3,194` vs. `5,806` mean tokens; `2.2×` shorter median on `MATH-500`, `5.2×` shorter on `MBPP+`). Under tight token budgets, the gap widens dramatically — **`+41.25 pp` at `2K`** (`73.00%` vs. `31.75%`) and **`+27.50 pp` at `4K`** (`83.50%` vs. `56.00%`) — and despite running `~2.15` adaptive recurrent passes plus Pantheon and Delphi per token at **50–58 tok/s**, it finishes the entire 400-problem suite **`15.1%` faster in end-to-end wall-clock time** (`409.9m` vs. `482.8m`).

![Final-400 Budget Curves & Token Reduction](assets/final400_budget_curves.png)

---

## Model Overview

- **Base Backbone (required separately, 100% frozen):** [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) (BF16 for PyTorch, or `Qwen3.5-9B-UD-Q4_K_XL.gguf` at `5.6 GiB` for `llama.cpp`; hybrid Gated DeltaNet + Full Attention, `d_model = 4096`, `24` GDN layers).
- **Sidecar Runtime Footprint:** `~69 MiB` total (`34 MiB` FP16 Loop sidecar in VRAM, `17.80M` params = `0.19%` of 9B + `35 MiB` L3-cache-resident CPU Pantheon v2.1 + Delphi sidecar).
- **Throughput (`Q4_K_XL`, `f16` KV, `1920X + R9700`):** **`50–58 tok/s`** full Bicameral stack (`15.1%` faster wall-clock than stock `Q4_K_XL` across 400 problems).
- **Formats Included:** Native `llama.cpp` GGUF v3 plus full PyTorch FP32 `.safetensors` reference bundles.

---

## How It Works

The Bicameral architecture divides test-time reasoning control cleanly between two complementary layers that never alter a single backbone weight.

![Looper Two-Tier Adaptive Recurrent Depth & Single Committed GDN State](assets/architecture_flow.png)

### 1. The Driver: Micro Adaptive Compute (`Looper`)

Rather than executing every layer at uniform depth on every token, `Looper` (`17.80M` parameters, `0.19%` of 9B) loops a **macro-block-aligned core `[12, 20)`** (two complete `3×GDN + 1×FullAttn` blocks) for `1..4` internal passes using zero-initialized `WorkspaceEntry` projections, per-layer `Mixer` gates, and pass-invariant `--no-rem` `LoRALinear` adapters (`lora_rank = 12, entry/mix = 96`), paired with an aligned `coda_lora` on `[20, 24)`.

All passes for token $t$ read from a **single committed GDN state (`--shared-gdn`)** $S_{t-1}$ and commit $S_t^{(p^*)}$ once on exit — shrinking GDN cache overhead 4× and guaranteeing bit-exact `B=1` vs. batched parity. Empirical settling-depth audits across `130,564` 9B tokens revealed that token settling follows a **Discretized Gamma** distribution (`−8,331 BIC` vs. memoryless Geometric on high-entropy decision tokens: `61.6%` peak sharply at `T = 2`, while `84.0%` of low-entropy boilerplate settles immediately at `T = 1`). `Looper` exploits this law with a two-tier early exit:
- **Tier 1 (`SkipGateHead`, `AUROC = 0.890`):** Bypasses extra core passes entirely on `39–61%` of boilerplate tokens at `T = 1` (keeping `coda_lora = True`).
- **Tier 2 (`HaltingHead`, `AUROC = 0.810` at `T = 2`):** Exits settled decision tokens cleanly at `T = 2/3` (`halt_thr = 0.98`) and applies `<think>`-gated `LoopCD` ($\omega = 0.15$) on the exit step.

![Discretized Gamma Settling Law & Adaptive Compute](assets/gamma_settling_law.png)

### 2. The Navigator: Macro Metacognitive Control (`Pantheon v2.1` & `Delphi`)

Watching from L3 cache on CPU (`35 MiB`), `Pantheon v2.1` monitors `layer 11` (prompt anchor), `layer 19` (step monitor), `96` GPU-reduced GDN state features, and six next-token uncertainty scalars.

After prompt prefill, a **12-domain prompt router** (`95.56%` held-out top-1 across `3,600` prefill-only anchors spanning prose reasoning, Python algorithms, docstring completion, bare `def`+docstring stubs, buggy-code repair, and concise math — hitting `100%` on `hephaestus`, `98.2%` on `artemis`, and `96.7%` on `apollo`) selects the top residual **Dodekatheon** specialist (`top_k = 1`, `residual_scale = 0.10` in v2.1; configurable) over the shared **`Olympus`** stem.

During `<think>` generation, the Navigator runs four coordinated mechanisms:
- **Two-Stage Rewind with Norm-Preserved GDN Carryover:** `strict_pre` arms a crystallization window (`t1 → t2`) so the Driver finishes articulating what went wrong; once `onset` and lexical/substantive checks confirm a dead end, Pantheon **hard-truncates the attention KV cache back to checkpoint `t0`** while carrying the corrective residual lesson forward through norm-preserved GDN state surgery (`conv_state` hard-reset to `t0`).
- **Code-Aware Block Splicing:** `CodeBlockTracker` eliminates mid-code checkpoints inside open code blocks with atomic `code_entry` / `code_exit` boundaries; on code domains (`artemis`/`hephaestus`), `--code-splice-only --code-strict-guard` cleanly splices Draft v2 over Draft v1 (`α = 1.0`, `max_rw = 4`).
- **Rewind Heat Gradient (Attractor Escape):** Across all domains, a targeted **rewind temperature gradient (`step2 + 1.5× cooloff`)** keeps clean and single-rewind traces (`rw = 0..1`) strictly greedy (`t = 0.0`), escalates temperature (`0.1 → 0.2 → 0.4`) only on repeated stalls (`rw >= 2`) to escape stubborn deterministic attractors, and cools back to `t = 0.0` after `1.5×` max rewind length and on `</think>`.
- **Convergence Control (`Delphi` Oracle, `AUROC = 0.9916`):** Detects internal convergence strictly inside `<think>` and injects a clean `</think>\n\n` at natural paragraph boundaries (`effort = low / medium / high`).

**Why Greedy (`temp = 0.0`, `presence_penalty = 0.0`) Is Intentional:** Unlike standard thinking recipes that rely on hot sampling (`temp = 0.6–1.0`) and heavy presence penalties (`1.5`) to keep models from looping, this stack intentionally runs at `temp = 0.0` and `presence_penalty = 0.0` — and achieves its best results from crisp greedy decoding. In conventional reasoning models, high temperature acts as a blunt, undirected form of search: injecting token-level randomness everywhere in the hope of nudging the model off a bad branch, at the cost of perturbing clean steps along the way. Here, adaptive recurrent looping and GDN-carried KV rewinds perform that search *structurally* and *selectively* — refining hard tokens internally and pruning dead ends while leaving sound reasoning deterministic. The residual warming on repeated stalls (`rw >= 2`) is strictly an escape hatch for stubborn attractors, and in principle should eventually be eliminated altogether as rewind boundaries and recurrent carryover continue to improve.

---

## Evaluation Results (`Qwen3.5-9B-UD-Q4_K_XL`, `1920X + R9700`, `f16` KV)

### 1. Reserved 400-Problem Suite (`32K` Cap)

On the reserved `4 × 100` battery (`MATH-500 [0:100]`, `GSM8K [0:100]`, `BBH [64:164]`, `MBPP+ [104:204]`), `Full-Kit v2` surpasses stock `Q4_K_XL` at official HF thinking settings while nearly halving token generation and finishing over an hour faster:

| Suite (`n=100`) | Stock HF Baseline (`Q4_K_XL`) | Full-Kit v2 (`Q4_K_XL`, `t=0`) | **Full-Kit v2.1 (`Q4_K_XL`)** |
| :--- | :---: | :---: | :---: |
| **`MATH-500`** | `88.0%` (`9,405` tok, `196.8m`) | `88.0%` (`6,226` tok, `208.0m`) | `[PENDING FINAL v2.1]` |
| **`GSM8K`** | `96.0%` (`3,983` tok, `81.7m`) | `94.0%` (`2,450` tok, `77.4m`) | `[PENDING FINAL v2.1]` |
| **`BBH`** | `100.0%` (`2,946` tok, `59.5m`) | `100.0%` (`1,409` tok, `40.4m`) | `[PENDING FINAL v2.1]` |
| **`MBPP+`** | `81.0%` (`6,892` tok, `144.8m`) | **`87.0%`** (`2,692` tok, `84.1m`) | `[PENDING FINAL v2.1]` |
| **MACRO (`400`)** | `91.25%` (`5,806` tok, `482.8m`) | **`92.25%`** (`3,194` tok, `409.9m`) | `[PENDING FINAL v2.1]` |

### 2. Token Budget Cutoffs & Causal Verification

The advantage of Bicameral reasoning is even more pronounced when token budgets are bounded — turning `9B` from a `31.8%` model into a **`73.0%` model at `2K` tokens**:

| Budget Cutoff (`n=400`) | Stock HF Baseline | **Full-Kit v2** | Delta |
| :--- | :---: | :---: | :---: |
| **`<= 2,048`** | `31.75%` | **`73.00%`** | **`+41.25 pp`** |
| **`<= 4,096`** | `56.00%` | **`83.50%`** | **`+27.50 pp`** |
| **`<= 8,192`** | `80.75%` | **`87.75%`** | **`+7.00 pp`** |
| **`<= 16,384`** | `88.75%` | **`91.75%`** | **`+3.00 pp`** |
| **`<= 32,768`** | `91.25%` | **`92.25%`** | **`+1.00 pp`** |

Two additional controlled checks confirm the gains are genuinely architectural rather than quantization noise or LoRA memorization:
- **BF16 ↔ `Q4_K_XL` parity (`GSM8K-32`, `2K` cap):** PyTorch BF16 (`26/32 = 81.2%`, `24` Delphi, `6.6 tok/s`) matched `llama.cpp` `Q4_K_XL` (`26/32 = 81.2%`, `22.8 tok/s`), reaching **`28/32 = 87.5%` at `52.5 tok/s`** on optimized `llama-loop-9b-v2`.
- **Matched-control causal proof (Looper standalone, BF16):** A data-matched 1-pass LoRA control (`ctrl_T1L_mixed`, even with lower static CE `0.1893`) scored `+0.0 pp` over stock on both `GSM8K-48` (`60.4%`) and `MATH-500-32` (`40.6%`), while Stage-1 Looper (`lora_logit_share = 10.8%`) jumped **`+14.6 pp`** on `GSM8K-48` (`75.0%`) and **`+12.5 pp`** on `MATH-500-32` (`53.1%`).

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

### Recommended Length Caps (`9B`)
- **General, Code, Logic & Arithmetic (`BBH`, `GSM8K`, `MBPP+`, `HumanEval+`):** **`8K–16K`** (virtually all valid answers finish by `8K`; rollouts past `16K` are predominantly loops).
- **Competition Math (`MATH-500`, `AIME`):** **`16K–32K`** (`9B` still solves `15/17` problems in `8K–16K` and `2/2` in `16K–32K`).

---

## What's in This Repository

| File | Format | Size | Role |
|---|---|---:|---|
| `gguf/qwen35-9b-loop-drgrpo-v2.gguf` | GGUF v3 | `68 MiB` (`34 MiB` FP16 VRAM) | Looper recurrent core `[12, 20)`, `coda_lora` `[20, 24)`, `SkipGateHead`, `HaltingHead` (Stage-1 `--shared-gdn` + Dr.GRPO v2 + frozen `--skip-only` re-fit) |
| `gguf/qwen35-9b-pantheon-v2_1.gguf` | GGUF v3 | `35 MiB` (CPU L3) | Pantheon v2.1 (`Olympus` + 12-expert `Dodekatheon` + `Delphi`; `anchor_L=11`, `monitor_L=19`, `gdn_dim=96`, 8/12 active specialists, `95.56%` 12-domain router) |
| `pytorch/loop/adapter.safetensors` + `adapter.json` | Safetensors | `68 MiB` | PyTorch FP32 Looper weights (bit-exact source of the GGUF sidecar) |
| `pytorch/pantheon_v2_1/` | Safetensors + JSON | `~35 MiB` | PyTorch Pantheon v2.1 bundle (`strict_pre/`, `onset/`, `delphi.safetensors`, summaries) |
| `manifest.json` | JSON | `<4 KiB` | SHA-256 checksums, source git commits, and locked inference flags |

> **Base model required (downloaded separately):** [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) (BF16 for PyTorch, or `Qwen3.5-9B-UD-Q4_K_XL.gguf` for `llama.cpp`). Base weights remain **100% frozen**.

---

## Training, Data & Decontamination

Every training corpus was built with strict **train/eval isolation** (`(Loop Train ∪ Pantheon Pool) ∩ Eval Benchmarks = ∅`) and filtered against an in-memory **exact-hash + 13-word shingle + distinctive Python entry-point** index covering all 11 evaluation benchmarks (`MATH-500`, `GSM8K test`, `AIME 24`, `AIME 25`, `HumanEval+`, `HumanEvalPack`, `MBPP+`, `LiveCodeBench v6`, `MMLU-Pro`, `BBH`, `GPQA Diamond`) with **`surviving_eval_overlaps: 0`**:

- **Looper Stage-1 (`--shared-gdn`):** `60%` procedural zero-download latent tasks (`v3+rg_chain`) + `40%` self-distilled verified `<4K` 9B traces (`1,913` traces from `pool9b.jsonl`) + `25%` KL retention, easy-token-only skip-dropout (`CE_0 < 0.25`, `</think>` excluded), 150-step LoRA freeze, and `15:1` gate:LoRA LR.
- **Looper Stage-2 (Dr.GRPO v2):** `40` steps on strictly disjoint `hendrycks_math` train (Levels 1–3), pure binary `0/1` symbolic reward, Schulman KL `beta = 0.05`, followed by a 200-step frozen `--skip-only` `SkipGateHead` re-fit.
- **Pantheon v2.1 + Delphi:** `374` internal-state traces across 12 domains (`artemis = 88` & `hephaestus = 64` with `CodeBlockTracker`-aware boundaries, `apollo = 70` math, zero `MBPP+`, zero `HumanEval`) plus `3,600` prefill-only 12-domain router anchors augmented with decontaminated docstring completion, bare stubs, assert-TDD, buggy-function repair, and concise math prompts.

---

## Limitations & Looking Ahead

This is a research prototype, and it comes with three clear limitations — all of them data-structuring and training-regime issues rather than fundamental flaws in the underlying mechanism:

1. **Pre-selected domains:** The 12 Dodekatheon domains were chosen a priori by surface topic rather than empirically clustered by stray-branch length and behavior; a stronger next generation should cluster directly by branching type and length so each domain owns genuinely unified rewind units.
2. **Inference-time code splicing:** While `v2.1` retrains `artemis` and `hephaestus` with `CodeBlockTracker`-aware structural boundaries (`--code-struct`), deferred code-block splicing (`--code-splice-only --code-strict-guard`) remains an inference-time guard matched to how `Qwen3.5` interleaves incremental code edits with prose self-checks; a native next-generation code regime should bake grammar-level splice units directly into end-to-end training.
3. **Post-hoc temperature gradients:** Rewind-triggered temperature escalation (`step2 + 1.5× cooloff`) is a blunt emergency escape hatch for breaking stubborn greedy attractors — rarely invoked on 9B's clean traces (`0` rewinds on `BBH` and `MBPP+`), and in principle replaceable altogether as rewind boundaries and recurrent carryover continue to improve.

In addition, three `9B`-specific operational notes apply:
- **Sidecars only:** Coupled to the frozen `Qwen/Qwen3.5-9B` representation space (BF16 or compatible quants like `UD-Q4_K_XL`); does not transfer directly to unrelated checkpoints.
- **Sampling settings:** Designed for `temp = 0, presence_penalty = 0` baseline decoding with targeted `2+`-rewind temperature escalation (`--rw-temp-mode step`). High global `presence_penalty` (`1.5`) degrades bounded-budget reasoning on looped models.
- **Very long contexts (`64K–128K`):** On `LongBench-v2 medium-32`, pure `temp = 0` still hit cap cuts at `32K`; keeping the `2+`-rewind heat gradient enabled is recommended for ultra-long contexts.

Taken together, the empirical picture is clear: excising polluting branches from attention KV while carrying residual context forward through GDN recurrent state — paired with adaptive per-token recurrent depth — delivers higher accuracy, **45% fewer tokens**, **+41 pp under tight `2K` budgets**, and **15% faster end-to-end wall-clock speed** without altering a single base weight.

---

## License & Attribution

- Sidecar weights and training code: **MIT License** (`Copyright (c) 2026 Lanilen`).
- Base model [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B): **Apache-2.0** (not redistributed here; users remain subject to the base model's license).
- Looped-core recipe adapted from [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT).
