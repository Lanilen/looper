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

> **Qwen3.5-Bicameral Family:** [`qwen-3.5-0.8B-Bicameral`](https://huggingface.co/Lanilen/qwen-3.5-0.8B-Bicameral) *(0.8B sister release)* · `qwen-3.5-9B-Bicameral` *(this repository)*
> **Code & Runtimes:** [`Lanilen/looper`](https://github.com/Lanilen/looper) · [`Lanilen/pantheon`](https://github.com/Lanilen/pantheon) · [`Lanilen/llama.cpp` (`loop-pantheon-preview`)](https://github.com/Lanilen/llama.cpp/tree/loop-pantheon-preview)

---

## Introduction

**`qwen-3.5-9B-Bicameral`** is a pair of lightweight plug-in sidecar adapters built for an untouched, **100% frozen [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B)** backbone. At runtime the active sidecars take `~68 MiB` total — `34 MiB` in VRAM for the FP16 Loop core (`0.19%` of the backbone's parameters) plus `34.26 MiB` in CPU L3 cache for the metacognitive supervisor. No base weights are modified or redistributed here; load a stock `Qwen3.5-9B` checkpoint — BF16 for full-precision parity, or 4-bit `Q4_K_XL` at `5.6 GiB` for fast local serving — and attach the sidecars at inference time.

This project was kickstarted by Jason Titus's [**`loopedqwen`**](https://github.com/jasontitus/loopedqwen) work on recurrent-depth looping for frozen Qwen models — full credit to him for the looped-core foundation that got this whole exploration off the ground. Building on top of that recurrent-depth core, we add macro-block shared-GDN adaptive early exit (`SkipGateHead` + `HaltingHead`, [**Looper**](https://github.com/Lanilen/looper)) and pair it with an external metacognitive supervisor ([**Pantheon**](https://github.com/Lanilen/pantheon) + **Delphi**).

Whereas the sister `0.8B` release rescues a small model from severe `<think>` collapse (`22.75% → 48.50%`, `-73%` KV, pushing past stock `Qwen3.5-2B`), `Qwen3.5-9B` already possesses strong mathematical, logical, and coding knowledge — its bottleneck in thinking mode is **verbosity, tight-budget collapse, and compute efficiency**. Stock `9B` routinely burns `6,000–10,000` thinking tokens on problems it could resolve in a fraction of that budget, collapsing sharply when constrained to `2K` or `4K` tokens.

The Bicameral stack solves this without touching a single base weight by pairing a **micro recurrent-depth adapter (`Looper`)** with a **macro metacognitive supervisor (`Pantheon v2.2` + `768 GDNHeadGates` + `Delphi`)**. Across our reserved 400-problem `32K` suite on `Q4_K_XL` (`1920X + R9700`), the full sidecar stack beats stock `Q4_K_XL` at official HF thinking settings (**`92.25%` vs. `91.25%`**, including `+6.0 pp` on `MBPP+`) while cutting generated tokens by **`45.0%`** (`3,194` vs. `5,806` mean tokens; `2.2×` shorter median on `MATH-500`, `5.2×` shorter on `MBPP+`). Under tight token budgets, the gap widens dramatically — **`+41.25 pp` at `2K`** (`73.00%` vs. `31.75%`) and **`+27.50 pp` at `4K`** (`83.50%` vs. `56.00%`) — finishing the 400-problem suite **`15.1%` faster in end-to-end wall-clock time** (`409.9m` vs. `482.8m`).

Across all nine full official BF16 external leaderboards — `21,333` items evaluated on a single frozen checkpoint with deterministic `temp = 0.0` and 0-shot `<think>` — `qwen-3.5-9B-Bicameral` reaches **`95.68%` on `GSM8K`**, **`85.00%` on `MATH-500`**, **`60.00%` on `AIME 24/25/26`** (`56.67%` at `32K`), **`86.81%` macro on full 27-subtask `BBH`** (`86.91%` micro across `6,511` items; `89.41%` excluding `dyck_languages`), **`74.88%` on full `MMLU-Pro`** (`9,009 / 12,032` strictly 0-shot), **`88.62%` on `MBPP` / `75.40%` on strict `MBPP+`**, **`92.68%` on `HumanEvalFix`** (`0` cap hits), and **`49.14%` on `LiveCodeBench v6`** (`100.00%` on Easy, `51.92%` on Medium). On `AIME 2026`, rerunning the 9 verified non-looping `32K` cuts at `64K` lifts accuracy to **`70.00%`**, and on strict EvalPlus **`HumanEval+`** (`80×` expanded tests) the frozen `9B` stack reaches **`85.98%`**, surpassing the 3× larger `Looped Qwen3.8-27B` (`82.9%`) by **`+3.1 pp`**.

![Final-400 Budget Curves & Token Reduction](assets/final400_budget_curves.png)

---

## Model Overview

- **Base Backbone (required separately, 100% frozen):** [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), a hybrid Gated DeltaNet + Full Attention model (`d_model = 4096`, `24` GDN layers × `32` heads). Use BF16 for exact parity / PyTorch, or `Qwen3.5-9B-UD-Q4_K_XL.gguf` (`5.6 GiB`) for fast local `llama.cpp` serving.
- **Sidecar Footprint:** `~68 MiB` active at runtime. `Looper` is `67.93 MiB` FP32 GGUF on disk (`34 MiB` FP16 in VRAM; `17.80M` params = `0.19%` of 9B), and `Pantheon v2.2 + Delphi + 768 GDNHeadGates` is `34.26 MiB` L3-cache-resident on CPU (`8.98M` total / `~1.5M` active params per step).
- **Throughput (`Q4_K_XL`, `f16` KV, `1920X + R9700`):** **`50–58 tok/s`** full Bicameral stack (`15.1%` faster wall-clock than stock `Q4_K_XL` across 400 problems).
- **Formats Included:** Native `llama.cpp` GGUF v3 plus full PyTorch FP32 `.safetensors` reference bundles (`MANIFEST.json` + `SHA256SUMS.txt`).

---

## How It Works

The Bicameral architecture divides test-time reasoning control cleanly between two complementary layers that never alter a single backbone weight.

![Looper Two-Tier Adaptive Recurrent Depth & Single Committed GDN State](assets/architecture_flow.png)

### 1. The Driver: Micro Adaptive Compute (`Looper`)

Rather than executing every layer at uniform depth on every token, `Looper` (`17.80M` parameters, `0.19%` of 9B) loops a **macro-block-aligned core `[12, 20)`** (two complete `3×GDN + 1×FullAttn` blocks) for `1..4` internal passes using zero-initialized `WorkspaceEntry` projections, per-layer `Mixer` gates, and pass-invariant `--no-rem` `LoRALinear` adapters (`lora_rank = 12, entry/mix = 96`), paired with an aligned `coda_lora` on `[20, 24)`.

All passes for token $t$ read from a **single committed GDN state (`--shared-gdn`)** $S_{t-1}$ and commit $S_t^{(p^*)}$ once on exit — shrinking GDN cache overhead 4× and guaranteeing bit-exact `B=1` vs. batched parity. Empirical settling-depth audits across `130,564` 9B tokens revealed that token settling follows a **Discretized Gamma** distribution rather than a memoryless Geometric prior: on high-entropy decision tokens it beats Geometric by `−8,331 BIC` with a sharp peak at `T = 2` (`61.6%`), while `84.0%` of low-entropy boilerplate settles immediately at `T = 1`. `Looper` exploits this law with a two-tier early exit:
- **Tier 1 (`SkipGateHead`, `AUROC = 0.890`):** Bypasses extra core passes entirely on `39–61%` of boilerplate tokens at `T = 1` (keeping `coda_lora = True`).
- **Tier 2 (`HaltingHead`, `AUROC = 0.810` at `T = 2`):** Exits settled decision tokens cleanly at `T = 2/3` (`halt_thr = 0.98`) and applies `<think>`-gated `LoopCD` ($\omega = 0.15$) on the exit step.

![Discretized Gamma Settling Law & Adaptive Compute](assets/gamma_settling_law.png)

### 2. The Navigator: Macro Metacognitive Control (`Pantheon v2.2` & `Delphi`)

Watching from L3 cache on CPU (`34.26 MiB`), `Pantheon v2.2` monitors `layer 11` (prompt anchor), `layer 19` (step monitor), `96` GPU-reduced GDN state features (`384 bytes/token`), and six next-token uncertainty scalars.

After prompt prefill, a **12-domain prompt router** selects the top residual **Dodekatheon** specialist over the shared **`Olympus`** stem (`top_k = 1`, `residual_scale = 0.10`). In surgical `v2.2`, the router reaches **`97.91%` held-out top-1** across `3,579` prefill-only anchors spanning prose reasoning, Python algorithms, docstring completion, bare `def`+docstring stubs, buggy-code repair, pre-2024 `TACO-verified` competitive programming, and concise math — hitting **`100%`** target routing on `HumanEval+`, `HumanEvalFix`, `MBPP+`, `LiveCodeBench v6`, `GSM8K`, and `MATH-500`.

During `<think>` generation, the Navigator runs four coordinated mechanisms:
- **Two-Stage Rewind with Norm-Preserved GDN Carryover (`768 GDNHeadGates`):** `strict_pre` (`pre_thr = 0.45`) arms a crystallization window (`t1 → t2`) so the Driver finishes articulating what went wrong. Once `onset` (`onset_thr = 0.50`) and lexical/substantive checks confirm a dead end, Pantheon **hard-truncates the attention KV cache back to structural checkpoint `t0`** while blending the post-realization GDN state $S(t_2)$ into $S(t_0)$ with per-head Frobenius norm preservation via **`24 × 32 = 768` learned `GDNHeadGates`** (`conv_state` hard-resets cleanly to `t0`). On held-out rewind trajectories, the learned gates reach `val_best_nll = 0.7429`, outperforming all uniform blend scalars.
- **Code-Aware Block Splicing:** `CodeBlockTracker` eliminates mid-code checkpoints inside open code blocks with atomic `code_entry` / `code_exit` boundaries; on code domains (`artemis`/`hephaestus`), `--code-splice-only --code-strict-guard` cleanly splices Draft v2 over Draft v1 (`α = 1.0`, `max_rw = 4`).
- **Rewind Heat Gradient (Attractor Escape):** Across all domains, a targeted **rewind temperature gradient (`step2 + 1.5× cooloff`)** keeps clean and single-rewind traces (`rw = 0..1`) strictly greedy (`t = 0.0`), escalates temperature (`0.1 → 0.2 → 0.4`) only on repeated stalls (`rw >= 2`) to escape stubborn deterministic attractors, and cools back to `t = 0.0` after `1.5×` max rewind length and on `</think>`.
- **Convergence Control (`Delphi` Oracle, `AUROC = 0.9916`):** Detects internal convergence strictly inside `<think>` and injects a clean `</think>\n\n` at natural paragraph boundaries (`effort = low / medium / high`).

**Why Greedy (`temp = 0.0`, `presence_penalty = 0.0`) Is Intentional:** Unlike standard thinking recipes that rely on hot sampling (`temp = 0.6–1.0`) and heavy presence penalties (`1.5`) to keep models from looping, this stack intentionally runs at `temp = 0.0` and `presence_penalty = 0.0` — and achieves its best results from crisp greedy decoding. In conventional reasoning models, high temperature acts as a blunt, undirected form of search: injecting token-level randomness everywhere in the hope of nudging the model off a bad branch, at the cost of perturbing clean steps along the way. Here, adaptive recurrent looping and GDN-carried KV rewinds perform that search *structurally* and *selectively* — refining hard tokens internally and pruning dead ends while leaving sound reasoning deterministic. The residual warming on repeated stalls (`rw >= 2`) is strictly an escape hatch for stubborn attractors, and in principle should eventually be eliminated altogether as rewind boundaries and recurrent carryover continue to improve.

---

## Evaluation Results

### 1. Official External Leaderboards (All 9 Benchmarks, `21,333` Items — Full BF16)

![Official 9-Suite BF16 Scoreboard and MMLU-Pro Breakdown](assets/bf16_official_9suites.png)

All official leaderboard numbers below were measured on a **single frozen checkpoint** in native `llama.cpp` BF16 across `1920X + R9700` Vulkan and `RTX 5090` CUDA, using an `f16` KV cache, zero expert skipping, deterministic `temp = 0.0`, 0-shot `<think>`, and strict closed-think grading:

| Official Benchmark (`n`) | Cap | **Frozen `9B` + This Kit (BF16)** | Reference (`Looped Qwen3.8-27B`¹ / Other) | Mean Tok | Cuts | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`GSM8K test` (`1,319`)** | `16K` | **`95.68%`** (`1,262/1,319`) | — | `1,891` | `18` | `100% apollo`; `94.0%` Delphi precision |
| **`MATH-500` (`500`)** | `32K` | **`85.00%`** (`425/500`) | — | `6,665` | `30` | `100% apollo`; `89.6%` Delphi; `25/30` cuts were loops |
| **`AIME 24/25/26` (`90`)** | `32K` / `64K`\* | **`56.67%`** (`32K`) / **`60.00%`** (`64K`\*) | `0.00%` on frozen `0.8B` | — | `9` → `4` | `2024: 46.7%`, `2025: 63.3%`, **`2026: 70.0%`** (`64K`\*) |
| **`BBH` (`6,511`, 27-task)** | `16K` | **`86.81%`** macro (`86.91%` micro) | `Qwen2.5-72B` `~79–83%`, `DeepSeek-V3` `87.5%` | `3,043` | `385` | Official `bbh_cot_zeroshot`; **`89.41%`** 26-task ex-`dyck_languages` |
| **`MMLU-Pro` (`12,032`)**† | `16K` | **`74.88%`** (`9,009/12,032`) | — | `6,262` | `1,480` | 0-shot pass@1 (`74.46%` macro; `86.0%` Delphi; see †) |
| **`MBPP` / `MBPP+` (`378`, EvalPlus)** | `16K` | **`88.62%`** / **`75.40%`** (`335` / `285`) | `83.1%` `MBPP+` (`Looped Qwen3.8-27B`¹) | `1,134` | `7` | Base (`test_list`) / strict 35× `test_plus`; `100% artemis` |
| **`HumanEval+` (`164`, EvalPlus)** | `16K` | **`85.98%`** (`141/164`) | `82.9%` (`Looped Qwen3.8-27B`¹) | `918` | `1` | **`+3.1 pp`** vs. 3× larger Looped 27B; `100% artemis` |
| **`HumanEvalFix` (`164`, Py)** | `16K` | **`92.68%`** (`152/164`) | — | `847` | **`0`** | `HumanEvalPack` Python; `100% hephaestus`, `0` cap hits |
| **`LiveCodeBench v6`**‡ (`test6`, `175`) | `32K` | **`49.14%`** (`86/175`) | `48.00%` (`84/175`, Stock `9B-BF16` HF `t=0.6`) | `18,381` | `55` | **`+1.14 pp` vs. stock**, **`−40.3%` med tok**; **`100.0%` Easy (`43/43`)**, `51.9%` Med, `20.0%` Hard |

*(References: `¹` Public `Looped Qwen3.8-27B` EvalPlus scorecard from [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen). `\*` `AIME 64K` reran only the `9` verified non-looping `32K` cap cuts at `64K`, explained below. `†` Standard `MMLU-Pro` is officially 5-shot CoT; our full `12,032` run is strictly 0-shot `<think>` pass@1. `‡` `LiveCodeBench v6` ran strictly on `test6.jsonl` — the newest `175`-problem incremental `v6` shard from `2025-01-04` to `2025-04-06` — explained below.)*

#### Reading the Results

**Math & Competition Reasoning (`GSM8K`, `MATH-500`, `AIME 24/25/26`).**
On `GSM8K`, the frozen `9B` stack reaches **`95.68%`** (`1,262/1,319`, `1,891` mean tokens, `94.0%` Delphi precision). *Data provenance note:* unlike the sister `0.8B` release — which used zero `gsm8k_train` — `9B`'s `pool9b` self-distillation corpus included `500` `gsm8k_train` prompts plus concise-math `apollo` router anchors, with zero `gsm8k_train` in Dr.GRPO and zero overlap with `gsm8k_test`. On `MATH-500`, it scores **`85.00%`** (`425/500`, `6,665` mean tokens, `89.6%` Delphi precision); an audit of all `30` cap hits (`6.0%`) confirmed `25` were verbatim/digit/brute-force loops and only `3–4` were late double-checks, so `85.00%` is locked as final without rerunning.

`AIME 24/25/26` (`90` items) illustrates the sharpest reciprocal contrast with **`qwen-3.5-0.8B-Bicameral`**: on the exact same `90` olympiad problems where frozen `0.8B` hits `0.00%` (a clean backbone capacity ceiling), frozen `9B` + Bicameral reaches **`56.67%` (`51/90`) at `32K`** (`2024: 14/30 = 46.67%`, `2025: 17/30 = 56.67%`, `2026: 20/30 = 66.67%`). Auditing the `32K` cap hits found `9` problems that were actively making genuine mathematical progress when cut off (not looping). Because decoding is deterministic (`temp = 0.0`), rerunning *only* those `9` non-looping cuts at `64K` closed `5/9` via Delphi and added `+3` correct answers (`2025:10`, `2025:17`, `2026:18`) for **`60.00%` (`54/90`)** overall (`2024: 46.67%`, `2025: 63.33%`, **`2026: 70.00%`**). Both `32K` and `64K` totals are reported side by side.

**Multi-Step Logic & General Reasoning (`BBH`, 27 Subtasks, `6,511` Items).**
Evaluated across all `6,511` items of BIG-Bench Hard using official `lm-evaluation-harness` `bbh_cot_zeroshot` scoring, the frozen `9B` stack hits **`86.81%` 27-task macro / `86.91%` micro (`5,659/6,511`)** at `3,043` mean tokens (`3,957` Delphi closures, `1,345` rewinds). Four subtasks hit a perfect **`100.0%`** (`tracking_shuffled_objects_{3,5,7}`, `web_of_lies`), with twelve more between `90.4%` and `99.6%`. The lone outlier is `dyck_languages` (`19.2%`), where strict greedy `temp = 0.0` fell into deterministic bracket-counting loops — across the other 26 subtasks, macro accuracy is **`89.41%`**. *Protocol note:* this is generative `<think>` CoT evaluation — comparable to `Qwen2.5-72B` (`~79–83%`) and `DeepSeek-V3` (`87.5%`), and distinct from non-CoT `acc_norm` log-probability leaderboards like `leaderboard_bbh`.

**Broad Knowledge & STEM (`MMLU-Pro`, `12,032` Items, †).**
We evaluated all `12,032` `MMLU-Pro` questions strictly **0-shot, pass@1, strict closed-think** (matching the sister `0.8B` protocol), scoring **`74.88%` micro (`9,009/12,032`, `74.46%` 14-subject macro)** at `87.7%` closure, `6,262` mean tokens, **`85.38%` closed-item precision**, and **`86.0%` Delphi precision** across `9,380` Delphi closures (`6,536` rewinds). Standard `MMLU-Pro` is officially **5-shot CoT**, whereas our run is strictly **0-shot** — so it is not directly comparable to 5-shot leaderboards. Rather than rerun `12,032` items 5-shot, we report our exact 0-shot protocol and full 14-category breakdown below:

<details>
<summary>Full 14-Category MMLU-Pro Breakdown (12,032 items, 0-shot pass@1, strict closed-think)</summary>

| Category | Score | Accuracy | Closed | Avg Tok | Delphi Precision |
|---|---:|---:|---:|---:|---:|
| biology | 645 / 717 | **89.96%** | 96.5% | 4,033 | 94.2% (604) |
| math | 1,167 / 1,351 | **86.38%** | 89.4% | 6,102 | 96.3% (1,007) |
| economics | 725 / 844 | **85.90%** | 98.0% | 4,001 | 89.3% (713) |
| physics | 1,069 / 1,299 | **82.29%** | 88.1% | 7,120 | 93.7% (1,056) |
| chemistry | 913 / 1,132 | **80.65%** | 86.0% | 7,861 | 93.9% (932) |
| psychology | 638 / 798 | **79.95%** | 96.6% | 3,694 | 84.0% (657) |
| business | 620 / 789 | **78.58%** | 86.9% | 5,862 | 90.4% (603) |
| computer science | 310 / 410 | **75.61%** | 85.9% | 6,627 | 88.4% (301) |
| health | 602 / 818 | **73.59%** | 93.4% | 5,047 | 80.8% (693) |
| other | 634 / 924 | **68.61%** | 90.0% | 4,936 | 76.7% (700) |
| philosophy | 337 / 499 | **67.54%** | 90.4% | 5,013 | 74.4% (402) |
| history | 256 / 381 | **67.19%** | 96.3% | 4,315 | 71.4% (329) |
| engineering | 558 / 969 | **57.59%** | 65.6% | 10,632 | 88.0% (601) |
| law | 535 / 1,101 | **48.59%** | 76.9% | 8,404 | 64.3% (782) |
| **Overall** | **9,009 / 12,032** | **74.88%** | **87.7%** | **6,262** | **86.0% (9,380)** |

</details>

**Coding & Reciprocal Single-God Routing Contrast (`MBPP+`, `HumanEval+`, `HumanEvalFix`, `LiveCodeBench v6`).**
With a single frozen checkpoint, `9B` achieves **`88.62%` on `MBPP` base (`335/378`) / `75.40%` on strict `MBPP+` (`285/378`, `1,134` mean tok)**, **`85.98%` on strict EvalPlus `HumanEval+` (`141/164`, `918` mean tok, `1` cut)** — outperforming the 3× larger `Looped Qwen3.8-27B` (`82.9%`) by **`+3.1 pp`** — and **`92.68%` on `HumanEvalFix` (`152/164`, `847` mean tok, `0` cuts)**. On **`LiveCodeBench v6`** (`test6.jsonl`, `175` items, `32K` cap), it reaches **`49.14%` (`86/175`, `18,381` mean / `16,711` median tok, `55` cuts)**, beating an apples-to-apples **Stock `Qwen3.5-9B-BF16`** run at official HF coding thinking settings (`temp = 0.6`, `top_p = 0.95`, `top_k = 20`, `presence_penalty = 0.0`): **`48.00%` (`84/175`, `23,558` mean / `28,000` median tok, `79` cuts)** — cutting median tokens **`−40.3%`**, cutting cap hits **`−30.4%`**, and leading by **`+16.0 pp` at `<=4K`** (`19.4%` vs. `3.4%`), **`+13.1 pp` at `<=8K`** (`28.0%` vs. `14.9%`), and **`+12.0 pp` at `<=16K`** (`40.6%` vs. `28.6%`). Auditing all `55` `32K` cuts found `46` dead loops/runaways and `9` Hard problems still doing genuine algorithmic work; rerunning those `9` items at `64K` closed `3/9` via Delphi and solved `0/9`, confirming `32K` saturation. Surgical `Olympus v2.2` adds `90` pre-2024 `TACO-verified` competitive coding anchors to the router, lifting `LiveCodeBench v6` routing to **`175/175 artemis (100.0%)`** with **zero routing flips** across all `1,196` audited items of `HumanEval+`, `HumanEvalFix`, `MBPP+`, `GSM8K`, `MATH-500`, and `AIME`.

| `LCB v6` (`test6`, `32K`) | `N` | Stock `9B-BF16` (`t=0.6` HF) | **`9B-Bicameral` (`t=0.0`)** | Accuracy Delta | Mean Tokens | Cuts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Easy** | `43` | `90.70%` (`39/43`) | **`100.00%`** (`43/43`) | **`+9.30 pp`** (`+4/-0`) | `9,398 → 4,498` (`−52.1%`) | `3 → 0` |
| **Medium** | `52` | **`59.62%`** (`31/52`) | `51.92%` (`27/52`) | `−7.69 pp` (`+4/-8`) | `23,788 → 16,159` (`−32.1%`) | `17 → 12` |
| **Hard** | `80` | `17.50%` (`14/80`) | **`20.00%`** (`16/80`) | **`+2.50 pp`** (`+7/-5`) | `31,019 → 27,286` (`−12.0%`) | `59 → 43` |
| **Overall** | **`175`** | **`48.00%`** (`84/175`) | **`49.14%`** (`86/175`) | **`+1.14 pp`** (`+15/-13`) | **`23,558 → 18,381` (`−22.0%`)** | **`79 → 55`** |

*Reading the split-level picture & reciprocal `0.8B` mirror:* Accounting for single-run temperature variance (`±3–4 pp` at `n = 175`), the three tiers tell a remarkably clean mechanical story. On **Easy**, `9B`'s baseline logic is already strong enough solo, so greedy code-focused looping and Delphi carry it to a perfect `43/43` in less than half the tokens while stock flounders on temperature variance (`39/43`, `3` cuts). On **Hard**, both models are struggling on `9B`'s capacity tail (`43` vs. `59` cuts, within noise) without meaningful separation. **Medium** is the one tier where stock's `temp = 0.6` pulls ahead (`59.6%` vs. `51.9%`): this is the exact same **single-god mixed logic+code limitation** exposed earlier on **`qwen-3.5-0.8B-Bicameral`** (`HumanEval+` / `HumanEvalPack`), simply pushed out to Medium competitive programming by `9B`'s stronger backbone. Because `artemis` (`--code-splice-only`) disables pre-code prose rewinds (`55/55` cuts had `rw = 0`), single-domain routing cannot fix both pre-code algorithmic planning and code correctness in the same pass, whereas stock's `temp = 0.6` nudges past pre-code stalls when the resulting code isn't too complex. For now, the cleanest practical mitigation for complex mixed logic+code tasks is **splitting them into multi-step agentic passes** so each turn stays domain-specific (`athena` resolves the algorithmic logic first, then `artemis`/`hephaestus` writes or debugs the code); the lasting fix is structural intra-trace phase routing (see [Limitations & Looking Ahead](#limitations--looking-ahead)).

*LiveCodeBench slice note (`‡`):* The cumulative `livecodebench/code_generation_lite` release spans `1,055` problems back to May 2023, and the default `release_v6` leaderboard view filters to `454` problems (`2024-08-01` to `2025-05-01`). Both our `9B` and `0.8B` evaluations intentionally run **only the newest `test6.jsonl` shard (`2025-01-04` to `2025-04-06`, `175` problems: `112` AtCoder + `63` LeetCode, `45.7%` Hard)** to minimize potential base-model pretraining contamination. Our matched stock BF16 score (`48.00%` at `32K`) also confirms that the official `Qwen3.5-9B` base card's `65.6%` LiveCodeBench figure reflects a different window, cap, or evaluation harness rather than a `32K` `test6.jsonl` run.

### 2. Reserved `400`-Problem Efficiency & Budget Study (`Q4_K_XL`, `32K`, `1920X + R9700`)

On our reserved `4 × 100` battery, the Bicameral stack surpasses stock `Q4_K_XL` at official HF thinking settings while nearly halving token generation and finishing over an hour faster. The battery covers `MATH-500 [0:100]`, `GSM8K [0:100]`, `BBH-TSO [64:164]` (`tracking_shuffled_objects` 5 & 7), and `MBPP+ [104:204]`:

| Suite (`n=100`) | Stock HF Baseline (`Q4_K_XL`) | **Full-Kit (`Q4_K_XL`, `t=0`)** | Token Reduction (Mean / Median) | Wall Time (Base → Full-Kit) |
| :--- | :---: | :---: | :---: | :---: |
| **`MATH-500`** | `88.0%` (`9,405` tok) | `88.0%` (`6,226` tok) | `−33.8%` / `2.2×` shorter | `196.8m → 208.0m` |
| **`GSM8K`** | `96.0%` (`3,983` tok) | `94.0%` (`2,450` tok) | `−38.5%` / `1.9×` shorter | `81.7m → 77.4m` |
| **`BBH-TSO`** | `100.0%` (`2,946` tok) | `100.0%` (`1,409` tok) | `−52.2%` / `1.9×` shorter | `59.5m → 40.4m` |
| **`MBPP+`** | `81.0%` (`6,892` tok) | **`87.0%` (`+6.0 pp`)** (`2,692` tok) | `−60.9%` / `5.2×` shorter | `144.8m → 84.1m` |
| **MACRO (`400`)** | `91.25%` (`5,806` tok) | **`92.25%` (`+1.0 pp`)** (`3,194` tok) | **`−45.0%` tokens** | **`482.8m → 409.9m (−15.1%)`** |

The advantage of Bicameral reasoning is even more pronounced when token budgets are bounded — turning `9B` from a `31.8%` model into a **`73.0%` model at `2K` tokens**:

| Budget Cutoff (`n=400`) | Stock HF Baseline | **Full-Kit (`Q4_K_XL`)** | Delta |
| :--- | :---: | :---: | :---: |
| **`<= 2,048`** | `31.75%` | **`73.00%`** | **`+41.25 pp`** |
| **`<= 4,096`** | `56.00%` | **`83.50%`** | **`+27.50 pp`** |
| **`<= 8,192`** | `80.75%` | **`87.75%`** | **`+7.00 pp`** |
| **`<= 16,384`** | `88.75%` | **`91.75%`** | **`+3.00 pp`** |
| **`<= 32,768`** | `91.25%` | **`92.25%`** | **`+1.00 pp`** |

Two additional controlled checks confirm the gains are genuinely architectural rather than quantization noise or LoRA memorization:
- **BF16 ↔ `Q4_K_XL` parity (`GSM8K-32`, `2K` cap):** PyTorch BF16 (`26/32 = 81.2%`, `24` Delphi, `6.6 tok/s`) matched `llama.cpp` `Q4_K_XL` (`26/32 = 81.2%`, `22.8 tok/s`), reaching **`28/32 = 87.5%` at `52.5 tok/s`** on the optimized [`loop-pantheon-preview`](https://github.com/Lanilen/llama.cpp/tree/loop-pantheon-preview) Vulkan backend.
- **Matched-control causal proof (Looper standalone, BF16):** A data-matched 1-pass LoRA control (`ctrl_T1L_mixed`, even with lower static CE `0.1893`) scored `+0.0 pp` over stock on both `GSM8K-48` (`60.4%`) and `MATH-500-32` (`40.6%`), while Stage-1 Looper (`lora_logit_share = 10.8%`) jumped **`+14.6 pp`** on `GSM8K-48` (`75.0%`) and **`+12.5 pp`** on `MATH-500-32` (`53.1%`).

![Outcome by Output Length & Throughput Ladder](assets/length_bucket_and_throughput.png)

---

## Quickstart (`llama.cpp` Vulkan — Recommended)

Download an untouched stock `Qwen3.5-9B` GGUF and run it with a `llama.cpp` build from the [Polaris Anniversary Fork (`loop-pantheon-preview` branch)](https://github.com/Lanilen/llama.cpp/tree/loop-pantheon-preview) supporting `qwen35loop` and Pantheon v2 (standalone [`recurrent-loop`](https://github.com/Lanilen/llama.cpp/tree/recurrent-loop) and [`pantheon`](https://github.com/Lanilen/llama.cpp/tree/pantheon) branches are also available). Use BF16 for exact leaderboard parity, or `Qwen3.5-9B-UD-Q4_K_XL.gguf` for fast 8 GB+ local serving. Calibrated thresholds (`pre_thr = 0.45`, `onset_thr = 0.50`) and `768` learned `GDNHeadGates` are embedded directly inside the `v2.2` Pantheon GGUF:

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
  --pantheon gguf/qwen35-9b-pantheon-v2_2-gates-p45.gguf \
  --pantheon-effort medium --temp 0 \
  --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 \
  --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
  --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
  --prompts prompts.jsonl --out out.jsonl
```

### Recommended Length Caps (`9B` vs. `0.8B`)
Unlike `0.8B` — where `0/1,200` valid answers exceeded `8K` tokens, making `8K–16K` universal — `9B` continues to resolve genuinely hard derivations at longer horizons:
- **General, Code, Logic & Arithmetic (`BBH`, `GSM8K`, `MBPP+`, `HumanEval+`, `HumanEvalFix`, `MMLU-Pro`):** **`8K–16K`** — virtually all valid answers finish by `8K`, and rollouts past `16K` are predominantly loops.
- **Competition Math & Hard Code (`MATH-500`, `LiveCodeBench v6`):** **`16K–32K`**.
- **Olympiad Math (`AIME`):** **`32K–64K`** — rerunning the `9` verified non-looping `32K` cuts at `64K` recovered `+3.3 pp` overall and `+3.3 pp` on `AIME 2026`.

---

## What's in This Repository

| File | Format | Size | Role |
|---|---|---:|---|
| `gguf/qwen35-9b-loop-drgrpo-v2.gguf` | GGUF v3 | `67.93 MiB` (`34 MiB` FP16 VRAM) | Looper recurrent core `[12, 20)`, `coda_lora` `[20, 24)`, `SkipGateHead`, `HaltingHead` (Stage-1 `--shared-gdn` + Dr.GRPO v2 + frozen `--skip-only` re-fit; `17.80M` params) |
| `gguf/qwen35-9b-pantheon-v2_2-gates-p45.gguf` | GGUF v3 | `34.26 MiB` (CPU L3) | **Recommended** Pantheon `v2.2` (`Olympus` + 12-expert `Dodekatheon` + `Delphi` + `768 GDNHeadGates`; `pre_thr=0.45`, `onset_thr=0.50`, `anchor_L=11`, `monitor_L=19`, `gdn_dim=96`, `97.91%` router top-1) |
| `pytorch/loop/adapter-200.safetensors` + `.json` | Safetensors | `67.94 MiB` | PyTorch FP32 Looper weights (bit-exact source of the GGUF sidecar; identical to `adapter-best`) |
| `pytorch/pantheon_v2_2/` | Safetensors + JSON | `~34.3 MiB` | PyTorch Pantheon `v2.2` bundle (`strict_pre/`, `onset/`, `delphi.safetensors`, `gdn_gates.safetensors`, summaries) |
| `MANIFEST.json` + `SHA256SUMS.txt` | JSON / Text | `<20 KiB` | SHA-256 checksums, build provenance, and locked inference flags |

> **Base model required (downloaded separately):** [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) (BF16 for exact parity / PyTorch, or `Qwen3.5-9B-UD-Q4_K_XL.gguf` for `llama.cpp`). Base weights remain **100% frozen**.

---

## Training, Data & Decontamination

Every training corpus was built with strict **train/eval isolation** (`(Loop Train ∪ Pantheon Pool) ∩ Eval Benchmarks = ∅`) and filtered against an in-memory **exact-hash + 13-word shingle + distinctive Python entry-point** index with **`surviving_eval_overlaps: 0`**. The decontamination index covers all 11 evaluation benchmarks: `MATH-500`, `GSM8K test`, `AIME 24/25/26`, `HumanEval+`, `HumanEvalPack`, `MBPP+`, `LiveCodeBench v6`, `MMLU-Pro`, `BBH`, and `GPQA Diamond`.

- **Looper Stage-1 (`--shared-gdn`):** `60%` procedural zero-download latent tasks (`v3+rg_chain`) + `40%` self-distilled verified `<4K` 9B traces + `25%` KL retention, using easy-token-only skip-dropout (`CE_0 < 0.25`, `</think>` excluded), a 150-step LoRA freeze, and `15:1` gate:LoRA LR. The self-distilled trace set comprises `1,913` verified traces from `pool9b.jsonl`, including `500` `gsm8k_train` prompts.
- **Looper Stage-2 (Dr.GRPO v2):** `40` steps on strictly disjoint `hendrycks_math` train (Levels 1–3 only; **zero `gsm8k_train`**), pure binary `0/1` symbolic reward, and Schulman KL `beta = 0.05`, followed by a 200-step frozen `--skip-only` `SkipGateHead` re-fit.
- **Pantheon `v2.1` + `768 GDNHeadGates` + Surgical `v2.2` + Delphi:** Harvested `374` internal-state traces across 12 domains — including `88` `artemis` and `64` `hephaestus` traces with `CodeBlockTracker`-aware boundaries, `70` `apollo` math traces, and zero `MBPP+` or `HumanEval` items — plus `24 × 32 = 768` per-head `GDNHeadGates` (`val_best_nll = 0.7429`). Surgical `v2.2` then warm-started the 12-way router on `3,579` anchors — combining `v2.1` with `90` pre-2024 `TACO-verified` competitive coding anchors in `artemis`, L2-anchored at `10.0` to `v2.1` — reaching `97.91%` held-out top-1 while patching only the `6` decoupled router tensors and keeping all `541` remaining GGUF tensors bit-exact frozen.

---

## Limitations & Looking Ahead

Conceptually, append-only `<think>` generation is structurally *monotonic* at the KV-cache level: retracted guesses stay in self-attention and keep pulling models back into redundant loops. Pantheon's KV excision plus GDN carryover is best understood as a **very lightweight, post-hoc neural attempt at non-monotonic belief revision** — retracting a failed branch from attention while keeping the lesson in recurrent state. This is not rigorous: bolted onto an unstructured thinking model like `Qwen3.5`, it is an intentionally rough prototype rather than a formal belief-revision engine.

That framing explains its three main limitations — all of them data-structuring and training-regime issues rather than fundamental flaws in the underlying mechanism:

1. **Pre-selected domains & single-god prompt routing:** The 12 Dodekatheon domains were chosen a priori by surface topic and assigned once per prompt rather than dynamically per reasoning phase. On `0.8B`, this mixed logic+code limitation surfaced immediately on `HumanEval+` and `HumanEvalPack` via disjoint `athena` vs. `artemis` wins. On `9B`, the stronger backbone carries pre-code planning solo across `HumanEval+` (`85.98%`), `HumanEvalFix` (`92.68%`), `MBPP` (`88.62%`), and `LiveCodeBench v6` Easy (`100.0%`) — before finally hitting that exact same ceiling on `LiveCodeBench v6` Medium (`51.9%` vs. stock `t=0.6`'s `59.6%`, with all `55` cuts sitting at `rw = 0` under `--code-splice-only`). In practice today, the cleanest mitigation for complex mixed tasks is dividing them into **multi-step agentic passes** so each turn stays domain-specific (`athena` resolves the logic first, then `artemis`/`hephaestus` writes or debugs the code). The lasting fix is structural: teaching the model explicit intra-trace phase markers so routing and rewinds switch seamlessly between logic and code within one thinking trace.
2. **Inference-time code splicing:** While `v2.1`/`v2.2` retrains `artemis` and `hephaestus` with `CodeBlockTracker`-aware structural boundaries (`--code-struct`), deferred code-block splicing (`--code-splice-only --code-strict-guard`) remains an inference-time guard matched to how `Qwen3.5` interleaves incremental code edits (typically monotonic extensions rather than retractions) with prose self-checks; a native next-generation code regime should bake grammar-level splice units directly into end-to-end training.
3. **Post-hoc temperature gradients & greedy outliers:** Rewind-triggered temperature escalation (`step2 + 1.5× cooloff`) is a blunt emergency escape hatch for breaking stubborn greedy attractors — rarely invoked on `9B`'s clean traces, yet strict greedy `temp = 0.0` can still trap repetitive symbolic tasks like `BBH dyck_languages` (`19.2%`, vs. `89.41%` across the other 26 BBH tasks). Both should eventually be eliminated altogether as rewind boundaries and recurrent carryover become native.

**Looking ahead:** Getting real rigor out of this idea means moving beyond retrofitting unstructured thinking traces — instead starting from an adaptable base model built to be trained on top of, and teaching it *structured thinking* with explicit branch and revision markers so rewind boundaries and GDN state blending become sharp and reliable by design.

In addition, three `9B`-specific operational notes apply:
- **Sidecars only:** Coupled to the frozen `Qwen/Qwen3.5-9B` representation space (BF16 or compatible quants like `UD-Q4_K_XL`); does not transfer directly to unrelated checkpoints. For an ultra-compact `~2.4 GiB` VRAM option, see the sister release [**`qwen-3.5-0.8B-Bicameral`**](https://huggingface.co/Lanilen/qwen-3.5-0.8B-Bicameral).
- **Sampling settings:** Designed for `temp = 0, presence_penalty = 0` baseline decoding with targeted `2+`-rewind temperature escalation (`--rw-temp-mode step`). High global `presence_penalty` (`1.5`) degrades bounded-budget reasoning on looped models.
- **Very long contexts (`64K–128K`):** On `LongBench-v2 medium-32`, pure `temp = 0` still hit cap cuts at `32K`; keeping the `2+`-rewind heat gradient enabled is recommended for ultra-long contexts.

Taken together, the empirical picture is clear: excising polluting branches from attention KV while carrying residual context forward through GDN recurrent state — paired with adaptive per-token recurrent depth — delivers higher accuracy, **45% fewer tokens**, **+41 pp under tight `2K` budgets**, and **15% faster end-to-end wall-clock speed** without altering a single base weight.

---

## License & Attribution

- Sidecar weights and training code ([`Lanilen/looper`](https://github.com/Lanilen/looper), [`Lanilen/pantheon`](https://github.com/Lanilen/pantheon)): **MIT License** (`Copyright (c) 2026 Lanilen`).
- Native `llama.cpp` runtime: [Polaris Anniversary Fork (`loop-pantheon-preview`)](https://github.com/Lanilen/llama.cpp/tree/loop-pantheon-preview) (MIT).
- Base model [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B): **Apache-2.0** (not redistributed here; users remain subject to the base model's license).
- Looped-core recipe adapted from [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT).
