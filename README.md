# Looper

**Recurrent-depth loop adapters with Gamma-law two-tier early exit, Single Committed GDN State, and outcome-based Dr.GRPO v2 RLVR for frozen LLMs.**

Looper attaches a lightweight (~0.19% parameter) recurrent-depth sidecar to a **completely frozen** base language model. Instead of scaling parameters or fine-tuning the whole backbone, a macro-block-aligned middle core runs `1..T` passes per token — dynamically skipping trivial boilerplate at `T=1`, exiting settled tokens early at `T=2/3`, and spending full `T=4` compute only on genuinely ambiguous reasoning tokens.

Built and verified on hybrid Gated DeltaNet + Full-Attention models (`Qwen3.5-9B`, `Qwen3.5-0.8B`) with a clean backbone abstraction for standard dense CausalLMs (e.g., upcoming `Qwen 4 4B`), native GGUF v3 sidecar export, and an optimized `llama.cpp` Vulkan runtime. Designed to pair with [Pantheon](../pantheon) (macro-level contradiction rewind & Delphi convergence control) for a full micro + macro adaptive reasoning stack.

---

## Architecture at a Glance

![Looper Two-Tier Adaptive Recurrent Depth & Single Committed GDN State](docs/assets/architecture_flow.png)

- **Zero base-weight drift:** Base weights stay 100% frozen. On 9B, the stack runs natively in `llama.cpp` with a `34 MiB` FP16 loop sidecar in VRAM and a `34.26 MiB` CPU Pantheon `v2.2` sidecar — **`5.7 GiB` total** on `Q4_K_XL`.
- **Zero-init identity:** Every gate and `lora_b` starts at zero, so an untrained adapter reproduces the exact stock model at any `T`.
- **Single Committed GDN State (`--shared-gdn`):** One canonical recurrent state per GDN layer (4× smaller recurrent cache, bit-exact `B=1` vs. batched parity).

---

## Headline Results (`Qwen3.5-9B`, 100% Frozen Backbone)

### 1. Official External Leaderboards (All 9 Benchmarks, `21,333` Items — Full BF16)

![Official 9-Suite BF16 Scoreboard and MMLU-Pro Breakdown](docs/assets/bf16_official_9suites.png)

Evaluated on a single frozen sidecar kit (`Looper Dr.GRPO v2` + `Pantheon v2.2` + `768 GDNHeadGates` + `Delphi`) in native `llama.cpp` BF16 with `f16` KV cache, deterministic `temp = 0.0`, 0-shot `<think>`, and strict closed-think grading:

| Official Benchmark (`n`) | Cap | **Frozen `9B` + Bicameral (BF16)** | Mean Tok | Cuts | Notes |
|---|---:|---:|---:|---:|---|
| **`GSM8K test` (`1,319`)** | `16K` | **`95.68%`** (`1,262/1,319`) | `1,891` | `18` | `100% apollo`; `94.0%` Delphi precision |
| **`MATH-500` (`500`)** | `32K` | **`85.00%`** (`425/500`) | `6,665` | `30` | `100% apollo`; `89.6%` Delphi |
| **`AIME 24/25/26` (`90`)** | `32K` / `64K`\* | **`56.67%`** / **`60.00%`** (`51` / `54`) | — | `9` → `4` | `2024: 46.7%`, `2025: 63.3%`, **`2026: 70.0%`** (`64K`\*) |
| **`BBH` (`6,511`, 27-task)** | `16K` | **`86.81%`** macro (`86.91%` micro) | `3,043` | `385` | Official `bbh_cot_zeroshot`; **`89.41%`** 26-task ex-`dyck_languages` |
| **`MMLU-Pro` (`12,032`)**† | `16K` | **`74.88%`** (`9,009/12,032`) | `6,262` | `1,480` | 0-shot pass@1 (`74.46%` macro; `86.0%` Delphi; `bio 90.0%`, `math 86.4%`) |
| **`MBPP` / `MBPP+` (`378`)** | `16K` | **`88.62%`** / **`75.40%`** (`335` / `285`) | `1,134` | `7` | Base (`test_list`) / strict 35× `test_plus`; `100% artemis` |
| **`HumanEval+` (`164`)** | `16K` | **`85.98%`** (`141/164`) | `918` | `1` | Strict 80× EvalPlus (**`+3.1 pp`** over `Looped Qwen3.8-27B`); `100% artemis` |
| **`HumanEvalFix` (`164`)** | `16K` | **`92.68%`** (`152/164`) | `847` | **`0`** | `HumanEvalPack` Python; `100% hephaestus`, `0` cuts |
| **`LiveCodeBench v6`**‡ (`test6`, `175`) | `32K` | **`49.14%`** (`86/175`) | `18,381` | `55` | Beats stock `9B-BF16` (`48.00%`, `23.6K` mean / `28K` med tok, `79` cuts); **`100%` Easy** (`43/43` vs `39/43`), `51.9%` Med (`59.6%` stock), `20.0%` Hard (`17.5%` stock) |

*\*`AIME 64K` reran only the `9` verified non-looping `32K` cap cuts at `64K`, closing `5/9` via Delphi and solving `+3`. †Standard `MMLU-Pro` is officially 5-shot CoT; our full `12,032` run is strictly 0-shot `<think>` pass@1. ‡`LiveCodeBench v6` ran strictly on `test6.jsonl` (`2025-01-04` to `2025-04-06`, `175` newest `v6` problems, `45.7%` Hard) rather than the wider `454`-problem window or `1,055`-problem `v1–v6` cumulative set to minimize base-model contamination risk; rerunning all `9` non-looping Hard `32K` cuts at `64K` added `0/9`, confirming `32K` saturation.*

### 2. Reserved `400`-Problem Efficiency & Budget Study (`Q4_K_XL`, `1920X + R9700`, `f16` KV)

![Final-400 Budget Curves & Token Reduction](docs/assets/final400_budget_curves.png)

Controlled 400-problem reserved benchmark comparing stock `Qwen3.5-9B-UD-Q4_K_XL` at official Hugging Face recommended thinking settings against **Full-Kit v2** (`Loop Dr.GRPO v2 + SkipGate + Pantheon v2 + Delphi`, greedy `temp=0, pp=0`). The suite covers `MATH-500 [0:100]`, `GSM8K [0:100]`, `BBH-TSO [64:164]` (`tracking_shuffled_objects` 5 & 7), and `MBPP+ [104:204]` at a `32,768` token cap with the exact `bicameral` grader:

| Suite (`n=100` each) | Stock HF Baseline (`Q4_K_XL`) | **Full-Kit v2 (`Q4_K_XL`, `t=0`)** | Token Reduction (Mean / Median) | Wall Time (Base → Full-Kit) |
|---|---:|---:|---:|---:|
| **`MATH-500`** | 88.0% (`9,405` / `6,147` tok) | **88.0%** (`6,226` / `2,830` tok) | **−33.8%** / **2.2× shorter** | 196.8m → 208.0m |
| **`GSM8K`** | 96.0% (`3,983` / `2,321` tok) | **94.0%** (`2,450` / `1,216` tok) | **−38.5%** / **1.9× shorter** | 81.7m → **77.4m** |
| **`BBH`** | 100.0% (`2,946` / `2,455` tok) | **100.0%** (`1,409` / `1,286` tok) | **−52.2%** / **1.9× shorter** | 59.5m → **40.4m** |
| **`MBPP+`** | 81.0% (`6,892` / `3,471` tok) | **87.0% (+6.0 pp)** (`2,692` / `663` tok) | **−60.9%** / **5.2× shorter** | 144.8m → **84.1m** |
| **MACRO (`n=400`)** | **91.25%** (`365/400`, `5,806` tok) | **92.25% (+1.0 pp)** (`369/400`, `3,194` tok) | **−45.0% tokens** | 482.8m → **409.9m (−15.1% faster!)** |

### Accuracy by Token Budget Cutoff (Macro across all 400)

| Budget Cutoff | Stock HF Baseline | **Full-Kit v2** | Delta |
|---|---:|---:|---:|
| **`<= 2,048` tokens** | 31.75% | **73.00%** | **+41.25 pp** |
| **`<= 4,096` tokens** | 56.00% | **83.50%** | **+27.50 pp** |
| **`<= 8,192` tokens** | 80.75% | **87.75%** | **+7.00 pp** |
| **`<= 16,384` tokens** | 88.75% | **91.75%** | **+3.00 pp** |
| **`<= 32,768` tokens** | 91.25% | **92.25%** | **+1.00 pp** |

- **Faster end-to-end than stock:** Running ~2.15 looped passes + Pantheon + Delphi at **50–58 tok/s** finishes **72.9 minutes faster** than 80 tok/s stock `Q4_K_XL` because it solves problems in **45% fewer tokens**. The optimized `llama-loop-9b-v2` backend runs 2.3× faster than the initial `llama.cpp` port and 8.2× faster than PyTorch BF16.
- **Pure-recurrence causal proof (Looper standalone, no Pantheon):** A matched-data, matched-LoRA 1-pass control (`ctrl_T1L_mixed`, lower static CE `0.1893`) scored **+0.0 pp over stock** on both `GSM8K-48` (`60.4%`) and `MATH-500-32` (`40.6%`), while Looper (`lora_logit_share = 10.8%`, **89.2% pure recurrence**) jumped **+14.6 pp on GSM8K (`75.0%`)** and **+12.5 pp on MATH-500 (`53.1%`)**.

---

## Documentation Map

| Document | What It Covers |
|---|---|
| **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** | `LoopedQwen35`, macro-block partitioning, `WorkspaceEntry`, `Mixer`, `--no-rem` pass invariance, `--shared-gdn` Single Committed GDN State, easy-token skip-dropout, backbone abstraction, two-stage backward, and `llama.cpp` speed optimizations |
| **[docs/GAMMA_AND_EARLY_EXIT.md](docs/GAMMA_AND_EARLY_EXIT.md)** | **Deep dive:** Empirical Discretized Gamma settling-depth law (`-8,331 BIC` vs Geometric on decision tokens), Two-Tier Early Exit (`SkipGateHead` + `HaltingHead`), threshold calibration, exit-depth `<think>`-gated `LoopCD`, and micro→macro Pantheon telemetry |
| **[docs/TRAINING.md](docs/TRAINING.md)** | End-to-end training manual: Stage-1 mixed curriculum + LoRA freeze, Stage-2 Dr.GRPO v2 outcome RLVR, Stage-2b frozen `--skip-only` re-fit, settling audit, and GGUF v3 export |
| **[docs/EVOLUTION_LOGLINE.md](docs/EVOLUTION_LOGLINE.md)** | Full chronological R&D logline from Prototype #1 to Final — including **10 Clean Negatives & Dead Ends** with exact methodology, numbers, and why each was rejected |
| **[docs/DATA_AND_REQUIREMENTS.md](docs/DATA_AND_REQUIREMENTS.md)** | Software/hardware requirements, 13-gram + entry-point decontamination protocol, exact dataset sources, and **Looper vs. Pantheon data differences** |
| **[docs/models/](docs/models/README.md)** | Per-model directory (`qwen35-9b.md`, `qwen35-08b.md`, `qwen4-4b.md`) detailing exact data, architecture, training, and inference differences per model |
| **[docs/RESULTS.md](docs/RESULTS.md)** | Full benchmark tables (all 11 stock baselines, Stage-1/2 ablations, `LongBench-v2`, Final-400) |
| **[docs/REVIEW_2026-12-02.md](docs/REVIEW_2026-12-02.md)** | Archived Dec 2 forensic audit that uncovered the early 0.8B LoRA hijack & format/shortcut illusions |

---

## Repository Layout

```
looper/
├── looper/                  # Core Python package
│   ├── model.py             # LoopedQwen35, LoopConfig, WorkspaceEntry, Mixer, LoRALinear, HaltingHead, SkipGateHead, loopcd
│   ├── backbones.py         # Model-agnostic BackboneAdapter (Qwen35Backbone + StandardCausalBackbone)
│   ├── train.py             # Stage-1 mixed staged-loop trainer, two-stage exact backward, --shared-gdn skip-dropout, --skip-only
│   ├── rlvr.py              # Stage-2 Dr.GRPO v2 outcome RLVR trainer (chunked LM-head, CPU stem cache, verifiable grading)
│   ├── generate.py          # Batched + B=1 cached generation with Single Committed GDN State, SkipGate, HaltingHead, LoopCD
│   ├── evalsettle.py        # Pure-stdlib MLE + AIC/BIC settling-depth fitter (Geometric, Poisson, NegBin, Discretized Gamma)
│   ├── prep9b.py            # 13-word shingle + entry-point benchmark decontamination pool builder
│   ├── distill9b.py         # Self-distillation trace generator (sharded, verifiable)
│   ├── pantheon9b.py        # 9B Pantheon v2/v2.1 code-aware trace harvester, 12-domain router refitter, and trainer
│   ├── llama_eval9b.py      # Prompt exporter & grader bridge for llama-pantheon-eval (Q4_K_XL / 128K middle-out)
│   └── tasks.py             # Shortcut-free synthetic direct latent tasks (chain_sum, machine_v2, pointer, py_trace)
├── configs/                 # Per-model environment profiles (qwen35-9b.env, qwen4-4b.template.env)
├── scripts/                 # Standalone helpers (grade_final400_9b.py, build_code_aug_pool.py)
├── eval/                    # Benchmark harnesses (eval9b.py, evalrun.py)
├── tests/                   # Zero-GPU CPU unit tests (test_model, test_settle, test_rlvr, test_shared_gdn)
├── docs/                    # Architecture, Gamma/Exit, Training, Evolution Logline, Data & per-model specs
└── jobs/                    # Reproducible lab job scripts
```

---

## Quickstart

```bash
# 1. Install (after installing PyTorch for your CUDA or ROCm GPU)
pip install -e ".[eval]"

# 2. Run all CPU unit tests (zero GPU required)
for t in tests/test_model.py tests/test_settle.py tests/test_rlvr.py tests/test_shared_gdn.py; do
    CUDA_VISIBLE_DEVICES="" python "$t"
done

# 3. Audit empirical settling-depth distribution (Gamma vs Geometric BIC + SkipGate Pareto)
python -m looper.evalsettle \
    --model /path/to/Qwen3.5-9B \
    --adapter /path/to/adapter.safetensors \
    --traces /path/to/traces9b.jsonl --val-traces 80 \
    --t-max 4 --max-len 4096 --eps "0.05,0.02,0.10" \
    --out settle_audit.json
```

See [docs/TRAINING.md](docs/TRAINING.md) and [docs/DATA_AND_REQUIREMENTS.md](docs/DATA_AND_REQUIREMENTS.md) for full dataset preparation, Stage-1 / Dr.GRPO v2 / SkipGate training commands, and `llama.cpp` GGUF v3 deployment.
