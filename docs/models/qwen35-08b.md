# Model Spec: `Qwen3.5-0.8B`

- **Base model:** `Qwen/Qwen3.5-0.8B` (frozen BF16 for both training and `llama.cpp` serving — `1.6 GiB`)
- **Target hardware:** `14600KF + RTX 4070 Ti` (12 GB VRAM) for training; also verified on `1920X + RX480x2` / `Vega` / `R9700` Vulkan.
- **Role in the project:** Fast mechanical testbed and standalone ultra-compact `0.8B` Full-Kit track (maintained in sibling `bicameral` repo). It validated `--scale-ranks`, `--no-rem`, `HaltingHead`, `--shared-gdn`, `CodeBlockTracker`, Deferred Code-Block Splice, and the 2+ Rewind Heat Gradient before scaling to `9B`.

---

## 1. Architecture & Parameter Budget

- **Layers:** 24 (`d_model = 1024`, `macro_block_size = 4`: 6 macro-blocks of 3 GDN + 1 Full-Attention)
- **Core:** `[8, 16)` (middle 2 macro-blocks = 8 layers)
- **Coda LoRA:** `[16, 20)` (1 aligned macro-block = 4 layers)
- **Ranks:** `lora_rank = 4` (`alpha = 8`, via `--scale-ranks`), `entry_rank = 64`, `mixer_rank = 64`
- **Heads:** `HaltingHead` (`hidden = 64`), `SkipGateHead` (`hidden = 64`), `--no-rem`, `--shared-gdn`
- **Total trainable adapter params:** **2.62M** (`10.00 MiB` GGUF v3, `qwen35-0.8b-loop-shared-gdn.gguf`)
- **Pantheon sidecar (`v2.1`):** `anchor_layer = 7`, `monitor_layer = 15`, `gdn_dim = 72`, `18 × 16 = 288` learned `GDNHeadGates`, **`10.69 MiB`** GGUF v3 (`2.79M` total / `~780K` active params, `92.3%` 12-way router top-1)

---

## 2. Exact Data Used — How & Why 0.8B Differed from 9B

### Why 0.8B Could NOT Self-Distill
Unlike `Qwen3.5-9B`, stock `Qwen3.5-0.8B` solved only **`29 / 3,000` (`0.97%`)** of `GSM8K + MATH` prompts under a 4,096-token cap (99% `<think>` doomloops). Self-distillation therefore could not produce a usable trace corpus.

### Stage 1 — Mixed Curriculum (`45%` Synthetic + `55%` Curated `<2K` Traces)
1. **Procedural Direct Latent Tasks (`45%`, zero download):** `looper/tasks.py` (`--mix-source "v3+rg_chain"`, `2,000` tasks, `steps_range = 4..9`): `chain_sum`, `machine_v2`, `pointer`, `py_trace`.
2. **Curated Multi-Domain Traces (`55%`, `loop_train_traces.jsonl` = `11,604` traces `<2K` tok, `120` held-out val):**
   - `9,124` `<think>` + `2,480` direct traces across 12 domains drawn from `Dolci v2`, `Nemotron`, `SmolTalk2`, and `Tulu3`: `math`, `code_algo`, `code_swe`, `stem_science`, `logic_verified`, `tabular_data`, `tool_agent`, `precise_if`, `persona_creative`, `chat_analysis`, `general_qa`, and `multilingual`.
   - Strictly decontaminated (`surviving_eval_overlaps: 0` across 10 eval benchmarks) AND **`0` exact overlap** with the 5,200-prompt Pantheon pool.
3. **General KL Retention (`20%` of steps):** `lam_kl = 0.10`, `lam_stop = 0.0`.

### Stage 2 — Dr.GRPO v2 Outcome RLVR (`bicameral.rlvr_grpo`)
- **Prompts:** Strictly decontaminated `hendrycks_math` train **Levels 1–4** (`60` steps × `2` prompts/step = `120` prompts; `G = 8` rollouts/prompt).
- **Reward:** Pure binary `0/1` symbolic match after clean `</think>`.

---

## 3. Training Hyperparameters & VRAM

| Stage | Steps | Batch (`B × accum`) | `max_len` | LR | Key Flags | Peak VRAM (`4070 Ti`) |
|---|---:|---|---:|---|---|---:|
| **Stage 1 (`stage1_shared_gdn`)** | 1,200 | `2 × 8` | 2,048 | gate `3e-4`, LoRA `2e-5`, skip `1.5e-3` | `--shared-gdn --skip-drop-max 0.50 --freeze-lora-steps 150 --scale-ranks --entry-rank 64 --mixer-rank 64 --anytime --no-rem` | `~6.5 GiB` |
| **Stage 2 (`rlvr_drgrpo_shared_gdn`)** | 60 | `P=2 × G=8` | 2,048 | `3e-5` | `--T 3 --beta-kl 0.05 --norm-len 512 --dr-grpo --pure-binary` | `~8.2 GiB` |

---

## 4. Verified Inference Operating Point (Differences vs. 9B)

- **Loop flags:** `--loop-passes 4 --loop-halt-thr 0.92 --loop-omega 0.0 --loop-skip-thr-think 0.95 --loop-skip-thr-answer 0.95`
- **Key differences from 9B:**
  - **`omega = 0.0`** (LoopCD extrapolation is off on 0.8B; 9B uses `0.15`).
  - **Looser exit thresholds (`halt=0.92`, `skip=0.95`):** 0.8B settles slightly less sharply than 9B, so `0.92 / 0.95` hits the optimal speed/accuracy Pareto point.
  - **16K natural answer ceiling:** On `0.8B`, `0 / 1,200` audited `32K` traces produced a correct answer past `8,192` tokens (anything beyond `8K–16K` is an unrecoverable loop), making `16K` the locked final benchmark cap (whereas `9B` still extracts signal at `16K–32K` on `MATH-500` and `32K–64K` on `AIME`).
- **Final official BF16 headline scores (`21,333` items across all 9 suites, 0-shot `<think>`):** Reserved `2×2` macro **`48.50%`** vs. `22.75%` stock (`-73%` KV); `MATH-500` **`42.40%`**, `GSM8K` **`59.29%`** (100% zero-shot, `0` `gsm8k_train`), `BBH-27 (6,511)` **`47.26%`** micro / **`47.73%`** macro, `MMLU-Pro (12,032)` **`32.41%`** (0-shot), `MBPP` / `MBPP+` **`29.37%` / `24.87%`**, `HumanEval+` **`23.17%`** (`v2` `athena`) / `17.68%` (`v2.1` `artemis` — disjoint mixed-skill union `27.4%`), `HumanEvalPack` **`12.20%`**, `LiveCodeBench v6` (`test6.jsonl`, Jan–Apr 2025, `175` items) **`7.43%`** (`30.2%` Easy `13/43`, `0%` Medium `0/52`, `0%` Hard `0/80`), `AIME 24/25/26` **`0.00%`** (backbone capacity ceiling vs. `60.00%` on `9B`).
