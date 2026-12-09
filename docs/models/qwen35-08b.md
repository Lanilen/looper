# Model Spec: `Qwen3.5-0.8B`

- **Base model:** `Qwen/Qwen3.5-0.8B` (frozen BF16 for both training and `llama.cpp` serving — `1.6 GiB`)
- **Target hardware:** `14600KF + RTX 4070 Ti` (12 GB VRAM) for training; also verified on `1920X + RX480x2` / `Vega` / `R9700` Vulkan.
- **Role in the project:** Fast mechanical testbed (validated `--scale-ranks`, `--no-rem`, `HaltingHead`, `--shared-gdn`, `CodeBlockTracker`, Deferred Code-Block Splice, and 2+ Rewind Heat Gradient) and standalone ultra-compact `0.8B` Full-Kit track (maintained in sibling `bicameral` repo).

---

## 1. Architecture & Parameter Budget

- **Layers:** 24 (`d_model = 1024`, `macro_block_size = 4`: 6 macro-blocks of 3 GDN + 1 Full-Attention)
- **Core:** `[8, 16)` (middle 2 macro-blocks = 8 layers)
- **Coda LoRA:** `[16, 20)` (1 aligned macro-block = 4 layers)
- **Ranks:** `lora_rank = 4` (`alpha = 8`, via `--scale-ranks`), `entry_rank = 64`, `mixer_rank = 64`
- **Heads:** `HaltingHead` (`hidden = 64`), `SkipGateHead` (`hidden = 64`), `--no-rem`, `--shared-gdn`
- **Total trainable adapter params:** **2.48M** (`0.31%` of 0.8B)
- **Pantheon sidecar:** `anchor_layer = 7`, `monitor_layer = 15`, `11 MiB` GGUF v3

---

## 2. Exact Data Used — How & Why 0.8B Differed from 9B

### Why 0.8B Could NOT Self-Distill
Unlike `Qwen3.5-9B`, stock `Qwen3.5-0.8B` solved only **`29 / 3,000` (`0.97%`)** of `GSM8K + MATH` prompts under a 4,096-token cap (99% `<think>` doomloops). Self-distillation therefore could not produce a usable trace corpus.

### Stage 1 — Mixed Curriculum (`45%` Synthetic + `55%` Curated `<2K` Traces)
1. **Procedural Direct Latent Tasks (`45%`, zero download):** `looper/tasks.py` (`--mix-source "v3+rg_chain"`, `2,000` tasks, `steps_range = 4..9`): `chain_sum`, `machine_v2`, `pointer`, `py_trace`.
2. **Curated Multi-Domain Traces (`55%`, `loop_train_traces.jsonl` = `11,604` traces `<2K` tok, `120` held-out val):**
   - `9,124` `<think>` + `2,480` direct traces across 12 domains (`math`, `code_algo`, `code_swe`, `stem_science`, `logic_verified`, `tabular_data`, `tool_agent`, `precise_if`, `persona_creative`, `chat_analysis`, `general_qa`, `multilingual`), drawn from `Dolci v2`, `Nemotron`, `SmolTalk2`, and `Tulu3`.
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
  - **16K natural answer ceiling:** On 0.8B, virtually no valid answers land past 8K–16K (anything beyond 16K is a loop), making `16K` the locked final benchmark cap.
