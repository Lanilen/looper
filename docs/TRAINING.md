# Training & Deployment Guide

## Overview

Training a Looper sidecar leaves **100% of the base model's weights frozen** and runs in three clean stages, followed by a single-command export to GGUF v3 for native `llama.cpp` Vulkan serving.

## How the Three Stages Fit Together

Naively fine-tuning a loop adapter on a model's own chain-of-thought traces fails for a subtle reason: the base model already predicts its own prose with low loss, so small LoRA weights absorb the entire gradient while the recurrent loop gates stay closed. The three-stage pipeline avoids every trap we hit during development:

1. **Stage 1 — Teach the loop to actually think (`looper.train`):** Mix shortcut-free algorithmic latent tasks (where the model *cannot* lean on chain-of-thought text and must use multiple passes to track state) with benchmark-disjoint reasoning traces. Freeze the LoRAs briefly at the start so the recurrent bridges open first, then train the halting and skip gates alongside anytime supervision across passes `1..4`.
2. **Stage 2 — Sharpen real-world outcomes (`looper.rlvr`, Dr.GRPO v2):** Never run extra teacher-forced SFT after Stage 1 — that drags `<think>` back toward stock's overthinking habit. Instead, freeze the exit gates and run pure outcome-based verifiable RL (`+1` for a clean, correct answer; `0` otherwise) on strictly decontaminated math prompts.
3. **Stage 2b — Recalibrate the fast path (`--skip-only`):** Because Stage 2 moves the recurrent representations slightly, run a fast ~15-minute pass with all recurrent and LoRA weights frozen to refit `SkipGateHead` on the final Stage-2 hidden states before exporting to GGUF v3.

The exact recipes, guardrails, commands, and health checks for each stage follow below.

---

## 1. Stage 1 — Mixed Staged-Loop Training (`looper.train`)

### Why Pure Trace SFT Fails to Open Loop Gates
Training `Qwen3.5-9B` solely on on-policy thinking traces fails to open the recurrent gates (`entry_rel_shift = 0.18%`): stock 9B's base CE on its own traces is already low (`0.2117`), so unfrozen LoRA absorbs 100% of the small gradient while `WorkspaceEntry` stays shut.

### The Verified Stage-1 Recipe (Five Non-Negotiable Rules)
1. **Mixed Curriculum (`--mix-source v3+rg_chain`):** Mix **60%** hard, shortcut-free direct latent tasks (`chain_sum`, `machine_v2`, `pointer`, `py_trace`, steps 4–9) with **40%** benchmark-disjoint thinking traces (`--trace-frac 0.40` on 9B; `0.55` on 0.8B) and **25%** general KL retention (`--ret-frac 0.25 --lam-kl 0.10 --lam-stop 0.50`). Direct latent tasks have no CoT crutch, forcing the model to open `WorkspaceEntry` and `Mixer` gates to track state across passes.
2. **Staged LoRA Freeze + 15:1 Gate:LoRA LR Ratio:** Freeze all LoRAs for the first **150 steps** (`--freeze-lora-steps 150`) so recurrent gates open first, then unfreeze LoRAs at `15:1` lower LR (`--lr 3e-4 --lora-lr 2e-5`). Monitor **`lora_logit_share`** — healthy Stage 1 stays at **`10–15%`** (85–90% pure recurrence).
3. **Name-Based No-Weight-Decay:** Never filter weight decay by `p.ndim == 2` — that silently decays 2D `*_pass` and `pass_delta` gate tables back toward zero. `LoopedQwen35.is_no_weight_decay_key` exempts all norms, biases, scalar/vector gates, and 2D pass/rem tables (`wd=0.0`).
4. **Anytime Supervision + Detached Monotone Hinge + `--no-rem`:** Supervise CE at every pass $p = 1..T_{\max}-1$ with balanced depth weights (`0.35, 0.35, 0.30`) and detached monotone hinge `ReLU(ce_p - (1 - mono_rel) * prev.detach())`.
5. **Single Committed GDN State + Easy-Token-Only Skip-Dropout (`--shared-gdn`):** Enable `--shared-gdn --skip-drop-ce 0.25 --skip-drop-frac 0.40 --skip-drop-max 0.35` (9B) so Pass-0 skips and Pass-$p^*$ updates interleave cleanly inside one canonical GDN state without dropping hard reasoning tokens or `</think>`.

### Reference Command (`Qwen3.5-9B`, `1920X + R9700`, 32 GB VRAM, `~28.5 GiB` peak)

```bash
python -m looper.train \
  --model /path/to/Qwen3.5-9B \
  --traces /path/to/traces9b.jsonl --val-traces 80 \
  --mix-source "v3+rg_chain" --trace-frac 0.40 --mix-batch 8 \
  --tasks 1500 --val 60 --steps-range "4,9" \
  --out runs/qwen35-9b/stage1_shared_gdn_v2 \
  --t-max 4 --depth-weights "0.35,0.35,0.30" \
  --anytime --no-rem --halt-head --skip-gate --lam-skip 1.0 --skip-lr 1.5e-3 \
  --shared-gdn --skip-drop-max 0.35 --skip-drop-frac 0.40 --skip-drop-ce 0.25 \
  --freeze-lora-steps 150 --scale-ranks \
  --steps 600 --batch 1 --accum 8 \
  --max-len 4096 --max-tokens 4096 \
  --lr 3e-4 --lora-lr 2e-5 \
  --lam-kl 0.10 --lam-stop 0.50 --ret-frac 0.25 \
  --eval-every 100 --telemetry-every 25 --ckpt-every 100 --seed 42
```

**Expected Stage-1 Health Targets (9B):**
- Held-out 80-trace CE: `0.2117 (T1) → ~0.1925 (T2–T4)`
- Held-out latent `v3+rg_chain`: `12.9% → ~32.5–33.3%`
- `lora_logit_share`: **`0.10–0.13`** (abort/investigate if `> 0.25`)
- `HaltingHead AUROC`: **`~0.80–0.82`** (`T=2`), **`~0.75–0.77`** (`T=3`)
- `SkipGateHead AUROC`: **`~0.89–0.90`**

> **ROCm Stability Note:** Keep `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` **OFF** on ROCm (`looper.train` uses two-stage exact backward + a built-in allocator defragment guard at 28 GiB instead).

---

## 2. Stage 2 — Outcome-Based RLVR: Dr.GRPO v2 (`looper.rlvr`)

### Never Polish Stage 1 with Extra On-Policy SFT (The Static-CE Trap)
Running extra on-policy SFT after Stage 1 lowers teacher-forced CE (`0.1925 → 0.1914`) while **regressing live reasoning by −6.2 pp on GSM8K and −9.3 pp on MATH-500** because teacher forcing pulls `</think>` length back toward stock's overthinking attractor.

After Stage 1, **only outcome-based verifiable RL** should update recurrent and LoRA weights.

### Dr.GRPO v2 Design (`looper/rlvr.py`)
- **Freezes:** Base model (`Qwen3.5-9B`), `HaltingHead`, and `SkipGateHead` (training only the `16.75M` recurrent/LoRA weights).
- **Prompts:** Strictly decontaminated `hendrycks_math` train (Levels 1–3 on 9B; Levels 1–4 on 0.8B — **0 overlap** with `MATH-500`, `GSM8K`, `AIME`).
- **Pure binary verifiable reward (`0/1`):** `+1.0` iff `</think>` closes cleanly and the extracted final answer matches gold symbolically (`sympy` / exact LaTeX normalization); `0.0` otherwise. No length-reward hacks.
- **Dr.GRPO advantage normalization:** Mean-centered per prompt group without std-dividing (`A_i = r_i - mean(r)`), normalized by fixed `--norm-len 1024` (eliminating standard GRPO's response-length bias).
- **Reference KL without duplicate base VRAM:** Unbiased Schulman KL (`beta_kl = 0.05`) computed by swapping only the tiny `16.75M` Stage-1 adapter weights in place on the shared frozen base, plus **CPU stem caching** and **chunked 512-token LM-head logprobs** (`24.46 GiB` peak VRAM on 9B!).
- **Built-in LoRA-hijack watchdog:** Halts if `lora_logit_share > 0.35`.

### Reference Command (`Qwen3.5-9B`, `1920X + R9700`, `24.46 GiB` peak VRAM)

```bash
python -m looper.rlvr \
  --model /path/to/Qwen3.5-9B \
  --init-adapter runs/qwen35-9b/stage1_shared_gdn_v2/adapter-600.safetensors \
  --out runs/qwen35-9b/rlvr_drgrpo_sgdn_v2 \
  --eval-root /path/to/evals \
  --levels 1,2,3 \
  --steps 40 --eval-every 10 --save-every 1 \
  --prompts-per-step 2 --group-size 8 --rollout-batch 8 \
  --T 3 --eval-T 4 --eval-halt-thr 0.98 --eval-omega 0.15 \
  --max-new 3072 --eval-max-math 4096 --eval-max-gsm 2048 --eval-batch 8 \
  --n-math500 32 --n-gsm8k 32 \
  --rollout-temp 0.7 --lr 2e-5 --beta-kl 0.05 --norm-len 1024 \
  --lm-chunk 512 --max-lora-share 0.35 --defrag-gib 27.5 \
  --seed 42 --device cuda
```

**Observed 9B Trajectory (`rlvr_drgrpo_sgdn_v2`):**
- Step 10: `MATH-32 40.6%` / `GSM-32 53.1%`
- Step 20: `MATH-32 50.0%` / `GSM-32 56.2%`
- Step 30: `MATH-32 43.8%` / `GSM-32 71.9%`
- **Step 40 (Best):** **`MATH-32 50.0% strict / 53.1% any`** (`3,058` tok) | **`GSM-32 75.0%`** (`1,481` tok) | `lora_logit_share = 0.2515`

---

## 3. Stage 2b — Frozen `--skip-only` `SkipGateHead` Re-Fit & Settling Audit

Because Dr.GRPO v2 slightly shifts recurrent representations, run a fast (~15 min) **frozen `--skip-only` re-fit** of `SkipGateHead` on top of the best RLVR checkpoint (preserving all recurrent, LoRA, and `HaltingHead` weights bit-for-bit):

```bash
python -m looper.train \
  --model /path/to/Qwen3.5-9B \
  --init-adapter runs/qwen35-9b/rlvr_drgrpo_sgdn_v2/adapter-best.safetensors \
  --traces /path/to/traces9b.jsonl --val-traces 80 \
  --out runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip \
  --t-max 4 --shared-gdn \
  --skip-only --skip-gate --lam-skip 1.0 --skip-lr 1.5e-3 --halt-eps 0.05 \
  --ret-frac 0.0 --lam-kl 0.0 --skip-init-eval \
  --steps 200 --batch 1 --accum 4 --max-len 4096 --max-tokens 4096 --seed 101
```

Then run `looper.evalsettle` to confirm `SkipGateHead AUROC (~0.89)`, `HaltingHead AUROC (~0.81)`, and select operating thresholds (`skip_thr_think=0.995, skip_thr_answer=0.85, halt_thr=0.98, omega=0.15` on 9B).

---

## 4. GGUF v3 Export & `llama.cpp` Deployment

Export the `.safetensors` + `.json` adapter to a standalone GGUF v3 sidecar (matching the frozen base model's architecture) and run with `llama-pantheon-eval` (or any `llama.cpp` build supporting `--loop-adapter`):

```bash
# Recommended R9700 Vulkan environment (omit RADV_PERFTEST=transfer_queue — regresses GPU->GPU copies by +0.35 ms/tok)
export GGML_VK_SPIN_WAIT=2000
export GGML_VK_FLOPS_PER_SUBMIT=100000000
export GGML_VK_SUBALLOCATION_BLOCK_SIZE=4294967296

llama-pantheon-eval \
  -m Qwen3.5-9B-UD-Q4_K_XL.gguf -ngl 99 -c 34816 -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -t 4 \
  --loop-adapter qwen35-9b-loop-drgrpo-v2.gguf \
  --loop-passes 4 --loop-halt-thr 0.98 --loop-omega 0.15 \
  --loop-skip-thr-think 0.995 --loop-skip-thr-answer 0.85 \
  --pantheon qwen35-9b-pantheon-v2.gguf --pantheon-effort medium --temp 0 \
  --prompts prompts.jsonl --out out.jsonl
```

On `1920X + R9700`, this runs 9B Full-Kit at **`50–58 tok/s`** (`52.5 tok/s` aggregate) inside **`~5.7 GiB`** of model + sidecar weights (`+` full-precision `f16` KV cache).
