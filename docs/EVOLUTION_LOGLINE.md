# Evolution Logline & Clean Negatives (Prototype #1 → Final)

This is the complete chronological record of how `looper` evolved from its first prototype to the final `92.25%` (`Q4_K_XL`) 9B Full-Kit system — including **every dead end, failed hypothesis, and clean negative** alongside what replaced it.

> **Why clean negatives are first-class here:** Half the breakthroughs in this project came directly from catching an illusion, proving a failure mode quantitatively, and fixing the root cause structurally instead of tuning around it.

---

## Part 1 — Chronological Milestone Logline

### Phase 0: Initial PyTorch Port & 0.8B Prototypes (2026-12-01 → 2026-12-02)
- **What we built:** Ported `jasontitus/loopedqwen` (`WorkspaceEntry`, `Mixer`, per-pass `LoRALinear`, `coda_lora`, `LoopCD`) to PyTorch on `Qwen3.5-0.8B` (`14600KF + RTX 4070 Ti`, then `1920X + R9700`).
- **What happened:** Early runs appeared to jump massively over stock (`4.4% → 41.3%` on Reasoning Gym direct; `14% → 37%` on synthetic thinking), **yet the matched 1-pass LoRA control tied or beat the loop on every single run** (`42.5%` vs `41.3%`; `42.0%` vs `37.3%`).
- **The Dec 2 Hard Stop & Forensic Audit ([REVIEW_2026-12-02.md](REVIEW_2026-12-02.md)):** Weight and logit decomposition proved **none of the 5 early loop adapters ever learned to loop** — unscaled 27B LoRA ranks (`r=16`) let 1-pass LoRA hijack **83–95% of all logit movement** while `WorkspaceEntry` gates stayed shut (`|g_state| = 0.003–0.006`, injecting only `1.1–2.7%` of `m_{p-1}`), and the apparent jumps over stock were format mismatch, 0-hop `path` shortcuts (`63.8%`), and 14-epoch trace memorization.

### Phase 1: Breaking the LoRA Hijack & Proving True Recurrence (2026-12-02 → 2026-12-03, `f2186a3`..`4e2b088`)
- **Changes landed:**
  - `--scale-ranks` (`r=4, mix=32` on 0.8B; `r=12, mix=96` on 9B) + macro-block-aligned `coda_lora`.
  - Name-based no-weight-decay (`is_no_weight_decay_key`) so 2D `*_pass` / `pass_delta` tables stop decaying to zero.
  - Staged LoRA freeze (`--freeze-lora-steps 150`) + `15:1` gate:LoRA LR ratio + `lora_logit_share` telemetry.
  - Detached monotone hinge (`prev.detach()`), `--no-rem` pass invariance, and learned `HaltingHead`.
  - Shortcut-free bare-answer synthetic tasks (`v2`/`v3`: `pointer`, `machine_v2`, `py_trace`, `rg_chain`).
- **Result (0.8B mechanical proof):** `lora_logit_share` dropped **`95.3% → 14.7%`** (pure zero-LoRA loop jumped `4.8% → 16.0%`), and the looped adapter **beat the converged 1-pass control** (`+5.5` to `+8.5 pp` on `chain_sum`, up to `+17 pp` on 7–10 term chains). With `--anytime --no-rem`, fixed-$T$ and single-trajectory early exit matched to 4 decimal places, and `HaltingHead` scaled exit depth monotonically with chain length (`4 → 2.17`, `10 → 3.03` passes) with zero difficulty supervision.

### Phase 2: Scaling to `Qwen3.5-9B`, Gamma Settling Law & Matched-Control Proof (2026-12-03 → 2026-12-05)
- **Decontaminated 9B self-distillation (`looper.prep9b` + `looper.distill9b`):** Built `pool9b.jsonl` (`5,737` prompts, `0` 13-gram/entry-point overlaps across 11 eval suites) and self-distilled `1,913` verified `<4K` 9B thinking traces (`traces9b.jsonl`).
- **Exact two-stage backward (`28.4 GiB` peak VRAM):** Enabled 9B BF16 Stage-1 training at `L=4096, T=4` on a single 32 GB R9700 (`expandable_segments` OFF).
- **Mixed Curriculum (`60%` direct latent + `40%` traces) + Staged Freeze (`stage1_mixed_staged_ee`):**
  - `lora_logit_share = 10.8%` (**89.2% pure recurrence**), contractive step norms `[0.214, 0.044, 0.044]`.
  - **Matched-control causal proof:** Data-matched 1-pass `ctrl_T1L_mixed` (lower static CE `0.1893`) scored **`+0.0 pp`** over stock on both `GSM8K-48` (`60.4%`) and `MATH-500-32` (`40.6%`), while Stage-1 Looper jumped **`+14.6 pp` on `GSM8K-48` (`75.0%`)**, **`+12.5 pp` on `MATH-500-32` (`53.1%`)**, and **`+9.4 pp` on `MMLU-Pro-32` (`59.4%`)** (`+9.1 pp` greedy / `+16.2 pp` HF-card 4-canary macro).
- **Empirical Gamma Settling-Depth Law (`evalsettle.py`, `130,564` tokens):** Proved token settling follows a **Discretized Gamma** distribution (`−2,186 BIC` overall, **`−8,331 BIC`** on high-entropy decision tokens with sharp `T=2` mode `61.6%`; `84.0%` of low-entropy tokens settled at `T=1`). Unlocked Pass-0 `SkipGateHead` (`AUROC = 0.8986`) + `HaltingHead (0.98)` + exit-depth `<think>`-gated `LoopCD (ω=0.15)`.

### Phase 3: Single Committed GDN State (`--shared-gdn`) + Easy-Token Skip-Dropout + Dr.GRPO v2 (2026-12-06 → 2026-12-07)
- **Single Committed GDN State (`6c9f613`):** Replaced 4 separate per-pass GDN state streams with one canonical committed GDN state (`4×` smaller GDN cache, bit-exact `B=1` vs. batched parity).
- **Easy-Token-Only Skip-Dropout (`1fdd554`):** Restricted parallel skip-dropout strictly to `CE_0 < 0.25` tokens (excluding `</think>`), fixing v1's blind skip-dropout regression and achieving **`−23.0%` real `B=1` wall-clock speedup** while beating `SkipGate OFF` by `+1.3 pp` macro (`skip_thr_think=0.99`).
- **9B Dr.GRPO v2 (`e37682c`, 40 steps, `MATH L1–3`, `24.46 GiB` peak VRAM) + frozen `--skip-only` re-fit (`18 min`):** Lifted Stage-1 v2 `GSM8K-48` (`64.6% → 70.8%`, `75.0%` on true `B=1`), `MATH-32` (`50.0% → 56.2%`), and `HumanEvalFix-32` (`78.1% → 84.4%` with `SkipGate`), `SkipGateHead AUROC = 0.8897`.

### Phase 4: 9B Full-Kit + Pantheon v2 + `llama.cpp` Speedup & 32K Final-400 Benchmark (2026-12-07 → 2026-12-09)
- **9B Pantheon v2 (`Olympus + Dodekatheon + Delphi`, `35 MiB` GGUF v3) + Loop (`68 MiB` disk / `34 MiB` FP16 VRAM):** Exact BF16 ↔ `Q4_K_XL` parity verified item-for-item on `GSM8K-32` (`26/32 = 81.2%`, `24` Delphi closures).
- **`llama.cpp` optimization (`llama-loop-9b-fast` → `llama-loop-9b-v2`, `22.8 → 52.5 tok/s`):** `2.3×` over baseline `llama.cpp` and `8.2×` over PyTorch BF16 (on-GPU GDN snapshot + boundary pool, 9-op batched `mul_mat`, AVX2+F16C L3-resident Pantheon + 4-thread CCX OpenMP, FP16 loop weights, skip outside `<think>`, direct greedy argmax).
- **Uncapped 32K 4-Domain 9B Full-Kit:** `GSM8K-32 96.9%`, `MATH-32 100.0%`, `HumanEvalFix-32 81.2%`, `MMLU-Pro-32 75.0%` (`88.3%` macro, `+14.9 pp` over 2K–4K cap); `LongBench-v2 128K short-32` jumped `3.1% → 53.1%`.
- **Controlled 400-Problem Reserved Benchmark (`Q4_K_XL`, 32K, `100 × 4`):** **Full-Kit v2 (`92.25%`, `369/400`) beat HF-recommended Stock Baseline (`91.25%`, `365/400`) on accuracy (`+1.0 pp` macro, `+6.0 pp` `MBPP+`), token efficiency (`−45.0%` tokens, `+41.25 pp` at `<=2K`, `+27.50 pp` at `<=4K`), AND total wall-clock time (`409.9m` vs `482.8m`, `−15.1%` faster than stock!).**
- **In progress (Pantheon v2.1):** Synced 0.8B's Code-Aware Structural BoundaryStack v2 + Deferred Code-Block Splice + 2+ Rewind Heat Gradient (`4b76cd682`), re-harvested `artemis` (`88` code-struct incl. decontaminated docstring/bare-stub/assert-TDD), `hephaestus` (`64` Nemotron Code code-struct), `apollo` (`70` math), and `3,600` augmented 12-domain router anchors (zero HumanEval, zero MBPP+).

---

## Part 2 — Clean Negatives & Rejected Ideas (What Didn't Work and Why)

| # | Attempted Idea | Methodology & Observed Result | Root Cause | Disposition / Replacement |
|---|---|---|---|---|
| **1** | **Unscaled 27B LoRA ranks (`r=16`) + `p.ndim==2` weight decay on 0.8B** | All 5 early loop runs tied/lost to 1-pass control; `lora_logit_share = 83–95%`, `entry_rel_shift = 1.1–2.7%`. | Oversized LoRA absorbed all gradient while `ndim==2` WD decayed 2D `*_pass` gate tables to zero. | **Rejected.** Replaced with `--scale-ranks`, name-based no-WD, 150-step LoRA freeze, `15:1` LR ratio (`lora_logit_share → 10.8%`). |
| **2** | **0.8B Self-Distillation on GSM8K/MATH** | Stock `Qwen3.5-0.8B` solved only **`29/3,000` (`0.97%`)** at 4K cap (99% `<think>` doomloops). | Base 0.8B cannot reliably close `<think>` on competition math; self-distillation yields empty/skewed traces. | **Rejected on 0.8B.** 0.8B Looper switched to curated `<2K` multi-domain traces (`loop_train_traces.jsonl`); self-distillation kept for 9B (`1,913` traces). |
| **3** | **Pure On-Policy Trace SFT on 9B (no direct latent tasks)** | `entry_rel_shift` stayed at **`0.18%`** — gates never opened. | Stock 9B already has low CE (`0.2117`) on its own CoT traces; no pressure to use latent recurrence. | **Rejected.** Replaced with 60/40 Mixed Curriculum (`v3+rg_chain` direct latent + traces) + 150-step LoRA freeze. |
| **4** | **`Qwen3.8-9B` Distill as Base Model** | At matched Q4: AIME **`52.5%` vs `60.8%` (−8.3 pp)**; LiveCodeBench **`40.6%` vs `52.6%` (−12.0 pp)** with **`31` vs `11` doomloops** (`0` right). | Distill under-thinks code and collapses into repetition loops more often than stock 3.5. | **Rejected & deleted.** Locked frozen stock `Qwen/Qwen3.5-9B`. |
| **5** | **Stage-2 On-Policy SFT Polish ("The Static-CE Trap")** | Lowered static 80-trace CE (`0.1925 → 0.1914`), yet **regressed live GSM8K-48 `75.0% → 68.8%` (−6.2 pp)** and **MATH-32 `53.1% → 43.8%` (−9.3 pp)**. | Tighter teacher-forced SFT/KL pulled `</think>` length back toward stock's overthinking attractor (`2,954 → 3,449` tok). | **Rejected.** Hard rule: never select post-Stage-1 checkpoints by static CE; use outcome-based **Dr.GRPO v2** only. |
| **6** | **Learned Momentum (`--momentum`), Doubling Momentum & Aitken Readout** | Learned `mom` stayed near `~0.007`; `dbl_w` (`68.8%` GSM / `50.0%` MATH) trailed `HaltingHead + LoopCD` (`75.0%` / `53.1%`) while paying full `4.00` passes. | Fixed over-relaxation applies blindly to already-settled passes and cannot skip or exit cleanly. | **Rejected.** Replaced by `HaltingHead (0.98)` + `<think>`-gated `LoopCD (ω=0.15)`. |
| **7** | **Zero-Shot `T=6` Extrapolation & Zeroing `LoopCD` at `T=2`** | `T=6` stayed stable (`53.1%` MATH-32) but spent `+1.03` extra passes (`4.05` vs `3.02`) for **`+0.0 pp`** gain. Zeroing `ω` at `T=2` dropped GSM8K **`75.0% → 60.4%` (−14.6 pp)**. | Passes 5–6 sit deep in contractive noise (`step_norm ≈ 0.04`); meanwhile the clean `T=2` exit step (`0.214`) carries the high-SNR LoopCD gain. | **Rejected.** Locked `T_max = 4` with `ω = 0.15` active on all `p >= 1` exits inside `<think>`. |
| **8** | **4× Separate Per-Pass GDN Caches at `B=1` + Blind Random Skip-Dropout (v1)** | Separate GDN caches broke `B=1` `T=1` skipping; v1 blind skip-dropout (`75% × 50%` over all tokens) dropped 4-domain macro **`68.0% → 58.6%` (−9.4 pp)** and `HumanEvalFix` **`−15.6 pp`**. | Dropping hard math/code/`</think>` tokens during training degraded recurrent core quality. | **Rejected.** Replaced by `--shared-gdn` + **Easy-Token-Only Skip-Dropout (v2, `CE_0 < 0.25`, `</think>` excluded)** (`−23%` true `B=1` wall time). |
| **9** | **`SkipGate` Raw `rel_shift` State-Drift Filter (`--skip-max-rel-shift 0.12`)** | Dropped `SkipGateHead AUROC` `0.8945 → 0.8615`, `GSM8K-48` **`66.7% → 60.4%` (−6.3 pp)**, `MMLU-Pro-32` **`56.2% → 53.1%` (−3.1 pp)**. | `rel_shift` is nearly identical between settled (`0.0893`) and unsettled (`0.0894`) tokens — filtering by it injected label noise. | **Rejected.** Kept pure logit-only supervision + tight `<think>` threshold calibration (`skip_thr_think=0.995`). |
| **10** | **RADV `transfer_queue` Env Flag & Bug-Fix Keyword Label Leakage** | `RADV_PERFTEST=transfer_queue` **slowed** R9700 `llama.cpp` decode by **`+0.35 ms/tok`** (cross-queue sync on GPU→GPU GDN copies). Bug-fix prompts in Pantheon harvest triggered **131 false-positive `strict` labels in 8 traces** (`strict > all_bt`) via `\bbug\b` in `CONTRADICTION_PATTERNS`. | Cross-queue semaphore overhead on Vulkan copies; literal word `"bug"` in prompt reasoning matched self-contradiction regex. | **Rejected.** Omitted `transfer_queue` on R9700; kept bug-fix prompts strictly in prefill-only `router_anchors_aug.pt` (zero lexical labels). |
