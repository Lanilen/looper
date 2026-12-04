# Looper Final Methodology & Pantheon / Multi-Model Handoff

Verified end-to-end on `Qwen3.5-9B` (`1920X + R9700`, BF16) and designed to transfer directly to `Qwen3.5-0.8B`, upcoming `Qwen 4 4B`, `pantheon` (`LooperBackend`), and the `llama.cpp` `qwen35loop` C++ port.

---

## 1. Core Architecture (Verified Recipe)

- **Backbone abstraction ([looper/backbones.py](file:///srv/work/src/looper/looper/backbones.py)):** Zero model-family hardcoding — `Qwen35Backbone` (hybrid GDN + FullAttn, M-RoPE) and `StandardCausalBackbone` (dense CausalLM / Qwen 4 template) share one `LoopedLM` (`LoopedQwen35`) interface.
- **Macro-block-aligned partitioning:** Core = middle 25% of layers aligned to `macro_block_size` (`[12, 20)` on 32L 9B = 2 full GDN+Attn blocks); `coda_lora_layers` aligned to whole macro-blocks (`4` on 32L 9B).
- **Rank scaling (`--scale-ranks`):** Scale `lora_rank` and `entry/mixer_rank` proportionally to `hidden_size / 5120` (`lora=12, entry=96, mix=96` on 9B → `17.80M` total params including `HaltingHead` + `SkipGateHead`).
- **Pass-invariant early-exit design (`--anytime --no-rem --halt-head --skip-gate`):**
  - Drop remaining-pass (`rem_*`) conditioning so pass `p` is bit-identical regardless of `T_max`.
  - Exact two-stage backward in [train.py](file:///srv/work/src/looper/looper/train.py) keeps only one coda autograd graph alive at a time (`max_diff = 7.45e-9` vs monolithic backward) + ROCm caching-allocator defragment guard (`>28–29 GiB` reserved) -> fits 9B at `L=4096, T=4` inside **`28.4–28.6 GiB`** on a single 32 GB R9700 with `expandable_segments` OFF.
  - `T_max = 4` is the empirical optimum: zero-shot `T=6` extrapolation stayed stable (`53.1%` on `MATH-500-32`) but spent `+1.03` extra passes (`4.05` vs `3.02`) for zero accuracy gain.

---

## 2. Training Methodology (Four Non-Negotiable Rules)

1. **Mixed Curriculum + Staged LoRA Freeze (Mandatory to Open Gates):**
   - Pure on-policy trace SFT fails to open 9B loop gates (`entry_rel_shift = 0.18%`) because base trace CE (`0.2117`) is already low and unfrozen LoRA absorbs the entire gradient.
   - **Verified Stage-1 recipe:** `60%` hard direct latent tasks (`v3+rg_chain`: `chain_sum`, `machine_v2`, `pointer`, `py_trace`) + `40%` benchmark-disjoint on-policy `<4K` traces + `25%` general KL retention (`lam_kl=0.10`, `lam_stop=0.50`), `--freeze-lora-steps 150`, `15:1` gate:LoRA LR (`3e-4` vs `2e-5`), balanced depth weights (`0.35 / 0.35 / 0.30`).
   - Result: **`lora_logit_share = 10.8%`** (**89.2% pure recurrence**), contractive `step_norms = [0.214, 0.044, 0.044]`, `+20.4 pp` pure recurrent jump on held-out latent tasks (`12.9% → 33.3%`).
2. **Name-Based No-Weight-Decay + Detached Monotone Hinge:**
   - Never use `p.ndim == 2` for weight decay (decays 2D `*_pass` / `pass_delta` gate tables); use `LoopedQwen35.is_no_weight_decay_key`.
   - Always detach `prev` in the `--anytime` monotone hinge (`ce_p - (1 - mono_rel) * prev.detach()`).
3. **Never Run Extra On-Policy SFT Polish After Stage 1 (The Static-CE Trap):**
   - Tightening KL (`0.10 → 0.12`, `ret_kl 0.0125 → 0.0048`) and raising `trace_frac` (`0.40 → 0.50`) lowered static teacher-forced 80-trace CE (`0.1925 → 0.1914`), **yet regressed live greedy Think accuracy by −6.2 pp on `GSM8K-48` (`75.0% → 68.8%`) and −9.3 pp on `MATH-500-32` (`53.1% → 43.8%`)** by pulling `</think>` length back toward stock's overthinking attractor (`2,954 → 3,449` think tokens).
   - **Rule:** Never select post-Stage-1 checkpoints by teacher-forced trace CE alone. After Stage 1, only **outcome-based RLVR** (verified answer + conciseness reward) should update recurrent/LoRA weights.
4. **Train `SkipGateHead` Strictly on a Frozen Stage-1 Champion (`--skip-only`):**
   - Freeze all Stage-1 weights (`--skip-only`) and train the Pass-0 `SkipGateHead` (`~0.53M` params on 9B) in ~18 minutes with **`coda_lora=True`** `T=1` oracle labels (matching decode's `coda_lora=True` fast-path so `</think>` never drifts to stock's doomloop attractor).
   - Preserves Stage-1 champion weights **100% bit-for-bit** while achieving **`0.8986` AUROC** on 130,564 held-out 9B trace tokens.

---

## 3. Empirical Settling-Depth Law & Inference Operating Points

### Gamma Settling-Depth Distribution (`evalsettle.py`, `130,564` 9B trace tokens)
- **`discretized_gamma` wins by BIC on 5/5 strata** (`all`, `in_think`, `post_think`, `high_entropy`, `low_entropy`), beating `geometric` by **−2,186 BIC** overall and **−8,331 BIC** on high-entropy decision tokens (`H >= 1.0`, crisp interior mode at `T=2`: `61.6–62.7%`; low-entropy boilerplate `83.6–84.0%` settled at `T=1`).

### Key Inference Findings (Greedy `temp=0`, Zero Sampling Noise)
- **Matched Control Proof (`ctrl_T1L_mixed`):** Trained on the exact same 60/40 data with identical LoRA capacity, 5× higher LoRA LR, and *lower* static trace CE (`0.1893`), yet scored **+0.0 pp over stock** on both `GSM8K-48` (`60.4%`) and `MATH-500-32` (`40.6%`). The entire **+12.5 to +14.6 pp** gain is causal from recurrence + `HaltingHead` + `LoopCD`.
- **Why `HaltingHead (0.98) + LoopCD (ω=0.15)` strictly dominates fixed `T=4 + ω=0.15`:**
  - Early-settled tokens exit at `T=2` and receive LoopCD on the large, clean `m_1 − m_0` step (`0.214`) instead of over-iterating passes 3–4 into residual drift (`0.044`), while hard tokens (`H >= 1.0`) continue to `T=3/4`.
  - Zeroing `ω` at `T=2` (`0, 0.05, 0.15`) dropped `GSM8K-48` from `75.0% → 60.4%`, proving the exit-depth LoopCD nudge at `T=2` is essential.
  - Note threshold calibration: because `98.0%` of 9B tokens settle by `T=2` at `ε=0.05`, uncalibrated `halt_thr=0.50` exits 100% of tokens at `T=2`; calibrated `halt_thr=0.98` yields adaptive `2.84–3.04` passes scaling automatically with difficulty.
- **Two Verified Production Operating Points (Single Checkpoint: `stage1_champion_skip/adapter-200.safetensors`):**
  1. **Quality Mode (`--T 4 --halt-thr 0.98 --omega 0.15`, `skip=off`):**
     - `GSM8K-48`: **`75.0%` (+14.6 pp)** | `2.84` passes (−29% vs `T4`) | `19` cut (vs `24`)
     - `MATH-500-32`: **`53.1%` (+12.5 pp)** | `3.02` passes (−25% vs `T4`) | `17` cut (vs `24`) | `−15.0%` think tokens
  2. **Fast / Balanced Mode (`--T 4 --skip-thr 0.70 --skip-thr-think 0.95 --halt-thr 0.98 --omega 0.15`):**
     - `MATH-500-32`: **`50.0%` (+9.4 pp, matches fixed `T=4 + ω=0.15`)** | **`2.31` passes (−42% vs `T4`, `49.8%` `T=1` skips!)** | `20` cut (vs `24`)

---

## 4. Pantheon & `llama.cpp` Integration Checklist

1. **Add `<think>`-gated LoopCD (`omega=0.15`) to `pantheon/backends/looper.py`:** Currently missing in `LooperBackend`; apply `loopcd(ms[exit_p], ms[exit_p - 1], omega)` strictly inside `<think>` at the `early_exited_p` / final readout (never during prefill or post-`</think>`). Worth **+8 to +12 pp** on 9B.
2. **Use `sync_pass_caches()` + `coda_lora=True` on `T=1` skip & early-exit `break`:** Reference implementation verified in [looper/generate.py](file:///srv/work/src/looper/looper/generate.py) (`B == 1` early-exit `break` + exact KV slice append + in-place GDN state copy).
3. **Micro-to-Macro Synergy:** Feed `HaltingHead` `p_halt`, `SkipGateHead` `p_skip`, and pass `step_norm` directly into Pantheon/Athena supervisors (already proven to lift `AthenaDone` AUROC from `0.906 → 0.997` on 0.8B).
4. **8 GB RX 480 `llama.cpp` Port Target:** `T_max = 4` (3 extra core passes over 8 layers, `coda_lora=4`, `lora_rank=12`, `entry/mix=96`, plus tiny `HaltingHead` + `SkipGateHead` FP16 heads) at `~2.3–2.9` mean passes with Q4_K_XL base weights (~5.8 GB) leaves ~2 GB VRAM for 4-pass KV/GDN caches.
