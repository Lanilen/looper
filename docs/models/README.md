# Per-Model Looper Specifications

Every model family and scale has its own entry below documenting exact **data sources, architecture splits, training hyperparameters, VRAM budgets, and inference operating points**.

## Side-by-Side Comparison (`Qwen3.5-9B` vs. `Qwen3.5-0.8B` vs. `Qwen 4 4B`)

| Dimension | [`Qwen3.5-9B`](qwen35-9b.md) | [`Qwen3.5-0.8B`](qwen35-08b.md) | [`Qwen 4 4B` (Template)](qwen4-4b.md) |
|---|---|---|---|
| **Backbone** | Hybrid GDN + FullAttn (32L, `d=4096`) | Hybrid GDN + FullAttn (24L, `d=1024`) | Dense CausalLM (`StandardCausalBackbone`) |
| **Core / Coda Split** | `[12, 20)` / `coda_lora=4` | `[8, 16)` / `coda_lora=4` | Middle 25% / ~half coda (`for_model`) |
| **Adapter Ranks (`lora/entry/mix`)** | `12 / 96 / 96` (**17.80M**, `0.19%`) | `4 / 64 / 64` (**2.62M**, `0.33%`) | Scaled via `--scale-ranks` (`~0.20%`) |
| **Stage-1 Trace Data** | **Self-distilled** on-policy (`traces9b.jsonl`, `1,913` `<4K` traces from `pool9b.jsonl`) | **Curated** multi-domain (`loop_train_traces.jsonl`, `11,604` `<2K` traces — 0.8B couldn't self-distill) | Self-distilled from `pool9b.jsonl` |
| **Stage-1 Mix (`latent / traces / ret`)** | `60%` `v3+rg_chain` / `40%` traces / `25%` KL ret | `45%` `v3+rg_chain` / `55%` traces / `20%` KL ret | `60%` `v3+rg_chain` / `40%` traces / `25%` KL ret |
| **Stage-1 Skip-Dropout (`--shared-gdn`)** | **Easy-token-only** (`ce<0.25`, `frac=0.40`, `max=0.35`, excl. `</think>`) | Uniform (`max=0.50`) | Easy-token-only (`ce<0.25`, `frac=0.40`, `max=0.35`) |
| **Stage-1 Steps / Max Len** | `600` (`batch 1×8`), `L=4096`, `lam_stop=0.50` | `1,200` (`batch 2×8`), `L=2048`, `lam_stop=0.0` | `800` (`batch 2×4`), `L=4096`, `lam_stop=0.50` |
| **Stage-2 Dr.GRPO v2 RLVR** | `hendrycks_math` **L1–3**, `40` steps, `max_new=3072`, `norm_len=1024`, `lr=2e-5` | `hendrycks_math` **L1–4**, `60` steps, `max_new=2048`, `norm_len=512`, `lr=3e-5` | `hendrycks_math` L1–3, `40–60` steps |
| **Post-RLVR `SkipGate` Re-Fit** | **Yes** (200 steps `--skip-only`, 15 min) | Kept frozen from Stage 1 | Recommended (`--skip-only`) |
| **Inference Operating Point** | `T=4`, **`halt=0.98`**, **`ω=0.15`**, `skip_think=0.995`, `skip_ans=0.85` | `T=4`, **`halt=0.92`**, **`ω=0.0`**, `skip_think=0.95`, `skip_ans=0.95` | Calibrate via `evalsettle` + sweep `ω ∈ {0, 0.10, 0.15}` |
| **Loop Sidecar Size (GGUF v3)** | `67.93 MiB` disk / `34 MiB` FP16 VRAM | `10.00 MiB` disk | `~25–35 MiB` disk |
| **Pantheon Sidecar (GGUF v3)** | `v2.2`: `34.26 MiB` (`768 GDNHeadGates`, `97.9%` router) | `v2.1`: `10.69 MiB` (`288 GDNHeadGates`, `92.3%` router) | Pure-KV (`gdn_dim=0`) |
| **Production Base Quant** | `BF16` (official evals) / `Q4_K_XL` (`5.6 GiB`, `52.5 tok/s`) | `BF16` (`1.6 GiB`, `145–155 fwd/s` on 4070 Ti) | `Q6_K` / `Q8_0` (~4–5 GiB, 8 GB GPU target) |

---

## Key Takeaway on Why 0.8B and 9B Differed

1. **Trace source:** 9B is strong enough to self-distill its own verified `<4K` reasoning traces (`traces9b.jsonl`) directly from `pool9b.jsonl`. Stock 0.8B solved only `0.97%` of `GSM8K+MATH` under a 4K cap, so 0.8B required external curated `<2K` traces (`loop_train_traces.jsonl`).
2. **Skip-dropout selectivity:** 9B's harder math/code trajectories regressed under blind uniform skip-dropout (`v1`, `−9.4 pp`), motivating **easy-token-only skip-dropout (`ce < 0.25`, `</think>` excluded)** (`v2`).
3. **LoopCD (`ω`):** 9B gains **+8 to +12 pp** from `<think>`-gated exit-depth `LoopCD (ω=0.15)`; 0.8B performs best with `ω=0.0`.
4. **Threshold calibration:** 9B settles more sharply (`98%` by `T=2` at `ε=0.05`), requiring tighter `halt_thr=0.98` and `skip_thr_think=0.995` vs. 0.8B's `0.92` / `0.95`.
5. **Scale & routing behavior (reciprocal contrast across all 9 official BF16 leaderboards):** On `0.8B`, Bicameral acts as a collapse-rescue layer (`+25.75 pp` macro, `-73%` KV, bounded by the `0.8B` capacity ceiling at `AIME 0%` and `8K–16K` caps, with disjoint single-god wins on mixed logic+code benchmarks). On `9B`, Bicameral acts as a precision and budget-compression layer (`-45%` tokens, `+41.25 pp` at `<=2K`, `60.0%` `AIME`, `85.98%` `HumanEval+`, `92.68%` `HumanEvalFix`, `49.14%` `LiveCodeBench v6` with `100%` Easy), where the stronger backbone carries pre-code planning solo under single-god `artemis`/`hephaestus` routing.
