# Looped thinking 9B on one 8 GB card: the plan

The user 12-01: "Can we bolt it on a thinking 9B instead, and does it fit in 8Gb VRAM once done?" Source recipe:
blog.tiltastech.com "Looped Qwen3.8-27B" (Nov 27-29), repo github.com/jasontitus/loopedqwen (MIT). Architecture and
training port: [PORT.md](PORT.md). Results: [RESULTS.md](RESULTS.md). Dated record: [LOG.md](LOG.md).

## The recipe (27B)
- Frozen Qwen3.8-27B (qwen3_5: 64 layers, GatedDeltaNet x3 + gated attention every 4th, 1 MTP layer).
- Middle layers 24-39 run T = 1..4 passes a token. Before each pass a zero-init gated "workspace" entry (RMSNorm +
  SwiGLU, tanh gate); a cross-pass mixer (rank 128) blends pass p with the pre-loop state from layer 23; rank-16 LoRA on
  the core and on coda layers 40-51. 62.85M params. T=1 = the stock model, bit-exact.
- LoopCD (arXiv 2610.02185): before the exit layers, h = rms_match(m_T-1 + w (m_T-1 - m_T-2)), w 0.15 at T=3.
- MTP head recalibrated (looping moves the final hidden state).
- Training: SFT on synthetic latent tasks, coding traces, GSM8K CoT, KL to T=1 top-128 at every depth, a one-sided
  </think> stop guard; MTP 400 steps. Claims: thinking tokens -50..-90%, accuracy up at capped budgets. Their low-bit
  table is 18 questions: one question = 5.6 points.

## The 9B
- Base: **stock Qwen/Qwen3.5-9B** if the distill Q4 baseline confirms (the Qwen3.8 distill did not hold up: see
  RESULTS.md). Same qwen3_5 arch: 32 layers (full attention 3, 7, ..., 31; 24 GatedDeltaNet), d 4096, ffn 12288,
  vocab 248,320, 1 MTP layer (in the HF weights; Unsloth's GGUF drops it).
- Mapping: core = layers 12-19 (the 27B's 37.5-62.5% band; holds full attention 15 and 19), anchor = layer 11 output,
  coda LoRA 20-25. The 27B adapter does not transfer: ours is trained (in BF16, not on quantized weights).

## Fit on one RX 480 (8 GB, UD-Q4_K_XL; base measured at 25.5 tok/s as a sidecar)
| item | MiB |
|---|---|
| layer weights | 4,338 |
| output (lm_head) | 796 |
| token_embd | 546, stays on the host |
| adapter (~25M params, F16; no bf16 on the RX 480) | ~50-100 |
| MTP layer (Q8_0 / Q4_K) | ~260 / ~140 |
| KV f16 at T=3: 8 + 2x2 looped attention slots = 48 KiB a token | 16k: 768, 32k: 1,536 (q8_0: half) |
| DeltaNet states, 24 + 2x6 slots | ~75 |
| compute buffer (-ub 256-512) | ~400-600 |
| total, 16k f16 KV / 32k q8_0 KV | ~6.9 / ~6.9 GiB |

At T=5: 64 KiB a token, ~7.1 GiB at 32k q8_0. At T=9: 96 KiB, ~7.6 GiB at 16k. Fits throughout.

## Speed (decode is bandwidth bound)
Base reads ~5.1 GiB a token; each extra pass re-reads layers 12-19 (~1.08 GiB): T=3 ~18 tok/s, T=5 ~14, T=9 ~9.5
without MTP. The win has to come from fewer thinking tokens and an early exit keeping the average near 3 passes.

## Steps
1. Baselines on our eval (done for the distill and stock 3.5 Q4).
2. The PyTorch trainer (looper) on the 0.8B on the 4070 Ti: smoke tests, thinking traces, nudges, exits (in progress).
3. Download Qwen/Qwen3.5-9B BF16 to perseus; self-distil thinking traces with llama.cpp; train on an R9700 (check
   fla/Triton under ROCm on gfx1201 first).
4. Go/no-go: T=1 vs T=3/5 against a no-loop control on AIME/LCB before any engine work.
5. Engine: a qwen35 loop arch in the fork after inkling2_loop (per-pass KV / DeltaNet slots, the adapter, LoopCD,
   the exit); GGUF converter for the adapter + MTP. CympUser/llama.cpp-qwen-loop is a reference.
6. Measure on the RX 480: VRAM, tok/s, accuracy and thinking tokens at T=1..5.

## Depth and the early exit
- Up to 5 passes, the exit trained in: T sampled per step; the exit rule a step norm ||m_p - m_p-1|| / ||m_p|| under a
  threshold, or a small halting head. The every-depth loss (looper `--anytime`) trains each pass as a valid exit.
- Max depth is a load-time knob (cache slots for --loop-max). Go past 5 only if the curve still climbs: read the gain
  per pass by task length (a ratio near 1 on long tasks = depth still pays there).
- Skipped passes' cache slots: the 2 attention layers copy the exit pass's K/V; the DeltaNet states have no cheap copy
  (skip the token in those slots, and train with that behaviour).

## Nudging (the user 12-01)
- Readout: every pass is a possible exit and gets nudged, m_p + w (m_p - m_p-1) = LoopCD at a variable exit.
- Trajectory: the nudged state also starts the next pass = momentum / over-relaxation (fixed, a schedule such as 0.15
  as 1+2+4+8, or learned per pass).
- Per token: w = r / (1 - r) with r the observed step ratio (the geometric tail left), clamped (Aitken).
- With momentum the exit must read the un-nudged step norm.

## Doomloops (the user 12-01)
- Sensor: per-token pass step norms and exit depths; a loop may show as tokens settling at the first pass with the same
  trajectory each cycle, before an n-gram detector fires.
- Knob: more passes, a larger nudge, or a perturbed workspace re-entry (change the computation, not just sampling).
- Data: the baselines' cap hits (flagged by repetition in their tails), replayed under each nudge with a trained adapter.
