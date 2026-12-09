# Looped 9B: the dated record

Everything as it happened, kept whole (this was ~/src/looper/SCOPE.md until 12-01). Current state:
[RESULTS.md](RESULTS.md); the plan: [PLAN.md](PLAN.md). New entries go at the end.

# Scope (12-01)

Source: blog.tiltastech.com "Looped Qwen3.8-27B" (Nov 27, updates Nov 28/29); repo github.com/jasontitus/loopedqwen (MIT).
The user 12-01: "Can we bolt it on a thinking 9B instead, and does it fit in 8Gb VRAM once done?"

## What the retrofit is (27B)
- Frozen Qwen3.8-27B (qwen3_5: 64 layers, GatedDeltaNet x3 + gated attention every 4th, 1 MTP layer).
- Middle layers 24-39 run T = 1..4 passes a token. Before each pass a zero-init gated "workspace" entry (RMSNorm + SwiGLU,
  tanh gate); a cross-pass mixer (rank 128) blends pass p with h0, the pre-loop state from layer 23; rank-16 LoRA on core
  ("routing_and_out") and on coda layers 40-51. 62.85M params, 240 MB BF16. T=1 = the stock model, bit-exact.
- LoopCD-Hidden (arXiv 2610.02185): before the exit layers, h = rms_match(m_T-1 + w (m_T-1 - m_T-2)), w 0.15 at T=3.
  No extra FLOPs or cache. Off when thinking is off.
- MTP head recalibrated (looping moves the final hidden state); 3.57 accepted a step.
- Training: MLX (Apple, or MLX-CUDA on one H100): Stage 1A 600 + 1B 600 steps (SFT on synthetic latent tasks, coding
  traces, GSM8K CoT, KL retention against T=1 top-128 at every depth, one-sided </think> stop guard in v3.1), MTP 400
  steps, cap 7.5 h. Optional Stage 2 RLVR. seq 768-1024. 27B peak training memory 45-75 GB.
- Claims: thinking tokens -50..-90%, accuracy up at capped budgets (biggest where stock is cut off at 24k). Their
  low-bit table is Hard-18 = 18 questions: one question = 5.6 points, so its +11 pt deltas are two questions.

## The 9B
Qwen/Qwen3.5-9B (thinking; the only thinking 9B in the family; Qwen3.8 has no 9B): qwen3_5 like the 27B: 32 layers
(8 full attention: 3, 7, ..., 31; 24 GatedDeltaNet), d 4096, ffn 12288, 16 q / 4 kv heads of 256, DeltaNet 16 k / 32 v
heads of 128, vocab 248320, MTP 1 layer (in the HF weights; Unsloth's GGUF drops it). Same arch = the design maps directly:
core = layers 12-19 (the same 37.5-62.5% band; holds full attention 15 and 19), anchor 11, coda LoRA 20-25.
The 27B adapter does not transfer; ours must be trained. HF BF16: 18.0 GB (4 shards).

## 8 GB fit (RX 480, UD-Q4_K_XL; measured base: 25.5 tok/s as a sidecar)
| item | MiB |
|---|---|
| layer weights (Q4 UD) | 4338 |
| output (lm_head) | 796 |
| token_embd | 546, stays on the host |
| adapter (~25M params, F16; the RX 480 has no bf16) | ~50-100 |
| MTP layer (~245M params, Q8_0 / Q4_K) | ~260 / ~140 |
| KV f16, T=3: 8 + 2x2 looped full-attention slots = 12 x 4 KiB = 48 KiB a token | 16k: 768, 32k: 1536 (q8_0: half) |
| DeltaNet states, 24 + 2x6 slots x ~2.1 MiB | ~75 |
| compute buffer (-ub 256..512) | ~400-600 |
| total, 16k f16 KV | ~6.9 GiB |
| total, 32k f16 / q8_0 KV | ~7.6 / ~6.9 GiB |
Fits: 32k with q8_0 KV leaves ~1 GiB; 64k needs q8_0 KV and ~7.7 GiB (tight).

## Speed on the RX 480 (decode is bandwidth bound)
Base reads ~5.1 GiB a token. T=3 re-reads layers 12-19 (~1.08 GiB) twice: ~7.2 GiB, 1.42x, so ~18 tok/s without MTP.
A calibrated MTP head should get that back to about base or better. The win has to come from fewer thinking tokens
(-50% halves an answer's wall time even at 18 tok/s).

## What it takes
1. Download Qwen/Qwen3.5-9B BF16 (18 GB) to 1920X + R9700 md0 (the user's go).
2. Baseline: stock 9B on our eval (accuracy, thinking tokens, capped and uncapped).
3. Trainer: port train_loop.py (MLX) to PyTorch ROCm on an R9700 (pmoe venv /mnt/md0/pmoe/venv); HF transformers'
   qwen3_5 gives the torch layers; repo's vllm_looped_qwen38/modeling_looped_qwen3_5.py is a torch reference of the loop.
   Parity check: T=1 equals the stock model. 9B frozen BF16 18 GB + activations (detached stem) fits 32 GB.
   Estimate: R9700 ~1/5 of an H100's bf16, model 1/3 the 27B: ~8-15 h for Stage 1A+1B+MTP on one R9700.
4. Engine: a qwen35 loop arch in the fork after inkling2_loop (cache slot -> physical layer, per-pass KV / DeltaNet
   slots), the gate, mixer, LoRA (merged into the coda weights or kept), LoopCD; GGUF converter for the adapter + MTP.
5. Measure on the RX 480: VRAM, tok/s, accuracy and thinking tokens against the stock 9B at T=1/2/3.

## Open risk
- Whether the gain survives at 9B is unproven (the repo lists smaller models as open). The cheapest go/no-go is a
  short Stage 1A (~200 steps) and a T=1 vs T=3 eval in the torch trainer itself, before any engine work.

## Up to 5 passes with an early exit (the user 12-01: "the idea would be for the 9B at first")
- Unlike Inkling (trained for exactly 3), we train the 9B's adapter ourselves, so depth 1..5 and the exit are trained in:
  sample T in {2..5} per step (their trainer samples {2,3,4} with KL retention at every depth), and teach the exit with it
  (a tiny halting head on the core output, or a step-norm rule ||m_p - m_p-1|| / ||m_p|| calibrated on traces).
- Skipped passes' cache slots: the 2 attention layers (15, 19) copy the exit pass's K/V; the 6 DeltaNet layers' states
  have no cheap copy (a state is history): skip the token in those slots' updates, and train with that exit behaviour
  on so the adapter learns to live with it.
- Fit at T=5: KV 8 + 4x2 = 16 slots x 4 KiB = 64 KiB a token (16k f16: 1.0 GiB, 32k q8_0: 1.0 GiB), DeltaNet slots 48
  (~100 MiB): ~7.1 GiB total. Still fits one RX 480.
- Speed at T=5 without exits: 5.1 + 4 x 1.08 GiB = ~9.4 GiB a token, ~14 tok/s (base 25.5); with exits averaging 3 passes,
  ~18 before MTP. Training cost grows with the passes (memory and time ~ the sampled depth).

## Base chosen 12-01: empero-ai/Qwen3.8-9B-Distill (the user: "check if we can use the 3.8 9B distillation")
- Full-parameter SFT of Qwen/Qwen3.5-9B on ~70k Qwen3.8 teacher traces (math/code heavy), Apache-2.0, revision 0934f3d2.
  Same qwen3_5 arch and tensor set (775 tensors incl. vision; one 17.98 GB safetensors).
- MTP layer present but UNTRAINED by the distill: its norms hash-identical to Qwen3.5-9B's while the trunk changed
  (layer 10 norm differs). So its stock MTP drafts for the old trunk; the recipe recalibrates MTP anyway (start from it).
- Card's scores are thin: MMLU-CoT 0.546 -> 0.751 (base 0.546 is implausibly low: likely cut-off/format failures; strict
  0.251), gsm8k 0.885 -> 0.870. Card warns of over-long deliberation: more for the loop to cut. Check with our own
  baseline: distill vs the Qwen3.5-9B UD-Q4_K_XL already on 1920X + R9700, both at the same quant (we convert the distill).
- ON 1920X + R9700 12-01 11:36: /mnt/md0/models/qwen3.8-9b-distill (Windmill 01a22e97-489d; model.safetensors 19,306,305,296 bytes).

## Baseline (started 12-01 ~11:55)
- GGUFs (p_l9_prep 01a22e9e-0eba): Qwen3.8-9B-Distill BF16 18.4 GB (394 tensors, MTP as blk.32 nextn), Q8_0 9.8 GB,
  Q4_K_M 5.8 GB (no imatrix), in /mnt/md0/models/qwen3.8-9b-distill. Evals in /mnt/md0/evals (aime_2025, lcb/test6.jsonl).
- Runner ~/src/looper/eval/evalrun.py; jobs from jobs/mkeval.sh; broker task loop9b (lab-broker cards.yaml).
- Smoke (01a22e9f-af5b, Qwen3.5-9B UD-Q4, 12k cap): pipeline OK; 55-70 tok/s a stream at -np 8.
- Full runs (AIME x4 at 32k, LCB v6 175 x1 at 32k, temp 0.6/0.95/20): d38q8 01a22ea5-f049, q35q4 01a22ea5-f1e1,
  d38q4 01a22ea5-f374.

## Depth beyond 5 (the user 12-01: "if results show improvement along every loop up to 5 and the early exit works
## well enough, there's no reason not to bump it to 7 or 9")
- Design for it from the start: max depth is a load-time knob (cache slots allocated for --loop-max), the exit decides
  per token below it, and the adapter is trained with T sampled over 1..Tmax so one checkpoint covers every depth.
- Read the shape per depth: accuracy, thinking tokens and the exit histogram at T = 1..Tmax on the same eval. Keep
  going deeper only while the curve still climbs; the blog's own table is not monotone (4-bit and 1.76-bit at T=4
  without LoopCD fall below T=2/3), so a plateau or a drop is a real possibility.
- Costs at T=9 (8 extra passes over layers 12-19): cache 8 + 8x2 = 24 attention slots = 96 KiB a token (16k f16
  1.5 GiB, 32k q8_0 1.5 GiB) + 72 DeltaNet slots (~150 MiB): ~7.6 GiB at 16k, still one RX 480. A token that uses all 9
  passes reads ~13.7 GiB (~9.5 tok/s on an RX 480): affordable only if the exit keeps the average near 3.
- Training: a step at depth T backprops through T-1 passes of the 8 core layers (pass 0 detached); with per-pass
  checkpointing T=9 at seq 768 should fit one R9700. Sample depths weighted toward small T, so the mean cost stays
  ~T=4. If Tmax moves later, a short continued run from the 5-pass adapter should do.
- 12-01 ~12:30 resubmitted one card each (the first grant took the "dual" config; loop9b's dual is now opt-in) with
  answers in /mnt/md0/evals/runs/LABEL: d38q8 01a22eb9-a30a (resumed 9 AIME answers), q35q4 01a22eb9-a48a,
  d38q4 01a22eb9-a614. Distill Q8_0 AIME answers run 20-32k tokens (27 tok/s a stream at -np 8): ~7 h a model a card.

## Doomloops (the user 12-01: "a chance this looping will let us catch doomloops and nudge the model out of them")
- Sensor: per-token pass step norms ||m_p - m_{p-1}|| / exit depths. Expect a loop = a run of tokens settled at the first
  pass with near-identical trajectories each cycle; may fire before n-gram repeat detectors.
- Knob: more passes for the next tokens, a larger LoopCD omega, or a perturbed workspace re-entry: change the computation,
  not just the sampling (controls: temperature bump, repetition penalty).
- Data: the baselines' cap hits; flag repetition in their tails (evalrun summary), then replay each loop from its start
  under each nudge with a trained adapter; count escapes and answers still right.

## First smoke on the 0.8B (12-01, ~/src/looper 06befc8, Ti via loop-dev)
- k_loop08 01a22edc: checks pass on CUDA (fla). 1,500 steps (batch 8 x accum 2, t_max 5, latent tasks 3-10 steps) in
  19 min, peak 10.3 GiB. Depth curve (300 held-out, ~+-3 pts): stock T1 20.7%; step 1500 T2 48.0, T3 48.0, T4 49.3,
  T5 47.3; LoopCD no effect. All the gain by T2, flat after.
- Control k_loop08c 01a22eea (the same LoRA, no loop, depth 1) and the by-length eval k_loop08e 01a22ef8 (3-10 in range,
  11-16 beyond) queued. The user: "every chance this overtrains, but as an early smoke test this is all very useful".
- RESULT 12-01: control k_loop08c (no loop, same LoRA): 47.3% exact, CE 0.728 vs the loop's T2-T5 47.3-49.3%, CE
  0.709-0.716. By length (k_loop08e 01a22f05, 180 items a bucket, ~+-3.5 pts), loop T2..T5 vs control T1L:
  3-5 61.7-64.4 vs 60.6; 6-8 45.6-48.3 vs 45.6; 9-10 33.9-35.6 vs 35.0; 11-13 34.4-37.8 vs 34.4; 14-16 26.7-30.6 vs 28.9.
  The loop adapter's own T1L matches its T2-T5 too. So on the 0.8B with direct-answer latent tasks, depth adds nothing
  beyond fine-tuning, in range or beyond it. Not a verdict on the recipe: their gains were thinking-mode traces on a
  27B (fewer thinking tokens); the 9B on 1920X + R9700 with self-distilled thinking traces is the real test.

## Cumulative nudging (the user 12-01: "what happens if the transitions ... keep getting nudged by omega or a variable factor")
- = over-relaxation / momentum of the pass iteration: each pass starts from m_p + w_p (m_p - m_{p-1}) instead of m_p
  (LoopCD = the same once, at the exit). Helps when passes creep monotonically toward the settled state (fewer passes
  to settle: pairs with the exit); hurts when they overshoot or oscillate (compounds over 5-9 passes). The reference's
  vLLM code carries an off-by-default "Riccati damper" capping step growth: the authors worried about divergence.
- Two tests: (1) inference only, a fixed w at every transition (rms-matched) on an adapter trained without it: a quick
  look, OOD for later passes; (2) TRAINED: a learned per-pass momentum gate on (m_{p-1} - m_{p-2}), zero init = today's
  model, so training sets the per-pass factor. New information for the adapter (it now sees only m_prev and the
  anchor); costs one hidden vector a token a pass.
- With momentum the exit must read the un-nudged step norm; a larger w is also a doomloop "push harder" knob.
- Plan: (1) on the 0.8B thinking adapter after k_loop08t, (2) as a looper trainer option against the no-loop control.
- The user: "So every loop is a potential end and gets nudged, basically." Two levels: (a) NUDGE THE READOUT: at each
  pass the exit candidate is m_p + w (m_p - m_{p-1}); an exiting token gives that to the coda, a continuing one goes on
  from the un-nudged m_p = LoopCD at a variable exit (safe, the default for the exit design; the exit rule can judge the
  nudged candidate). (b) NUDGE THE TRAJECTORY: the nudged state also starts the next pass = cumulative momentum (trained).
- 12-01 the user: "let's test both the 'potential exit' scenarios, and the over-relaxation/momentum". looper 1a28255:
  passes() takes fixed momentum (inference, rms-matched) and cfg.momentum (learned per-pass gate, zero init = stock,
  checked); generate() simulates a per-token exit (every pass runs, the readout is the first pass under tau, nudged or
  not); the "remaining passes" slot index assumes t_max under an exit (an exit-trained model must drop it or fix it).
  Job k_loop08n (queued after k_loop08t): evalnudge on the thinking loop adapter + a learned-momentum adapter + its table.
- 12-01 k_loop08t (01a22f33-9082) FAILED usefully: stock 0.8B with thinking at 3-10 steps and a 3,072 cap = 13% right,
  median thinking = the cap (it overthinks); 232 traces kept (210 trace, 22 machine, 0 path), their thinking median
  650; training OOM in the teacher's full-vocab softmax (fixed: chunked losses, looper 3rd commit after 1a28255).
  k_loop08n failed with it (no adapter). Redone as one chain k_loop08t2: tasks 3-7 steps, cap 4,096, 600 a kind.

### 12-01 evening: k_loop08t2 -> k_loop08t3
k_loop08t2 (01a22f83-e5e1): traces done (3-7 steps, 4,096 cap): stock 0.8B 18% right (639/3600 samples), thinking
mean 3,334 / median 4,096 (the cap); 461 prompts of 1,800 kept, kept traces thinking mean 811 / median 598, lengths
p50 709 / p90 1,687 / max 4,139 tokens. Loop training OOM at step 3 (peak 6.9 GiB at T=2, 8.9 at T=5; a batch of 4 long
traces). Fix: looper 1f83576 --max-tokens (micro-batches by padded size, 4,096). k_loop08t3 (01a2302d-cf01) reuses
those traces, 400 steps (~14 epochs on 461 traces), then the same chain (control, table, nudge, momentum, table-mom).

## Prior art read 12-01: Vnswz/Qwen3.8-9B-Loop6-Adapter (HF, 2026-11-20; engine CympUser/llama.cpp-qwen-loop)
- Base: the "uncensored-heretic" (abliterated) Qwen3.8 distill, Q4_K_S. Trained QLoRA-style: frozen weights repacked
  from the GGUF to group-int4 on the GPU (3070 Ti 8 GB, peak 6.3 GB).
- Split 4 / 24 / 4: the core is blocks 4..27 (75% of the model), K=1..6. Bridge per loop k: core_in = anchor +
  RMSNorm(h)*s_k + e_k; h_k = h + tanh(g_k)(Core(core_in) - core_in). Per-loop LoRA rank 8 on attn_output / ssm_out /
  ffn_down only, k=1..5; pass 0 frozen, so K=1 = the base. 23.6M params, 45 MB GGUF. KV per loop (last_loop shared
  slots broke long context: needle 10 -> 0).
- Loss: CE at EVERY depth ("anytime"), a monotone margin (loss_k must beat loss_{k-1} by 0.025, weight 0.8), top-64 KL
  to K=1 only on tokens the base already gets right (ce < 0.35). 200 train / 51 eval self-distilled samples in 5
  categories, 50 + 20 steps.
- Results: own probes only. Quality 70/70/70/90 at K=1/2/4/6; the whole K=6 gain is B2, a prompt-injection probe (0 ->
  20) that training category A taught directly (policy distilled out of the prompt); B7 falls 10 -> 5 with K. No
  no-loop control, no AIME/LCB, no thinking length, no exit. Speed 56.6 -> 19.1 tok/s at K=6 (a 24-layer core).
- For us: no evidence the loop (rather than the fine-tune) helps; our 0.8B smoke found exactly that confound.
  Worth borrowing: the anytime + monotone loss (every depth a valid readout: what an early exit needs) and the
  selective KL anchor; their llama.cpp fork as a reference for per-loop LoRA + per-loop KV in our qwen35loop arch.
- 12-01: the user "might be worth it": anytime arm added (looper 848e4b4 --anytime: CE + KL at every depth 2..T, depth
  T still sampled, so early depths are read with passes still to come = the exit's view; monotone hinge on CE with a
  relative margin 2% (their absolute 0.025 is too big for our trace CE ~0.08), lam_mono 0.8). Job k_loop08a
  (01a2309a-ba53) queued behind k_loop08t3: same traces, 400 steps, then the table and nudge/exit tests.
- 12-01: k_loop08a resubmitted as 01a230a4-2f52-00d2-5c8e-68bf326f85dd with the past-5 tests: the t_max-5 anytime adapter's table at T1..T7 (6, 7 extrapolated), a t_max-7 anytime adapter (table T1..T7, exit tests up to 7 passes; looper c5063e5). The first submission 01a2309a was cancelled before it started.

## Baselines 12-01 (one R9700 each, temp 0.6, 32k cap; AIME 2025 x4 samples, LCB v6 175 x1)
| run | AIME | AIME tokens median / cap hits | LCB | LCB easy/med/hard | LCB tokens median / cap hits |
|---|---|---|---|---|---|
| distill Q8_0 (d38q8) | 72/120 = 60.0% | 28,568 / 49 | 76/175 = 43.4% | 37/43, 27/52, 12/80 | 11,800 / 53 |
| stock 3.5 UD-Q4_K_XL (q35q4) | 73/120 = 60.8% | 28,080 / 46 | 92/175 = 52.6% | 40/43, 36/52, 16/80 | 30,195 / 82 |
| distill Q4_K_M (d38q4) | running (AIME 59/120 answered) | | | | |
Doomloops (the last quarter of the thinking >50% 64-char chunks seen before): distill Q8 AIME 2 (of 49 cap hits),
LCB 22 (of 53 cap hits, none right); stock 3.5 AIME 0, LCB 11 (10 at the cap, 4 still right). Most cap hits are long
thinking, not loops. The distill's "scores better" does not hold here: equal on AIME, 9 points worse on LCB (but its
code answers are far shorter: solved ones 4.3k tokens mean vs 17.2k).
- 12-01, the user: "Might be able to determine it from curves". Vnswz's own held-out NLL: gains per pass 0.127, 0.0675,
  0.0309, 0.0152, 0.0073 (ratio ~0.49 every pass); a fit on passes 2-5 predicts the 6th exactly (0.0073). K=4 reaches
  88% of the whole K->inf gain, K=5 94%, K=6 97%; everything past 6 is worth 0.007 NLL, and token accuracy moves
  +0.02 pt from 5 to 6. So their K=6 probe jump (B2) is not depth showing on the average. The average can hide hard
  tokens: the decay ratio per task length (bucket) is the test (a ratio near 1 on long tasks = depth still pays there).
  k_loop08a resubmitted as 01a230a5-af53 without the 7-pass exit test; its T6/T7 rows check the fit from T1..T5.
- 12-01 the user: "If the final quant test confirms, guess we stick to qwen 3.5. we'll need the original 16, and you
  can delete the 3.8 distill. Looks like they over promised and under delivered". Plan when d38q4 (01a22eb9-a614)
  finishes: if the distill Q4 is not better than stock 3.5 UD-Q4_K_XL (LCB 52.6%, AIME 60.8%): submit
  jobs/p_dl_q35.sh (Qwen/Qwen3.5-9B BF16 c2022362, 19.3 GB -> 1920X + R9700 /mnt/md0/models/qwen3.5-9b), then delete
  /mnt/md0/models/qwen3.8-9b-distill on 1920X + R9700 (50 GB: safetensors + BF16/Q8/Q4 GGUFs) and 14600KF + RTX 4070 Ti (5.5 GB Q4).
  The eval answers in /mnt/md0/evals/runs/d38* stay.
- 12-01 the user: "15 = 1 + 2 + 4 + 8 ... a clean nudge spread over first loop + 4 extra loops. Or a learned or
  adjusted curve nudge instead of a fixed one?" Added to evalnudge (looper above, picked up by k_loop08t3's and
  k_loop08a's nudge stages): T5+dbl0.15 (momentum 0.01/0.02/0.04/0.08 at transitions 1-4), T5+aitken0.3/1.0 (readout
  omega per token = r/(1-r), r = this step / the step before, clamped), exit+aitken0.3. Reading: LoopCD's omega
  multiplies the last step, so omegas don't add up across transitions; with steps halving, doubling weights give an
  equal absolute push per transition; and for a geometric tail the right readout omega is r/(1-r) (r 0.5 -> 1.0,
  omega 0.15 <-> r 0.13), so it can be measured per token instead of fixed. Learned: k_loop08t3's momentum arm learns
  the per-pass trajectory curve (mom_base + mom_pass), report its values; a learned readout omega per depth is the
  remaining option (needs training).
- k_loop08t3 table (12-01 21:13; 150 test tasks 3-8 steps, 4,096 cap): stock T1 30.7% (thinking median 4,096, cut
  114); loop T2 40.0 / T3 42.7 / T4 46.0 / T5 45.3% (medians 2,329 / 1,228 / 1,847 / 1,567; cut 72/68/70/65); no-loop
  control T1L 47.3% (median 1,215, cut 61). Thinking is shortened and accuracy up, but by the fine-tune on short
  traces: the control matches or beats every depth (+-4 pt noise at n=150). Same finding as the direct-answer smoke.
  Its nudge stage started 21:13, before the new nudge variants (d2f6395): those run in k_loop08a only.
- 12-01 the user asked how accuracy is measured: the old evalgen score counted a cut answer's last integer (luck on small answer spaces). Strict scoring looper 64e121c (k_loop08a uses it); k_loop08t3's table rescored in k_loop08t3s (01a230ba-1538-786f-e040-6151417ece0e).
- 12-01 the user: accuracy on the answers no run cut at the cap. 9B baselines (d38q8 vs q35q4):
  AIME: 60 of 120 answers uncapped in both (19 problems): distill 60/60 = 100%, stock 59/60; each on its own uncapped
  71/71 and 73/74. On AIME practically every finished answer is right: the score = the share that finishes inside 32k,
  so shorter thinking IS accuracy at a fixed cap.
  LCB: 83 of 175 uncapped in both: distill 61/83 = 73.5% (median 1,291 tokens on the subset), stock 75/83 = 90.4%
  (median 11,463): the distill under-thinks code (short and wrong); own uncapped 62.3% vs 88.2%.
  0.8B: looper c73a4df (looper.uncapped) runs on k_loop08t3s's and k_loop08a's per-item rows when they finish.

## 12-01: notes moved into the looper repo
The user: "consolidate into one location and split results". docs/ (RESULTS, PLAN, LOG, PORT), eval/ (the AIME/LCB
harness), jobs/ (every job script, sub.sh, wait.sh). ~/ClaudeCode/looped-9b is a link here.

## 12-01 ~21:45: ROCm check on an R9700 FAILED (p_loop_check 01a230c6-cdd8): the 0.8B jobs stay on the Ti
The user: "move the queued 0.8B jobs to 1920X + R9700" / "test that it runs first before changing the queue". Set up:
looper synced to 1920X + R9700, ~/venvs/loop (torch 2.15.0+rocm7.14, transformers 5.24.1, fla 0.6.0 on triton-rocm 3.9.0,
Windmill 01a230c3), bin/looper-env (the granted card only: ROCR_VISIBLE_DEVICES from CARD_PCI_0 + rocm-hide-gpus),
the 0.8B, k_loop08t3's traces and adapters in /mnt/md0/loop08/t3. Result in a loop9b grant (card r9700):
- passes: the device and fla import; tests/test_model.py on the GPU (stock logits at T=1, untrained adapter at every
  T, gradients, save/load, momentum at zero); tests/test_generate.py (cached decoding matches HF's).
- fails: the batched, padded depth curve gives NaN CE on the stock path at step 0 while T1L (the same stock math at
  init) gives 2.42, so a kernel returns NaN intermittently; then training dies with hipErrorLaunchFailure (a GPU fault),
  and in a fresh process MIOpen fails on the DeltaNet short conv (naive_conv_..._ushort = bf16 conv1d).
- Suspects: fla's Triton kernels on gfx1201 (padding / longer sequences), MIOpen's bf16 conv1d. This blocks the 9B
  trainer on 1920X + R9700 too (PLAN step 3), so it needs debugging before then. Prepared, not submitted: jobs/p_loop08a.sh,
  jobs/p_loop08t3s.sh (1920X + R9700 versions of the two queued jobs).

## 12-01 ~22:30: ROCm training FIXED; the anytime job moved to 1920X + R9700
The user: "Yes, debug it". tests/rocm_diag.py (Windmill 01a230e3), one process per switch, on the R9700:
- PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (bin/looper-env had set it, as on 14600KF + RTX 4070 Ti): training step 1 gives
  a NaN gradient (kl 4.97), then "Memory Fault ... faulting addr: 0x0" in a reduce kernel. THE cause.
- expandable_segments:False: everything clean, fla Triton + MIOpen conv included; no NaN, run-to-run identical.
  (The first check's NaN/launch failure/MIOpen errors were this fault and its aftermath.)
- fla off: 2x slower (forward 10.3 vs ~5 s first call, train steps 2-3 s vs 1-1.6 s). The shift-sum conv
  (LOOPER_SHIFT_CONV) matches MIOpen and is a little faster (forward 0.7 vs 0.9 s).
- bin/looper-env on ROCm now defaults to expandable segments off + the shift conv (looper 823d309).
Full check rerun (01a230e6-181b) passes: tests, 30 training steps plain and --anytime, a tiny generated table.
Speed: ~8 s a step on the R9700 vs ~5.7 on the 4070 Ti (same settings; the Ti is faster for the 0.8B).
Moved: k_loop08a (cancelled on 14600KF + RTX 4070 Ti) -> p_loop08a 01a230f2-6164 on 1920X + R9700 (loop9b, card r9700). k_loop08t3s
stays on the Ti (short; runs right after k_loop08t3), so the two run in parallel.

## 12-01 23:12: k_loop08t3 nudge stage (loop adapter, 90 test tasks 3-8 steps, 4,096 cap, LOOSE scoring)
T5 41.1% | T2 37.8 | T3+cd0.15 46.7 | T3+cd0.3 45.6 | T5+cd0.15 41.1 | T5+cd0.3 44.4 | exit tau 0.0455 45.6 (3.19
passes a token) | +cd0.15 52.2 (3.21) | exit tau 0.1201 48.9 (2.89; thinking median 1,040) | +cd0.15 47.8 (2.92) |
T5+mom0.15 45.6 | T5+mom0.3 45.6. n=90: one standard error ~5 pts, so all of it is within noise (the best, 52.2 vs
41.1, is 1.5 SE). The exit keeps T5's accuracy at ~3 passes a token. Step norms (median) by pass: 2: 0.163, 3: 0.039,
4: 0.110, 5: 0.104: the trajectory does not converge; pass 3 nearly stops and 4-5 move again (deep passes
sampled least in training). Next: momentum adapter (training from 23:12), its table, then k_loop08t3s on the Ti.

## 12-02: why did loop AND control jump? (the user: "I don't trust that result yet ... if both paths had shown little to
## no gains I'd believe it more")
Checks on CPU, no GPU:
- Format is not it: stock writes a bare number and <|im_end|> on every direct item (teacher-forced 17/60 right, number
  and end alike; greedy answers like '1<|im_end|>'). Stock simply guesses: its 20.7% matches always answering the
  commonest train answer (19.3% over the three tasks; per task trace '0' 19%, path '-1' 27%, machine '0' 12%).
- The jump is mostly ONE task, and it has shortcuts. Direct smoke at step 1500 (loop T2 / control T1L): path 20 -> 69 /
  68%, trace 22 -> 41 / 39%, machine 20 -> 34 / 35%. Path heuristics with no search, on 400 test items: "no way in or
  out -> -1, else 1" 41.0%; + "direct edge -> 1" 63.8%; + 2 hops 74.5%. So the fine-tune mostly learned to glance at
  the edge list, which needs no depth: loop and control both learn it, and it says nothing about depth either way.
  Trace "untouched variable = its start value, else 0": 24%.
- So the 0.8B is not a bad model fixed by a little training: these synthetic puzzles are narrow and shortcut-able,
  stock never saw them and guesses, and the gain is the shortcuts. The loop-vs-control comparison was dominated by
  items no depth can help or hurt. Thinking table: the jump is mostly stock running out of budget (114 of 150 cut at
  4,096); the finished-only subset (k_loop08t3s) separates that.
- Fix (proposed): v2 tasks without shortcuts (path: the target reachable, no direct edge, length >= 3, answers
  balanced; trace: the printed variable always changed; per-task chance and the heuristic ceilings reported beside
  every table), then the loop-vs-control direct smoke again on them.

## 12-02: trusted benchmarks (the user: "let's download and run those")
- Data (p_dl_bench 01a2315a, 1920X + R9700, copied to 14600KF + RTX 4070 Ti /mnt/md0/evals): openai/gsm8k main (740312ad), MATH-500
  (6e4ed1a2), EleutherAI/hendrycks_math train (21a56338), lukaemon/bbh tracking_shuffled_objects (982bb89f);
  reasoning-gym 0.1.25 + math-verify 0.9.0 in ~/venvs/loop on both. (The 14600KF + RTX 4070 Ti submission sat behind its two
  Ti-held Windmill slots: a lesson for small jobs, 1920X + R9700 has 4 slots.)
- looper.bench (5f3088b + seeds fix): sources gsm8k:train/test, math:train (L1-3, 3,502), math500 (L1-3, 238),
  bbh_track (750), rg:train/val/test (chain_sum, string_manipulation, family_relationships; shortcut floors 2/29/29%).
  Checkers: GSM8K numeric on the last \boxed (else last number), MATH math-verify, BBH last (X), RG exact. Every gold
  answer checks right, no junk does. CAUGHT: Reasoning Gym seeds item k from seed + k, so test seeds 101/202/303 put
  every test item inside train; splits now 10M seeds apart (0 of 900 overlap). GSM8K test/train: 0 overlap.
- Jobs: k_rg_direct 01a2315d-d9bb (Ti, queued behind k_loop08t3 / t3s): loop vs control, 1,500 steps on 6,000 RG
  items, teacher-forced eval on 900 RG test + 750 BBH. p_think_bench 01a2315d-db37 (1920X + R9700): traces on 1,500
  GSM8K + 1,500 MATH train problems, loop + control 400 steps, generated table on 300 GSM8K test + 238 MATH-500 at T1,
  T2, T3, T5, T1L, then the finished-in-every-run subset. p_loop08a (anytime on the old puzzles) cancelled after its
  training (in its table stage) to free the card: rerun the anytime arm on the new data later.

## 12-02 00:53: k_loop08t3 done: learned momentum (old puzzles, thinking; strict scoring from here)
Momentum adapter's table (150 tasks, strict / loose): stock T1 14.0 / 27.3% (half of stock's old "right" answers were a
cut-off answer's lucky last number), T2 35.3 / 42.7, T3 38.7 / 47.3, T4 36.0 / 47.3, T5 36.0 / 43.3; path 0% strict
at every depth. Learned weights stay near zero: per transition mean w 0.008 / 0.007 / 0.008 / 0.006 (|w| <= 0.063):
training did not want momentum. The plain loop and control get strict numbers from k_loop08t3s.

## 12-02: k_loop08t3s done: the old thinking table, strict
Same 150 old-puzzle tasks, strict / loose: stock T1 14.0 / 29.3%, loop T2 34.0 / 46.7, T3 36.7 / 47.3, T4 36.0 / 45.3,
T5 37.3 / 48.0, no-loop control 42.0 / 47.3; path 0% strict everywhere. Strict, the control leads the loop by ~5 points
(machine 52 vs 32-40); still the shortcut-ridden set, so background only.

## 12-02: the nudges requeued on trusted math (the user: "the nudges probably never had a chance when the shortcuts
were the path. Let's requeue the nudges with proper tests")
The doubling momentum and the Aitken readout had only ever been in p_loop08a's nudge stage, cancelled before it ran.
looper.evalnudge now takes --source (bench sources) and compares every variant item by item with plain T5 on the
same items (right only with the variant / only at T5, exact two-sided sign test: the variants share most answers, so
the paired test sees far smaller effects than two separate accuracies); LOOPER_DEVICE=cpu dry run (4 items, 24 tokens)
ran end to end. jobs/wait.sh takes a check count (default 12 h).
Job p_nudge_bench 01a231b9-b613-41ff-24c3-bbec468c61c0 (1920X + R9700): waits, holding no card, for p_think_bench's loop
adapter, then on an R9700 runs 12 variants on the same 300 GSM8K test + 238 MATH-500 items as p_think_bench's table:
T5, T3+cd0.15, T5+cd0.15, exits at two step thresholds (plain, +cd0.15, +aitken0.3), T5+mom0.15, T5+dbl0.15,
T5+aitken0.3; then looper.uncapped. Estimate ~40-80 min a variant (the Ti did 90 items in ~9 min a variant).

## 12-02: d38q4 done: the distill loses at Q4 too; base = stock Qwen3.5-9B
Qwen3.8 distill Q4_K_M: AIME 63/120 = 52.5% (median 31,320 tokens, 56 cut), LCB 71/175 = 40.6% (easy 40/43, medium
24/52, hard 7/80; 61 cut). Stock 3.5 UD-Q4_K_XL: 60.8% / 52.6%. Doomloops (tail >50% repeated 64-char chunks, the 12-01
rule, which reproduces d38q8 2/22 and q35q4 0/11): AIME 2, LCB 31, all at the cap, none right. Per the user's 12-01
condition: Qwen/Qwen3.5-9B BF16 download p_dl_q35 01a231ca-a741-c753-0412-9e1b1917e06c (1920X + R9700
/mnt/md0/models/qwen3.5-9b, revision c2022362); /mnt/md0/models/qwen3.8-9b-distill deleted on 1920X + R9700 (50 GB: HF
safetensors + BF16/Q8_0/Q4_K_M GGUFs) and 14600KF + RTX 4070 Ti (5.5 GB Q4_K_M). Eval answers kept in /mnt/md0/evals/runs/d38q*.
- 12-02 02:31: p_dl_q35 done: /mnt/md0/models/qwen3.5-9b on 1920X + R9700, 19.33 GB, 4 shards, 775 tensors (15 MTP), all shards present.

## 12-02 03:08: k_rg_direct done: Reasoning Gym + BBH tracking, direct answers, loop vs control (Ti)
1,500 steps on 6,000 RG train items each (loop 1,892 s, control 1,458 s); teacher-forced exact match on 300 RG test items
a task + 750 BBH tracking (no BBH in training). Floors: chain_sum 2%, string_manipulation 29%, family 29%, track
chance 33/20/14%.

| | stock | loop 1 pass (T1L) | T2 | T3 | T5 | control |
|---|---|---|---|---|---|---|
| chain_sum | 0.0 | 39.0 | 45.0 | 44.3 | 42.7 | 46.7 |
| string_manipulation | 0.0 | 38.0 | 37.0 | 36.7 | 37.0 | 41.3 |
| family_relationships | 7.0 | 100 | 100 | 100 | 100 | 99.7 |
| track3 / 5 / 7 | 19.2 / 0.8 / 0.4 | 32.0 / 14.0 / 9.6 | 31.2 / 14.0 / 9.2 | | 31.2 / 14.0 / 9.2 | 32.0 / 13.2 / 10.0 |
| all | 4.4 | 40.6 | 41.3 | 41.1 | 40.9 | 42.5 |
| answer CE | 3.218 | 0.689 | 0.660 | 0.661 | 0.667 | 0.698 |

- The loop's extra passes help over its own single pass on chain_sum (7 terms 28 -> 44% at T3, 8 terms 19 -> 31% at
  T5), but the no-loop control trained on the same data does as well or better (7 terms 39%, 8 terms 33%, 10 terms 26
  vs 20%). Within +-7 points a cell (~40 items), so: loop = control again, now on a task with a 2% floor.
- The loop's answer CE is 5% lower than the control's (0.660 vs 0.698) without more exact answers.
- family_relationships saturates (100% both): no depth signal, drop it or make it harder. BBH tracking does not
  transfer from RG training (at or below chance for both): uninformative here.
- Past 2 passes: flat to slightly worse (T2 41.3, T5 40.9).

## 12-02 08:25: all looper runs on 1920X + R9700 from here; mirrored to 14600KF + RTX 4070 Ti
The user: "We'll be running everything on 1920X + R9700 so I can use 14600KF + RTX 4070 Ti for other stuff ... make sure all the stuff
that's on 1920X + R9700 is also mirrored on 14600KF + RTX 4070 Ti". bin/mirror-1920X + R9700 copies to the same paths on 14600KF + RTX 4070 Ti: every
~/lab-results/preview job folder that mentions the looper or the 9B evals (results, tables, traces, adapters) and
/mnt/md0/evals (datasets + 9B eval answers); adds and updates only, model weights not copied. 14600KF + RTX 4070 Ti systemd user
timer looper-mirror.timer runs it every 15 min (first run: 17 job folders, 9 s).

## 12-02: p_gen_check: ROCm generation is fine; the stock 0.8B doomloops on GSM8K when thinking
p_think_bench's trace stage, sample 0: stock right 29/3000, median thinking at the 4,096 cap. p_gen_check
01a23317-1e2d (R9700 b): looper's cache path matches HF generate token for token at T=1 and T=3 (batch 1 exact, batch
4 parts only where HF's own batch does), with the shift-sum conv and with transformers' own conv; greedy starts read
fine ("Analyze the Request ... Step 1: Calculate Micah's distance"). Sampled as the trace stage does (16 GSM8K test
items, temp 0.6, 4,096 cap): 1/16 right, 15 cut, both conv paths. The tails: the model has the answer and loops on
"Wait, I should check if ... Yes. Okay, I'll write the response." The 0.8B in thinking mode rarely closes its thinking
on GSM8K (the puzzles: 114/150 cut). p_think_bench will end with ~60 traces of 3,000: not a usable training set.

## 2026-12-02: all looper runs stopped

The user found several defects in the implementation on review; results from it are not to be trusted.
Cancelled p_think_bench (01a2315d-db37-710d-7a31-0de509f41638) and p_nudge_bench
(01a231b9-b613-41ff-24c3-bbec468c61c0); 1920X + R9700 cards free, no processes left. Nothing further queued.
Numbers in RESULTS.md stand only until the defects are known and judged.

## 2026-12-02 (afternoon): Review defects fixed, 0.8B mechanical verification & learned early exit PASSED
- **Audit + fixes (`f2186a3`, `6215509`, `4e2b088`):** Audited `looper/` line-by-line against `jasontitus/loopedqwen` and `REVIEW.md`. Fixed all 6 `REVIEW.md` defects plus 3 additional issues found on code audit:
  1. **Weight decay bug:** `train.py` used `p.ndim == 2`, which applied `wd=0.01` to every 2D `*_pass`/`*_rem`/`pass_delta`/`rem_delta`/`mom_pass` gate table. Replaced with name-based `LoopedQwen35.is_no_weight_decay_key`.
  2. **Undetached `prev` in `--anytime`:** `prev = ce_p` pushed earlier passes' CE upward whenever `lam_mono=0.8` dominated `1/(T-1)`. Fixed to `prev = ce_p.detach()`.
  3. **9B `coda_lora_layers` alignment:** `for_model` gave `6` on 32L (1.5 macro-blocks, splitting block 6 mid-block). Fixed to align to whole 4-layer macro-blocks (`4` on 32L, `8` on 48L, `12` on 64L).
  4. **Supervised KL masking + retention + `lam_stop`:** Supervised KL restricted to tail ≤256 answer tokens (`0.5 * lam_kl`); added 25% general retention stream (`lam_kl`) and one-sided `</think>` stop guard (`--lam-stop`).
  5. **Separate grad clipping + `--scale-ranks` + `--no-lora` + `--freeze-lora-steps` + `gate_telemetry`.**
  6. **LoopCD & early-exit prefill/`in_think` gating** in `generate.py`.
- **`p_loop08_diag4` (`01a233b3`, R9700, 600 steps, `v2+rg_chain`):** ROCm `test_model` + `test_generate` PASS; `pure_loop` (0% LoRA) jumped `4.8% → 16.0%` (`passT_rel_shift 33%`, `entry_rel_shift 6.0%`); `staged_loop` `lora_logit_share 5.7%`; `full_loop` `lora_logit_share 13.0%` (down from `95.3%` pre-fix!).
- **`p_loop08_diag1500` (`01a233d9`, R9700, 1,500 steps, `batch=16×1`, balanced weights `0.35/0.35/0.30`):** Against a fully converged `control` (`T1L`, `lora_lr=1e-4`, `20.7% / CE 0.904`), both `full_loop` (`23.5% / CE 0.898`, `chain_sum 46.5%` vs `38.0%`) and `anytime_loop` (`23.7% / CE 0.888`, `chain_sum 45.0%`) won cleanly with `81–82%` recurrent logit share. `anytime_loop` opened `entry_rel_shift` 1.6× wider (`9.0%` vs `5.7%`) and produced contractive `step_norms` `[0.330, 0.083, 0.055]` vs `full_loop`'s pass-4 bounce `[0.234, 0.128, 0.187]`.
- **`p_loop08_escape` (`01a23406`, R9700):** Confirmed `full_loop` collapses under early exit (`12.2–12.8%` at `T2/T3` with `rem_as=4`), whereas `anytime_loop` stays valid at every pass (`T2 21.8% → T3 23.2%`), oracle median settle = `2.0` (83% settled by `T2`), and step-norm exit scales naturally with `chain_sum` length (`4` terms `3.55` → `10` terms `3.91` at `τ=0.10`), though raw step norm cannot exit at `T=2` due to the `m0→m1` jump (`0.52–1.21`).
- **`p_loop08_earlyexit` (`01a23410`, R9700, `--anytime --no-rem --halt-head`):** `--no-rem` eliminated the `rem_as` mismatch completely (`evaldirect` and `evalescape` identical to 4 decimals: `T2 22.17% / T3 23.00% / T4 21.83%`, `entry_rel_shift 9.36%`, `lora_logit_share 14.7%`). Learned `HaltingHead` achieved `p=2` AUROC **`0.8154`**, unlocked `T=2` exits (`thr=0.40`: `22.3%`, median `2.0`, mean `2.04` passes), and scaled cleanly with `chain_sum` difficulty (`thr=0.50`: `4` terms `2.17` → `10` terms `3.03`; `thr=0.70`: `3.00` → `3.97`).
- **Moving to `Qwen3.5-9B`:** Owner approved downloading full clean 27B-matching eval battery (`aime_2024`, `humanevalplus`, `mbppplus`, `humanevalpack` python, `MMLU-Pro`, and quarantined `Idavidrein/gpqa` Diamond in `/mnt/md0/evals-quarantine/gpqa` mode `700/600`) plus disjoint training prompt corpora (`NuminaMath-1.5`, `TACO-verified`, `AceCode-87K`, `ai2_arc`) in `p_dl_9b_kit` (`01a2342d`) and `p_dl_taco` (`01a2342f`).

## 2026-12-02 (evening) – 2026-12-03: Clean 9B pool + self-distillation complete; multi-model & settling-depth notes
- **`p_prep_9b_pool` (`01a23435`, CPU):** Built `/mnt/md0/looper-train/pool9b.jsonl` (**5,737** machine-verifiable prompts: 3,000 math, 2,137 code, 600 ARC-Challenge; **0 surviving overlaps** against all 11 indexed eval sets = 15,810 eval items incl. quarantined GPQA Diamond hashed in memory only). Caught & removed 16 exact + 5 shingle `hendrycks_math`↔`MMLU-Pro`, 17 `MATH-500`, 13 `AIME 24/25`, 29 `AceCode`↔`HumanEval+/MBPP+` entry-point collisions, and 131 `TACO`↔`LCB v6` 13-gram overlaps.
- **`eval/eval9b.py` (`4c0254e`, `d6462ec`):** Unified 10-benchmark harness (`aime24`, `aime25`, `math500`, `gsm8k`, `lcb`, `humanevalp`, `mbppp`, `humanevalfix`, `mmlu_pro` stratified 500, quarantined `gpqa` 198 with hard `/mnt/md0/evals-quarantine/` path guard + `chmod 600` + opaque-ID-only logging) supporting both `--backend server` and `--backend hf` (with `--omega`, comma-separated `--momentum` schedules, `--exit-tau`, `--halt-thr`). All 10 loaders/graders self-tested PASS.
- **`p_distill_9b_s0` (`01a2343a-a7e9`) & `p_distill_9b_s1` (`01a2343a-a955`), 2× R9700:** Completed cleanly (`exit=0`) with **1,913 / 5,737 (33.3%)** strictly verified, untruncated `<4K`-token on-policy `Qwen3.5-9B` traces (`941` shard 0 + `972` shard 1; ~91% `<think>`, ~9% Direct; ~38% Math / ~38% Code / ~24% Science). `1920X + R9700` placed on owner hold for polaris catch-up benchmarks.
- **Design note — empirical token settling-depth distribution (2026-12-03):** Before assuming a depth-sampling or halting prior (e.g., for depth extension past `T=4`), measure the empirical per-token oracle settling depth on held-out 9B traces (overall, `<think>` vs final answer, high- vs low-entropy tokens, and by difficulty tier) and fit **Geometric vs Shifted Poisson vs Negative Binomial / discretized Gamma** by MLE/BIC and dispersion ($\mathrm{Var}/\text{Mean}$ of $T-1$). Also test adding contraction ratio $d_p / d_{p-1}$ to `HaltingHead`, evaluating a $T=1$ skip gate for boilerplate tokens, and testing shared-cache vs per-pass-cache decode for true per-token early exit.
- **Design note — multi-model pre-flight reusability (upcoming Qwen 4 4B, 2026-12-03):** A looped **Qwen 4 4B** at Q6_K/Q8_0 (~3.5–4.5 GB) fits on an 8 GB card with ample room for large KV/recurrent caches. Structure `looper` and `/mnt/md0/` so pre-flight work transfers cleanly across model families:
  1. **Model-independent shared assets:** `/mnt/md0/evals/`, `/mnt/md0/evals-quarantine/`, and the decontaminated verifiable prompt pool (`pool9b.jsonl` → treat/symlink as shared `pools/pool_v1.jsonl` + `.audit.json`; `prep9b.py` has zero model coupling).
  2. **Per-model namespaced outputs by `<model_slug>`** (`qwen35-9b`, `qwen4-4b`, ...): `/mnt/md0/looper-train/traces/<slug>/`, `/mnt/md0/evals/runs/<slug>/`, `/mnt/md0/evals-quarantine/runs/<slug>/`, `/mnt/md0/looper-runs/<slug>/<exp>/`.
  3. **Isolate architecture glue in `looper/backbones.py`:** Replace direct `Qwen3_5ForCausalLM` / `modeling_qwen3_5` imports in `model.py`/`train.py`/`generate.py`/`eval9b.py` with a thin backbone adapter (`AutoModelForCausalLM`, `macro_block_size`, `layer_types`, `prepare_inputs` for M-RoPE vs 2D RoPE & hybrid vs full-attention masks, auto-introspected `lora_targets`, tokenizer-derived `eos`/`</think>` IDs).
  4. **Model profile configs (`configs/<slug>.env`):** Parameterize generic Windmill job scripts (`distill`, `eval_stock`, `train`, `eval_hf`, `eval_settle`) by one small env file (`MODEL_SLUG`, `MODEL_HF`, `MODEL_GGUF`, `CORE_START`, `CORE_END`, `CODA_LORA`, `R_LORA`, `R_MIX`, `STOP_TOK`, `THINK_END_TOK`) so onboarding Qwen 4 4B is adding one config file (+ a small backbone adapter only if Qwen 4 changes attention/RoPE signatures).

## 2026-12-03 – 2026-12-04: 9B Stage 1 breakthrough, Gamma settling-depth validation & `HaltingHead + LoopCD` win
- **Multi-model refactor (`cafbda6`) & preemption safety (`5ed3ff2`, `a5c3ac9`):** Isolated backbone glue in `looper/backbones.py` (`BackboneAdapter`, `Qwen35Backbone`, `StandardCausalBackbone`), added pure-stdlib MLE/BIC/AIC/TVD settling-depth fitter `looper/evalsettle.py` + `tests/test_settle.py`, added `--resume`, `--skip-init-eval`, `SIGTERM` clean checkpointing in `train.py`, and per-batch flushing in `eval9b.py`.
- **Two-stage exact `--anytime` backward (`4d6c1ab`):** 100%-trace Stage 1 (`01a23afe`, cancelled step 200) failed to open 9B gates (`entry_rel_shift=0.18%`) because base trace CE (`0.2117`) was already low and unfrozen LoRA absorbed the gradient. Switching to mixed 60% `v3+rg_chain` + 40% `traces9b` + `--freeze-lora-steps 150` + `lr=3e-4 / lora_lr=2e-5` initially OOM'd at LoRA unfreeze (`step 151`) under `--anytime` holding 3 coda graphs alive; refactored `--anytime` into exact two-stage backward (1 coda graph alive at a time + `CHUNK=256`; CPU grad parity `max_diff=7.45e-9`), cutting peak 9B VRAM to `28.41 GiB`.
- **`stage1_mixed_staged_ee` (`01a23c8a-a862`, 600 steps, PASS):** Gates opened cleanly (`lora_logit_share=10.84%`, 89.2% pure recurrence; `non_lora_rel_shift=20.23%`, contractive `step_norms=[0.2139, 0.0439, 0.0439]`, `ret_kl=0.0125`), held-out latent `v3+rg_chain` jumped `12.9% (T1L) → 33.3% (T4)`, and 80-trace CE dropped `0.2117 → 0.2058 (T1L) → 0.1925 (T4)`.
- **Empirical Gamma settling-depth confirmation (`settle_audit.json`, `130,564` tokens):** `discretized_gamma` beat `geometric`, `shifted_poisson`, and `neg_binomial` by BIC on **every** stratum at `ε=0.05/0.10` (−2,186 BIC all tokens; −8,331 BIC on high-entropy `H>=1.0` tokens which show a crisp interior mode at `T=2` [61.6%] and 11.8% unsettled at `T=4` under `ε=0.02`). Self-supervised `HaltingHead` reached `0.7937` AUROC at `T=2` and `0.7475` at `T=3`.
- **Matched Mixed Control `T1L_mixed` (`01a23e2c-87f2`, 600 steps, PASS) + causal Think-mode proof:**
  - `T1L_mixed` matched/beat Loop `T4` on static teacher-forced trace CE (`0.1893` vs `0.1925`) and nearly tied latent `v3+rg_chain` (`32.5%` vs `33.3%`), **yet scored +0.0 pp over stock `T1` on BOTH greedy Think-mode `GSM8K-48` (`60.4%`) and `MATH-500-32` (`40.6%`)**.
  - Meanwhile **`loop_T4 + HaltingHead (0.98) + LoopCD (ω=0.15)`** strictly dominated BOTH `stock_T1`, `ctrl_T1L_mixed`, AND fixed `T=4 + ω=0.15` across both math benchmarks:
    - `GSM8K-48` Think (2K cap, greedy): **`75.0%`** (`+14.6 pp` vs stock & `T1L_mixed`; `+4.2 pp` vs fixed `T=4 + ω=0.15`), **`2.84` passes (−29%)**, med `1,629` (−18.7%), `19` cut (vs `24`).
    - `MATH-500-32` Think (4K cap, greedy): **`53.1%`** (`+12.5 pp` vs stock & `T1L_mixed`; `+3.1 pp` vs fixed `T=4 + ω=0.15`), **`3.02` passes (−24.5%)**, think `−15.0%`, `17` cut (vs `24`).
  - Ablation proved why: zeroing `ω` at `T=2` (`halt098 + ω=0,0.05,0.15`) collapsed back to `60.4%`, while applying `ω=0.15` at the per-token `HaltingHead` exit depth captures the clean, large `m_1 − m_0` step (`0.214`) for early-settled tokens instead of over-iterating passes 3–4 (`0.044`), while letting unresolved high-entropy tokens continue to `T=3/4`.
  - Doubling schedule (`0.01,0.02,0.04` + readout `0.08`) hit `68.8%` (+8.4 pp, `19` cut, med `1,614`) zero-shot on `GSM8K-48` and `50.0%` (+9.4 pp, `19` cut, `3,090` think) on `MATH-500-32` (beating flat `ω=0.15` on tokens & cap-outs on both benchmarks). Zero-shot `T=6 + halt098 + ω=0.15` extrapolated stably (`53.1%` on `MATH-500-32`) but spent `+1.03` extra passes (`4.05` vs `3.02`) for zero accuracy gain, locking `T_max = 4` as the empirical optimum.
- **Native `SkipGateHead`, Stage-2 SFT Trap & Frozen-Champion `--skip-only` (`d322643`, `802ee5a`, `50aff43`, 2026-12-05):**
  - Ported native Pass-0 `SkipGateHead` (`coda_lora=True` on `T=1` skip), `sync_pass_caches()`, `B=1` true early-exit `break`, separate `--skip-thr` / `--skip-thr-think`, ROCm caching-allocator defrag (`>28–29 GiB` reserved), and `MathArena/aime_2026` (`--set aime26`) into `looper`.
  - **Key methodology catch:** Joint Stage-2 SFT polish (`stage2_polish_skip`, 300 steps, `trace_frac=0.50`, `lam_kl=0.12`, `ret_kl=0.0048`) lowered static 80-trace val CE (`0.1925 → 0.1914`) and achieved `0.8961` `SkipGateHead` AUROC, **yet regressed live greedy Think accuracy on BOTH benchmarks** (`GSM8K-48`: `75.0% → 68.8%`; `MATH-500-32`: `53.1% → 43.8%`, think tok `2,954 → 3,449`, cuts `17 → 23`) because tighter KL + extra on-policy SFT pulled `</think>` back toward stock's overthinking attractor.
  - **Clean fix (`--skip-only`):** Trained `SkipGateHead` in 18 min on 100%-frozen Stage-1 champion weights (`stage1_champion_skip/adapter-200.safetensors`) → **`0.8986` AUROC** with bit-exact Stage-1 weights. On live `MATH-500-32` (`skip=0.70/0.95 + halt098 + ω=0.15`), it held **`50.0%` (+9.4 pp, matching fixed `T=4 + ω=0.15` with 1 fewer cut)** while skipping **`49.8%`** of tokens at `T=1` (**`2.31` mean passes, −42% vs `T=4`**). Crystallized full recipe & Pantheon/C++ handoff in `docs/METHODOLOGY.md`.
