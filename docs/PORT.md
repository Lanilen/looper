# Looper code: port design (scoped 12-01 on 14600KF + RTX 4070 Ti)

Reference: github.com/jasontitus/loopedqwen (MIT): looped_qwen38.py (MLX model), train_loop.py (MLX trainer),
vllm_looped_qwen38/ (PyTorch inference), data/latent_tasks.py + data/coding_tasks.py (synthetic data). Read through
two fetch agents 12-01; their full reports are summarised here. Nothing cloned or run yet.

## 1. The architecture (theirs, mapped to the 9B)
Notation: d hidden, T passes, S = T_max - 1 pass slots, ranks r_e = r_m = 128, r_L = 16 (alpha 32, scale 2).
- Prelude runs once; **anchor = the prelude's output**. Core runs T times: pass 0 = the stock layers, no adapters.
  Coda runs once after the loop, then the final norm and lm_head.
  27B: prelude 0-23, core 24-39, coda 40-63, coda LoRA 40-51. **9B: prelude 0-11, core 12-19 (DeltaNet 12-14, 16-18;
  attention 15, 19), coda 20-31, coda LoRA 20-25.** The core must be whole 4-layer blocks.
- Pass p >= 1, with pi = p-1, ri = T-1-p (both clamped to S-1), m_prev = the previous pass's output:
  ```
  workspace entry (once a pass):
    ns = RMSNorm_1e-5(m_prev) * norm_s ; na = RMSNorm_1e-5(anchor) * norm_a
    s_hat = ns * rms(anchor) / rms(ns)                    # rms over d, eps 1e-6, fp32
    delta = entry_b @ (entry_a @ cat[ns, na])             # entry_a (r_e, 2d), entry_b (d, r_e)
    gs = g_state_base + g_state_pass[pi] + g_state_rem[ri];  gm = g_mix_base + g_mix_pass[pi] + g_mix_rem[ri]
    x = anchor + tanh(gs) * (s_hat - anchor) + gm * delta
  each core layer i (before it):
    u = RMSNorm_1e-5(m_prev) * mixer.norm ; dlt = mix_b @ (mix_a @ u)     # mix_a (r_m, d), mix_b (d, r_m)
    x = x + dk * x + g * dlt ;  dk = delta_kappa + dkappa_pass[pi] + dkappa_rem[ri] ;  g = gamma + gamma_pass + gamma_rem
    x = layer_i with LoRA(x)
  m_p = x
  ```
  Every gate is zero at init, so an untrained adapter reproduces the stock model at any T.
- LoRA (passes >= 1 only, all core layers; "routing_and_out"): DeltaNet in_proj_qkv (not z), in_proj_b, in_proj_a,
  out_proj; attention q_proj (with its gate half), k_proj, v_proj, o_proj; mlp up_proj and down_proj (not gate).
  y = W x + 2 * B diag(1 + pass_delta[pi] + rem_delta[ri]) A x. A ~ N(0,1)/sqrt(in), B = 0. Coda LoRA: same targets, no
  pass terms.
- LoopCD-Hidden after the last pass, before the coda, only while thinking and T >= 2 (their default omega 0.15 at T >= 3,
  ref = m_{T-2}): h = m_{T-1} + omega (m_{T-1} - m_{T-2}); h *= rms(m_{T-1}) / rms(h) (fp32, eps 1e-6).
- Caches: every pass has its own attention KV and DeltaNet conv/recurrent state (vLLM: a prefix per pass; MLX: cache
  list prelude + T x core + coda). Same positions every pass. Cache sized by T; T_max only clamps the slot index.
- MTP: fed the coda's output before the final norm (layer 31's output for the 9B); calibrated after training.
- Checkpoint: safetensors keys workspace_entry.*, core_steps.{i}.mixer.*, core_steps.{i}.layer.<proj>.{lora_a,lora_b,
  pass_delta,rem_delta}, coda.{j}.<proj>.{lora_a,lora_b}; sidecar json with loop_config.

## 2. The training (theirs)
- Stages run (27B, one H100 80 GB, ~4-8 h in all): 1A 600 steps seq 2048 grad-accum 2, lr 3e-5 gates / 1e-5 LoRA,
  lam_kl 0.15; 1B 600 steps seq 4096, lr 2e-5 / 7e-6, lam_kl 0.20, KL on every step; MTP 400 steps. lam_stop 0 (unused).
  Depth per micro-batch from {2,3,4}: 1A 0.45 / 0.385 / 0.165, 1B 0.65 / 0.245 / 0.105.
- Loss: CE on the final pass only (supervised items, answer tokens) + 0.5 lam_kl KL + 0.15 MTP CE; retention items
  (25% of micro-batches): lam_kl KL + 0.02 tap loss (cosine to the stock model's hidden states at a few layers).
  KL: the stock T=1 model (coda LoRA off) as teacher, its top-128 log-probs + a tail bucket, over the last 256 positions.
  AdamW, clip 1.0, 5% warmup then cosine to 0.1x, weight decay 0.01 on matrices only.
- Detached stem: the prelude + pass 0 run without gradient (one forward serves the teacher and the student's start);
  gradients flow through passes 1..T-1 and the coda. 27B peak 62.7 GB at seq 2048.
- Data: synthetic latent tasks (Python state tracing, graph BFS / pointer chains, a modular register machine: direct
  answers), five verified synthetic bug-fix families, ~45 hand-written retention prompts, 300 GSM8K CoT items, and
  their curated SFT set (9,040 items of Qwen3.8-27B traces: SWE-smith, OpenCodeReasoning, KodCode... on HF
  sliderforthewin/loopedqwen-v3-staging). For our 9B the traces should be the distill's own (self-distilled, as their v2),
  made with llama.cpp on 1920X + R9700 from coding/math prompts disjoint from the eval sets.

## 3. Our changes
- Depth sampled over 2..T_max with T_max a knob (5 first; 7-9 if the curve keeps climbing), weighted toward small T;
  slots S = T_max - 1 (their MLX default max_passes 8 = S 7 already allows 8 passes).
- The exit: first the free rule (step norm ||m_p - m_{p-1}|| / ||m_p||, their TO_EXPLORE suggestion), then a small
  trained halting head if the rule is weak. In training, sample exits too so the adapter learns skipped-pass caches.
- Skipped passes' caches: attention slots copy the exit pass's K/V; DeltaNet slots skip the token (trained in).

## 4. The trainer port (PyTorch)
- Base: HF transformers >= 5 (Qwen3_5 classes; 1920X + R9700's pen venv has 5.22.2, no 14600KF + RTX 4070 Ti env has qwen3_5 yet).
  DeltaNet with gradients: flash-linear-attention's chunk_gated_delta_rule (Triton, forward + backward). On CUDA (the
  Ti) it should just work; on ROCm (the R9700) Triton for gfx1201 must be checked first, else transformers' torch
  chunked fallback with checkpointing (slower, more memory).
- Wrapper: stem under no_grad (layers 0..core_start-1, pass 0) -> teacher logits top-128 from stem + coda + head ->
  passes 1..T-1 with adapter modules (LoRA wrappers on the listed projections, entry, mixers) -> coda (+ coda LoRA) ->
  chunked CE + KL. Activation checkpointing per layer; chunked lm_head (vocab 248,320: full logits at 4096 tokens are
  4 GB in fp32).
- 9B on one R9700 (32 GB): frozen BF16 18 GB + adapter (~25M params, fp32 + Adam ~0.4 GB) + checkpointed activations:
  fits at seq 2048-4096. Steps of a few seconds; 1,200 steps + MTP in hours.
- Checks before any training: T=1 logits = HF stock; zero-init adapter at T=2..5 = stock (within bf16); gradients reach
  every adapter tensor; save/load round trip.

## 5. The llama.cpp side (the fork)
- Arch qwen35loop after inkling2_loop: slots n_layer + (T_max-1) x 8 with layer_phys(il); hparams loop.start, loop.end,
  loop.count (T), loop.max, loopcd.omega. Graph: prelude, anchor, pass 0, passes >= 1 (entry, mixers, LoRA'd layers),
  LoopCD, coda, output; MTP via the fork's existing qwen35 nextn path.
- LoRA at inference: per-pass B_p = 2 B diag(1 + pass_delta + rem_delta) folded at load (small); the rank-16 pairs stay
  separate matmuls. Many small ops a pass: fuse the A's sharing an input (q/k/v/up, qkv/b/a) into one matmul. Coda LoRA
  merged into the coda weights at conversion.
- Converter: base GGUF + adapter safetensors -> one qwen35loop GGUF (adapter tensors F16/F32: the RX 480 has no bf16).
- Parity: torch reference logits vs llama.cpp at T = 1..T_max on a few prompts (KL ~1e-3 at Q8_0).
- Early exit later: graph split at pass boundaries, a host decision a pass, slot fill for skipped passes.

## 6. Dev on 14600KF + RTX 4070 Ti (the Ti), training on 1920X + R9700
- Qwen3.5-0.8B (24 layers, d 1024, same layer pattern + MTP, Apache-2.0, 1.63 GiB BF16) for the trainer port and a
  first tiny training run (core 8-15): fast iterations on the Ti, and an early look at the depth curve's shape.
- The 9B itself for llama.cpp work on the Ti: the distill's Q4_K_M (5.8 GB) fits the card for inference.
- Qwen3.5-4B (32 layers like the 9B, same heads; 8.68 GiB) only if a same-layout check is needed short of the 9B.
- Real training: 1920X + R9700, one R9700 per run (loop9b broker task).
