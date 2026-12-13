# Looper Architecture

## Overview

This document explains how `looper` adds adaptive recurrent depth to a **100% frozen** language model ([looper/model.py](../looper/model.py), [looper/backbones.py](../looper/backbones.py), [looper/generate.py](../looper/generate.py)) and how that design is accelerated inside the `llama.cpp` Vulkan runtime.

## How It Works (Intuition)

Think of a frozen transformer as a three-stage assembly line:

1. **The Prelude** reads the incoming token and turns it into an initial contextual representation (`anchor`).
2. **The Recurrent Core** (the middle quarter of layers) is where the model does its heavy reasoning. Normally every token passes through this section exactly once. Looper adds a tiny, zero-initialized bridge that feeds the core's output back into its own input so ambiguous tokens can loop through the same frozen weights `2` to `4` times before committing.
3. **The Coda** takes the refined representation and converts it into next-token logits.

Because every new gate and low-rank adapter starts at exact zero, an untrained sidecar changes nothing. Two design choices keep the loop practical on modern hybrid models like `Qwen3.5`:
- **Ranks scale with model width**, preventing the per-pass LoRAs from hijacking the gradient and ensuring ~85–90% of the gain comes from genuine latent recurrence rather than a shallow 1-pass LoRA.
- **One committed recurrent memory (`--shared-gdn`)** avoids keeping 4 conflicting copies of the Gated DeltaNet state across passes — shrinking recurrent cache memory 4× and keeping single-token generation bit-exact with batched runs.

![Looper Two-Tier Adaptive Recurrent Depth & Single Committed GDN State](assets/architecture_flow.png)

---

## 1. Frozen-Base Partitioning & Backbone Abstraction

`LoopedQwen35` wraps any causal language model through [looper/backbones.py](../looper/backbones.py) (`BackboneAdapter`), keeping **100% of base weights frozen**:

- **`Qwen35Backbone`:** Hybrid Gated DeltaNet (GDN linear attention) + Full-Attention models with M-RoPE (`macro_block_size = 4`: 3 GDN layers + 1 Full-Attention layer per macro-block).
- **`StandardCausalBackbone`:** Dense CausalLM models (e.g., Llama / Qwen 4 dense variants, `macro_block_size = 1`).

### Macro-Block-Aligned Split (`LoopConfig.for_model`)
Every transformer is divided into three contiguous sections aligned to `macro_block_size`:

1. **Prelude `[0, core_start)`:** Runs once per token, producing the frozen representation `anchor`.
2. **Recurrent Core `[core_start, core_end)`:** Middle ~25% of layers aligned to whole macro-blocks. Runs `1..T` passes per token (`T_max = 4` is the empirical optimum; zero-shot `T=6` adds `+1.03` passes for `+0.0 pp` gain).
3. **Coda `[core_end, n_layers)`:** Runs once per token on the exiting pass's readout. The first `coda_lora_layers` layers (~half the coda, macro-block-aligned) receive `coda_lora`.

| Model | Layers (`d_model`) | Macro-Block | Core `[start, end)` | `coda_lora` | Ranks (`lora / entry / mix`) | Adapter Params | % of Base |
|---|---:|---:|---|---:|---|---:|---:|
| **`Qwen3.5-9B`** | 32 (`4096`) | 4 (3 GDN + 1 Attn) | `[12, 20)` (2 blocks) | 4 `[20, 24)` | `12 / 96 / 96` | **17.80M** | **0.19%** |
| **`Qwen3.5-0.8B`** | 24 (`1024`) | 4 (3 GDN + 1 Attn) | `[8, 16)` (2 blocks) | 4 `[16, 20)` | `4 / 64 / 64` | **2.48M** | **0.31%** |

### Why `--scale-ranks` Is Mandatory
Keeping 27B ranks (`lora=16, entry=128, mix=128`) on smaller models causes severe **LoRA hijacking**: on 0.8B (`d=1024`), unscaled rank-16 LoRA gave the 1-pass LoRA enough capacity to absorb 83–95% of all logit movement while `WorkspaceEntry` gates stayed shut (`0.003–0.006`). Scaling `lora_rank` and `entry/mixer_rank` proportionally to `d_model / 5120` restores the intended capacity balance so recurrence carries ~85–90% of the computation (`lora_logit_share = 10.8–12.2%` on 9B Stage 1).

---

## 2. Core Recurrent Primitives (Zero-Init Identity)

Pass `p = 0` runs the unmodified stock core on `anchor` to produce `m_0` (no `WorkspaceEntry`, no `Mixer`, no core LoRA). Passes `p = 1 .. T-1` (`pi = min(p - 1, S - 1)`, `S = t_max - 1`) inject recurrent state through three zero-initialized modules:

### 2.1 `WorkspaceEntry` (RMS-Matched State Blending)
At the start of pass `p >= 1`, `m_{p-1}` is RMS-normalized, scale-matched to `anchor`, and blended back into `anchor` with a learned low-rank nonlinear residual:

```math
n_s = \text{RMSNorm}(m_{p-1}) \odot w_s, \qquad n_a = \text{RMSNorm}(a) \odot w_a, \qquad \hat{s} = n_s \cdot \frac{\text{RMS}(a)}{\text{RMS}(n_s)}
```

```math
x = a + \tanh(g_s) \odot (\hat{s} - a) + g_m \odot \big(E_b E_a [n_s;\, n_a]\big)
```

where $`g_s = g_{s,\text{base}} + g_{s,\text{pass}}[\text{pi}]`$ and $`g_m = g_{m,\text{base}} + g_{m,\text{pass}}[\text{pi}]`$. Because $`g_s`$ and $`g_m`$ initialize to zero, an untrained pass `p` receives exact `anchor`.

### 2.2 Per-Layer Cross-Pass `Mixer`
Before every core layer `il in [core_start, core_end)` on pass `p >= 1`, a lightweight low-rank mixer injects `m_{p-1}` directly into the residual stream:

```math
x \leftarrow x + \delta_\kappa \odot x + \gamma \odot \big(M_b M_a\, \text{RMSNorm}(m_{p-1})\big)
```

with zero-initialized base + per-pass-slot vectors $`\gamma`$ and $`\delta_\kappa`$.

### 2.3 Pass-Invariant `LoRALinear` (`--no-rem`)
Every linear projection inside core layers `[core_start, core_end)` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`, `gate_proj`, `up_proj`, `down_proj`) receives pass-modulated LoRA:

```math
y = W x + \frac{\alpha}{r}\, B \big((1 + \Delta_{\text{pass}}[\text{pi}]) \odot (A x)\big)
```

- **Pass invariance (`use_rem = False` / `--no-rem`):** Upstream looped architectures condition on *remaining passes* (`rem_delta[T - 1 - p]`), which makes pass `p=1` depend on whether `T=2` or `T=4` — breaking early exit (intermediate passes collapsed to `12.2%` when evaluated without knowing `T` in advance). Dropping `rem_*` makes pass `p` **bit-identical regardless of `T_max`**, enabling exact single-trajectory early exit and zero-shot depth extrapolation.
- **`coda_lora`:** Applied on `[core_end, core_end + coda_lora_layers)` whenever the adapter is active (including `T=1` `SkipGateHead` skips, so skipping never drops back into the stock model's overthinking attractor).

---

## 3. Single Committed GDN State (`--shared-gdn`) & Easy-Token Skip-Dropout

### The Hybrid-GDN `B=1` Dilemma
On pure KV-attention transformers, keeping `T` separate KV caches (one per pass) works cleanly at `B=1`. On hybrid Gated DeltaNet (`Qwen3.5`) models, each GDN layer maintains a **stateful recurrent matrix** $S_t \in \mathbb{R}^{H \times d_k \times d_v}$ updated sequentially at every token. Maintaining `T` separate GDN state streams creates an unsolvable conflict when `SkipGateHead` exits a token at `T=1`:

- **Copying Pass-0 stock state into passes `1..T-1`** overwrites the looped GDN memory accumulated on previous reasoning tokens, collapsing `</think>` closure.
- **Leaving passes `1..T-1` GDN states untouched** silently drops the skipped token from looped GDN memory, causing state desynchronization at `B=1`.

### Structural Fix: One Canonical Committed GDN State (`--shared-gdn`)
Instead of `T` separate GDN streams, every GDN layer keeps **exactly one canonical committed state $S_{t-1}$**:

1. **Pre-step snapshot:** Before running Pass 0 at token $t$, snapshot $S_{t-1}$ for the core GDN layers (on GPU in `llama.cpp`, 0.012 ms).
2. **Shared read across passes:** Pass 0, Pass 1, ..., Pass $p^*$ all read from the **exact same pre-step $S_{t-1}$** (restoring $S_{t-1}$ before each extra pass `p >= 1`).
3. **Single commit on exit:** Whichever pass $`p^* \in \{0, 1, \dots, T-1\}`$ exits for token $t$ (`T=1` skip, `T=2/3` halt, or `T=4` max) commits its post-step state $`S_t^{(p^*)}`$ as the sole $`S_t`$ for token $`t+1`$.

**Two immediate wins:**
1. **4× smaller GDN cache** (critical for 8 GB GPUs and long 128K contexts).
2. **Bit-exact `B=1` vs. batched parity** (verified in [tests/test_shared_gdn.py](../tests/test_shared_gdn.py)).

### Training Alignment: Easy-Token-Only Parallel Skip-Dropout
At inference, $S_t$ is a single GDN stream mixing Pass-0 updates (from skipped boilerplate tokens) and Pass-$p^*$ updates (from looped reasoning tokens). To keep training 100% parallel across full `4,096`-token sequences while matching that exact mixed stream, `looper/train.py` applies **Easy-Token-Only Parallel Skip-Dropout**:

- On `40%` of microbatches (`--skip-drop-frac 0.40`), sample a skip rate $p_{\text{skip}} \sim U(0.05, 0.35)$ (`--skip-drop-max 0.35`).
- Restrict eligibility strictly to **easy tokens** where stock Pass-0 cross-entropy $\text{CE}_0 < 0.25$ nats (`--skip-drop-ce 0.25`), **explicitly excluding `</think>` and EOS** so hard reasoning tokens and closure boundaries are never dropped.
- On masked positions, `LoRALinear` (`ctx.token_mask`), `WorkspaceEntry`, and `Mixer` bypass cleanly so their hidden state equals Pass-0 `m_0` inside the single shared chunked GDN pass.

Blind random skip-dropout (`v1`: `75% × 50%` over all tokens) dropped hard math/code/`</think>` tokens and lost `−9.4 pp` macro; switching to easy-token-only skip-dropout (`v2`) eliminated the regression and delivered **`−23.0%` real `B=1` wall-clock speedup**.

---

## 4. Exact Two-Stage Backward (VRAM Efficiency)

Training 9B BF16 (`18 GiB` frozen weights) at `L = 4096, T = 4` with `--anytime` supervision at every pass would naively keep 4 simultaneous coda autograd graphs + 248K-vocab logits alive, overflowing a 32 GB GPU.

`looper/train.py` uses **exact two-stage backward**:
1. Run the core through `p = 0 .. T-1` under gradient checkpointing, storing only detached core readouts $m_p$ (`requires_grad=True` leaf proxies).
2. For each pass $p$ sequentially, run the coda + chunked `256`-token LM-head loss (`CHUNK = 256` keeps FP32 vocab logits at ~0.25 GiB) and backpropagate immediately into `coda_lora` + $\partial \mathcal{L} / \partial m_p$, freeing the coda graph before the next pass.
3. Backpropagate the accumulated $\sum_p \partial \mathcal{L} / \partial m_p$ through the recurrent core once.

Verified numerically identical to monolithic backward (`max_diff = 7.45e-9`), keeping 9B BF16 Stage-1 training at **`28.4–28.6 GiB` peak VRAM** on a single 32 GB R9700 (with ROCm `expandable_segments` OFF and an automatic allocator defragment guard at 27.5–28.5 GiB).

---

## 5. `llama.cpp` GGUF v3 Sidecar & Runtime Optimization (`22.8 → 52.5 tok/s`)

![9B Full-Kit Throughput Ladder & Length Outcome](assets/length_bucket_and_throughput.png)

The trained PyTorch loop adapter exports cleanly to a standalone GGUF v3 sidecar (`68 MiB` on disk, **`34 MiB` FP16 in VRAM** on 9B) loaded on top of any quantized base GGUF (`Qwen3.5-9B-UD-Q4_K_XL.gguf`, `5.6 GiB`).

Profiling on `1920X + R9700` (Vulkan / RADV) showed plain stock `Q4_K_XL` at **`85.4 tok/s`** (`11.71 ms/tok`) vs. the initial unoptimized Full-Kit port at **`22.8 tok/s`**. Two rounds of optimization (`llama-loop-9b-fast` → `llama-loop-9b-v2`) lifted 9B Full-Kit throughput to **`52.5 tok/s` (`2.3×` over baseline `llama.cpp`, `8.2×` over PyTorch BF16)**:

| Optimization | Impact |
|---|---|
| Persistent on-GPU core GDN snapshot (`ggml_backend_tensor_copy_n`) + removed redundant `synchronize()` | Eliminated host round-trips on every pass restore |
| Per-phase cached single-token decode graphs (`loop_phase_slots` + `can_reuse`) | Eliminated per-pass graph rebuilds |
| 9-op zero-intermediate batched `ggml_mul_mat` for Pantheon GDN feature extraction | `3.29 → 0.64 ms/tok` |
| Reusable 8-slot on-GPU boundary snapshot pool | `1.30 → 0.012 ms/tok` |
| AVX2+F16C L3-resident Pantheon weights (`10 MB → 5 MB`, fits Zen-1 8 MB CCX L3) + 4-thread CCX OpenMP | `0.99 → 0.39 ms/tok` |
| Skip Pantheon/GDN/boundary work after `</think>` + FP16 runtime loop weights + direct greedy `argmax` | `sample: 0.46 → 0.18 ms/tok`, `−34 MiB` VRAM |
| Tuned R9700 Vulkan env (`GGML_VK_SPIN_WAIT=2000`, `FLOPS_PER_SUBMIT=1e8`, `SUBALLOC=4GiB`; **no** `transfer_queue`) | Within `~1.3 ms/tok` of raw hardware bandwidth ceiling |
