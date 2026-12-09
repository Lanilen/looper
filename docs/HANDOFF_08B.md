# Qwen3.5-0.8B Looped Model — Handoff Brief

Compact reference for continuing experiments on the looped `Qwen3.5-0.8B` model (e.g., **KV cache rewind + latent carry-over / Driver–Navigator** experiments) in a fresh session.

---

## 1. Where Everything Lives

All paths below are identical on **`1920X + R9700`** and mirrored to **`14600KF + RTX 4070 Ti`** (via `looper-mirror.timer`, every 15 min).

### Code & Python Environments
- **Repo:** `/srv/work/src/looper` (git remote `lab` = `storage-host:/srv/lab/git/looper.git`; sync to `1920X + R9700` via `git push workstation-r9700:src/looper main:refs/heads/from-14600KF + RTX 4070 Ti`).
- **Python venvs:**
  - `1920X + R9700`: `~/venvs/loop/bin/python` (PyTorch + ROCm 7.14 + `transformers 5.24.1` + `fla`). **Always invoke via `~/src/looper/bin/looper-env` inside `card run --task loop9b`** — it pins `ROCR_VISIBLE_DEVICES` to the granted card, sets `LOOPER_SHIFT_CONV=1` (avoids MIOpen bf16 depthwise `conv1d` fault on RDNA4), and keeps `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`.
  - `14600KF + RTX 4070 Ti` (CPU smoke tests only; all GPU looper runs go on `1920X + R9700`): `~/venvs/loop/bin/python` with `LOOPER_DEVICE=cpu CUDA_VISIBLE_DEVICES=""`.

### Base Weights (`Qwen/Qwen3.5-0.8B`, BF16, 1.7 GB)
- **Path:** `/mnt/md0/models/qwen3.5-0.8b`
- **Architecture:** `24` layers (`6` macro-blocks of `3× linear_attention [Gated DeltaNet] + 1× full_attention`), `hidden_size = 1024`, `intermediate_size = 3584`, `vocab_size = 248,320`, `tie_word_embeddings = true`, M-RoPE (`partial_rotary_factor = 0.25`).
  - Full-attention layers (6): indices `3, 7, 11, 15, 19, 23` (`num_key_value_heads = 2`, `head_dim = 256`).
  - Linear-attention / GDN layers (18): all other indices (`16` key/value heads, `head_dim = 128`, `linear_conv_kernel_dim = 4`, fp32 recurrent state).
- **Special tokens:** `<|im_end|>` (`248046`), `<think>` (`248068`), `</think>` (`248069`).

### Verified Post-Review 0.8B Looped Checkpoints (2026-12-02)
> **Ignore pre-review checkpoints** (`k_loop08*` / `/mnt/md0/loop08/t3` from 2026-12-01): those were trained before fixing LoRA hijack, weight decay on 2D gate tables, KL prompt leakage, and undetached `--anytime` hinge (see `REVIEW.md` and `docs/LOG.md`).

All verified checkpoints below share the same aligned `8 / 8 / 8` architecture (`core = [8, 16)`, `coda_lora = 4` on `[16, 20)`, `--scale-ranks` → `lora_rank = 4`, `entry_rank = 32`, `mixer_rank = 32`, `t_max = 4`, **`1.78M` adapter params = `0.22%` of base**; `0.76M` for `pure_loop`), trained on `v2+rg_chain` (`pointer` + `machine_v2` + `chain_sum`, held-out `n = 600`):

| Recommended use | Checkpoint path (`.safetensors` + sibling `.json`) | Training config | Key verified numbers (held-out `n = 600`) |
| --- | --- | --- | --- |
| **Best all-around / early-exit & rewind ready** | `~/lab-results/preview/01a23410-72f3-1574-e212-bc59a03a3ba2/ee_loop/adapter-1500.safetensors` | 1,500 steps, `--anytime --no-rem --halt-head`, `lr=3e-4`, `lora_lr=3e-5` | `T1 4.8%` → `T2 22.2%` → `T3 23.0%` → `T4 21.8%` (rem-invariant across `T`), `lora_logit_share 14.7%`, contractive `step_norms [0.349, 0.073, 0.060]`, `HaltingHead` `p=2` AUROC **`0.8154`** (exits scale monotonically with difficulty) |
| **Best anytime (with `rem` conditioning)** | `~/lab-results/preview/01a233d9-db97-75af-db46-424f6748417d/anytime_loop/adapter-1500.safetensors` | 1,500 steps, `--anytime`, `lr=3e-4`, `lora_lr=3e-5` | **`23.7%` (`T2`), best `CE 0.888` (`T3`), `chain_sum 45.0%`**, `entry_rel_shift 9.0%`, contractive `step_norms [0.330, 0.083, 0.055]`, `lora_logit_share 17.7%` |
| **Standard loop (fixed depth, no early exit)** | `~/lab-results/preview/01a233d9-db97-75af-db46-424f6748417d/full_loop/adapter-1500.safetensors` | 1,500 steps, final-pass loss only, `lr=3e-4`, `lora_lr=3e-5` | `23.5%` (`T3`, `CE 0.898`, `chain_sum 46.5%`), **collapses if exited early** (`12.2–12.8%` at `T2/T3` with `rem_as=4`) |
| **Matched no-loop control (`T1L`)** | `~/lab-results/preview/01a233d9-db97-75af-db46-424f6748417d/control/adapter-1500.safetensors` | 1,500 steps, `--control`, `lora_lr=1e-4` (converged) | `20.7%` (`CE 0.904`, `chain_sum 38.0%`) — baseline that loop beats by `+2.8–3.0 pp` overall and `+7–8.5 pp` on `chain_sum` |
| **Pure-Loop ablation (zero LoRA)** | `~/lab-results/preview/01a233b3-bc00-0320-97cd-447ba4222d6d/pure_loop/adapter-600.safetensors` | 600 steps, `--no-lora` (`0.76M` params, entry + mixers only) | `4.8% → 16.0%` (`CE 1.702 → 1.040`, `lora_logit_share = 0%`) — proves pure latent recurrence works without LoRA |

> **Important behavioral caveat on stock 0.8B:** Stock `Qwen3.5-0.8B` in `<think>` mode tends to doomloop on multi-step math (e.g., GSM8K 15/16 hit the 4K cap) and emits chat prose on raw Reasoning Gym prompts, while behaving cleanly on direct-answer algorithmic tasks (`v2+rg_chain`) and short bounded generations. Keep that in mind when picking test tasks for Driver/Navigator rewind!

---

## 2. How to Load & Run the 0.8B Looped Model

```python
import json, torch
from transformers import AutoTokenizer
from looper.backbones import load_base_model
from looper.model import LoopConfig, LoopedQwen35
from looper.generate import generate

MODEL = "/mnt/md0/models/qwen3.5-0.8b"
ADAPTER = "/home/roger/lab-results/preview/01a23410-72f3-1574-e212-bc59a03a3ba2/ee_loop/adapter-1500.safetensors"

tok = AutoTokenizer.from_pretrained(MODEL)
base = load_base_model(MODEL, dtype=torch.bfloat16).to("cuda").eval()
cfg = LoopConfig.from_dict(json.load(open(ADAPTER.rsplit(".", 1)[0] + ".json")))
lm = LoopedQwen35(base, cfg).to("cuda").eval()
lm.load(ADAPTER)

# Stock baseline: T=1 | Looped: T=2..4 | Learned early exit: halt_thr=0.50
res = generate(lm, tok, [{"prompt": "..."}], mode="loop", T=4, halt_thr=0.50, thinking=False, max_new=64)
```

Key modules in `/srv/work/src/looper`:
- [looper/model.py](file:///srv/work/src/looper/looper/model.py): `LoopConfig`, `WorkspaceEntry`, `Mixer`, `HaltingHead`, `LoopedQwen35` (`stem`, `passes`, `coda`, `gate_telemetry`), `loopcd`.
- [looper/backbones.py](file:///srv/work/src/looper/looper/backbones.py): `Qwen35Backbone` / `StandardCausalBackbone` abstraction (`prepare_train`, `prepare_decode`, `call_layer`).
- [looper/generate.py](file:///srv/work/src/looper/looper/generate.py): `_forward` and batched `generate` with per-pass `DynamicCache`s (`caches[0..T-1]`), `LoopCD`, `exit_tau`, and `halt_thr`.
- [looper/tasks.py](file:///srv/work/src/looper/looper/tasks.py) & [looper/bench.py](file:///srv/work/src/looper/looper/bench.py): deterministic `v2` (`pointer`, `machine_v2`) + `rg_chain` (`chain_sum`) task suites.
- [looper/evaldirect.py](file:///srv/work/src/looper/looper/evaldirect.py), [looper/evalescape.py](file:///srv/work/src/looper/looper/evalescape.py), [looper/evalsettle.py](file:///srv/work/src/looper/looper/evalsettle.py): evaluation & diagnostic harnesses.

---

## 3. Technical Notes Specifically for KV Cache Rewind + Latent Carry-Over (Driver / Navigator)

Because `Qwen3.5-0.8B` is a **hybrid `3× Gated DeltaNet + 1× Full Attention` architecture**, cache rewind has one critical gotcha and three natural latent carry-over hooks:

### Critical Gotcha: Hybrid Cache Rewind Cannot Slice DeltaNet Backwards
A `transformers` `DynamicCache` for `Qwen3.5` stores two completely different state types across the 24 layers:
1. **6 Full-Attention layers (`3, 7, 11, 15, 19, 23`):** Standard KV tensors `(B, 2, seq_len, 256)` — trivially rewindable by truncating/cropping `seq_len` back to `t0`.
2. **18 Gated DeltaNet layers (all other indices):**
   - `recurrent_states[l]`: fixed-size associative memory matrix `(B, 16, 128, 128)` in `float32` — **cannot be sliced back in time**!
   - `conv_states[l]`: rolling depthwise causal conv buffer `(B, C, 4)` — **cannot be sliced back in time**!

**How to rewind cleanly:** Snapshot (`.clone()`) the 18 GDN `recurrent_states` + `conv_states` at any candidate checkpoint `t0` (only **~19 MB total** at `B=1` on 0.8B!), and on rewind restore the GDN snapshot while truncating the 6 Full-Attention KV tensors back to `t0` (and resetting `pos` / `mask` to `t0`).

### Three Natural Latent Carry-Over Hooks ("Navigator → Driver")
When the **Driver** drafts tokens `t0 → t1`, the **Navigator** inspects/critiques (or detects a bad trajectory / high uncertainty / high `HaltingHead` difficulty), and you rewind the token stream + Full-Attention KV cache back to `t0`, you have three clean places to carry latent information across the rewind:

1. **Selective / Blended DeltaNet State Carry-Over (zero extra parameters!):**
   - Truncate the 6 Full-Attention KV caches strictly back to `t0` (so explicit token attention sees a clean rewind), while blending the GDN recurrent memory $S_{\text{rewind}} = (1 - \alpha)\, S_{t_0} + \alpha\, S_{t_1}$ (either across all 18 GDN layers, or **only inside the core `[8, 16)`** while hard-rewinding prelude `[0, 8)` and coda `[16, 24)`!).
   - Because GDN's $128\times 128$ state acts like a fast-weight associative scratchpad, this literally carries compressed latent memory of the aborted/navigated branch without keeping its tokens in the prompt or KV cache.
2. **Looped `WorkspaceEntry` / `Mixer` Carry-Over (reuses the trained loop bridge directly!):**
   - Feed a pooled/final hidden state $m_{\text{nav}}$ from the Navigator pass (or the end of the aborted `t0 → t1` rollout) as `m_prev` into `lm.entry(m_nav, anchor, pi, ri)` and `lm.mixers[k](x, m_nav, pi, ri)` when the Driver re-decodes from `t0`!
   - With `ee_loop/adapter-1500.safetensors` (`--no-rem`), `WorkspaceEntry` and `Mixer` are already trained to blend a prior latent state into the frozen `anchor` without breaking the base distribution (and RMS-matching prevents scale blow-up).
3. **Asymmetric Per-Pass Caches (`caches[0]` vs `caches[1..T-1]`):**
   - In `looper/generate.py`, pass 0 (`caches[0]`) is the stock base path and passes `1..T-1` (`caches[1..]`) are the recurrent passes. Rewinding `caches[0]` (Driver) back to `t0` while keeping or selectively blending `caches[1]` (Navigator) lets the looped core attend/recur over the Navigator's trajectory while the prelude/coda generate cleanly from `t0`.

---

## 4. Lab Rules Reminder for the New Session
- Run all GPU workloads on **`1920X + R9700`** via Windmill jobs (`jobs/sub.sh`, `jobs/wait.sh`) inside `card run --task loop9b` using `~/src/looper/bin/looper-env` (never run GPU looper jobs on 14600KF + RTX 4070 Ti's Ti without explicit owner go).
- Check `card status` before submitting on `1920X + R9700` (do not submit during an active `fork-check` demand or owner hold).
- Never delete or overwrite existing `/mnt/md0/looper-train/` or `/mnt/md0/evals*` files (especially quarantined `/mnt/md0/evals-quarantine/gpqa/`).
