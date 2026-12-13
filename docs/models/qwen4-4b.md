# Model Spec: `Qwen 4 4B` (Porting Template)

- **Config template:** [configs/qwen4-4b.template.env](../../configs/qwen4-4b.template.env)
- **Target hardware:** `1920X + R9700` (32 GB) for fast BF16 training (`~12–16 GiB` VRAM at `batch=2`); `Q6_K` / `Q8_0` (`~4–5 GiB`) fits comfortably on an 8 GB GPU (`1920X + RX480x2`) with generous KV-cache headroom.

---

## 1. Architecture & Backbone Pre-Flight

1. **Backbone check ([looper/backbones.py](../../looper/backbones.py)):**
   - If `Qwen 4 4B` is a standard dense CausalLM, `StandardCausalBackbone` (`macro_block_size = 1`) works automatically with zero code changes (already verified by `tests/test_model.py`).
   - If it introduces a new hybrid linear-attention / M-RoPE layer signature, add a ~25-line `BackboneAdapter` subclass mirroring `Qwen35Backbone`.
2. **Partitioning & rank scaling:**
   - Use `LoopConfig.for_model(n_layers, interval=macro_block_size, hidden_size=d_model, scale_ranks=True)` so core = middle 25% of layers and adapter params stay at **`~0.20–0.25%`** of base parameters.
   - If the backbone is pure KV-attention (no GDN layers), `--shared-gdn` is a clean no-op and per-pass KV caches remain compact.

---

## 2. Data Plan (Zero Rework on Shared Pools)

Reuse the exact model-independent, 13-gram-decontaminated prompt pool:
1. **Prompt pool:** `pool9b.jsonl` (`5,737` prompts across `hendrycks_math`, `numina_math_15`, `gsm8k_train`, `acecode_87k`, `taco_verified`, `ai2_arc`; `surviving_eval_overlaps: 0`).
2. **Self-distillation check (`looper.distill9b`):**
   - Run stock `Qwen 4 4B` on `pool9b.jsonl` (`max_tokens = 4096`).
   - If stock 4B achieves a healthy solve rate (`>= 25%`, expected for a 4B reasoning model), use its self-distilled verified `<4K` traces (9B recipe).
   - Only if stock 4B cannot close `<think>` reliably, fall back to curated multi-domain `<2K` traces (0.8B recipe).
3. **Stage-1 synthetic mix:** `60%` `v3+rg_chain` (`looper/tasks.py`, zero download) + `40%` verified traces + `25%` KL retention (`lam_kl=0.10, lam_stop=0.50`).
4. **Stage-2 Dr.GRPO v2:** Decontaminated `hendrycks_math` train (Levels 1–3), pure binary `0/1` reward, `40–60` steps.

---

## 3. Porting Checklist

- [ ] Copy `configs/qwen4-4b.template.env` → `configs/qwen4-4b.env` and set `MODEL_HF` / `MODEL_GGUF`.
- [ ] Run stock baselines (`eval/eval9b.py`) before any training.
- [ ] Self-distill verified `<4K` traces (`looper.distill9b`).
- [ ] Train Stage 1 (`--anytime --no-rem --halt-head --skip-gate --freeze-lora-steps 150 --scale-ranks`, easy-token skip-dropout if hybrid) + matched 1-pass control (`--control`) to verify causal recurrence gain and `lora_logit_share < 0.15`.
- [ ] Run `looper.evalsettle` to confirm Gamma settling parameters and calibrate `halt_thr` / `skip_thr`.
- [ ] Sweep `<think>`-gated `LoopCD` $`\omega \in \{0.0, 0.10, 0.15\}`$ (9B likes `0.15`, 0.8B likes `0.0`).
- [ ] Run Stage-2 Dr.GRPO v2 + Stage-2b `--skip-only` re-fit, then export GGUF v3 sidecar.
