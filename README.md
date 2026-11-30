# looper

Looped recurrent depth for Qwen3.5-architecture models (the recipe of jasontitus/loopedqwen, MIT, ported to PyTorch):
a frozen base, layers [core_start, core_end) run T times a token through a trained adapter (gated workspace entry,
cross-pass mixers, per-pass LoRA, coda LoRA), LoopCD at inference. Target: Qwen3.8-9B-Distill on one 8 GB RX 480,
depth up to 5 (7-9 if it pays) with an early exit. Design: ~/ClaudeCode/looped-9b/PORT.md.

- `looper/model.py`: the wrapper (`LoopedQwen35`), `LoopConfig.for_model` scales the 27B's split.
- `tests/test_model.py`: stock logits at T=1 and with an untrained adapter at every T, gradients, save/load.
  CPU by default (hides fla and the GPU); `LOOPER_DEVICE=cuda` only inside a broker grant (`card run --task loop-dev`).
