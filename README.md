# looper

Looped recurrent depth for Qwen3.5-architecture models (the recipe of jasontitus/loopedqwen, MIT, ported to PyTorch):
a frozen base, layers [core_start, core_end) run T times a token through a trained adapter (gated workspace entry,
cross-pass mixers, per-pass LoRA, coda LoRA), LoopCD and other nudges at inference. Target: a looped thinking 9B on one
8 GB RX 480, depth up to 5 (more if it pays) with an early exit. An experiment, not part of the fork yet.

## Docs
- [docs/RESULTS.md](docs/RESULTS.md): where it stands, conclusions and tables. Start here.
- [docs/PLAN.md](docs/PLAN.md): the plan, the 8 GB fit, depth, exits, nudges, doomloops.
- [docs/PORT.md](docs/PORT.md): the architecture and training recipe as ported.
- [docs/LOG.md](docs/LOG.md): the dated record of every run.

## Code
- `looper/model.py`: the wrapper (`LoopedQwen35`); `LoopConfig.for_model` scales the 27B's split.
- `looper/train.py`: the trainer (direct tasks or self-distilled traces; `--control`, `--momentum`, `--anytime`,
  `--max-tokens`). `looper/traces.py`: self-distilled shortest-correct thinking traces.
- `looper/generate.py`: batched sampling with a cache per pass, nudges, the simulated exit.
- `looper/evalgen.py` (accuracy and thinking by depth, strict scoring, per-item rows), `evalnudge.py` (readout nudges,
  exits, momentum), `evalcurve.py` (teacher-forced curve by task length), `uncapped.py` (accuracy on items every run
  finished). `looper/tasks.py`: the synthetic tasks.
- `tests/`: stock logits at T=1 and with an untrained adapter at every T, gradients, save/load (CPU by default:
  hides fla and the GPU); the cached generation against HF's (GPU, inside a broker grant only).

## Lab
- `eval/evalrun.py`: the 9B baseline harness against llama-server (AIME 2025, LiveCodeBench v6; full answers kept).
- `jobs/`: every job as submitted. `jobs/sub.sh NAME` submits jobs/NAME.sh to Windmill (`TAG=perseus` for perseus,
  default kallista); `jobs/wait.sh ID` waits for it. Kallista jobs run on the 4070 Ti through the broker task
  `loop-dev`, perseus jobs through `loop9b`. Results: Kallista `~/lab-results/preview/<job id>/`, perseus job dirs and
  `/mnt/md0/evals/runs/`.
