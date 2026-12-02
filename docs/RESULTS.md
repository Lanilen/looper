# Looped Qwen3.5: results so far

> **2026-12-02 update:** The pre-review 0.8B tables below are historical only (invalidated by the implementation defects documented in [REVIEW.md](../REVIEW.md)). All defects are now fixed (`f2186a3`..`4e2b088`) and verified on `perseus`; clean post-fix 0.8B mechanical verification results appear first below, and the project is moving to `Qwen3.5-9B`.

Current conclusions first; the tables below them; the full dated record in [LOG.md](LOG.md), the design in
[PLAN.md](PLAN.md) and [PORT.md](PORT.md). Updated 2026-12-02.

## Post-review 0.8B mechanical verification (2026-12-02, `perseus` R9700)
Fixes landed (`f2186a3`, `4e2b088`): supervised KL masked strictly to tail ≤256 **answer** tokens (`0.5 * lam_kl`) + 25% general retention stream (`lam_kl`); name-based no-weight-decay for all norms/gates/2D pass-rem tables; separate gradient clipping for gates vs LoRA vs halting head; `LoopCD` and early-exit prefill guard + `in_think` gating; aligned macro-block `coda_lora_layers` (`4` on 9B); `--scale-ranks` (`r=4, m=32` on 0.8B); detached `prev` in `--anytime` monotone hinge; `--no-rem` pass invariance; learned `HaltingHead` (`--halt-head`).

Evaluated on shortcut-free, bare-answer direct tasks (`v2:test` = `pointer` + `machine_v2` + `rg_chain:test`, `n=600` held-out; stock 0.8B natively outputs bare integers on `v2`):

| Run (1,500 steps, `t_max=4`, `batch=16×1`) | `lora_logit_share` | `entry_rel_shift` | `step_norms` (`p=2,3,4`) | Best Acc (`all`) | Best CE | `chain_sum` (2% floor) |
|---|---:|---:|---|---:|---:|---:|
| Stock `T1` | — | 0.0% | — | 4.8% | 1.702 | 1.5% |
| Converged `control` (`T1L`, `lora_lr=1e-4`) | 100.1% | 0.0% | `[0.228, 0.013, 0.013]` | 20.7% (`T1L`) | 0.904 | 38.0% |
| `full_loop` (`lr=3e-4`, `lora_lr=3e-5`) | **19.2%** | 5.7% | `[0.234, 0.128, 0.187]` | **23.5%** (`T2/T3`) | 0.898 (`T3`) | **46.5%** (`T3`, +8.5 pp) |
| `anytime_loop` (fixed `prev.detach()`) | **17.7%** | 9.0% | **`[0.330, 0.083, 0.055]`** | **23.7%** (`T2`) | **0.888** (`T3`) | **45.0%** (`T2/T3`, +7.0 pp) |
| `ee_loop` (`--anytime --no-rem --halt-head`) | **14.7%** | **9.4%** | **`[0.349, 0.073, 0.060]`** | **23.0%** (`T3`) | 0.900 (`T3`) | **43.5%** (`T3`, +5.5 pp) |

Key mechanical takeaways:
- **LoRA hijack broken:** `lora_logit_share` dropped from `95.3%` (pre-fix) to `14.7–19.2%` (`0%` in the 600-step `pure_loop` zero-LoRA check, which jumped `4.8% → 16.0%` solely via `WorkspaceEntry + Mixer`). Both looped arms beat the converged 1-pass `control` (`+2.3` to `+3.0 pp` overall, `+5.5` to `+8.5 pp` on `chain_sum`, up to `+17 pp` on hard 7–10 term sums).
- **`--anytime` + `--no-rem` enables exact early exit:** Without `--anytime`, `full_loop` collapsed to `12.2–12.8%` on intermediate passes under a fixed `rem_as=4` trajectory. With `--anytime --no-rem`, fixed-`T` (`evaldirect`) and single-trajectory (`evalescape`) accuracies match to 4 decimal places (`T2 22.2%`, `T3 23.0%`, `T4 21.8%`) with clean contractive step norms (`0.349 → 0.073 → 0.060`).
- **Learned `HaltingHead` unlocks `T=2` exits & adaptive difficulty scaling:** `p=2` oracle-settling **AUROC = `0.8154`**; at `thr=0.40` it beats both fixed `T2` and `T4` in **`2.04` mean passes** (median `2.0`, `576` exit at `T2`); at `thr=0.50` `chain_sum` exit depth scales monotonically with problem length (`4` terms `2.17` → `6` terms `2.35` → `8` terms `2.74` → `10` terms `3.03`) with zero difficulty supervision.

---

## Historical pre-review 0.8B conclusions (superseded — kept for record)
- **On a shortcut-free task the loop still only ties the control (12-02).** Reasoning Gym chain_sum (2% floor):
  loop 45% at 2 passes, control 47%; overall 41.3 vs 42.5%. Thinking on GSM8K/MATH and the nudges are running.
- **The 0.8B comparisons on our own puzzles couldn't tell (12-02).** Both arms' big jump over stock is mostly shortcuts: on the
  path task a glance at the edge list (no way in/out = -1, a direct edge = 1) scores 64% with no search, and trained
  models score ~69%; stock just guesses (its 20.7% = always answering the commonest answer). Items that need depth are
  a minority, so loop = control says little either way. v2 tasks without shortcuts are proposed (LOG.md 12-02).
- **No evidence yet that the loop itself helps.** On the 0.8B, both with direct answers and with thinking, a no-loop
  control fine-tuned on the same data matches the looped adapter at every depth (2 to 5 passes). The gains over stock
  come from the fine-tune. The 9B, trained on self-distilled thinking traces, is the real test (not started).
- **Thinking gets shorter, accuracy goes up on the 0.8B, but the control does it too** (stock median thinking 4,096 =
  the cap, ~1.2-2.3k after training on the shortest correct traces).
- **Base for the 9B: stock Qwen3.5-9B (decided 12-02).** At the same Q4 the Qwen3.8 distill is 8 points worse on AIME
  (52.5 vs 60.8%) and 12 on LiveCodeBench (40.6 vs 52.6%), with 31 LCB doomloops (none right) vs 11. Qwen/Qwen3.5-9B
  BF16 downloading to perseus; the distill deleted (its eval answers kept).
- **On AIME the cap decides the score:** nearly every answer that finishes inside 32k tokens is right. So shorter
  thinking would be accuracy directly, if the loop can shorten it.
- **Past 5 passes looks worthless on the only curve we have** (Vnswz's adapter): each pass gains half the previous one;
  checking on ours (the 6 and 7 rows of k_loop08a).
- **Scoring was fixed 12-01:** the 0.8B tables before looper 64e121c counted a cut-off answer's last number (luck on
  small answer spaces). Tables from that commit on are strict, with the old score kept as `acc_loose`.

### Trusted benchmarks, direct answers (k_rg_direct, 12-02)
Reasoning Gym, 1,500 steps on 6,000 items, 300 test items a task; teacher-forced exact match.

| | stock | loop 1 pass | T2 | T3 | T5 | no-loop control |
|---|---|---|---|---|---|---|
| chain_sum (floor 2%) | 0.0 | 39.0 | 45.0 | 44.3 | 42.7 | 46.7 |
| string_manipulation (floor 29%) | 0.0 | 38.0 | 37.0 | 36.7 | 37.0 | 41.3 |
| family_relationships | 7.0 | 100 | 100 | 100 | 100 | 99.7 (saturated) |
| all, with BBH tracking (no transfer, at chance) | 4.4 | 40.6 | 41.3 | 41.1 | 40.9 | 42.5 |

Extra passes beat the loop's own single pass on long sums, but the control matches or beats the loop everywhere.

## 9B baselines (no loop)
One R9700 each, llama-server -np 8, temp 0.6 / top-p 0.95 / top-k 20, 32k-token cap. AIME 2025: 30 problems x 4
samples. LiveCodeBench v6: 175 problems x 1. Answers with full thinking: perseus `/mnt/md0/evals/runs/<run>/`.

| run | AIME | median tokens / cut at cap | LCB | LCB easy / medium / hard | median tokens / cut at cap |
|---|---|---|---|---|---|
| Qwen3.8 distill Q8_0 (d38q8) | 72/120 = 60.0% | 28,568 / 49 | 76/175 = 43.4% | 37/43, 27/52, 12/80 | 11,800 / 53 |
| stock Qwen3.5 UD-Q4_K_XL (q35q4) | 73/120 = 60.8% | 28,080 / 46 | 92/175 = 52.6% | 40/43, 36/52, 16/80 | 30,195 / 82 |
| Qwen3.8 distill Q4_K_M (d38q4) | 63/120 = 52.5% | 31,320 / 56 | 71/175 = 40.6% | 40/43, 24/52, 7/80 | 13,756 / 61 |

On the answers that finished in both runs:

| | AIME (60 answers, 19 problems) | LCB (83 problems) |
|---|---|---|
| distill Q8_0 | 60/60 = 100% | 61/83 = 73.5% (median 1,291 tokens) |
| stock 3.5 Q4 | 59/60 = 98.3% | 75/83 = 90.4% (median 11,463 tokens) |

The distill under-thinks code: short and wrong more often. Doomloops (the last quarter of the thinking mostly
repeating earlier text): distill Q8 AIME 2, LCB 22 (none right); distill Q4 AIME 2, LCB 31 (none right); stock AIME 0, LCB 11 (4 still right). Most cap hits are
long thinking, not loops.

## 0.8B (Qwen3.5-0.8B, core layers 8-15, on the 4070 Ti)

### Direct answers, no thinking (k_loop08 / 08c / 08e)
Synthetic tasks (trace a program, shortest path, a mod-7 register machine), teacher-forced exact match, ~+-3 points.

| | T1 stock | T2 | T3 | T4 | T5 | no-loop control |
|---|---|---|---|---|---|---|
| exact match | 20.7% | 48.0 | 48.0 | 49.3 | 47.3 | 47.3 |

By task length (3-5 up to 14-16 steps, beyond the training range), loop and control stay within noise of each other.

### Thinking on (k_loop08t3)
Trained on 461 self-distilled shortest-correct traces (3-7 steps), 400 steps. Generated on 150 test tasks (3-8 steps),
4,096-token cap. Loose scoring in the table; strict (k_loop08t3s, 12-02): stock 14.0%, T2 34.0, T3 36.7, T4 36.0, T5
37.3, control 42.0.

| | accuracy | median thinking | cut at cap |
|---|---|---|---|
| stock T1 | 30.7% | 4,096 | 114 |
| loop T2 | 40.0% | 2,329 | 72 |
| loop T3 | 42.7% | 1,228 | 68 |
| loop T4 | 46.0% | 1,847 | 70 |
| loop T5 | 45.3% | 1,567 | 65 |
| no-loop control | 47.3% | 1,215 | 61 |

Nudges on these puzzles (loose, n=90) were all within noise, and learned momentum stayed near zero (~0.007); with the
shortcuts they could hardly show. Requeued on GSM8K + MATH-500 with a paired sign test against plain T5
(p_nudge_bench, after p_think_bench): LoopCD readout, simulated exits, fixed and doubling momentum, Aitken readout.
The anytime arm and depths 6-7 wait for a rerun on the new data.

## Prior art: Vnswz/Qwen3.8-9B-Loop6-Adapter (read 12-01)
QLoRA-style (frozen Q4_K_S weights repacked to int4), a 24-of-32-layer core, 1-6 passes, per-pass rank-8 LoRA, 200
training samples, judged only on its own probes, no no-loop control. Its own held-out loss gains per pass: 0.127,
0.068, 0.031, 0.015, 0.007, halving each pass (a fit on passes 2-5 predicts the 6th exactly); 4 passes reach 88% of
the gain, 6 reach 97%. Borrowed: the every-depth loss with a monotone margin (looper `--anytime`).
