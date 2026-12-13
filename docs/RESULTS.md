# Looped Qwen3.5: Results

> **2026-12-13 update:** Complete **9-suite Official BF16 External Leaderboards (`21,333` items)** added at the top, covering `GSM8K`, `MATH-500`, `AIME 24/25/26`, full 27-subtask `BBH`, full `MMLU-Pro`, `MBPP` / `MBPP+`, `HumanEval+`, `HumanEvalFix`, and `LiveCodeBench v6` on our single frozen `9B` sidecar kit (`Looper Dr.GRPO v2` + `Pantheon v2.2` + `768 GDNHeadGates` + `Delphi`). Controlled `Q4_K_XL` `Final-400`, `LongBench-v2 128K`, and historical tables follow below.

See [README.md](../README.md) for overview, [ARCHITECTURE.md](ARCHITECTURE.md), [GAMMA_AND_EARLY_EXIT.md](GAMMA_AND_EARLY_EXIT.md), [TRAINING.md](TRAINING.md), [EVOLUTION_LOGLINE.md](EVOLUTION_LOGLINE.md), and [DATA_AND_REQUIREMENTS.md](DATA_AND_REQUIREMENTS.md).

---

## Qwen3.5-9B Official Full BF16 External Leaderboards (All 9 Benchmarks, `21,333` Items, 2026-12-13)

![Official 9-Suite BF16 Scoreboard and MMLU-Pro Breakdown](assets/bf16_official_9suites.png)

Evaluated natively in `llama.cpp` BF16 across `1920X + R9700` Vulkan and `RTX 5090` CUDA on a single frozen sidecar configuration (`qwen35-9b-loop-drgrpo-v2.gguf` + `qwen35-9b-pantheon-v2_2-gates-p45.gguf` with `768` learned `GDNHeadGates`, `pre_thr=0.45`, `onset_thr=0.50`, `Delphi effort=medium`), using `f16` KV cache, zero expert skipping, deterministic `temp = 0.0`, 0-shot `<think>`, and strict closed-think grading:

| Official Benchmark (`n`) | Cap | **Frozen `9B` + Bicameral (BF16)** | Closed | Cuts | Mean Tok | Key Breakdown / Notes |
|---|---:|---:|---:|---:|---:|---|
| **`GSM8K test` (`1,319`)** | `16K` | **`95.68%`** (`1,262/1,319`) | `98.6%` | `18` | `1,891` | `100% apollo`; `94.0%` Delphi precision |
| **`MATH-500` (`500`)** | `32K` | **`85.00%`** (`425/500`) | `94.0%` | `30` | `6,665` | `100% apollo`; `89.6%` Delphi (`380/424`); `25/30` cuts were loops |
| **`AIME 24/25/26` (`90`)** | `32K` | **`56.67%`** (`51/90`) | `90.0%` | `9` | — | `2024: 14/30 (46.67%)`, `2025: 17/30 (56.67%)`, `2026: 20/30 (66.67%)` |
| **`AIME 24/25/26` (`90`, `64K`\* rerun)** | `64K`\* | **`60.00%`** (`54/90`) | `95.6%` | `4` | — | `2024: 14/30 (46.67%)`, `2025: 19/30 (63.33%)`, **`2026: 21/30 (70.00%)`** |
| **`BBH` (`6,511`, 27 subtasks)** | `16K` | **`86.81%`** macro (`86.91%` micro) | `94.1%` | `385` | `3,043` | `5,659/6,511` (`bbh_cot_zeroshot`); **`89.41%`** 26-task ex-`dyck_languages` (`19.2%`); `3,957` Delphi |
| **`MMLU-Pro` (`12,032`)**† | `16K` | **`74.88%`** (`9,009/12,032`) | `87.7%` | `1,480` | `6,262` | 0-shot pass@1 (`74.46%` macro; `85.38%` closed prec; `86.0%` Delphi across `9,380` closures) |
| **`MBPP` / `MBPP+` (`378`)** | `16K` | **`88.62%`** / **`75.40%`** (`335` / `285`) | `98.1%` | `7` | `1,134` | `evalplus/mbppplus` base (`test_list`) / strict 35× `test_plus`; `100% artemis` |
| **`HumanEval+` (`164`)** | `16K` | **`85.98%`** (`141/164`) | `99.4%` | `1` | `918` | `evalplus/humanevalplus` strict 80× tests (**`+3.1 pp`** vs. `Looped Qwen3.8-27B` `82.9%`); `100% artemis` |
| **`HumanEvalFix` (`164`, Py)** | `16K` | **`92.68%`** (`152/164`) | **`100.0%`** | **`0`** | `847` | `bigcode/humanevalpack` Python; `100% hephaestus`, `91.9%` Delphi |
| **`LiveCodeBench v6`**‡ (`test6`, `175`) | `32K` | **`49.14%`** (`86/175`) | `68.6%` | `55` | `18,381` | Beats stock `9B-BF16` (`48.00%`, `79` cuts, `−40.3%` med tok); **`Easy 43/43 (100.0%)`**, `Med 27/52 (51.9%)`, `Hard 16/80 (20.0%)`; `64K` 9-cut rerun: `0/9` |

*\*`AIME 64K` reran only the `9` verified non-looping `32K` cap cuts at `64K`; `5/9` closed cleanly via Delphi and `+3` solved (`2025:10`, `2025:17`, `2026:18`). †Standard `MMLU-Pro` is officially 5-shot CoT; our full `12,032` run is strictly 0-shot `<think>` pass@1. On `318` overlapping `MMLU-Pro` items run independently across two separate `8× RTX 5090` clusters, `316/318` (`99.4%`) matched character-for-character and grade-for-grade. ‡`LiveCodeBench v6` ran strictly on `test6.jsonl` (`2025-01-04` to `2025-04-06`, `175` problems: `112` AtCoder + `63` LeetCode, `45.7%` Hard) rather than the default `454`-problem window (`2024-08`–`2025-05`) or `1,055`-problem cumulative `v1–v6` set to minimize potential base-model pretraining contamination; because later shards skew harder, the wider `454`-problem set would likely score higher while being less informative. Rerunning all `9` verified non-looping Hard `32K` cuts at `64K` closed `3/9` and added `0/9`, confirming `32K` saturation.*

### Apples-to-Apples `LiveCodeBench v6` (`test6.jsonl`, `175` Items @ `32K`, BF16)

Stock `Qwen3.5-9B-BF16` evaluated at official HF coding thinking settings (`temp=0.6, top_p=0.95, top_k=20, pp=0.0`, `seed=42`, `92.0 tok/s` on RTX 5090) vs. **`9B-Bicameral`** (`temp=0.0`, `100% artemis`, `--code-splice-only`):

| Split (`N`) | Stock `9B-BF16` (`t=0.6` HF) | **`9B-Bicameral` (`t=0.0`)** | Accuracy Delta | Mean Tokens | Cuts |
|---|---:|---:|---:|---:|---:|
| **Easy (`43`)** | `90.70%` (`39/43`) | **`100.00%`** (`43/43`) | **`+9.30 pp`** (`+4/-0`) | `9,398 → 4,498` (`−52.1%`) | `3 → 0` |
| **Medium (`52`)** | **`59.62%`** (`31/52`) | `51.92%` (`27/52`) | `−7.69 pp` (`+4/-8`) | `23,788 → 16,159` (`−32.1%`) | `17 → 12` |
| **Hard (`80`)** | `17.50%` (`14/80`) | **`20.00%`** (`16/80`) | **`+2.50 pp`** (`+7/-5`) | `31,019 → 27,286` (`−12.0%`) | `59 → 43` |
| **Overall (`175`)** | **`48.00%`** (`84/175`) | **`49.14%`** (`86/175`) | **`+1.14 pp`** (`+15/-13`) | **`23,558 → 18,381` (`−22.0%`; med `28,000 → 16,711 = −40.3%`)** | **`79 → 55`** |

- **Budget cutoffs (`n=175`):** `<=4K`: **`19.43%`** vs. `3.43%` (**`+16.00 pp`**, `5.7×`); `<=8K`: **`28.00%`** vs. `14.86%` (**`+13.14 pp`**); `<=16K`: **`40.57%`** vs. `28.57%` (**`+12.00 pp`**); `<=32K`: **`49.14%`** vs. `48.00%` (**`+1.14 pp`**).
- **Diagnosis & mitigation:** Easy logic is strong enough solo for greedy code-looping to hit `43/43` while stock loses `4` items to temperature variance; Hard is a capacity-tail wash (`±4.5 pp` variance); Medium is where single-domain `--code-splice-only` (`55/55` cuts at `rw=0`) cannot unwind pre-code logic stalls and guard code simultaneously — the exact same mixed-skill ceiling seen earlier on `0.8B` (`HumanEval+` / `HumanEvalPack`). Practical mitigation today: split complex mixed logic+code problems into multi-step agentic passes (`athena` logic pass → `artemis`/`hephaestus` code pass); structural fix next: intra-trace phase-aware routing.

### Full 14-Subject `MMLU-Pro` Breakdown (`12,032` Items, 0-Shot BF16)

| Category | Score | Accuracy | Closed | Avg Tok | Delphi Precision |
|---|---:|---:|---:|---:|---:|
| biology | 645 / 717 | **89.96%** | 96.5% | 4,033 | 94.2% (604) |
| math | 1,167 / 1,351 | **86.38%** | 89.4% | 6,102 | **96.3%** (1,007) |
| economics | 725 / 844 | **85.90%** | 98.0% | 4,001 | 89.3% (713) |
| physics | 1,069 / 1,299 | **82.29%** | 88.1% | 7,120 | 93.7% (1,056) |
| chemistry | 913 / 1,132 | **80.65%** | 86.0% | 7,861 | 93.9% (932) |
| psychology | 638 / 798 | **79.95%** | 96.6% | 3,694 | 84.0% (657) |
| business | 620 / 789 | **78.58%** | 86.9% | 5,862 | 90.4% (603) |
| computer science | 310 / 410 | **75.61%** | 85.9% | 6,627 | 88.4% (301) |
| health | 602 / 818 | **73.59%** | 93.4% | 5,047 | 80.8% (693) |
| other | 634 / 924 | **68.61%** | 90.0% | 4,936 | 76.7% (700) |
| philosophy | 337 / 499 | **67.54%** | 90.4% | 5,013 | 74.4% (402) |
| history | 256 / 381 | **67.19%** | 96.3% | 4,315 | 71.4% (329) |
| engineering | 558 / 969 | 57.59% | 65.6% | 10,632 | 88.0% (601) |
| law | 535 / 1,101 | 48.59% | 76.9% | 8,404 | 64.3% (782) |
| **Overall** | **9,009 / 12,032** | **74.88%** | **87.7%** | **6,262** | **86.0% (9,380)** |

---

## Qwen3.5-9B Full-Kit v2 vs. HF Baseline (`Q4_K_XL`, `1920X + R9700`, `llama-loop-9b-v2`, 2026-12-08)

![Final-400 Budget Curves & Token Reduction](assets/final400_budget_curves.png)

Controlled 400-problem reserved benchmark on `Qwen3.5-9B-UD-Q4_K_XL.gguf` (`5.6 GiB`) + `qwen35-9b-loop-drgrpo-v2.gguf` (`34 MiB` FP16 VRAM) + `qwen35-9b-pantheon-v2.gguf` (`35 MiB` CPU L3). The suite covers `MATH-500 [0:100]`, `GSM8K [0:100]`, `BBH-TSO [64:164]` (`tracking_shuffled_objects` 5 & 7), and `MBPP+ [104:204]` at `-c 34816`, `f16` KV, `max_new = 32,768`, scored with the exact `bicameral` grader:

| Suite (`n=100`) | Arm | Acc (`32K`) | Fin OK | Cuts | Delphi OK | Tok Mean / Med | tok/s | Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`MATH-500`** | Baseline (HF) | 88.0% (`88/100`) | 88 / 94 | 6 | — | 9,405 / 6,147 | 79.6 | 196.8m |
| | **Full-Kit v2 (`t=0, pp=0`)** | **88.0%** (`88/100`) | **88 / 95** | **5** | 77 / 84 (91.7%) | **6,226 / 2,830** | 49.9 | 208.0m |
| **`GSM8K`** | Baseline (HF) | **96.0%** (`96/100`) | 96 / 99 | 1 | — | 3,983 / 2,321 | 81.3 | 81.7m |
| | **Full-Kit v2 (`t=0, pp=0`)** | 94.0% (`94/100`) | 94 / 97 | 3 | 59 / 61 (96.7%) | **2,450 / 1,216** | 52.8 | **77.4m** |
| **`BBH`** | Baseline (HF) | 100.0% (`100/100`) | 100 / 100 | 0 | — | 2,946 / 2,455 | 82.5 | 59.5m |
| | **Full-Kit v2 (`t=0, pp=0`)** | **100.0%** (`100/100`) | **100 / 100** | **0** | 50 / 50 (100%) | **1,409 / 1,286** | 58.1 | **40.4m** |
| **`MBPP+`** | Baseline (HF) | 81.0% (`81/100`) | 81 / 88 | 12 | — | 6,892 / 3,471 | 79.4 | 144.8m |
| | **Full-Kit v2 (`t=0, pp=0`)** | **87.0% (+6.0 pp)** (`87/100`) | **87 / 95** | **5** | 35 / 40 (87.5%) | **2,692 / 663** | 53.4 | **84.1m** |
| **MACRO (`400`)** | **Baseline (HF)** | 91.25% (`365/400`) | 365 / 381 (95.8%) | 19 | — | 5,806 | ~80.2 | 482.8m |
| | **Full-Kit v2 (`t=0, pp=0`)** | **92.25% (+1.0 pp)** (`369/400`) | **369 / 387 (95.3%)** | **13** | **221 / 235 (94.0%)** | **3,194 (−45.0%)** | ~52.0 | **409.9m (−15.1%)** |

### Cumulative Budget Cutoffs & Marginal Length-Bucket Breakdown (`n=400`)

![Outcome by Output Length & Throughput Ladder](assets/length_bucket_and_throughput.png)

| Budget Cutoff | Baseline Acc | Full-Kit v2 Acc | Delta | Finished Bucket | Baseline (`ok/n`) | Full-Kit v2 (`ok/n`) |
|---|---:|---:|---:|---|---:|---:|
| **`<= 2,048`** | 31.75% | **73.00%** | **+41.25 pp** | **`0–2K`** | 127 / 133 (95.5%) | **292 / 301 (97.0%)** |
| **`<= 4,096`** | 56.00% | **83.50%** | **+27.50 pp** | **`2K–4K`** | 97 / 98 (99.0%) | **42 / 46 (91.3%)** |
| **`<= 8,192`** | 80.75% | **87.75%** | **+7.00 pp** | **`4K–8K`** | 99 / 102 (97.1%) | **17 / 18 (94.4%)** |
| **`<= 16,384`** | 88.75% | **91.75%** | **+3.00 pp** | **`8K–16K`** | 32 / 35 (91.4%) | **16 / 20 (80.0%)** |
| **`<= 32,768`** | 91.25% | **92.25%** | **+1.00 pp** | **`16K–32K`** | 10 / 13 (76.9%) | **2 / 2 (100.0%)** |
| | | | | **`32K_cut`** | 0 / 19 (0.0%) | **0 / 13 (0.0%)** |

### Additional Uncapped 32K / 128K `Q4_K_XL` 9B Full-Kit v2 Verifications (`1920X + R9700`)
- **BF16 ↔ `Q4_K_XL` parity (`GSM8K-32`, 2K cap):** PyTorch BF16 `26/32 (81.2%, fin_ok=26/26, 24 Delphi, 6.6 tok/s)` vs. `llama.cpp` `Q4_K_XL` `26/32 (81.2%, fin_ok=26/26, 24 Delphi, 22.8 tok/s)` → `llama-loop-9b-v2` **`28/32 (87.5%, 27/27 fin_ok, 52.5 tok/s)`**.
- **Uncapped 32K 4-Domain Canary (`n=32` each):** `GSM8K-32` **`96.9%`** (`31/32`, `0` cut), `MATH-32` **`100.0%`** (`32/32`, `0` cut), `HumanEvalFix-32` **`81.2%`** (`26/32`, `0` cut), `MMLU-Pro-32` **`75.0%`** (`24/32`, `19/19` Delphi right, `4` temp-0 cuts) → **`88.3%` macro (`+14.9 pp` over 2K–4K cap)**.
- **`LongBench-v2` 128K Context (`-c 163840`, 32K cap):** `short-32` **`17/32 = 53.1%`** (`fin_ok=17/30`, `2` cut, `6,413` tok, `19` Delphi, `32.2 tok/s` — up from `3.1%` 2K PyTorch Think); `medium-32` **`9/32 = 28.1%`** (`fin_ok=7/17`, `15` cuts under `temp=0, pp=0`).

---

## Post-review 0.8B mechanical verification (2026-12-02, `1920X + R9700`)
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
  BF16 downloading to 1920X + R9700; the distill deleted (its eval answers kept).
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

## Qwen3.5-9B Stage 1 Looped Results (2026-12-04, `1920X + R9700`)

### Architecture & Training (`stage1_mixed_staged_ee`, 600 steps, BF16)
- Core `[12, 20)` (8 layers = 2 full GDN+Attn macro-blocks), aligned `coda_lora=4`, `--scale-ranks` (`lora=12, entry=96, mix=96`, 17.27M adapter params), `--anytime --no-rem --halt-head`, `--freeze-lora-steps 150`, `lr=3e-4 / lora_lr=2e-5`, exact two-stage backward (`28.41 GiB` peak VRAM).
- **Curriculum:** 60% direct latent tasks (`v3+rg_chain`: `chain_sum`, `machine_v2`, `pointer`, `py_trace`) + 40% verified benchmark-disjoint on-policy 9B traces (`traces9b.jsonl`, 1,913 `<4K`-token traces; 0 overlaps across 15,810 indexed eval items) + 25% KL retention (`lam_kl=0.10, lam_stop=0.50`).
- **Matched Control `T1L_mixed` (`stage1_ctrl_t1l_mixed`, 600 steps):** Identical 60/40 data mix and LoRA capacity, depth-1 LoRA only (`lr=1e-4`).

| Model | Held-out 80-Trace CE (`130,564` tok) | Held-out Latent `v3+rg_chain` (`n=240`) | `lora_logit_share` |
|---|---:|---:|---:|
| Stock `T1` | 0.2117 | 12.9% (CE 1.190) | — |
| Matched Control `T1L_mixed` | **0.1893** | 32.5% (CE 0.744) | 101.5% (pure LoRA) |
| **Mixed Staged-Loop `T4`** | 0.1925 | **33.3%** (CE 0.751) | **10.8%** (89.2% pure recurrence) |

### Empirical Settling-Depth Audit (`settle_audit.json`, `130,564` held-out 9B trace tokens)
- Self-supervised `HaltingHead` AUROC: **`0.7937`** at `T=2`, **`0.7475`** at `T=3`.
- **`discretized_gamma` wins by BIC on every stratum** at `ε=0.05` and `ε=0.10` (and 7/8 strata at `ε=0.02`):
  - **All tokens (`ε=0.05`):** PMF `[76.8% T1, 21.2% T2, 1.2% T3, 0.9% T>=4]`, mean oracle depth **`1.261`**; `discretized_gamma(k=1.80, θ=0.39)` BIC `165,222` vs `neg_binomial` `165,610`, `shifted_poisson` `165,669`, `geometric` `167,408` (**−2,186 BIC**).
  - **High-entropy decision tokens (`H >= 1.0`, `n=16,493`, `ε=0.05`):** Clear **interior mode at `T=2`**: `[27.1% T1, 61.6% T2, 6.5% T3, 4.8% T>=4]`; `discretized_gamma(k=4.89, θ=0.29)` beats `geometric` by **−8,331 BIC** (`33,785` vs `42,116`). At `ε=0.02`, `24.3%` need `T>=3` and `11.8%` remain unsettled at `T=4`.
  - **Low-entropy boilerplate (`H < 1.0`, `n=114,071`, `ε=0.05`):** `84.0%` already settled at `T=1`, `99.3%` by `T=2`.

### Greedy Think-Mode Reasoning (`temp=0`, zero sampling noise, PyTorch BF16)

#### `GSM8K-48` Think (2,048-token cap)
| Arm | Passed | Mean Tok | Think Tok | Med Tok | Cap-Outs | Mean Passes |
|---|---:|---:|---:|---:|---:|---:|
| `stock_T1` (official HF card `t=1.0, pp=1.5`) | 26/48 (54.2%, −6.2 pp) | 1,721 | 1,580 | 2,048 | 25 | 1.00 |
| `stock_T1` (greedy `t=0, pp=0`) | 29/48 (60.4%) | 1,684 | 1,555 | 2,003 | 24 | 1.00 |
| `ctrl_T1L_mixed` (matched data) | 29/48 (60.4%, +0.0 pp) | 1,638 | 1,486 | 1,840 | 22 | 1.00 |
| `loop_T4` (`ω=0`) | 30/48 (62.5%, +2.1 pp) | 1,566 | 1,396 | 1,648 | 20 | 4.00 |
| `loop_T4 + halt098 + ω 0,0.05,0.15` | 29/48 (60.4%, +0.0 pp) | 1,657 | 1,493 | 2,048 | 25 | 2.86 |
| `loop_T4 + step:0.20:0.05` | 31/48 (64.6%, +4.2 pp) | 1,578 | 1,416 | **1,582 (−21.0%)** | **19** | 4.00 |
| `loop_T4 + dbl_w` (`0.01,0.02,0.04`+`0.08`) | 33/48 (68.8%, +8.4 pp) | 1,584 | 1,412 | 1,614 (−19.4%) | **19** | 4.00 |
| `loop_T4 + LoopCD (ω=0.15)` | 34/48 (70.8%, +10.4 pp) | 1,596 | 1,428 | 1,686 (−15.8%) | 21 | 4.00 |
| **`loop_T4 + halt098 + LoopCD (ω=0.15)`** | **36/48 (75.0%, +14.6 pp)** | **1,584** | **1,420 (−8.7%)** | **1,629 (−18.7%)** | **19** | **2.84 (−29%)** |

#### `MATH-500-32` Think (4,096-token cap)
| Arm | Passed | Mean Tok | Think Tok | Solved Mean | Cap-Outs | Mean Passes | `T=1` Skip |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stock_T1` (official HF card `t=1.0, pp=1.5`) | 10/32 (31.2%, −9.4 pp) | 3,576 | 3,455 | 2,432 | 24 | 1.00 | — |
| `stock_T1` (greedy `t=0, pp=0`) | 13/32 (40.6%) | 3,590 | 3,473 | 2,850 | 24 | 1.00 | — |
| `ctrl_T1L_mixed` (matched data) | 13/32 (40.6%, +0.0 pp) | 3,422 | 3,287 | 2,438 | 22 | 1.00 | — |
| Stage-2 SFT polish (`halt098 + ω=0.15`) | 14/32 (43.8%, +3.2 pp) | 3,570 | 3,449 | 2,894 | 23 | 2.97 | 0.0% |
| Stage-1 `loop_T4 + LoopCD (ω=0.15)` | 16/32 (50.0%, +9.4 pp) | 3,329 | 3,151 (−9.3%) | 2,563 | 21 | 4.00 | 0.0% |
| Stage-1 `loop_T4 + dbl_w` (`0.01,0.02,0.04`+`0.08`) | 16/32 (50.0%, +9.4 pp) | 3,298 | 3,090 (−11.0%) | 2,500 | 19 | 4.00 | 0.0% |
| Stage-1 zero-shot `loop_T6 + halt098 + ω=0.15` | 17/32 (53.1%, +12.5 pp) | 3,240 | 3,073 (−11.5%) | 2,484 | 20 | 4.05 | 0.0% |
| **Stage-1 + `SkipGate (0.70/0.95)` + `halt098 + ω=0.15`** *(batched `B=8`, see `shared_gdn` note)* | **16/32 (50.0%, +9.4 pp)** | 3,418 | 3,243 | 2,741 | 20 | **2.31 (−42%)** | **49.8%** |
| **Stage-1 `loop_T4 + halt098 + LoopCD (ω=0.15)`** | **17/32 (53.1%, +12.5 pp)** | **3,202** | **2,954 (−15.0%)** | **2,413** | **17 (−7)** | **3.02 (−24.5%)** | 0.0% |

#### `MMLU-Pro-32` Think (14 stratified categories, 4,096-token cap)
| Arm | Passed | Mean Tok | Think Tok | Solved Mean | Cap-Outs | Mean Passes | `T=1` Skip |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stock_T1` (official HF card `t=1.0, pp=1.5`) | 13/32 (40.6%, −9.4 pp) | 3,860 | 3,748 | 3,514 | 25 | 1.00 | — |
| `stock_T1` (greedy `t=0, pp=0`) | 16/32 (50.0%) | 3,844 | 3,718 | 3,592 | 25 | 1.00 | — |
| `ctrl_T1L_mixed` (matched data, greedy) | 18/32 (56.2%, +6.2 pp) | 3,639 | 3,496 | 3,283 | 22 | 1.00 | — |
| **Stage-1 `loop_T4 + halt098 + LoopCD (ω=0.15)`** | **19/32 (59.4%, +9.4 pp vs greedy / +18.8 pp vs HF card)** | **3,589** | **3,412 (−8.2%)** | **3,242** | **20 (−5)** | **3.40** | 0.0% |
| Stage-1 + `SkipGate (0.70/0.95)` + `halt098 + ω=0.15` *(batched `B=8` readout)* | **21/32 (65.6%, +15.6 pp vs greedy / +25.0 pp vs HF card)** | 3,731 | 3,594 | 3,540 | 24 | **2.76** | **37.9%** |

- **4-Canary Macro Average (`GSM8K-48`, `MATH-500-32`, `MMLU-Pro-32`, `HumanEvalFix-32`):**
  - Vanilla 9B Official HF Card (`t=1.0/pp=1.5`; code `t=0.6/pp=0`): **`51.8%`**
  - Vanilla 9B Greedy (`t=0, pp=0`): **`58.9%`**
  - Data-matched `ctrl_T1L_mixed`: **`61.2%`**
  - **Stage-1 Champion Quality Mode (`halt098 + ω=0.15`):** **`68.0%`** (**`+16.2 pp`** vs HF card, **`+9.1 pp`** vs greedy vanilla, **`+6.8 pp`** vs data-matched control)

#### Hybrid-GDN `B=1` Architecture Fix (`--shared-gdn`, commit `6c9f613`)
- True `B=1` ablation on 0.8B proved that keeping separate per-pass GDN caches breaks `B=1` `T=1` skipping (`sync_pass_caches(0→1..3)` overwrites looped GDN memory with Pass-0 stock state while `kv_only_sync` leaves it stale). Fixed structurally via **Single Committed GDN State (`--shared-gdn`) + Parallel Skip-Dropout (`--skip-drop-max 0.50`)** (`tests/test_shared_gdn.py` verified bit-exact `B=1` vs `B=3` parity on hybrid KV+GDN); 9B Stage-1 retrain running in `stage1_shared_gdn`.

#### Frozen Stage-1 + Native Pass-0 `SkipGateHead` (`stage1_champion_skip/adapter-200.safetensors`, `--skip-only`)
- Trained in 18 min on frozen Stage-1 weights (`coda_lora=True` `T=1` labels; 100% bit-exact Stage-1 core/LoRA/halt weights): **`SkipGateHead AUROC = 0.8986`** on `130,564` held-out tokens (`skip=0.95`: `44.3%` skipped, `mean_T=2.42`, `+0.00037` nats; `skip=0.70`: `65.7%` skipped, `mean_T=1.985`, `+0.00215` nats).
- See [METHODOLOGY.md](file:///srv/work/src/looper/docs/METHODOLOGY.md) for the complete final looper recipe, static-CE trap diagnosis, and Pantheon / `llama.cpp` integration handoff.

#### Coding sanity checks (`HumanEvalFix`)
- **`HumanEvalFix Direct` (164 items, `temp=0.6`, 1 sample):** `stock_T1` `90/164 (54.9%, 135 tok)`, `ctrl_T1L` `87/164 (53.0%, 142 tok)`, `loop_T2` `86/164 (52.4%, 123 tok)`, `loop_T3` `87/164 (53.0%, 119 tok)`, `loop_T4` `89/164 (54.3%, 125 tok)`, `loop_T4_halt050` `92/164 (56.1%, 125 tok, passes 2.00 — uncalibrated threshold 0.50 exits all tokens at T=2)`.
- **`HumanEvalFix-32` Think (3072 cap, short/near-saturated slice):** `stock_T1` HF card (`t=0.6, pp=0`) `26/32 (81.2%, 801 tok, 2 cut)`, `stock_T1` greedy `27/32 (84.4%, 602 tok, 1 cut)`, `ctrl_T1L_mixed` `28/32 (87.5%, 455 tok)`, `loop_T4 + ω=0.15` `27/32 (84.4%, 626 tok, 4.00 passes)`, `loop_T4 + halt098 + ω=0.15` `27/32 (84.4%, 593 tok, 3.04 passes)`.

### Single Committed GDN State (`--shared-gdn`) & Easy-Token Skip-Dropout (`1920X + R9700`, 2026-12-06)
Architectural fix for the hybrid-GDN `B=1` `SkipGate` dilemma: instead of keeping `T` independent GDN recurrent state streams (where `T=1` skipping either overwrote looped GDN memory or left it stale), all passes read pre-step $S_{t-1}$ and commit a single canonical GDN state $S_t^{(p^*)}$ from the exiting pass (4× smaller GDN cache, bit-exact `B=1` vs batched parity).
- **v1 (`stage1_shared_gdn`, blind random `--skip-drop-frac 0.75 --skip-drop-max 0.50`):** Proved true `B=1` `SkipGate` wall-clock speedup (`-10.6%`: `1,989s` vs `2,226s`, zero trace bloat), but uniform skip-dropout dropped hard math/code/`</think>` tokens and regressed 4-domain macro `-9.4 pp` (`68.0% → 58.6%`, `HumanEvalFix-32` `68.8%`).
- **v2 (`stage1_shared_gdn_v2`, easy-token-only `--skip-drop-ce 0.25 --skip-drop-frac 0.40 --skip-drop-max 0.35`, `</think>` excluded):** Stronger heads, zero early-closure collapse, and **`-23.0%` real `B=1` wall-clock speedup**. Head metrics: `HaltingHead AUROC T2=0.8190 / T3=0.7672`, `SkipGateHead AUROC=0.8945`, `lora_logit_share=0.1215`, `T1 0.2117 → T2 0.1925`, and latent accuracy `12.9% → 32.5%`:

| Domain (Greedy Think) | Vanilla Greedy | Old Stage-1 (4× GDN) | v1 Quality (`blind`) | **v2 Quality (`easy-only`)** | v2 `skip85/t95` (`45–50%` skip) | **v2 `skip85/t99` (`20–35%` skip)** |
|---|---:|---:|---:|---:|---:|---:|
| `GSM8K-48` (`2048`) | 60.4% (`24` cut) | 75.0% (`19` cut) | 68.8% (`19` cut) | **64.6%** (`19` cut, `2.69p`) | 62.5% (`24` cut, `2.21p`) | **66.7%** (`21` cut, `2.39p`, `33.0%` skip) |
| `MATH-32` (`4096`) | 40.6% (`24` cut) | 53.1% (`17` cut) | 46.9% (`21` cut) | **50.0%** (`19` cut, `2.78p`) | 46.9% (`20` cut, `2.29p`) | **56.2%** (`16` cut, `2.48p`, `30.8%` skip!) |
| `MMLU-Pro-32` (`4096`) | 50.0% (`25` cut) | 59.4% (`20` cut) | 50.0% (`22` cut) | **59.4%** (`20` cut, `3.14p`) | 46.9% (`25` cut, `2.79p`) | **56.2%** (`23` cut, `2.96p`, `19.6%` skip) |
| `HumanEvalFix-32` (`3072`) | 84.4% (`1` cut) | 84.4% (`1` cut) | 68.8% (`3` cut) | **78.1%** (`0` cut, `2.93p`) | **81.2%** (`0` cut, `2.48p`) | **78.1%** (`1` cut, `2.52p`, `35.5%` skip) |
| **4-Domain Macro** | **58.9%** | **68.0%** | **58.6%** | **63.0%** (`+4.1 pp` vs vanilla) | 59.4% (`-3.6 pp`) | **64.3% (`+1.3 pp` *above* `SkipGate OFF`!)** |

- **SkipGate Ablation (Threshold vs State-Drift Guard on `stage1_shared_gdn_v2`):**
  - Tightening `skip_thr_think` from `0.95` (`45–50%` skip, past v2's skip-dropout density) to **`0.99`** (`20–35%` skip, zero retrain, keeping `AUROC 0.8945` logit-only head) lifted 4-domain macro by **`+4.9 pp` (`59.4% → 64.3%`)** — beating `SkipGate OFF` (`63.0%`) by **`+1.3 pp`** and setting a new Stage-1 `MATH-32` high (`56.2%`, `18/32`, `16` cut).
  - Filtering `SkipGateHead` supervision by raw `--skip-max-rel-shift 0.12` (Arm 3) underperformed pure threshold calibration on both tested domains (`GSM8K-48`: `60.4%` vs `66.7%`; `MMLU-Pro-32`: `53.1%` vs `56.2%`) because `rel_shift` is nearly identical between settled (`0.0893`) and unsettled (`0.0894`) tokens (`AUROC 0.8945 → 0.8615`).
  - On `MMLU-Pro-32` (`4096` cap), finished-item (`stop`) accuracy is **`100.0%`** across stock (`7/7`), v2 Quality (`12/12`), and v2 `skip85/t99` (`9/9`); all misses are 4K-cap truncations.
- **True `B=1` Single-Stream Proof (`GSM8K-12`, `par=1`, `1920X + R9700`, v2):**
  - `SkipGate OFF` (`halt098+o015`): `8/12 (66.7%)`, `1,586` tok (`solved 1,355`), `5 cut`, `2.62` passes, **`2,327s`**
  - `SkipGate ON` (`skip85/t95+halt098+o015`): **`8/12 (66.7%)`**, **`1,442` tok** (`solved 1,140`, `-144` tok), **`4 cut`** (`-1` cut), **`2.05` passes (`55.4%` skip)**, **`1,791s` (`-23.0%` real wall-clock speedup!)**
  - `SkipGate ON` (`skip85/t99+halt098+o015`): `7/12 (58.3%)`, `1,593` tok, `6 cut`, `2.28` passes (`36.6%` skip), **`2,266s`**.
- **9B Dr.GRPO v2 (`rlvr_drgrpo_sgdn_v2`, steps `0 → 40` on `stage1_shared_gdn_v2`, `MATH L1–3`, `G=8 × P=2`, pure `0/1` reward, `24.46 GiB` peak VRAM):**
  - `RLVR_EVAL` trajectory: Step 10 (`MATH 40.6%` / `GSM 53.1%`, `score 0.6719`) → Step 20 (`50.0%` / `56.2%`, `0.7812`) → Step 30 (`43.8%` / `71.9%`, `0.7969`) → **Step 40 BEST (`MATH 50.0%` strict / `53.1%` any, `3,058` tok; `GSM 75.0%` / `81.25%` closed, `1,481` tok; `lora_logit_share = 0.2515`; `score = 0.8750`)**.
  - Frozen `--skip-only` re-fit (`rlvr_drgrpo_sgdn_v2_skip/adapter-200.safetensors`, `18 min`): `HaltingHead AUROC` `T2=0.8101 / T3=0.7491`, `SkipGateHead AUROC = 0.8897` (`skip=0.99` → `29.9%` skip, `+0.00012` nats; `skip=0.85` → `61.0%` skip).
  - **Post-Dr.GRPO v2 4-Domain + `LongBench-v2` Verification (`1920X + R9700`, Greedy):**

| Domain | Vanilla Greedy | Stage-1 v2 Quality | **Dr.GRPO v2 Quality (`halt098+o015`)** | **Dr.GRPO v2 `skip85/t99`** |
|---|---:|---:|---:|---:|
| `GSM8K-48` (`2048`) | `60.4%` (`24` cut) | `64.6%` (`19` cut) | **`70.8%` (`34/48`, `16` cut, `1,549` tok, `2.75p`)** | `62.5%` (`30/48`, `21` cut, `2.38p`, `38.3%` skip) |
| `MATH-32` (`4096`) | `40.6%` (`24` cut) | `50.0%` (`19` cut) | **`56.2%` (`18/32`, `16` cut, `3,058` tok, `2.86p`)** | `53.1%` (`17/32`, `16` cut, `2.49p`, `36.4%` skip) |
| `MMLU-Pro-32` (`4096`) | `50.0%` (`25` cut) | `59.4%` (`20` cut) | `46.9%` (`15/32`, `23` cut, `3.23p`) | `46.9%` (`15/32`, `21` cut, `2.94p`, `25.9%` skip) |
| `HumanEvalFix-32` (`3072`, OOD) | `84.4%` (`1` cut) | `78.1%` (`0` cut) | `81.2%` (`26/32`, `0` cut, `462` tok, `2.95p`) | **`84.4%` (`27/32`, `1` cut, `534` tok, `2.61p`, `35.5%` skip)** |
| **4-Domain Macro** | `58.9%` | `63.0%` | **`63.8%` (`+4.9 pp` vs vanilla)** | `61.7%` |
| `LongBench-v2 Direct-32` (`512` cap, 16K ctx) | `12.5%` (`24` cut) | `12.5%` (`19` cut) / `15.6%` (`skip99`, `16` cut) | `9.4%` (`3/32`, `14` cut, `430` tok) | `9.4%` (`3/32`, `18` cut, `441` tok) |
| `GSM8K-12 True B=1` (`par=1`) | — | `66.7%` (`5` cut, `2,327s`) | — | **`75.0%` (`9/12`, `3` cut, `2.22p`, `43.9%` skip, `2,108s`)** |

### Expanded Stock `Qwen3.5-9B-UD-Q4_K_XL` Baselines (ALL 11 COMPLETE — `1920X + R9700`, `temp=0.6 / top-p 0.95 / top-k 20`)
- `AIME 2024 ×4` (32K): **66.7%** (`80/120`, mean `24,012` tok / `23,243` think, med `25,978`, solved `19,635`, 40 cut)
- `AIME 2025 ×4` (32K): **60.8%** (`73/120`, 46 cut)
- `AIME 2026 ×4` (32K, unseen): **67.5%** (`81/120`, mean `25,062` tok / `24,263` think, med `26,537`, 38 cut)
- `MATH-500` (Think, 16K): **75.8%** (`379/500`, mean `8,660` tok / `8,176` think, med `6,904`, solved `6,264`, 138 cut)
- `LiveCodeBench v6` (32K): **52.6%** (`92/175`, 82 cut)
- `HumanEval+`: Direct **86.0%** (`141/164`) | Think **93.3%** (`153/164`, 0 cut)
- `MBPP+`: Direct **68.3%** (`258/378`) | Think **74.1%** (`280/378`, 5 cut)
- `HumanEvalFix`: Direct **49.4%** (`81/164`) | Think **58.5%** (`96/164`, 7 cut)
- `MMLU-Pro 500` (Think, 8K): **57.0%** (`285/500`, 238 cut)
- `GPQA Diamond 198` (Think, 16K, quarantined): **47.0%** (`93/198`, 128 cut)

## 9B baselines (no loop)
One R9700 each, llama-server -np 8, temp 0.6 / top-p 0.95 / top-k 20, 32k-token cap. AIME 2025: 30 problems x 4
samples. LiveCodeBench v6: 175 problems x 1. Answers with full thinking: 1920X + R9700 `/mnt/md0/evals/runs/<run>/`.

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
