# The Discretized Gamma Settling Law & Two-Tier Early Exit

## Overview

The single biggest unlock in `looper` is an empirical finding about how recurrent depth works in practice: **tokens do not settle like memoryless coin flips**. Instead, trivial tokens are already done on pass 1, while genuinely hard reasoning tokens follow a peaked **Discretized Gamma** settling curve centered around passes 2–3. Matching our early-exit mechanism to that two-regime shape beats fixed-depth looping on **both accuracy and speed**.

## Plain-English Intuition

If you loop a transformer 4 times on every single token, most of your extra compute is wasted on easy tokens — punctuation, function words, formatting — whose prediction after pass 1 already matches pass 4. On the other hand, classic adaptive-compute papers often assume a **Geometric** halting prior: every extra pass has the same flat chance of finishing, as if each token flipped a biased coin at every step.

When we measured the true settling depth on held-out reasoning traces, we saw something completely different:
- **Regime 1 (Easy boilerplate):** A huge fraction of tokens already match their final `T = 4` prediction after pass 0 (`T = 1`). They never needed the loop at all.
- **Regime 2 (Hard decision tokens):** Once a token actually *does* need recurrence, it rarely finishes immediately — it accumulates refinement across passes 1 → 2 → 3 and settles around a clear mode before trailing off smoothly (a classic **Gamma** shape). That is also why scaling deeper than `T = 4` shows rapid diminishing returns: the Gamma tail past `T = 4` has very little probability mass left.

A single halting gate struggles to represent both regimes cleanly. Separating the decision into **two tiny specialized gates** solves it:
1. **`SkipGateHead`** runs right after pass 0 and bypasses the loop completely for trivial tokens (`T = 1`).
2. **`HaltingHead`** watches passes `p >= 2` and exits hard tokens the moment their hidden state stops moving meaningfully, saving `T = 4` for the true pivot steps.

The detailed statistical proof, threshold calibration, and `LoopCD` readout rules follow below.

---

## 1. The Empirical Discovery: Token Settling Is Discretized Gamma, Not Geometric

Most adaptive-compute / universal-transformer designs implicitly assume either:
- **Fixed depth** (every token runs `T_max` passes), or
- **Memoryless / Geometric pondering** (each pass has a constant hazard rate $p$ of halting, as in ACT/PonderNet geometric priors).

To test how tokens *actually* settle inside a trained recurrent transformer, [looper/evalsettle.py](../looper/evalsettle.py) measures the **exact oracle settling depth** $`T^* \in \{1, 2, \dots, T_{\max}\}`$ for every supervised token on held-out traces:

```math
T^* = \min \Big\{ t \in \{1, \dots, T_{\max}\} \;:\; \arg\max \ell^{(t)} = \arg\max \ell^{(T_{\max})} \;\land\; \text{CE}^{(t)} \le \text{CE}^{(T_{\max})} + \varepsilon \Big\}
```

and fits four right-censored discrete survival models by exact MLE + AIC/BIC (pure stdlib `math`, regularized lower incomplete gamma $`P(k, x)`$):

1. **Geometric($`p`$)** — 1 param, memoryless / flat hazard $`h(t) = p`$.
2. **Shifted Poisson($`\lambda`$)** — 1 param, equidispersed light tail.
3. **Negative Binomial($`r, p`$)** — 2 params, discrete Gamma-Poisson mixture.
4. **Discretized Gamma($`k, \theta`$)** — 2 params, continuous Gamma CDF bins:

   ```math
   P(Y = y) = P\!\left(k,\frac{y+1}{\theta}\right) - P\!\left(k,\frac{y}{\theta}\right), \qquad P(Y \ge M) = 1 - P\!\left(k,\frac{M}{\theta}\right)
   ```

### Measured Results on `130,564` Held-Out `Qwen3.5-9B` Trace Tokens (`settle_audit.json`, $\varepsilon = 0.05$)

![Discretized Gamma Settling Law & Adaptive Compute](assets/gamma_settling_law.png)

| Stratum | Tokens | Oracle PMF `[T=1, T=2, T=3, T>=4]` | Mean $`T^*`$ | Discretized Gamma $`(k, \theta)`$ | Gamma BIC | Geometric BIC | $`\Delta`$ BIC (Gamma vs. Geom) |
|---|---:|---|---:|---|---:|---:|---:|
| **All tokens** | 130,564 | `[76.8%, 21.2%, 1.2%, 0.9%]` | `1.261` | $`k=1.80,\;\theta=0.39`$ | **165,222** | 167,408 | **−2,186** |
| **Low-entropy boilerplate** ($`H < 1.0`$) | 114,071 | `[84.0%, 15.3%, 0.4%, 0.3%]` | `1.170` | — | Winner | — | Strongly Gamma |
| **High-entropy decision tokens** ($`H \ge 1.0`$) | 16,493 | **`[27.1%, 61.6%, 6.5%, 4.8%]`** | `1.890` | $`k=4.89,\;\theta=0.29`$ | **33,785** | 42,116 | **−8,331** |

`discretized_gamma` wins by BIC on **5/5 strata** (`all`, `in_think`, `post_think`, `high_entropy`, `low_entropy`) at $\varepsilon = 0.05$ and $\varepsilon = 0.10$ (and 7/8 strata at $\varepsilon = 0.02$, where `24.3%` of high-entropy tokens still need $T \ge 3$ and `11.8%` remain unsettled at $T = 4$).

### Why This Is a Huge Unlock for Anyone Building Looped Models

Look at the two regimes revealed by the stratified PMF:

1. **Two totally distinct populations of tokens:**
   - **84% of low-entropy tokens** (syntax, formatting, predictable continuations) are **already converged at `T=1`** before the first recurrent pass even runs. Spending passes 2–4 on them is pure wasted FLOPs.
   - **High-entropy decision tokens ($H \ge 1.0$)** are **NOT monotonically decaying from `T=1`** — they have a **sharp interior mode at `T=2` (`61.6%`)**, followed by a heavy tail of hard tokens (`11.3%` at $\varepsilon=0.05$, `24.3%` at $\varepsilon=0.02$) that genuinely need `T=3` or `T=4`. The fitted shape parameter $k = 4.89 \gg 1$ implies an *increasing* hazard from `T=1` to `T=2` — the exact signature of a Gamma waiting time for a multi-step computation to complete.
2. **Consequence for architecture design:**
   - A single pass-`p` exit gate wastes a full extra core pass on the 84% of boilerplate tokens that never needed pass 2 in the first place.
   - A geometric prior or uncalibrated exit threshold either starves the `T=2` interior mode or over-iterates already-settled `T=2` tokens through passes 3–4 where contractive step norms (`0.214 → 0.044 → 0.044`) turn into residual drift!
   - The optimal exit system therefore **mirrors the Gamma bimodal structure directly**: a **Pass-0 Skip Gate** to skim off the `T=1` boilerplate mass at zero extra core cost, paired with a **Pass-`p` Halting Head** to catch the `T=2` interior mode while letting the Gamma tail run to `T=3/4`.

---

## 2. Two-Tier Early Exit Design

### Tier 1: Pass-0 `SkipGateHead` (`T=1` Fast Path — Zero Extra Core Layers)

Evaluated immediately after Pass 0 (`m_0`) using only `(m_0, anchor)` before `WorkspaceEntry` or Pass 1 ever runs ([looper/model.py](../looper/model.py)):

```math
f_{\text{skip}} = \Big[\text{RMSNorm}(m_0),\;\text{RMSNorm}(m_0 - a),\;\log\!\Big(\frac{\|m_0 - a\|}{\|m_0\|} + 10^{-4}\Big),\;\cos(m_0, a),\;\log(\text{RMS}(m_0) + 10^{-4})\Big]
```

```math
p_{\text{skip}} = \sigma\big(W_2\,\text{SiLU}(W_1 f_{\text{skip}})\big) \qquad (\text{hidden}=64;\; \sim\!525\text{K params on 9B})
```

- **Supervision target:** Binary label $`y_{\text{skip}} = 1`$ iff Pass 0 (decoded through `coda_lora=True`!) matches $`T_{\max}`$'s argmax AND $`\text{CE}^{(1)} \le \text{CE}^{(T_{\max})} + 0.05`$, with **`</think>` and EOS explicitly forbidden** from being labeled skippable.
- **Why `coda_lora=True` on `T=1` skips is critical:** Skipping core passes must NOT revert the coda to stock weights — keeping `coda_lora=True` preserves the adapter's concise `</think>` closure policy even on skipped tokens.
- **Measured performance on 9B:** **`SkipGateHead AUROC = 0.890–0.899`** on `130,564` held-out tokens:
  - At `skip_thr = 0.995` inside `<think>` and `0.85` in the answer, `SkipGateHead` skips **`35–61%` of tokens at `T=1`** with just **`+0.00012` nats** CE delta, scaling automatically by domain: `39.3%` on `MATH-500`, `49.7%` on `GSM8K`, `60.9%` on `BBH`, and `58.4%` on `MBPP+`.
  - In true `B=1` decoding under `--shared-gdn`, cuts real wall-clock time by **`−23.0%`** while matching or exceeding `SkipGate OFF` accuracy!
- **Why pure threshold calibration beat state-drift filtering:** We tested filtering `y_skip` by hidden-state shift (`--skip-max-rel-shift 0.12`), and it **hurt** both AUROC (`0.8945 → 0.8615`) and live accuracy (`−6.3 pp` GSM8K, `−3.1 pp` MMLU-Pro) because `rel_shift` is nearly identical between settled (`0.0893`) and unsettled (`0.0894`) tokens. Pure logit-based supervision + tight `<think>` threshold (`0.99`–`0.995`) strictly won.

### Tier 2: Pass-`p` `HaltingHead` (`T=2/3/4` Adaptive Exit)

For tokens not skipped at `T=1`, `HaltingHead` runs after every extra pass $`p \in \{1, \dots, T_{\max}-2\}`$:

```math
s_p = \frac{\|m_p - m_{p-1}\|}{\|m_p\|}, \qquad f_{\text{halt}} = \Big[\text{RMSNorm}(m_p),\;\text{RMSNorm}(m_p - m_{p-1}),\;\log(s_p + 10^{-4})\Big]
```

```math
p_{\text{halt}} = \sigma\big(W_2\,\text{SiLU}(W_1 f_{\text{halt}}) + b_{\text{pass}}[\text{pi}]\big)
```

If $`p_{\text{halt}} \ge \tau_{\text{halt}}`$, the loop exits immediately at pass $p$ (total passes $T = p + 1$), commits $`S_t^{(p)}`$ once (`--shared-gdn`), and hands $`m_p`$ to the readout.

#### Critical Prerequisite: `--no-rem` Pass Invariance + `--anytime` Supervision
For exiting at `T=2` or `T=3` to produce valid representations without re-running the core, pass $p$ must be **independent of $`T_{\max}`$**:
- `--no-rem` removes all remaining-pass (`rem_*`) tables from `WorkspaceEntry`, `Mixer`, and `LoRALinear`.
- `--anytime` supervises the cross-entropy loss at **every** pass $`p = 1..T_{\max}-1`$ plus a **detached monotone improvement hinge**:

  ```math
  \mathcal{L}_{\text{mono}} = \text{ReLU}\!\big(\text{CE}_p - (1 - \mu)\,\text{CE}_{p-1}.\text{detach}()\big)
  ```

  (Detaching `prev` is mandatory — without `.detach()`, the hinge pushes earlier passes *worse* to satisfy the margin!)
- Verification: with `--anytime --no-rem`, fixed-$T$ accuracy and single-trajectory early-exit accuracy match to **4 decimal places** (`T2 22.2%, T3 23.0%, T4 21.8%`) with clean contractive step norms (`0.214 → 0.044 → 0.044` on 9B).

#### Critical Operational Detail: Calibrating `halt_thr`
Because **98.0% of all 9B tokens** (and 88.7% of high-entropy tokens) are already settled by `T=2` at $\varepsilon = 0.05$, the `HaltingHead`'s calibrated posterior $p_{\text{halt}}$ sits heavily above `0.50` at `T=2`:
- **Uncalibrated `halt_thr = 0.50`:** Exits **100% of tokens at `T=2`** (`mean_passes = 2.00`), cutting off the Gamma tail!
- **Calibrated `halt_thr = 0.98` (9B) / `0.92` (0.8B):** Lets the `T=2` mode exit cleanly while sending ambiguous tokens in the Gamma tail to `T=3` and `T=4`, producing **emergent monotonic difficulty scaling with zero difficulty supervision**:
  - Direct `chain_sum` (0.8B): `4` terms → `2.17` passes, `6` terms → `2.35`, `8` terms → `2.74`, `10` terms → `3.03`.
  - 9B Final-400 (with `SkipGate` + `HaltingHead`): `BBH` → **`1.85` passes**, `MBPP+` → **`2.05` passes**, `GSM8K` → **`2.18` passes**, `MATH-500` → **`2.50` passes**, `LongBench-v2` → **`2.86` passes**.

---

## 3. Exit-Depth `<think>`-Gated `LoopCD` (Why Adaptive Exit Beats Fixed `T=4`)

When a token exits at pass $`p^* \ge 1`$ **strictly inside `<think>`** (never during prefill and never post-`</think>`), we apply a norm-preserving contrastive extrapolation step (`loopcd` in [looper/model.py](../looper/model.py)):

```math
h = m_{p^*} + \omega\,(m_{p^*} - m_{p^*-1}), \qquad h_{\text{out}} = h \cdot \frac{\text{RMS}(m_{p^*})}{\text{RMS}(h)}
```

On `Qwen3.5-9B` ($\omega = 0.15$), combining **`HaltingHead (0.98)` + exit-depth `LoopCD (0.15)`** strictly beats **fixed `T=4` + `LoopCD (0.15)`** on both accuracy and compute:

| 9B Arm (Greedy `temp=0`, BF16, Stage-1 Champion) | `GSM8K-48` (2K cap) | `MATH-500-32` (4K cap) | Mean Passes |
|---|---:|---:|---:|
| Stock `T=1` | 60.4% (`29/48`) | 40.6% (`13/32`) | 1.00 |
| Fixed `T=4` ($\omega = 0$) | 62.5% (`30/48`) | — | 4.00 |
| Fixed `T=4` + `LoopCD` ($\omega = 0.15$) | 70.8% (`34/48`) | 50.0% (`16/32`) | 4.00 |
| `HaltingHead (0.98)` + `LoopCD` zeroed at `T=2` (`0, 0.05, 0.15`) | 60.4% (`29/48`) | — | 2.86 |
| **`HaltingHead (0.98)` + exit-depth `LoopCD` ($\omega = 0.15$)** | **75.0% (`36/48`, +14.6 pp)** | **53.1% (`17/32`, +12.5 pp)** | **2.84–3.02 (−25–29%)** |

**Why does adaptive exit beat running all 4 passes?**
1. Because contractive step norms are `[0.214, 0.044, 0.044]`, tokens that settle at the Gamma mode (`T=2`) have a **large, high-SNR step** $m_1 - m_0$ (`0.214`). Exiting at `T=2` applies `LoopCD` directly to that clean step, whereas forcing passes 3–4 drives $m_3 - m_2$ down into tiny residual noise (`0.044`).
2. Proof: zeroing $\omega$ on `T=2` exits (`0, 0.05, 0.15`) dropped `GSM8K-48` by **−14.6 pp** (`75.0% → 60.4%`), proving that the `T=2` exit-depth contrast nudge is load-bearing.
3. Note on model scale: on `Qwen3.5-0.8B`, $\omega = 0.0$ is optimal (0.8B's smaller hidden space does not benefit from extrapolation), whereas on `Qwen3.5-9B`, `<think>`-gated $\omega = 0.15$ is worth **+8 to +12 pp**.

---

## 4. Micro-to-Macro Telemetry Handoff to Pantheon

Every exiting token exposes three micro-level uncertainty signals to macro supervisors (Pantheon / Delphi) at zero extra compute:
- `p_halt`: `HaltingHead` settling probability at exit,
- `p_skip`: `SkipGateHead` pass-0 confidence,
- `step_norm`: $`\|m_{p^*} - m_{p^*-1}\| / \|m_{p^*}\|`$.

Feeding these loop-dynamics features alongside hidden states and GDN cache deltas into Pantheon/Delphi directly links **micro per-token compute allocation** (Looper) with **macro thought-unit backtracking and convergence** (Pantheon).
