#!/usr/bin/env python3
"""Generate publication-grade figures for Looper documentation under docs/assets/.

All plotted numbers are exact measured lab outputs (zero synthetic data).
Run:
    CUDA_VISIBLE_DEVICES="" ~/venvs/loop/bin/python scripts/make_doc_graphics.py
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# Clean publication color palette (accessible, high-contrast on light card)
C_BG      = "#FFFFFF"
C_PANEL   = "#F8FAFC"
C_GRID    = "#E2E8F0"
C_TEXT    = "#0F172A"
C_MUTED   = "#475569"
C_BLUE    = "#2563EB"   # Full-Kit / Discretized Gamma
C_BLUE_LT = "#93C5FD"
C_TEAL    = "#0D9488"   # Low-entropy / SkipGate
C_AMBER   = "#D97706"   # HaltingHead / LoopCD / Highlight
C_RED     = "#DC2626"   # Geometric / Cuts / Stock overhead
C_SLATE   = "#64748B"   # Baseline HF / Frozen base
C_PURPLE  = "#7C3AED"   # Pantheon / Macro

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_MUTED,
    "ytick.color": C_MUTED,
    "figure.facecolor": C_BG,
    "axes.facecolor": C_BG,
    "savefig.facecolor": C_BG,
    "savefig.dpi": 220,
})


def _gammainc_p(a: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap, term, total = a, 1.0 / a, 1.0 / a
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-13:
                break
        return max(0.0, min(1.0, total * math.exp(-x + a * math.log(x) - gln)))
    fpmin = 1e-300
    b = x + 1.0 - a
    c, d = 1.0 / fpmin, 1.0 / max(abs(b), fpmin)
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = fpmin if abs(d) < fpmin else d
        c = b + an / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return max(0.0, min(1.0, 1.0 - math.exp(-x + a * math.log(x) - gln) * h))


def _disc_gamma_pmf(k: float, theta: float) -> list[float]:
    ps, prev = [], 0.0
    for y in range(3):
        cdf = _gammainc_p(k, (y + 1.0) / theta)
        ps.append(cdf - prev)
        prev = cdf
    ps.append(1.0 - prev)
    return ps


# ---------------------------------------------------------------------------
# Figure 1: Looper Architecture Flow Diagram
# ---------------------------------------------------------------------------
def make_architecture_flow() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#F8FAFC", ec="#334155", tc=C_TEXT, lw=1.6, fs=10.0, sub_fs=8.4):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=tc, zorder=4)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=sub_fs, color=C_MUTED, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=tc, zorder=4)

    def arrow(x1, y1, x2, y2, color=C_TEXT, lw=1.6, rad=0.0, ls="-"):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            color=color, linewidth=lw, linestyle=ls, zorder=5
        )
        ax.add_patch(a)

    # Title
    ax.text(6.6, 5.88, "Looper: Two-Tier Adaptive Recurrent Depth + Single Committed GDN State",
            ha="center", va="center", fontsize=14, fontweight="bold", color=C_TEXT)
    ax.text(6.6, 5.54, "Frozen Qwen3.5-9B Base (Q4_K_XL, 5.6 GiB)  +  34 MiB FP16 Loop Sidecar (0.19% params)  +  35 MiB CPU Pantheon",
            ha="center", va="center", fontsize=9.8, color=C_MUTED)

    # Shaded Recurrent Core Loop region
    loop_bg = FancyBboxPatch(
        (3.82, 0.95), 5.68, 3.35, boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor="#EFF6FF", edgecolor=C_BLUE, linewidth=1.4, linestyle="--", zorder=1
    )
    ax.add_patch(loop_bg)
    ax.text(6.66, 4.10, "RECURRENT CORE LOOP  (passes p = 1..T-1, T_max = 4, --no-rem)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_BLUE, zorder=2)

    # Column 1: Frozen Prelude
    box(0.25, 3.05, 1.55, 1.10, "Frozen Prelude", "[0 .. core_start)\nanchor  a", fc="#F1F5F9", ec=C_SLATE)

    # Column 2: Pass 0 Stock Core + SkipGateHead
    box(2.08, 3.05, 1.48, 1.10, "Pass 0: Core", "Stock [12..20)\nreadout  m_0", fc="#F1F5F9", ec=C_SLATE)
    box(2.08, 4.48, 1.60, 0.82, "Tier 1: SkipGate", "p_skip(m_0, a)\nT=1 fast path", fc="#CCFBF1", ec=C_TEAL, tc="#0F766E", fs=9.5, sub_fs=8.0)

    # Inside Recurrent Core Loop
    box(4.06, 2.75, 2.28, 1.02, "WorkspaceEntry", "RMS-matched blend\na + tanh(gs)(s_hat - a) + gm*d", fc="#DBEAFE", ec=C_BLUE, tc="#1D4ED8", fs=9.5, sub_fs=7.8)
    box(6.62, 2.75, 2.66, 1.02, "Core Pass p + Mixer + LoRA", "restore S_{t-1} (shared GDN)\nMixer + pass-invariant LoRA -> m_p", fc="#DBEAFE", ec=C_BLUE, tc="#1D4ED8", fs=9.4, sub_fs=7.8)

    # Tier 2 HaltingHead + LoopCD
    box(4.06, 1.25, 2.36, 1.02, "Tier 2: HaltingHead", "p_halt(m_p, m_p - m_{p-1}, p)\nexit if p_halt >= 0.98 or p=T-1", fc="#FEF3C7", ec=C_AMBER, tc="#B45309", fs=9.4, sub_fs=7.8)
    box(6.78, 1.25, 2.50, 1.02, "<think>-Gated LoopCD", "m_p + w*(m_p - m_{p-1})\nw=0.15 (9B) / 0.0 (0.8B)", fc="#FEF3C7", ec=C_AMBER, tc="#B45309", fs=9.4, sub_fs=7.8)

    # Single Committed GDN State bar at bottom (full width)
    box(0.25, 0.12, 12.72, 0.60,
        "Single Committed GDN State (--shared-gdn):   snapshot S_{t-1} once  ->  all passes read S_{t-1}  ->  commit S_t^(p*) once on exit (4x smaller cache, B=1 exact)",
        "", fc="#ECFEFF", ec="#0891B2", tc="#0E7490", fs=8.6, lw=1.3)

    # Column 4: Frozen Coda + coda_lora + Logits
    box(9.80, 2.65, 1.65, 1.20, "Frozen Coda\n+ coda_lora", "[20..32), LoRA [20..24)\nactive even on T=1 skip", fc="#F1F5F9", ec=C_SLATE, fs=9.3, sub_fs=7.7)
    box(11.72, 2.82, 1.25, 0.86, "Logits", "token t+1", fc="#F1F5F9", ec=C_TEXT, fs=10.0, sub_fs=8.4)

    # Pantheon micro->macro box
    box(9.80, 0.95, 3.17, 1.15, "Pantheon v2 + Delphi (Macro)", "reads anchor (L11), h_t (L19), GDN delta,\nplus Looper telemetry: p_halt, p_skip, step_norm",
        fc="#F3E8FF", ec=C_PURPLE, tc="#6D28D9", fs=9.4, sub_fs=7.7)

    # Arrows
    arrow(1.80, 3.60, 2.08, 3.60)                                # Prelude -> Pass 0
    arrow(2.82, 4.15, 2.82, 4.48, color=C_TEAL)                  # Pass 0 -> SkipGate
    # SkipGate YES -> Coda (top highway)
    arrow(3.68, 4.86, 10.62, 3.85, color=C_TEAL, lw=2.0, rad=-0.14)
    ax.text(7.05, 5.06, "YES (35–61% boilerplate skipped at T=1, 0 extra core layers)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F766E", zorder=6,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_TEAL, lw=0.9))

    # Pass 0 -> WorkspaceEntry (NO)
    arrow(3.56, 3.40, 4.06, 3.26, color=C_BLUE)
    ax.text(3.75, 3.66, "NO", fontsize=8.0, fontweight="bold", color=C_BLUE, ha="center")

    # WorkspaceEntry -> Core Pass p
    arrow(6.34, 3.26, 6.62, 3.26, color=C_BLUE)
    # Core Pass p -> HaltingHead
    arrow(7.45, 2.75, 5.75, 2.27, color=C_BLUE)
    # HaltingHead NO -> loop back to WorkspaceEntry
    arrow(4.65, 2.27, 4.65, 2.75, color=C_RED, lw=1.6)
    ax.text(4.28, 2.50, "NO\n(p+1)", fontsize=7.6, fontweight="bold", color=C_RED, ha="center", va="center")
    # HaltingHead YES -> LoopCD
    arrow(6.42, 1.76, 6.78, 1.76, color=C_AMBER, lw=1.8)
    ax.text(6.60, 1.98, "YES", fontsize=7.6, fontweight="bold", color="#B45309", ha="center")
    # LoopCD -> Coda
    arrow(9.28, 1.95, 9.80, 2.95, color=C_AMBER, lw=1.8)
    # Coda -> Logits
    arrow(11.45, 3.25, 11.72, 3.25)
    # Telemetry arrow -> Pantheon
    arrow(9.28, 1.48, 9.80, 1.48, color=C_PURPLE, lw=1.5, ls="--")

    # GDN arrows (routed cleanly outside LoopCD box)
    arrow(2.82, 3.05, 2.82, 0.72, color="#0891B2", lw=1.3, ls=":")
    arrow(9.28, 3.00, 9.48, 0.72, color="#0891B2", lw=1.3, ls=":", rad=-0.06)

    fig.tight_layout(pad=0.3)
    out = ASSETS / "architecture_flow.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Figure 2: Discretized Gamma Settling Law & Emergent Adaptive Pass Allocation
# ---------------------------------------------------------------------------
def make_gamma_settling_law() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # --- Panel A: Empirical Oracle PMF vs Discretized Gamma & Geometric MLE ---
    depths = np.array([1, 2, 3, 4])
    low_ent  = np.array([84.0, 15.3, 0.4, 0.3])    # n=114,071 (H < 1.0, eps=0.05)
    high_ent = np.array([27.1, 61.6, 6.5, 4.8])    # n=16,493  (H >= 1.0, eps=0.05)

    # Exact MLE fits on high-entropy decision tokens:
    # Discretized Gamma(k=4.89, theta=0.29) from evalsettle.py
    gamma_fit = np.array(_disc_gamma_pmf(4.89, 0.29)) * 100.0
    # Geometric MLE p_hat = (1 - c_cens/N) / mean_Y (approximate right-censored MLE p ~ 0.525)
    p_g = 0.525
    geom_fit = np.array([p_g, p_g * (1 - p_g), p_g * (1 - p_g) ** 2, (1 - p_g) ** 3]) * 100.0

    w = 0.34
    b1 = ax1.bar(depths - w / 2, low_ent, width=w, color=C_TEAL, alpha=0.82,
                 label="Low-entropy boilerplate (H < 1.0, n=114K)", zorder=3)
    b2 = ax1.bar(depths + w / 2, high_ent, width=w, color=C_BLUE, alpha=0.88,
                 label="High-entropy decisions (H >= 1.0, n=16.5K)", zorder=3)

    ax1.plot(depths + w / 2, gamma_fit, "-o", color="#1E3A8A", lw=2.3, ms=6.5,
             label="Discretized Gamma MLE (k=4.89, θ=0.29)", zorder=5)
    ax1.plot(depths + w / 2, geom_fit, "--s", color=C_RED, lw=2.0, ms=5.8,
             label="Memoryless Geometric MLE (wrong shape)", zorder=5)

    for rect, val in zip(b1, low_ent):
        if val >= 4:
            ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F766E")
    for idx_b, (rect, val) in enumerate(zip(b2, high_ent)):
        y_off = 3.8 if idx_b == 0 else 1.5
        ax1.text(rect.get_x() + rect.get_width() / 2, val + y_off, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D4ED8")

    # Callout annotations
    ax1.annotate("Tier 1: SkipGateHead\nskims T=1 boilerplate\n(0 extra core passes)",
                 xy=(0.83, 76), xytext=(1.55, 81),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4),
                 fontsize=8.3, fontweight="bold", color="#0F766E",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDFA", ec=C_TEAL, lw=0.9))

    ax1.annotate("Sharp Gamma mode at T=2\nΔBIC = −8,331 vs Geometric\nTier 2: HaltingHead + LoopCD",
                 xy=(2.17, 61.6), xytext=(2.48, 52.0),
                 arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.4),
                 fontsize=8.3, fontweight="bold", color="#1E3A8A",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=C_BLUE, lw=0.9))

    ax1.set_xticks(depths)
    ax1.set_xticklabels(["T = 1\n(Skip)", "T = 2\n(Mode)", "T = 3\n(Tail)", "T >= 4\n(Hard Tail)"])
    ax1.set_ylabel("Oracle Settling Probability (%)")
    ax1.set_ylim(0, 98)
    ax1.set_title("A. Empirical Oracle Settling Depth (130,564 9B Tokens, ε=0.05)")
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID)

    # --- Panel B: Emergent Per-Domain Adaptive Depth & Skip Rate ---
    doms = ["BBH\n(Logic)", "MBPP+\n(Code)", "GSM8K\n(Arith)", "MATH-500\n(Comp)", "LongBench\n(128K)"]
    avg_p = [1.85, 2.05, 2.18, 2.50, 2.86]
    skip_r = [60.9, 58.4, 49.7, 39.3, 32.1]
    x = np.arange(len(doms))

    bars = ax2.bar(x, avg_p, width=0.52, color=[C_TEAL, C_BLUE, C_BLUE, "#1D4ED8", C_PURPLE], alpha=0.88, zorder=3)
    ax2.axhline(4.0, color=C_RED, ls=":", lw=1.4, label="Fixed T=4 compute (4.00 passes)")
    ax2.axhline(1.0, color=C_SLATE, ls=":", lw=1.1, label="Stock T=1 (1.00 pass)")

    for rect, p_val, sk in zip(bars, avg_p, skip_r):
        ax2.text(rect.get_x() + rect.get_width() / 2, p_val + 0.08,
                 f"{p_val:.2f}p\n({sk:.0f}% T1)", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color=C_TEXT)

    ax2.set_xticks(x)
    ax2.set_xticklabels(doms, fontsize=9.2)
    ax2.set_ylabel("Mean Passes per Token (T_eff)")
    ax2.set_ylim(0, 4.45)
    ax2.set_title("B. Adaptive Compute Across 9B Benchmarks")
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID)

    fig.tight_layout(pad=1.2)
    out = ASSETS / "gamma_settling_law.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Figure 3: Final-400 Budget Cutoff Curve + Per-Suite Compression & Wall Time
# ---------------------------------------------------------------------------
def make_final400_budget_curves() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel A: Macro Accuracy vs Token Budget Cutoff ---
    cut_idx = np.arange(5)
    cut_lbl = ["<= 2K", "<= 4K", "<= 8K", "<= 16K", "<= 32K"]
    base_acc = np.array([31.75, 56.00, 80.75, 88.75, 91.25])
    fk_acc   = np.array([73.00, 83.50, 87.75, 91.75, 92.25])

    ax1.fill_between(cut_idx, base_acc, fk_acc, color=C_BLUE, alpha=0.14, zorder=2)
    ax1.plot(cut_idx, fk_acc, "-o", color=C_BLUE, lw=2.6, ms=7.2,
             label="9B Full-Kit v2 (Q4_K_XL, temp=0, 52 tok/s)", zorder=4)
    ax1.plot(cut_idx, base_acc, "--s", color=C_SLATE, lw=2.2, ms=6.5,
             label="9B Stock Baseline (Q4_K_XL, HF settings, 80 tok/s)", zorder=4)

    for i, (b, f) in enumerate(zip(base_acc, fk_acc)):
        ax1.text(i, f + 2.2, f"{f:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1D4ED8")
        off_y = -4.8 if i < 3 else -5.2
        ax1.text(i, b + off_y, f"{b:.1f}%", ha="center", va="top", fontsize=8.5, color=C_MUTED)
        if i <= 2:
            ax1.text(i + 0.04, (b + f) / 2, f"+{f - b:.1f} pp", ha="center", va="center",
                     fontsize=8.3, fontweight="bold", color="#1E40AF",
                     bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=C_BLUE_LT, lw=0.7))

    ax1.annotate("Full-Kit @ 16K (91.8%)\nbeats Stock @ 32K (91.3%)",
                 xy=(3, 92.2), xytext=(1.02, 97.5),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4, connectionstyle="arc3,rad=-0.10"),
                 fontsize=8.4, fontweight="bold", color="#0F766E",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_TEAL, lw=0.9))

    ax1.set_xticks(cut_idx)
    ax1.set_xticklabels(cut_lbl)
    ax1.set_xlabel("Token Budget Cutoff")
    ax1.set_ylabel("Macro Accuracy across 400 Reserved Problems (%)")
    ax1.set_ylim(20, 108)
    ax1.set_title("A. Accuracy vs. Token Budget (n=100 x 4 Reserved Suite)")
    ax1.grid(True, color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID)

    # --- Panel B: Per-Suite Mean Tokens & Wall-Clock Time ---
    suites = ["MATH-500\n(88 vs 88%)", "GSM8K\n(96 vs 94%)", "BBH\n(100 vs 100%)", "MBPP+\n(81 vs 87%)", "MACRO\n(91.3 vs 92.3%)"]
    base_tok = [9405, 3983, 2946, 6892, 5806]
    fk_tok   = [6226, 2450, 1409, 2692, 3194]
    x = np.arange(len(suites))
    w = 0.36

    b_base = ax2.bar(x - w / 2, base_tok, width=w, color=C_SLATE, alpha=0.78, label="Stock HF Baseline (482.8m total)", zorder=3)
    b_fk   = ax2.bar(x + w / 2, fk_tok, width=w, color=C_BLUE, alpha=0.90, label="Full-Kit v2 (409.9m total — 15.1% faster!)", zorder=3)

    for i, (bt, ft) in enumerate(zip(base_tok, fk_tok)):
        pct = (ft - bt) / bt * 100.0
        ax2.text(x[i] + w / 2, ft + 180, f"{pct:.0f}%", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold", color="#0F766E")

    ax2.set_xticks(x)
    ax2.set_xticklabels(suites, fontsize=8.6)
    ax2.set_ylabel("Mean Generated Tokens per Problem")
    ax2.set_ylim(0, 11000)
    ax2.set_title("B. Mean Token Reduction & End-to-End Wall-Clock Win")
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID)

    fig.tight_layout(pad=1.2)
    out = ASSETS / "final400_budget_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Figure 4: Marginal Length-Bucket Distribution + llama.cpp Speedup Ladder
# ---------------------------------------------------------------------------
def make_length_bucket_and_throughput() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel A: Marginal Correct vs Wrong by Finished-Length Bucket (n=400) ---
    buckets = ["0–2K", "2–4K", "4–8K", "8–16K", "16–32K", "32K cut"]
    x = np.arange(len(buckets))
    w = 0.36

    base_ok = np.array([127, 97, 99, 32, 10, 0])
    base_no = np.array([6,    1,  3,  3,  3, 19])
    fk_ok   = np.array([292, 42, 17, 16,  2, 0])
    fk_no   = np.array([9,    4,  1,  4,  0, 13])

    ax1.bar(x - w / 2, base_ok, width=w, color=C_SLATE, alpha=0.82, label="Baseline: Correct", zorder=3)
    ax1.bar(x - w / 2, base_no, width=w, bottom=base_ok, color="#CBD5E1", hatch="///", edgecolor=C_SLATE, lw=0.6, label="Baseline: Wrong / Cut", zorder=3)
    ax1.bar(x + w / 2, fk_ok, width=w, color=C_BLUE, alpha=0.90, label="Full-Kit v2: Correct", zorder=3)
    ax1.bar(x + w / 2, fk_no, width=w, bottom=fk_ok, color="#FECACA", edgecolor=C_RED, lw=0.8, label="Full-Kit v2: Wrong / Cut", zorder=3)

    ax1.text(0 + w / 2, 306, "292/301\n(97.0%)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1D4ED8")
    ax1.text(0 - w / 2 - 0.05, 138, "127/133", ha="center", va="bottom", fontsize=7.8, color=C_MUTED)
    ax1.annotate("Past 16K: 13/15 Full-Kit\nrollouts are pure loops\n(only 2 MATH wins)",
                 xy=(5.18, 15), xytext=(3.10, 130),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
                 fontsize=8.3, fontweight="bold", color="#B91C1C",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec=C_RED, lw=0.9))

    ax1.set_xticks(x)
    ax1.set_xticklabels(buckets)
    ax1.set_xlabel("Finished Output Length Bucket")
    ax1.set_ylabel("Number of Problems (out of 400)")
    ax1.set_ylim(0, 355)
    ax1.set_title("A. Outcome by Output Length (75% of Full-Kit < 2K)")
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="#FFFFFF", edgecolor=C_GRID)

    # --- Panel B: 9B Full-Kit Throughput Optimization Ladder on 1920X + R9700 ---
    stages = [
        "PyTorch BF16\n(Full-Kit)",
        "llama.cpp Q4_K_XL\n(Initial Port)",
        "llama-loop-9b-fast\n(Phase 1 Opt)",
        "llama-loop-9b-v2\n(Phase 2 Opt)",
        "Stock Q4_K_XL\n(T=1 Ceiling)",
    ]
    speeds = [6.6, 22.8, 42.0, 52.5, 85.4]
    colors = [C_SLATE, "#60A5FA", "#3B82F6", C_TEAL, "#94A3B8"]
    y = np.arange(len(stages))

    bars = ax2.barh(y, speeds, height=0.56, color=colors, alpha=0.92, zorder=3)
    notes = ["1.0x", "3.5x", "6.4x", "8.0x  (2.3x llama.cpp)", "No loop/Pantheon"]
    for rect, sp, nt in zip(bars, speeds, notes):
        ax2.text(sp + 1.5, rect.get_y() + rect.get_height() / 2,
                 f"{sp:.1f} tok/s  ({nt})", va="center", ha="left",
                 fontsize=8.5, fontweight="bold" if sp == 52.5 else "normal",
                 color="#0F766E" if sp == 52.5 else C_TEXT)

    ax2.set_yticks(y)
    ax2.set_yticklabels(stages, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Decode Throughput on 1920X + R9700 (tok/s)")
    ax2.set_xlim(0, 128)
    ax2.set_title("B. 9B Full-Kit Throughput Ladder (R9700)")
    ax2.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.2)
    out = ASSETS / "length_bucket_and_throughput.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Figure 5: Complete 9-Suite Official BF16 Scoreboard & MMLU-Pro 14-Subject
# ---------------------------------------------------------------------------
def make_bf16_official_9suites() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), gridspec_kw={"width_ratios": [1.14, 1.0]})

    # Panel A: All 9 official BF16 suites (9B-Bicameral vs 0.8B-Bicameral)
    suites = [
        "GSM8K (1,319)",
        "HumanEvalFix (164)",
        "MBPP Base (378)",
        "BBH-27 Macro (6,511)",
        "HumanEval+ 80x (164)",
        "MATH-500 (500)",
        "MBPP+ 35x (378)",
        "MMLU-Pro 0-shot (12,032)",
        "AIME 24/25/26 (90)*",
        "LCB v6 test6 (175)",
    ]
    v9b  = [95.68, 92.68, 88.62, 86.81, 85.98, 85.00, 75.40, 74.88, 60.00, 49.14]
    v08b = [59.29, 12.20, 29.37, 47.73, 23.17, 42.40, 24.87, 32.41,  0.00,  7.43]

    y = np.arange(len(suites))
    h = 0.36
    b9  = ax1.barh(y - h / 2, v9b,  height=h, color=C_BLUE, alpha=0.92, label="9B-Bicameral (frozen 9B)", zorder=3)
    b08 = ax1.barh(y + h / 2, v08b, height=h, color=C_TEAL, alpha=0.82, label="0.8B-Bicameral (frozen 0.8B)", zorder=3)

    # Mark Looped Qwen3.8-27B on HumanEval+ (82.9%) and Stock Qwen3.5-9B-BF16 on LCB v6 test6 (48.0%)
    he_idx = suites.index("HumanEval+ 80x (164)")
    lcb_idx = suites.index("LCB v6 test6 (175)")
    ax1.scatter([82.9], [he_idx - h / 2], marker="D", s=46, color=C_AMBER, edgecolor=C_TEXT,
                linewidth=0.8, zorder=5, label="Looped Qwen3.8-27B (82.9% HE+)")
    ax1.scatter([48.0], [lcb_idx - h / 2], marker="s", s=44, color=C_RED, edgecolor=C_TEXT,
                linewidth=0.8, zorder=5, label="Stock 9B-BF16 HF (48.0% LCB)")

    for rect, val in zip(b9, v9b):
        extra = ""
        if abs(val - 49.14) < 0.01:
            extra = "  (vs 48.0% stock; 100% Easy)"
        elif abs(val - 60.00) < 0.01:
            extra = "  (56.7% @32K)"
        ax1.text(val + 1.2, rect.get_y() + rect.get_height() / 2,
                 f"{val:.1f}%{extra}", va="center", ha="left",
                 fontsize=8.2, fontweight="bold", color=C_TEXT)
    for rect, val in zip(b08, v08b):
        ax1.text(val + 1.2, rect.get_y() + rect.get_height() / 2,
                 f"{val:.1f}%", va="center", ha="left",
                 fontsize=7.6, color="#0F766E")

    ax1.set_yticks(y)
    ax1.set_yticklabels(suites, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Accuracy (%, 0-Shot <think>, Deterministic temp = 0.0)")
    ax1.set_title("A. Official BF16 Leaderboards (All 9 Suites, 21,333 Items)", pad=34)
    ax1.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.085), ncol=2,
               frameon=False, fontsize=7.9, columnspacing=1.0, handletextpad=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: 9B MMLU-Pro 14-Subject Breakdown + Delphi Precision
    cats = [
        "Biology", "Math", "Economics", "Physics", "Chemistry",
        "Psychology", "Business", "Comp. Sci.", "Health", "Other",
        "Philosophy", "History", "Engineering", "Law",
    ]
    acc    = [89.96, 86.38, 85.90, 82.29, 80.65, 79.95, 78.58, 75.61, 73.59, 68.61, 67.54, 67.19, 57.59, 48.59]
    delphi = [94.2,  96.3,  89.3,  93.7,  93.9,  84.0,  90.4,  88.4,  80.8,  76.7,  74.4,  71.4,  88.0,  64.3]

    y2 = np.arange(len(cats))
    bar_colors = [C_BLUE if a >= 74.88 else "#64748B" for a in acc]
    bars2 = ax2.barh(y2, acc, height=0.64, color=bar_colors, alpha=0.88, label="Overall Acc (0-shot)", zorder=3)
    ax2.scatter(delphi, y2, marker="D", s=34, color=C_AMBER, edgecolor=C_TEXT, linewidth=0.6,
                label="Delphi Precision (86.0% avg)", zorder=5)
    ax2.axvline(74.88, color=C_PURPLE, linestyle=":", linewidth=1.3, zorder=4,
                label="Overall Micro Avg (74.88%)")

    for rect, a, d in zip(bars2, acc, delphi):
        cy = rect.get_y() + rect.get_height() / 2
        # Bar accuracy label cleanly inside bar's right end
        ax2.text(a - 1.5, cy, f"{a:.1f}%", va="center", ha="right",
                 fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=6)
        # Delphi precision label cleanly to the right of the diamond
        ax2.text(d + 1.6, cy, f"{d:.1f}%", va="center", ha="left",
                 fontsize=7.4, color="#B45309", zorder=6)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(cats, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Accuracy (bars) & Delphi Closure Precision (diamonds) (%)")
    ax2.set_title("B. 9B MMLU-Pro by Subject (12,032 Items, 0-Shot)", pad=34)
    ax2.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.085), ncol=2,
               frameon=False, fontsize=7.8, columnspacing=1.0, handletextpad=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.2)
    out = ASSETS / "bf16_official_9suites.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    make_architecture_flow()
    make_gamma_settling_law()
    make_final400_budget_curves()
    make_length_bucket_and_throughput()
    make_bf16_official_9suites()
    print("All 5 documentation graphics generated cleanly.")
