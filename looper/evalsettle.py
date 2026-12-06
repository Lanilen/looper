"""Empirical token settling-depth analyzer & distribution fitter (Geometric vs Shifted Poisson
vs Negative Binomial vs Discretized Gamma).

Measures, on held-out traces (or any dataset), the exact oracle settling depth T* in {1..T_max}
for every supervised token (broken down by overall, <think> vs post-think, high vs low base
entropy, and domain), computes empirical hazard rates h(t) = P(T*=t | T*>=t), and fits four
right-censored discrete settling models by exact MLE + AIC/BIC:
  1. Geometric(p)             - 1 param, memoryless / flat hazard
  2. ShiftedPoisson(lam)      - 1 param, equidispersed, light tail
  3. NegBinomial(r, p)        - 2 params, discrete Gamma-Poisson mixture (overdispersed)
  4. DiscretizedGamma(k, th)  - 2 params, direct continuous-to-discrete Gamma CDF bins

All statistical routines use Python stdlib `math` only (zero scipy dependency).

Usage:
  python -m looper.evalsettle --model DIR --adapter ADAPTER.safetensors \
      --traces /mnt/md0/looper-train/traces9b.jsonl --val-traces 80 \
      --t-max 4 --eps 0.05 --out settle_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict


# ---------------------------------------------------------------------------
# Pure-stdlib regularized lower incomplete gamma P(a, x) (series + Lentz CF)
# ---------------------------------------------------------------------------

def _gammainc_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) = (1/Gamma(a)) * int_0^x t^{a-1} e^{-t} dt."""
    if x <= 0.0:
        return 0.0
    if a <= 0.0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-13:
                break
        val = total * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, val))
    # Lentz continued fraction for Q(a, x) = 1 - P(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) > fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    q = math.exp(-x + a * math.log(x) - gln) * h
    return max(0.0, min(1.0, 1.0 - q))


def _clamp_probs(ps: list[float]) -> list[float]:
    eps = 1e-15
    s = sum(max(eps, p) for p in ps)
    return [max(eps, p) / s for p in ps]


def pmf_geometric(M: int, p: float) -> list[float]:
    """Right-censored bins [P(0), P(1), ..., P(M-1), P(>=M)] for Geometric(p) on Y=0,1,..."""
    p = max(1e-9, min(1.0 - 1e-9, p))
    q = 1.0 - p
    ps = [p * (q ** y) for y in range(M)]
    ps.append(max(1e-15, q ** M))
    return _clamp_probs(ps)


def pmf_poisson(M: int, lam: float) -> list[float]:
    lam = max(1e-9, lam)
    ps = []
    acc = 0.0
    for y in range(M):
        lp = -lam + y * math.log(lam) - math.lgamma(y + 1.0)
        py = math.exp(lp) if lp > -700 else 0.0
        ps.append(py)
        acc += py
    ps.append(max(1e-15, 1.0 - acc))
    return _clamp_probs(ps)


def pmf_negbin(M: int, r: float, p: float) -> list[float]:
    r = max(1e-4, r)
    p = max(1e-9, min(1.0 - 1e-9, p))
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_r = math.lgamma(r)
    ps = []
    acc = 0.0
    for y in range(M):
        lp = math.lgamma(y + r) - math.lgamma(y + 1.0) - lg_r + r * log_p + y * log_q
        py = math.exp(lp) if lp > -700 else 0.0
        ps.append(py)
        acc += py
    ps.append(max(1e-15, 1.0 - acc))
    return _clamp_probs(ps)


def pmf_disc_gamma(M: int, k: float, theta: float) -> list[float]:
    k = max(1e-4, k)
    theta = max(1e-4, theta)
    ps = []
    prev_cdf = 0.0
    for y in range(M):
        cdf = _gammainc_p(k, (y + 1.0) / theta)
        ps.append(max(1e-15, cdf - prev_cdf))
        prev_cdf = cdf
    ps.append(max(1e-15, 1.0 - prev_cdf))
    return _clamp_probs(ps)


def _loglik(counts: list[int], ps: list[float]) -> float:
    return sum(c * math.log(max(1e-15, p)) for c, p in zip(counts, ps) if c > 0)


def _nelder_mead_2d(fn, x0: tuple[float, float], step: tuple[float, float], iters: int = 220):
    """Lightweight 2D Nelder-Mead minimizer (pure stdlib)."""
    simplex = [
        (x0[0], x0[1]),
        (x0[0] + step[0], x0[1]),
        (x0[0], x0[1] + step[1]),
    ]
    vals = [fn(p[0], p[1]) for p in simplex]
    for _ in range(iters):
        order = sorted(range(3), key=lambda i: vals[i])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if vals[2] - vals[0] < 1e-11:
            break
        cx = 0.5 * (simplex[0][0] + simplex[1][0])
        cy = 0.5 * (simplex[0][1] + simplex[1][1])
        # Reflect
        rx, ry = cx + (cx - simplex[2][0]), cy + (cy - simplex[2][1])
        rv = fn(rx, ry)
        if vals[0] <= rv < vals[1]:
            simplex[2], vals[2] = (rx, ry), rv
        elif rv < vals[0]:
            ex, ey = cx + 2.0 * (rx - cx), cy + 2.0 * (ry - cy)
            ev = fn(ex, ey)
            if ev < rv:
                simplex[2], vals[2] = (ex, ey), ev
            else:
                simplex[2], vals[2] = (rx, ry), rv
        else:
            kx, ky = cx + 0.5 * (simplex[2][0] - cx), cy + 0.5 * (simplex[2][1] - cy)
            kv = fn(kx, ky)
            if kv < vals[2]:
                simplex[2], vals[2] = (kx, ky), kv
            else:
                for i in (1, 2):
                    simplex[i] = (
                        simplex[0][0] + 0.5 * (simplex[i][0] - simplex[0][0]),
                        simplex[0][1] + 0.5 * (simplex[i][1] - simplex[0][1]),
                    )
                    vals[i] = fn(simplex[i][0], simplex[i][1])
    best = min(range(3), key=lambda i: vals[i])
    return simplex[best], vals[best]


def _golden_section_1d(fn, lo: float, hi: float, iters: int = 80) -> tuple[float, float]:
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = fn(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = fn(d)
    x = 0.5 * (lo + hi)
    return x, fn(x)


def fit_settling_models(counts: list[int], offset: int = 1) -> dict:
    """Fit 4 right-censored discrete settling distributions to bin counts [c_0, c_1, ..., c_M],
    where index y corresponds to depth T* = offset + y, and bin M is right-censored (>= offset + M).
    """
    N = sum(counts)
    M = len(counts) - 1
    if N == 0 or M < 1:
        return {"n": N, "error": "insufficient_data"}

    emp = [c / N for c in counts]
    mean_y = sum(y * c for y, c in enumerate(counts)) / N
    var_y = sum(((y - mean_y) ** 2) * c for y, c in enumerate(counts)) / N
    disp = var_y / mean_y if mean_y > 1e-12 else 0.0

    # Empirical hazard h(y) = P(Y = y | Y >= y) for uncensored bins y = 0..M-1
    hazards = []
    surv = N
    for y in range(M):
        hazards.append(round(counts[y] / surv, 4) if surv > 0 else None)
        surv -= counts[y]

    def summarize(name: str, n_params: int, params: dict, ps: list[float]) -> dict:
        ll = _loglik(counts, ps)
        aic = 2.0 * n_params - 2.0 * ll
        bic = n_params * math.log(N) - 2.0 * ll
        tvd = 0.5 * sum(abs(e - p) for e, p in zip(emp, ps))
        return {
            "model": name,
            "k_params": n_params,
            "params": {k: round(v, 5) for k, v in params.items()},
            "loglik": round(ll, 3),
            "aic": round(aic, 3),
            "bic": round(bic, 3),
            "tvd": round(tvd, 5),
            "pmf": [round(p, 4) for p in ps],
        }

    # 1. Right-censored Geometric closed-form MLE: p_hat = sum_{y<M} c_y / (sum_{y<M} (y+1)*c_y + M*c_M)
    num = sum(counts[:M])
    den = sum((y + 1) * counts[y] for y in range(M)) + M * counts[M]
    p_geo = max(1e-6, min(1.0 - 1e-6, num / max(den, 1)))
    m_geo = summarize("geometric", 1, {"p": p_geo}, pmf_geometric(M, p_geo))

    # 2. Right-censored Shifted Poisson (1D golden section on log(lam))
    u_poi, _ = _golden_section_1d(lambda u: -_loglik(counts, pmf_poisson(M, math.exp(u))), -8.0, 4.0)
    lam_hat = math.exp(u_poi)
    m_poi = summarize("shifted_poisson", 1, {"lam": lam_hat}, pmf_poisson(M, lam_hat))

    # 3. Right-censored Negative Binomial (multi-start 2D Nelder-Mead in (log r, logit p))
    def nb_nll(lr: float, lp: float) -> float:
        r = math.exp(max(-6.0, min(6.0, lr)))
        p = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, lp))))
        return -_loglik(counts, pmf_negbin(M, r, p))

    best_nb = ((0.0, 0.0), float("inf"))
    for lr0 in (-1.5, 0.0, 1.5, 3.0):
        for lp0 in (-1.5, 0.0, 1.5):
            pt, val = _nelder_mead_2d(nb_nll, (lr0, lp0), (0.6, 0.6))
            if val < best_nb[1]:
                best_nb = (pt, val)
    r_hat = math.exp(max(-6.0, min(6.0, best_nb[0][0])))
    p_nb = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, best_nb[0][1]))))
    m_nb = summarize("neg_binomial", 2, {"r": r_hat, "p": p_nb}, pmf_negbin(M, r_hat, p_nb))

    # 4. Right-censored Discretized Gamma (multi-start 2D Nelder-Mead in (log k, log theta))
    def gam_nll(lk: float, lt: float) -> float:
        k = math.exp(max(-5.0, min(5.0, lk)))
        th = math.exp(max(-5.0, min(5.0, lt)))
        return -_loglik(counts, pmf_disc_gamma(M, k, th))

    best_gam = ((0.0, 0.0), float("inf"))
    for lk0 in (-1.5, -0.3, 0.5, 1.5):
        for lt0 in (-1.2, 0.0, 1.0):
            pt, val = _nelder_mead_2d(gam_nll, (lk0, lt0), (0.5, 0.5))
            if val < best_gam[1]:
                best_gam = (pt, val)
    k_hat = math.exp(max(-5.0, min(5.0, best_gam[0][0])))
    th_hat = math.exp(max(-5.0, min(5.0, best_gam[0][1])))
    m_gam = summarize("discretized_gamma", 2, {"k": k_hat, "theta": th_hat}, pmf_disc_gamma(M, k_hat, th_hat))

    fits = sorted([m_geo, m_poi, m_nb, m_gam], key=lambda m: m["bic"])
    return {
        "n": N,
        "offset": offset,
        "bins": [f"T={offset+y}" for y in range(M)] + [f"T>={offset+M}"],
        "counts": counts,
        "emp_pmf": [round(e, 4) for e in emp],
        "emp_mean_T": round(offset + mean_y, 4),
        "emp_var_Y": round(var_y, 4),
        "dispersion_Y": round(disp, 4),
        "emp_hazards": hazards,
        "best_by_bic": fits[0]["model"],
        "best_by_aic": min(fits, key=lambda m: m["aic"])["model"],
        "fits": fits,
    }


def _auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def evaluate_traces(model_dir: str, adapter_path: str, traces_path: str, val_traces: int,
                    t_max: int, max_len: int, eps_list: list[float], device: str,
                    skip_max_rel_shift: float = 0.0) -> dict:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    from looper.backbones import load_base_model, resolve_special_tokens
    from looper.model import LoopConfig, LoopedQwen35
    from looper.train import CHUNK, collate, encode

    tok = AutoTokenizer.from_pretrained(model_dir)
    sp = resolve_special_tokens(tok)
    think_end_id = sp["think_end_id"]

    base = load_base_model(model_dir, dtype=torch.bfloat16).to(device).eval()
    cfg_path = adapter_path.rsplit(".", 1)[0] + ".json"
    cfg = LoopConfig.from_dict(json.load(open(cfg_path)))
    lm = LoopedQwen35(base, cfg).to(device).eval()
    lm.load(adapter_path)

    all_tr = [json.loads(l) for l in open(traces_path)]
    if val_traces > 0 and len(all_tr) > val_traces:
        split_rng = random.Random(2026)
        idx = list(range(len(all_tr)))
        split_rng.shuffle(idx)
        items = [all_tr[i] for i in idx[:val_traces]]
    else:
        items = all_tr

    pad = tok.pad_token_id or 0
    strata_counts = {eps: defaultdict(lambda: [0] * t_max) for eps in eps_list}
    loop_only_counts = {eps: defaultdict(lambda: [0] * max(1, t_max - 1)) for eps in eps_list}
    ce_sums = [0.0] * t_max
    n_tok_total = 0
    halt_scores = defaultdict(list)
    halt_labels = defaultdict(list)
    skip_scores = []
    skip_labels = []
    skip_labels_safe = []
    skip_ce_t1c = []  # per-token CE of T=1 with coda_lora=True (matching decode fast-path)
    all_rel_shifts = []
    all_logit_settled = []
    all_ce_cols = [[] for _ in range(t_max)]
    all_halt_cols = [[] for _ in range(max(0, t_max - 2))]

    with torch.no_grad():
        for it in items:
            ids, P = encode(tok, it, max_len)
            x, tgt, _ = collate([(ids, P)], pad, device)
            mask = tgt != -100
            if not bool(mask.any()):
                continue
            tg_ans = tgt[mask]
            n_ans = int(len(tg_ans))
            n_tok_total += n_ans

            # Determine in_think vs post_think per supervised position
            ans_pos = mask[0].nonzero(as_tuple=False).squeeze(-1).tolist()
            in_think_flags = []
            currently_thinking = (it.get("mode", "think") == "think")
            seen_end = False
            for pos in ans_pos:
                if currently_thinking and not seen_end:
                    in_think_flags.append(True)
                    if think_end_id is not None and ids[pos] == think_end_id:
                        seen_end = True
                else:
                    in_think_flags.append(False)

            kw, anchor, m0 = lm.stem(x)
            ms = lm.passes(kw, anchor, m0, t_max)

            ces = []
            preds = []
            ent0 = None
            for p_ in range(t_max):
                normed, _ = lm.coda(kw, ms[p_], lora=(p_ > 0))
                h_ans = normed[mask]
                ce_chunks, pred_chunks, ent_chunks = [], [], []
                for i in range(0, n_ans, CHUNK):
                    lg = lm.backbone.lm_head(h_ans[i:i + CHUNK]).float()
                    ce_chunks.append(F.cross_entropy(lg, tg_ans[i:i + CHUNK], reduction="none").cpu())
                    pred_chunks.append(lg.argmax(-1).cpu())
                    if p_ == 0:
                        probs0 = lg.softmax(-1)
                        ent_chunks.append(-(probs0 * (probs0.clamp_min(1e-12).log())).sum(-1).cpu())
                ce_v = torch.cat(ce_chunks)
                ce_sums[p_] += float(ce_v.sum().item())
                ces.append(ce_v)
                preds.append(torch.cat(pred_chunks))
                if p_ == 0:
                    ent0 = torch.cat(ent_chunks)

            # Evaluate HaltingHead AUROC against primary eps_list[0]
            eps0 = eps_list[0]
            if lm.halt is not None and t_max >= 3:
                for p_ in range(1, t_max - 1):
                    pi = min(p_ - 1, cfg.slots - 1)
                    hp_t = torch.sigmoid(lm.halt(ms[p_], ms[p_ - 1], pi)[mask]).float().cpu()
                    all_halt_cols[p_ - 1].append(hp_t)
                    y_exit = ((preds[p_] == preds[-1]) & (ces[p_] <= ces[-1] + eps0)).int().tolist()
                    halt_scores[p_ + 1].extend(hp_t.tolist())
                    halt_labels[p_ + 1].extend(y_exit)

            # Per-token relative hidden-state shift between Pass-0 (m0) and final pass (ms[-1])
            mf_ans = ms[-1][mask].float()
            rs_t = ((mf_ans - m0[mask].float()).norm(dim=-1) / mf_ans.norm(dim=-1).clamp_min(1e-6)).cpu()
            all_rel_shifts.append(rs_t)

            # Evaluate Pass-0 SkipGateHead AUROC & Pareto (with coda_lora=True fast-path!)
            if lm.skip is not None:
                sp_t = torch.sigmoid(lm.skip(m0, anchor)[mask]).float().cpu()
                norm0c, _ = lm.coda(kw, m0, lora=True)
                h0c = norm0c[mask]
                c0c_parts, p0c_parts = [], []
                for i in range(0, n_ans, CHUNK):
                    lg0c = lm.backbone.lm_head(h0c[i:i + CHUNK]).float()
                    c0c_parts.append(F.cross_entropy(lg0c, tg_ans[i:i + CHUNK], reduction="none").cpu())
                    p0c_parts.append(lg0c.argmax(-1).cpu())
                ce0c = torch.cat(c0c_parts)
                pr0c = torch.cat(p0c_parts)
                logit_ok = (pr0c == preds[-1]) & (ce0c <= ces[-1] + eps0)
                all_logit_settled.append(logit_ok)
                y_skip = logit_ok.int().tolist()
                skip_scores.extend(sp_t.tolist())
                skip_labels.extend(y_skip)
                if skip_max_rel_shift > 0.0:
                    y_safe = (logit_ok & (rs_t <= skip_max_rel_shift)).int().tolist()
                    skip_labels_safe.extend(y_safe)
                skip_ce_t1c.append(ce0c)
                for p_ in range(t_max):
                    all_ce_cols[p_].append(ces[p_])

            dom = it.get("domain", "unknown")
            for eps in eps_list:
                # Settled at pass p_ (0-indexed -> T* = p_+1) iff pred matches final AND ce <= final + eps
                settled_mat = torch.stack([
                    (preds[p_] == preds[-1]) & (ces[p_] <= ces[-1] + eps)
                    for p_ in range(t_max)
                ])  # (t_max, n_ans)
                # First settled index in 0..t_max-1 (always True at last row t_max-1)
                first_y = settled_mat.float().argmax(dim=0).tolist()
                ent_list = ent0.tolist()
                for y, ith, e0 in zip(first_y, in_think_flags, ent_list):
                    strata_counts[eps]["all"][y] += 1
                    strata_counts[eps][f"domain:{dom}"][y] += 1
                    strata_counts[eps]["in_think" if ith else "post_think"][y] += 1
                    strata_counts[eps]["high_entropy" if e0 >= 1.0 else "low_entropy"][y] += 1
                    if y >= 1 and t_max >= 3:
                        loop_only_counts[eps]["all"][y - 1] += 1
                        loop_only_counts[eps]["high_entropy" if e0 >= 1.0 else "low_entropy"][y - 1] += 1

    def _qstats(t: torch.Tensor) -> dict:
        if t.numel() == 0:
            return {}
        qs = torch.quantile(t.float(), torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90])).tolist()
        return {
            "n": int(t.numel()),
            "mean": round(float(t.float().mean().item()), 5),
            "p10": round(qs[0], 5), "p25": round(qs[1], 5), "p50": round(qs[2], 5),
            "p75": round(qs[3], 5), "p90": round(qs[4], 5),
        }

    rs_all = torch.cat(all_rel_shifts) if all_rel_shifts else torch.empty(0)
    rel_shift_summary = {"all": _qstats(rs_all)}
    if all_logit_settled:
        ls_mask = torch.cat(all_logit_settled)
        rel_shift_summary["logit_settled"] = _qstats(rs_all[ls_mask])
        rel_shift_summary["logit_unsettled"] = _qstats(rs_all[~ls_mask])

    skip_pareto = []
    skip_auroc = _auroc(skip_scores, skip_labels) if skip_scores else None
    skip_auroc_safe = _auroc(skip_scores, skip_labels_safe) if skip_labels_safe else None
    if skip_scores and skip_ce_t1c:
        sp_all = torch.tensor(skip_scores, dtype=torch.float32)
        ce_t1c_all = torch.cat(skip_ce_t1c)
        ce_mat = torch.stack([ce_t1c_all] + [torch.cat(all_ce_cols[p_]) for p_ in range(1, t_max)], dim=0)
        halt_mat = (
            torch.stack([torch.cat(c) for c in all_halt_cols], dim=0)
            if (all_halt_cols and all_halt_cols[0]) else None
        )
        ce_tmax = float(ce_mat[-1].mean().item())
        for hthr in (0.98, 0.95):
            for sthr in (1.01, 0.995, 0.99, 0.98, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60):
                chosen = torch.full((len(sp_all),), t_max - 1, dtype=torch.long)
                if halt_mat is not None:
                    for p_idx in range(halt_mat.shape[0] - 1, -1, -1):
                        chosen = torch.where(halt_mat[p_idx] >= hthr, torch.full_like(chosen, p_idx + 1), chosen)
                skipped = sp_all >= sthr
                chosen = torch.where(skipped, torch.zeros_like(chosen), chosen)
                ce_sel = float(ce_mat.gather(0, chosen.unsqueeze(0)).squeeze(0).mean().item())
                sk_rs = float(rs_all[skipped].mean().item()) if bool(skipped.any()) else 0.0
                skip_pareto.append({
                    "halt_thr": hthr,
                    "skip_thr": "off" if sthr > 1.0 else sthr,
                    "t1_skip_rate": round(float(skipped.float().mean().item()), 4),
                    "mean_T": round(float((chosen + 1).float().mean().item()), 3),
                    "ce": round(ce_sel, 5),
                    "delta_vs_Tmax": round(ce_sel - ce_tmax, 5),
                    "skipped_rel_shift": round(sk_rs, 5),
                })

    report = {
        "model": model_dir,
        "adapter": adapter_path,
        "n_traces": len(items),
        "n_tokens": n_tok_total,
        "t_max": t_max,
        "ce_by_T": {f"T{p+1}": round(ce_sums[p] / max(1, n_tok_total), 5) for p in range(t_max)},
        "halt_auroc_by_T": {
            f"T{t}": round(a, 4) if a is not None else None
            for t, a in ((t, _auroc(halt_scores[t], halt_labels[t])) for t in sorted(halt_scores))
        },
        "skip_gate_auroc": round(skip_auroc, 4) if skip_auroc is not None else None,
        **({"skip_gate_auroc_state_safe": round(skip_auroc_safe, 4),
            "skip_max_rel_shift": skip_max_rel_shift} if skip_auroc_safe is not None else {}),
        "rel_shift_summary": rel_shift_summary,
        "skip_pareto": skip_pareto,
        "by_eps": {},
    }
    for eps in eps_list:
        ek = f"eps={eps}"
        report["by_eps"][ek] = {
            "all_tokens_T1_to_Tmax": {
                k: fit_settling_models(v, offset=1) for k, v in sorted(strata_counts[eps].items())
            },
            "looped_only_T2_to_Tmax": {
                k: fit_settling_models(v, offset=2) for k, v in sorted(loop_only_counts[eps].items())
            } if t_max >= 3 else {},
        }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--val-traces", type=int, default=80)
    ap.add_argument("--t-max", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--eps", default="0.05,0.02,0.10", help="comma-separated CE tolerances (nats)")
    ap.add_argument("--skip-max-rel-shift", type=float, default=0.0, help="optional state-drift threshold for state-safe SkipGate AUROC")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    eps_list = [float(x) for x in a.eps.split(",")]
    rep = evaluate_traces(a.model, a.adapter, a.traces, a.val_traces, a.t_max, a.max_len, eps_list, a.device,
                          skip_max_rel_shift=a.skip_max_rel_shift)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"CE by T: {rep['ce_by_T']}", flush=True)
    if rep.get("rel_shift_summary"):
        print(f"RelShift summary: {rep['rel_shift_summary']}", flush=True)
    if rep["halt_auroc_by_T"]:
        print(f"HaltingHead AUROC: {rep['halt_auroc_by_T']}", flush=True)
    if rep.get("skip_gate_auroc") is not None:
        safe_s = (f" | state_safe(rs<={rep['skip_max_rel_shift']})={rep['skip_gate_auroc_state_safe']}"
                  if "skip_gate_auroc_state_safe" in rep else "")
        print(f"SkipGateHead AUROC: {rep['skip_gate_auroc']}{safe_s}", flush=True)
        for row in rep.get("skip_pareto", []):
            if row["halt_thr"] == 0.98:
                print(
                    f"  [pareto h=0.98 skip={str(row['skip_thr']):>4s}] skip={100*row['t1_skip_rate']:5.1f}% "
                    f"mean_T={row['mean_T']:.3f} ce={row['ce']:.5f} (dTmax={row['delta_vs_Tmax']:+.5f}, "
                    f"sk_rs={row.get('skipped_rel_shift', 0.0):.4f})",
                    flush=True,
                )
    primary = rep["by_eps"][f"eps={eps_list[0]}"]["all_tokens_T1_to_Tmax"]
    for name in ("all", "in_think", "post_think", "high_entropy", "low_entropy"):
        if name in primary:
            s = primary[name]
            print(
                f"  [{name:12s}] n={s['n']:6d} mean_T={s['emp_mean_T']:.3f} disp={s['dispersion_Y']:.3f} "
                f"pmf={s['emp_pmf']} haz={s['emp_hazards']} best_BIC={s['best_by_bic']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
