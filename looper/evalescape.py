"""Analyze per-pass escape points, step-norm distributions, oracle settling depth, and simulated step-norm early
exits (with optional extrapolation past t_max) on direct-answer benchmarks.

  python -m looper.evalescape --model DIR --adapter A.safetensors [--adapter B.safetensors ...]
      --source v2:test+rg_chain:test --n 200 --max-depth 6 --out OUT.json
"""
import argparse, json, statistics as st
from collections import defaultdict

import torch
import torch.nn.functional as F

from looper import bench
from looper.model import LoopConfig, LoopedQwen35
from looper.train import collate, encode


def _quantiles(t: torch.Tensor):
    f = t.float().flatten()
    if f.numel() == 0:
        return {}
    return {
        "p10": round(float(f.quantile(0.10)), 4),
        "p25": round(float(f.quantile(0.25)), 4),
        "median": round(float(f.quantile(0.50)), 4),
        "mean": round(float(f.mean()), 4),
        "p75": round(float(f.quantile(0.75)), 4),
        "p90": round(float(f.quantile(0.90)), 4),
        "p99": round(float(f.quantile(0.99)), 4),
        "max": round(float(f.max()), 4),
    }


@torch.no_grad()
def analyze_adapter(lm, tok, items, dev, max_depth=6, batch=16, max_len=1024):
    lm.eval()
    pad = tok.pad_token_id or 0
    T_train = lm.cfg.t_max
    T_run = max(T_train, max_depth)

    # Collect per-item answer-position step norms and per-pass predictions/CEs
    # Run passes once with rem_as=T_train (the realistic early-exit setting where total T isn't known ahead of time!)
    # and also record exact fixed-T predictions for T=1..T_train for comparison.
    all_steps_ans = [[] for _ in range(T_run - 1)]     # step p+2 (index p = 0..T_run-2): ||m_{p+1} - m_p|| / ||m_{p+1}||
    all_steps_all = [[] for _ in range(T_run - 1)]     # all non-pad positions
    all_halt_ans = [[] for _ in range(T_run - 1)] if lm.halt is not None else None
    item_rows = []

    for b0 in range(0, len(items), batch):
        chunk = items[b0:b0 + batch]
        x, tgt, _ = collate([encode(tok, it, max_len) for it in chunk], pad, dev)
        ans_mask = tgt != -100
        nonpad = x != pad
        kw, anchor, m0 = lm.stem(x)

        # Single trajectory up to T_run using rem_as=T_train (when use_rem=False, rem_as has no effect!)
        ms = lm.passes(kw, anchor, m0, T_run, rem_as=T_train)

        # Step norms & optional learned halt probabilities at each pass transition p = 1..T_run-1 (pass count = p+1)
        step_tensors = []
        halt_tensors = []
        for p in range(1, T_run):
            sn = (ms[p].float() - ms[p - 1].float()).norm(dim=-1) / ms[p].float().norm(dim=-1).clamp_min(1e-6)
            step_tensors.append(sn)
            all_steps_ans[p - 1].append(sn[ans_mask].cpu())
            all_steps_all[p - 1].append(sn[nonpad].cpu())
            if lm.halt is not None:
                hp = torch.sigmoid(lm.halt(ms[p], ms[p - 1], min(p - 1, lm.cfg.slots - 1)))
                halt_tensors.append(hp)
                all_halt_ans[p - 1].append(hp[ans_mask].cpu())
        steps_stack = torch.stack(step_tensors, dim=0)   # (T_run-1, B, L)
        halt_stack = torch.stack(halt_tensors, dim=0) if lm.halt is not None else None

        # Per-pass logits/CE/exact on answer tokens along this trajectory (p=0 = stock T=1, p>=1 = coda lora on)
        pass_exact = []   # list of (B,) bool
        pass_pred = []    # list of list[list[int]]
        pass_ce = []      # list of (B,) float
        for p in range(T_run):
            normed, _ = lm.coda(kw, ms[p], lora=(p > 0))
            lg = lm.base.lm_head(normed[ans_mask]).float()
            ce_tok = F.cross_entropy(lg, tgt[ans_mask], reduction="none")
            pred_tok = lg.argmax(-1)
            right_mat = torch.ones_like(ans_mask)
            right_mat[ans_mask] = pred_tok == tgt[ans_mask]
            pass_exact.append(right_mat.all(-1).cpu().tolist())
            # split per item
            ce_items, pr_items = [], []
            off = 0
            for b in range(len(chunk)):
                cnt = int(ans_mask[b].sum().item())
                ce_items.append(float(ce_tok[off:off + cnt].mean().item()) if cnt else 0.0)
                pr_items.append(pred_tok[off:off + cnt].cpu().tolist())
                off += cnt
            pass_ce.append(ce_items)
            pass_pred.append(pr_items)

        # Per-item step norms (max across the item's answer tokens) & halt probs (min across answer tokens = most cautious)
        for b, it in enumerate(chunk):
            am = ans_mask[b]
            item_sn = [round(float(steps_stack[p, b, am].max().item()), 5) for p in range(T_run - 1)]
            item_sn_mean = [round(float(steps_stack[p, b, am].mean().item()), 5) for p in range(T_run - 1)]
            item_hp = ([round(float(halt_stack[p, b, am].min().item()), 5) for p in range(T_run - 1)]
                       if halt_stack is not None else None)
            # Oracle settle pass (1..T_train): earliest pass p where prediction equals T_train prediction & never changes after
            ref_pred = pass_pred[T_train - 1][b]
            settle = T_train
            for p in range(T_train - 1, -1, -1):
                if pass_pred[p][b] == ref_pred:
                    settle = p + 1
                else:
                    break
            # First pass that gets it right (if any in 1..T_train)
            first_ok = next((p + 1 for p in range(T_train) if pass_exact[p][b]), None)
            item_rows.append({
                "task": it["task"],
                "level": it["level"],
                "exact": [pass_exact[p][b] for p in range(T_run)],
                "ce": [round(pass_ce[p][b], 4) for p in range(T_run)],
                "step_max": item_sn,
                "step_mean": item_sn_mean,
                "halt_min": item_hp,
                "oracle_settle": settle,
                "first_ok": first_ok,
            })

    # Summaries
    out = {
        "t_train": T_train,
        "max_depth": T_run,
        "n_items": len(item_rows),
        "step_norms_ans": {f"p{p+2}": _quantiles(torch.cat(all_steps_ans[p])) for p in range(T_run - 1)},
        "step_norms_all": {f"p{p+2}": _quantiles(torch.cat(all_steps_all[p])) for p in range(T_run - 1)},
        "trajectory_acc": {f"T{p+1}": round(sum(r["exact"][p] for r in item_rows) / len(item_rows), 4) for p in range(T_run)},
        "trajectory_ce": {f"T{p+1}": round(st.mean(r["ce"][p] for r in item_rows), 4) for p in range(T_run)},
    }

    # Oracle settle distribution (in 1..T_train)
    settles = [r["oracle_settle"] for r in item_rows]
    hist_settle = {p: settles.count(p) for p in range(1, T_train + 1)}
    out["oracle_settle_to_Tmax"] = {
        "median": st.median(settles),
        "mean": round(st.mean(settles), 3),
        "max": max(settles),
        "hist": hist_settle,
    }
    first_oks = [r["first_ok"] for r in item_rows if r["first_ok"] is not None]
    out["oracle_first_correct"] = {
        "n_solved_any": len(first_oks),
        "median": st.median(first_oks) if first_oks else None,
        "mean": round(st.mean(first_oks), 3) if first_oks else None,
        "max": max(first_oks) if first_oks else None,
        "hist": {p: first_oks.count(p) for p in range(1, T_train + 1)},
    }

    # Transitions between passes (flips gained / lost)
    flips = {}
    for p in range(1, T_run):
        gained = sum((not r["exact"][p - 1]) and r["exact"][p] for r in item_rows)
        lost = sum(r["exact"][p - 1] and (not r["exact"][p]) for r in item_rows)
        flips[f"T{p}->T{p+1}"] = {"gained": gained, "lost": lost, "net": gained - lost}
    out["flips"] = flips

    # Simulated step-norm early exit sweep over tau, both capped at T_train (4) and T_run (6)
    taus = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30]
    for cap_name, cap in ((f"cap_T{T_train}", T_train), (f"cap_T{T_run}", T_run)):
        sweep = {}
        for tau in taus:
            exits, oks, ces = [], [], []
            by_level = defaultdict(list)
            for r in item_rows:
                # first pass p in 2..cap where step_max[p-2] < tau, else cap
                ex = cap
                for p in range(2, cap + 1):
                    if r["step_max"][p - 2] < tau:
                        ex = p
                        break
                exits.append(ex)
                oks.append(r["exact"][ex - 1])
                ces.append(r["ce"][ex - 1])
                if r["task"] == "chain_sum":
                    by_level[r["level"]].append(ex)
            sweep[str(tau)] = {
                "acc": round(sum(oks) / len(oks), 4),
                "ce": round(st.mean(ces), 4),
                "exit_median": st.median(exits),
                "exit_mean": round(st.mean(exits), 3),
                "exit_p90": sorted(exits)[int(0.9 * (len(exits) - 1))],
                "exit_max": max(exits),
                "hist": {p: exits.count(p) for p in range(2, cap + 1)},
                "chain_sum_mean_by_terms": {lv: round(st.mean(v), 2) for lv, v in sorted(by_level.items())},
            }
        out[f"exit_sweep_{cap_name}"] = sweep

    if lm.halt is not None:
        out["halt_probs_ans"] = {f"p{p+2}": _quantiles(torch.cat(all_halt_ans[p])) for p in range(T_run - 1)}
        # AUROC of p_exit(p=2) predicting oracle_settle <= 2
        pos = [r["halt_min"][0] for r in item_rows if r["oracle_settle"] <= 2]
        neg = [r["halt_min"][0] for r in item_rows if r["oracle_settle"] > 2]
        if pos and neg:
            wins = sum((1.0 if a > b else (0.5 if a == b else 0.0)) for a in pos for b in neg)
            out["halt_p2_auroc"] = round(wins / (len(pos) * len(neg)), 4)
        thrs = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
        hsweep = {}
        for thr in thrs:
            exits, oks, ces = [], [], []
            by_level = defaultdict(list)
            for r in item_rows:
                ex = T_train
                for p in range(2, T_train + 1):
                    if r["halt_min"][p - 2] >= thr:
                        ex = p
                        break
                exits.append(ex)
                oks.append(r["exact"][ex - 1])
                ces.append(r["ce"][ex - 1])
                if r["task"] == "chain_sum":
                    by_level[r["level"]].append(ex)
            hsweep[str(thr)] = {
                "acc": round(sum(oks) / len(oks), 4),
                "ce": round(st.mean(ces), 4),
                "exit_median": st.median(exits),
                "exit_mean": round(st.mean(exits), 3),
                "exit_p90": sorted(exits)[int(0.9 * (len(exits) - 1))],
                "exit_max": max(exits),
                "hist": {p: exits.count(p) for p in range(2, T_train + 1)},
                "chain_sum_mean_by_terms": {lv: round(st.mean(v), 2) for lv, v in sorted(by_level.items())},
            }
        out[f"halt_sweep_cap_T{T_train}"] = hsweep
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", required=True)
    ap.add_argument("--source", default="v2:test+rg_chain:test")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    a = ap.parse_args()
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model)
    items = []
    for src in a.source.split("+"):
        items += bench.load(src, a.n if src.startswith(("rg", "v2")) else 0)
    results = {}
    for ad in a.adapter:
        cfg = LoopConfig.from_dict(json.load(open(ad.rsplit(".", 1)[0] + ".json")))
        base = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
        lm = LoopedQwen35(base, cfg).to(a.device)
        lm.load(ad)
        res = analyze_adapter(lm, tok, items, a.device, max_depth=a.max_depth)
        results[ad] = res
        print(f"=== {ad} ===")
        print("  trajectory_acc:", res["trajectory_acc"])
        print("  trajectory_ce: ", res["trajectory_ce"])
        print("  flips:         ", res["flips"])
        print("  oracle_settle: ", res["oracle_settle_to_Tmax"])
        print("  first_correct: ", res["oracle_first_correct"])
        print("  step_norms_ans (answer tokens):")
        for k, q in res["step_norms_ans"].items():
            print(f"    {k}: {q}")
        print(f"  exit_sweep (cap T={cfg.t_max}):")
        for tau, s in res[f"exit_sweep_cap_T{cfg.t_max}"].items():
            print(f"    tau={tau:>4s}: acc={s['acc']:.3f} ce={s['ce']:.3f} | exit med={s['exit_median']} mean={s['exit_mean']:.2f} p90={s['exit_p90']} max={s['exit_max']} hist={s['hist']}")
        if f"halt_sweep_cap_T{cfg.t_max}" in res:
            print(f"  halt_probs_ans (p2 AUROC={res.get('halt_p2_auroc')}):")
            for k, q in res["halt_probs_ans"].items():
                print(f"    {k}: {q}")
            print(f"  halt_sweep (learned HaltingHead, cap T={cfg.t_max}):")
            for thr, s in res[f"halt_sweep_cap_T{cfg.t_max}"].items():
                print(f"    thr={thr:>4s}: acc={s['acc']:.3f} ce={s['ce']:.3f} | exit med={s['exit_median']} mean={s['exit_mean']:.2f} p90={s['exit_p90']} max={s['exit_max']} hist={s['hist']} | cs_by_terms={s['chain_sum_mean_by_terms']}")
        del lm, base
        torch.cuda.empty_cache()
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
