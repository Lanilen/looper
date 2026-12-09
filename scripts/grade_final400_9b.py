#!/usr/bin/env python3
"""Grade 9B llama-pantheon-eval outputs on the exact 0.8B Final-400 (100x4) reserved suite.

Uses the exact bicameral reserved slices & graders (read-only import from /srv/work/src/bicameral):
  - math500 : MATH-500 [0:100]
  - gsm8k   : GSM8K test [0:100]
  - bbh     : BBH tracking_shuffled_objects [64:164]
  - mbpp    : MBPP+ [104:204]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/srv/work/src/bicameral")
from bicameral.eval_final_2x2_32k import CUTOFFS, SUITES, _load_reserved_suites  # noqa: E402
from bicameral.eval_vanilla_08b_baseline import _grade_item  # noqa: E402


def grade_arm(out_dir: Path, prefix: str, suites_data: dict[str, list], max_new: int = 32768) -> dict:
    suite_results: dict[str, dict] = {}
    for sname in SUITES:
        p = out_dir / f"{prefix}_{sname}_32k.jsonl"
        if not p.exists():
            continue
        by_idx: dict[int, dict] = {}
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                idx = int(r["idx"]) if "idx" in r else int(str(r["id"]).split(":")[-1])
                by_idx[idx] = r
        items = suites_data[sname]
        recs = []
        for idx, it in enumerate(items):
            if idx not in by_idx:
                continue
            r = by_idx[idx]
            txt = r["text"]
            n_tok = int(r["n_tokens"])
            fwd = int(r.get("total_fwd", n_tok))
            closed = int("</think>" in txt)
            strict_ok = int(_grade_item(sname, txt, it, require_think_close=True))
            ext_ok = int(_grade_item(sname, txt, it, require_think_close=False))
            finished = int(r.get("finish_reason") == "stop")
            by_cut = {
                str(c): {
                    "ok": int(strict_ok and n_tok <= c),
                    "closed": int(closed and n_tok <= c),
                }
                for c in CUTOFFS
                if c <= max_new
            }
            recs.append({
                "idx": idx,
                "id": it.id,
                "ok": strict_ok,
                "ext_ok": ext_ok,
                "finished": finished,
                "closed": closed,
                "delphi": int(bool(r.get("closed_by_delphi", False))),
                "n_tok": n_tok,
                "fwd": fwd,
                "rw": int(r.get("n_rewinds", 0)),
                "avg_p": float(r.get("avg_passes", 1.0)),
                "t1_skips": int(r.get("t1_skips", 0)),
                "elapsed_s": float(r.get("elapsed_ms", 0.0)) / 1000.0,
                "by_cut": by_cut,
            })
        n = len(recs)
        if n == 0:
            continue
        tot_tok = sum(x["n_tok"] for x in recs)
        tot_fwd = sum(x["fwd"] for x in recs)
        tot_s = sum(x["elapsed_s"] for x in recs)
        fin = [x for x in recs if x["finished"]]
        delp = [x for x in recs if x["delphi"]]
        cuts = {
            str(c): {
                "acc": round(sum(x["by_cut"][str(c)]["ok"] for x in recs) / n, 4),
                "closed": round(sum(x["by_cut"][str(c)]["closed"] for x in recs) / n, 4),
            }
            for c in CUTOFFS
            if c <= max_new
        }
        buckets = {}
        for label, lo, hi, cut_only in (
            ("0-2K", 0, 2048, False),
            ("2K-4K", 2048, 4096, False),
            ("4K-8K", 4096, 8192, False),
            ("8K-16K", 8192, 16384, False),
            ("16K-32K", 16384, 32768, False),
            ("32K_cut", 32768, 10**9, True),
        ):
            if cut_only:
                grp = [x for x in recs if not x["finished"]]
            else:
                grp = [x for x in recs if x["finished"] and lo < x["n_tok"] <= hi]
            buckets[label] = {"ok": sum(x["ok"] for x in grp), "n": len(grp)}
        suite_results[sname] = {
            "n": n,
            "ok": sum(x["ok"] for x in recs),
            "acc": round(sum(x["ok"] for x in recs) / n, 4),
            "ext_ok": sum(x["ext_ok"] for x in recs),
            "fin_n": len(fin),
            "fin_ok": sum(x["ok"] for x in fin),
            "cuts_n": n - len(fin),
            "closed_n": sum(x["closed"] for x in recs),
            "delphi_n": len(delp),
            "delphi_ok": sum(x["ok"] for x in delp),
            "tok_mean": round(tot_tok / n, 1),
            "tok_median": round(float(statistics.median(x["n_tok"] for x in recs)), 1),
            "tok_max": max(x["n_tok"] for x in recs),
            "avg_passes": round(sum(x["avg_p"] * x["fwd"] for x in recs) / max(tot_fwd, 1), 3),
            "skip_pct": round(100.0 * sum(x["t1_skips"] for x in recs) / max(tot_fwd, 1), 1),
            "rewinds_tot": sum(x["rw"] for x in recs),
            "tok_s": round(tot_fwd / max(tot_s, 1e-6), 1),
            "wall_m": round(tot_s / 60.0, 1),
            "by_cutoff": cuts,
            "by_bucket": buckets,
        }
    return suite_results


def print_table(label: str, res: dict[str, dict]) -> None:
    print(f"\n=== {label} ===")
    hdr = f"{'Suite':<8} {'n':>4} {'Acc':>11} {'FinOK':>9} {'Cut':>4} {'Delphi':>9} {'TokMean':>8} {'TokMed':>7} {'AvgP':>5} {'Skip%':>6} {'RW':>4} {'tok/s':>6} {'Min':>6}"
    print(hdr)
    print("-" * len(hdr))
    for s in SUITES:
        if s not in res:
            continue
        r = res[s]
        acc_s = f"{r['ok']}/{r['n']} ({r['acc']*100:.1f}%)"
        fin_s = f"{r['fin_ok']}/{r['fin_n']}"
        del_s = f"{r['delphi_ok']}/{r['delphi_n']}" if r["delphi_n"] else "-"
        print(
            f"{s:<8} {r['n']:>4} {acc_s:>11} {fin_s:>9} {r['cuts_n']:>4} {del_s:>9} "
            f"{r['tok_mean']:>8.1f} {r['tok_median']:>7.1f} {r['avg_passes']:>5.2f} {r['skip_pct']:>5.1f}% "
            f"{r['rewinds_tot']:>4} {r['tok_s']:>6.1f} {r['wall_m']:>6.1f}"
        )
    if len(res) == 4:
        tot_ok = sum(r["ok"] for r in res.values())
        tot_n = sum(r["n"] for r in res.values())
        macro = sum(r["acc"] for r in res.values()) / 4.0
        tot_cut = sum(r["cuts_n"] for r in res.values())
        tot_m = sum(r["wall_m"] for r in res.values())
        mean_tok = sum(r["tok_mean"] for r in res.values()) / 4.0
        print("-" * len(hdr))
        print(f"{'MACRO':<8} {tot_n:>4} {f'{tot_ok}/{tot_n} ({macro*100:.1f}%)':>11} {'':>9} {tot_cut:>4} {'':>9} {mean_tok:>8.1f} {'':>7} {'':>5} {'':>6} {'':>4} {'':>6} {tot_m:>6.1f}")
        print("\nBy cutoff (Macro Acc / Closed):")
        for c in ("2048", "4096", "8192", "16384", "32768"):
            ma = sum(r["by_cutoff"][c]["acc"] for r in res.values()) / 4.0
            mc = sum(r["by_cutoff"][c]["closed"] for r in res.values()) / 4.0
            print(f"  <={int(c):5d}: acc={ma*100:5.1f}%  closed={mc*100:5.1f}%")
        print("\nMarginal correctness by finished-length bucket (all 400):")
        for b in ("0-2K", "2K-4K", "4K-8K", "8K-16K", "16K-32K", "32K_cut"):
            bok = sum(r["by_bucket"][b]["ok"] for r in res.values())
            bn = sum(r["by_bucket"][b]["n"] for r in res.values())
            pct = f"{100.0 * bok / bn:5.1f}%" if bn else "    -"
            per_s = "  ".join(f"{s}:{res[s]['by_bucket'][b]['ok']}/{res[s]['by_bucket'][b]['n']}" for s in SUITES)
            print(f"  {b:<8}: {bok:3d}/{bn:<3d} ({pct})  |  {per_s}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Directory containing {base,fullkit}_{suite}_32k.jsonl")
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON report")
    a = ap.parse_args()

    out_dir = Path(a.dir)
    suites_data = _load_reserved_suites(limit=100)
    report = {}
    for prefix, label in (
        ("base", "9B Baseline (HF Recommended Thinking, Q4_K_XL)"),
        ("fullkit", "9B Full-Kit v2 (Loop v2 + Pantheon v2 + Delphi, temp=0 pp=0, Q4_K_XL)"),
        ("fullkit_v21", "9B Full-Kit v2.1 (Loop v2 + Pantheon v2.1 + code-splice-only + rw-temp, Q4_K_XL)"),
    ):
        r = grade_arm(out_dir, prefix, suites_data)
        if r:
            report[prefix] = r
            print_table(label, r)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
