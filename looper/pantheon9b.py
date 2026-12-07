"""9B Pantheon v2 (Olympus + 12-Expert Dodekatheon + Delphi) harvest, train, and eval driver.

Uses `pantheon` (`LooperBackend` with `shared_gdn=True`, adaptive per-domain harvest caps,
class-balanced learned rewind depth, Delphi convergence oracle with unclosed negatives,
and `artemis`/`hephaestus` Delphi-only 0-rewind defaults) directly on 9B `looper` adapters.

Subcommands:
  harvest  Sharded, resumable per-domain internal-state trace harvesting across all 12 domains.
  train    Train Olympus + 12 residual specialists + prompt router + Delphi + verify round-trip.
  eval     Closed-loop 9B PantheonKit benchmark evaluation (with item-level resumability).
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch

_PANTHEON_DIR = Path.home() / "src" / "pantheon"
if _PANTHEON_DIR.is_dir() and str(_PANTHEON_DIR) not in sys.path:
    sys.path.insert(0, str(_PANTHEON_DIR))

from looper.backbones import load_base_model
from looper.model import LoopConfig, LoopedQwen35


DEEP_GODS = {"apollo", "artemis", "hephaestus", "athena"}


def load_9b_model(model_dir: str, adapter_path: str, device: str = "cuda"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    base = load_base_model(model_dir, dtype=torch.bfloat16).to(device).eval()
    cfg_path = adapter_path.rsplit(".", 1)[0] + ".json"
    cfg = LoopConfig.from_dict(json.load(open(cfg_path)))
    lm = LoopedQwen35(base, cfg).to(device).eval()
    lm.load(adapter_path)
    return lm, tok


def load_pool_by_domain(pool_path: str | Path) -> dict[str, list[dict]]:
    by_dom: dict[str, list[dict]] = collections.defaultdict(list)
    with open(pool_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            by_dom[d["domain"]].append(d)
    return dict(by_dom)


def summarize_domain(traces: list[dict]) -> dict:
    closed_lens = sorted(
        int(t["think_close_idx"])
        for t in traces
        if t.get("think_close_idx") is not None and int(t["think_close_idx"]) >= 12
    )
    depth_counts = collections.Counter(d for t in traces for _, d in t.get("depth_targets", ()))
    stalls = sum(1 for t in traces if t.get("finish") == "stall")
    p50 = closed_lens[len(closed_lens) // 2] if closed_lens else None
    p90 = closed_lens[int(0.9 * (len(closed_lens) - 1))] if closed_lens else None
    caps = [int(t.get("used_cap", 0)) for t in traces]
    return {
        "n": len(traces),
        "closed": len(closed_lens),
        "stalls": stalls,
        "p50_think": p50,
        "p90_think": p90,
        "final_cap": caps[-1] if caps else None,
        "strict_events": sum(len(t.get("strict_bt_tok_indices", ())) for t in traces),
        "all_bt_events": sum(len(t.get("bt_tok_indices", ())) for t in traces),
        "depth_dist": {str(k): int(depth_counts.get(k, 0)) for k in (0, 1, 2)},
        "mean_T": round(sum(float(t.get("mean_T", 1.0)) for t in traces) / max(1, len(traces)), 3),
        "t1_skip_rate": round(
            sum(float(t.get("t1_skip_rate", 0.0)) for t in traces) / max(1, len(traces)), 4
        ),
    }


def balanced_shard_spec(spec: tuple[tuple[str, str, str], ...], shard_idx: int, num_shards: int):
    """Distribute deep and fast domains evenly across shards so dual-GPU harvests finish together."""
    if num_shards <= 1:
        return list(spec)
    deep = [x for x in spec if x[0] in DEEP_GODS]
    fast = [x for x in spec if x[0] not in DEEP_GODS]
    ordered = deep + fast
    return [x for i, x in enumerate(ordered) if (i % num_shards) == shard_idx]


def cmd_harvest(a: argparse.Namespace) -> None:
    from pantheon import LooperBackend
    from pantheon.domains import DODEKATHEON_SPEC
    from pantheon.training import harvest_traces

    preempted = [False]

    def _on_sigterm(_sig, _frame):
        preempted[0] = True
        print("[PREEMPT] SIGTERM received; will finish current domain and exit cleanly.", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)

    feat_dir = Path(a.features_dir)
    feat_dir.mkdir(parents=True, exist_ok=True)
    pool = load_pool_by_domain(a.pool)

    if a.domains:
        wanted = {x.strip() for x in a.domains.split(",") if x.strip()}
        my_spec = [x for x in DODEKATHEON_SPEC if x[0] in wanted]
    else:
        my_spec = balanced_shard_spec(DODEKATHEON_SPEC, a.shard_idx, a.num_shards)
    pending = []
    for god, dom, _ in my_spec:
        fp = feat_dir / f"features_{god}_{dom}.pt"
        if not fp.exists():
            pending.append((god, dom, fp))

    print(
        f"[PANTHEON9B HARVEST] shard {a.shard_idx}/{a.num_shards}: "
        f"{len(my_spec)} assigned, {len(pending)} pending -> {feat_dir}",
        flush=True,
    )
    if not pending:
        print("All assigned domains already harvested.", flush=True)
        return

    lm, tok = load_9b_model(a.model, a.adapter, a.device)
    skip_think = a.skip_thr_think if a.skip_thr_think <= 1.0 else None
    skip_ans = a.skip_thr if a.skip_thr <= 1.0 else None
    backend = LooperBackend(
        lm,
        tok,
        T=a.T,
        halt_thr=a.halt_thr,
        omega=a.omega,
        skip_thr=skip_think,
        skip_thr_answer=skip_ans,
        device=a.device,
    )
    bkw = {
        "T": a.T,
        "halt_thr": a.halt_thr,
        "omega": a.omega,
        "skip_thr": skip_think,
        "skip_thr_answer": skip_ans,
    }

    t0 = time.time()
    for god, dom, fp in pending:
        if preempted[0]:
            sys.exit(143)
        t_dom = time.time()
        n_items = a.n_deep if god in DEEP_GODS else a.n_fast
        items = pool[dom][:n_items]
        print(
            f"[HARVEST START] {god} ({dom}): {len(items)} items "
            f"(adaptive cap [{a.min_cap}..{a.max_cap}], pilot={a.pilot_n})",
            flush=True,
        )
        traces = harvest_traces(
            backend,
            items,
            adaptive_cap=True,
            min_cap=a.min_cap,
            max_cap=a.max_cap,
            pilot_n=a.pilot_n,
            cap_multiplier=a.cap_mult,
            stall_ngram=32,
            stall_repeats=3,
            min_unit_tokens=a.min_unit_tokens,
            min_rewind_tokens=12,
            strict_pre_only_contradictions=True,
            backend_kwargs=bkw,
        )
        tmp_fp = fp.with_suffix(".pt.tmp")
        torch.save(traces, str(tmp_fp))
        os.replace(tmp_fp, fp)
        stats = summarize_domain(traces)
        stats["elapsed_s"] = round(time.time() - t_dom, 1)
        print(f"HARVEST_DOM[{god:10s}|{dom:16s}]: {json.dumps(stats)}", flush=True)
        del traces
        gc.collect()
        if a.device == "cuda":
            torch.cuda.empty_cache()

    print(
        f"HARVEST_SHARD_DONE shard={a.shard_idx}/{a.num_shards} elapsed_s={round(time.time() - t0, 1)}",
        flush=True,
    )


def cmd_train(a: argparse.Namespace) -> None:
    from pantheon.domains import DODEKATHEON_SPEC
    from pantheon.training import train_pantheon_bundle

    t0 = time.time()
    feat_dir = Path(a.features_dir)
    bundle_dir = Path(a.bundle_out)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    domain_traces: dict[str, list[dict]] = {}
    harvest_meta: dict[str, dict] = {}
    missing = []
    for god, dom, _ in DODEKATHEON_SPEC:
        fp = feat_dir / f"features_{god}_{dom}.pt"
        if not fp.exists():
            missing.append(str(fp))
            continue
        trs = torch.load(str(fp), map_location="cpu", weights_only=False)
        domain_traces[god] = trs
        harvest_meta[god] = {"domain": dom, **summarize_domain(trs)}
    if missing:
        raise SystemExit(f"Missing harvested domain files ({len(missing)}): {missing[:4]}")

    with open(bundle_dir / "harvest_summary.json", "w") as f:
        json.dump(harvest_meta, f, indent=2)

    print("=== Training 9B Native shared_gdn Pantheon v2 Bundle (Olympus + Dodekatheon + Delphi) ===", flush=True)
    summary = train_pantheon_bundle(
        domain_traces,
        bundle_dir,
        val_frac=a.val_frac,
        epochs_olympus=a.epochs_olympus,
        epochs_spec=a.epochs_spec,
        epochs_done=a.epochs_done,
        train_residual_scale=0.5,
        depth_loss_weight=a.depth_loss_weight,
        balance_depth_classes=True,
        include_unclosed_done=True,
        auto_calibrate=True,
        device=a.device,
    )
    summary["train_elapsed_s"] = round(time.time() - t0, 1)

    with open(bundle_dir / "pantheon_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if a.export_gguf:
        try:
            from pantheon.export_gguf import export_pantheon_gguf

            gguf_path = bundle_dir / "qwen35-9b-pantheon-v2.gguf"
            export_pantheon_gguf(bundle_dir, gguf_path, anchor_layer=11, monitor_layer=19, base_name="Qwen3.5-9B")
            summary["gguf_path"] = str(gguf_path)
            print(f"[EXPORT_GGUF] Wrote {gguf_path} ({gguf_path.stat().st_size / 1024:.1f} KiB)", flush=True)
        except Exception as e:
            print(f"[WARN] GGUF export skipped: {e}", flush=True)

    compact = {
        "strict_pre_auroc": summary["targets"]["strict_pre"]["pantheon_all"]["auroc"],
        "strict_pre_depth_acc": summary["targets"]["strict_pre"]["pantheon_all"].get("depth_acc"),
        "strict_pre_events": summary["targets"]["strict_pre"]["pantheon_all"]["events"],
        "strict_pre_tk_sc": [
            summary["targets"]["strict_pre"]["top_k"],
            summary["targets"]["strict_pre"]["residual_scale"],
        ],
        "onset_auroc": summary["targets"]["onset"]["pantheon_all"]["auroc"],
        "router_top1": summary["targets"]["strict_pre"]["router_top1"],
        "delphi_auroc": summary["delphi"].get("auroc"),
        "delphi_closed_unclosed": [
            summary["delphi"].get("train_closed"),
            summary["delphi"].get("train_unclosed_neg"),
        ],
        "train_elapsed_s": summary["train_elapsed_s"],
        "bundle_out": str(bundle_dir),
    }
    print(f"PANTHEON9B_TRAIN_DONE: {json.dumps(compact)}", flush=True)


def cmd_eval(a: argparse.Namespace) -> None:
    from eval.eval9b import grade_one_task, load_benchmark
    from pantheon import LooperBackend, PantheonKit

    preempted = [False]

    def _on_sigterm(_sig, _frame):
        preempted[0] = True
        print("[PREEMPT] SIGTERM received; will finish current item and exit cleanly.", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)

    probs = load_benchmark(
        a.set,
        a.eval_root,
        gpqa_path="/mnt/md0/evals-quarantine/gpqa/gpqa_diamond.csv",
        mode=a.mode,
        mmlu_slice=a.mmlu_slice,
        lb_length=a.lb_length,
        lb_max_ctx_chars=a.lb_max_ctx_chars,
    )
    if a.limit > 0:
        probs = probs[: a.limit]

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    existing_rows: list[dict] = []
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done_ids.add(str(r["id"]))
            existing_rows.append(r)

    todo = [p for p in probs if str(p["id"]) not in done_ids]
    print(
        f"[PANTHEON9B EVAL] {a.set}/{a.mode} effort={a.effort}: "
        f"{len(todo)} to go ({len(done_ids)} already done) -> {out_path}",
        flush=True,
    )

    if todo:
        lm, tok = load_9b_model(a.model, a.adapter, a.device)
        skip_think = a.skip_thr_think if a.skip_thr_think <= 1.0 else None
        skip_ans = a.skip_thr if a.skip_thr <= 1.0 else None
        backend = LooperBackend(
            lm,
            tok,
            T=a.T,
            halt_thr=a.halt_thr,
            omega=a.omega,
            skip_thr=skip_think,
            skip_thr_answer=skip_ans,
            device=a.device,
        )
        kit = PantheonKit.load(a.bundle, device=a.device)
        if a.no_depth_head:
            kit.has_trained_depth = False
        bkw = {
            "T": a.T,
            "halt_thr": a.halt_thr,
            "omega": a.omega,
            "skip_thr": skip_think,
            "skip_thr_answer": skip_ans,
        }

        with open(out_path, "a", encoding="utf-8") as fout:
            for idx, prob in enumerate(todo):
                if preempted[0]:
                    sys.exit(143)
                t0 = time.time()
                res = kit.generate(
                    backend,
                    "",
                    effort=a.effort,
                    max_new=a.max_tokens,
                    thinking=(a.mode == "think"),
                    temp=a.temp,
                    presence_penalty=a.presence_penalty,
                    seed=a.seed + idx,
                    messages=prob["messages"],
                    backend_kwargs=bkw,
                )
                txt = res.final_text
                if "</think>" in txt:
                    reasoning, content = txt.split("</think>", 1)
                else:
                    reasoning, content = (txt, "") if a.mode == "think" else ("", txt)
                rec = {
                    "id": prob["id"],
                    "sample": 0,
                    "content": content,
                    "reasoning": reasoning,
                    "tokens": len(res.final_ids),
                    "forward_steps": res.total_forward_steps,
                    "finish": res.finish,
                    "mean_T": round(float(res.mean_T), 3),
                    "t1_skip_rate": round(float(res.t1_skip_rate), 4),
                    "rewinds": len(res.rewinds),
                    "closed_by_delphi": bool(res.closed_by_supervisor),
                    "elapsed_s": round(time.time() - t0, 2),
                }
                ok, detail = grade_one_task((a.set, rec, prob))
                rec["ok"] = bool(ok)
                rec["detail"] = detail
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                existing_rows.append(rec)
                if (idx + 1) % 4 == 0 or (idx + 1) == len(todo):
                    n_ok = sum(1 for r in existing_rows if r.get("ok"))
                    n_cut = sum(1 for r in existing_rows if r.get("finish") != "stop")
                    n_rw = sum(int(r.get("rewinds", 0)) for r in existing_rows)
                    n_dl = sum(1 for r in existing_rows if r.get("closed_by_delphi"))
                    print(
                        f"  [{a.set} {len(existing_rows)}/{len(probs)}] "
                        f"acc={n_ok}/{len(existing_rows)} ({100*n_ok/len(existing_rows):.1f}%) "
                        f"cut={n_cut} rewinds={n_rw} delphi_closed={n_dl}",
                        flush=True,
                    )

    n = max(1, len(existing_rows))
    n_ok = sum(1 for r in existing_rows if r.get("ok"))
    n_cut = sum(1 for r in existing_rows if r.get("finish") != "stop")
    n_rw = sum(int(r.get("rewinds", 0)) for r in existing_rows)
    n_dl = sum(1 for r in existing_rows if r.get("closed_by_delphi"))
    mean_tok = sum(int(r.get("tokens", 0)) for r in existing_rows) / n
    mean_T = sum(float(r.get("mean_T", 1.0)) for r in existing_rows) / n
    mean_sk = sum(float(r.get("t1_skip_rate", 0.0)) for r in existing_rows) / n
    print(
        f"PANTHEON9B_EVAL_SUMMARY[{out_path.name}]: {n_ok}/{len(existing_rows)} = {100*n_ok/n:.1f}% | "
        f"tok={mean_tok:.0f} | cut={n_cut} | passes={mean_T:.2f} (skip={100*mean_sk:.1f}%) | "
        f"rewinds={n_rw} | delphi_closed={n_dl}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("harvest")
    p_h.add_argument("--model", required=True)
    p_h.add_argument("--adapter", required=True)
    p_h.add_argument("--pool", default="/mnt/md0/bicameral-data/dodekatheon_v1/pantheon_pool.jsonl")
    p_h.add_argument("--features-dir", required=True)
    p_h.add_argument("--shard-idx", type=int, default=0)
    p_h.add_argument("--num-shards", type=int, default=1)
    p_h.add_argument("--domains", default="", help="optional comma-separated god names to harvest (overrides shard)")
    p_h.add_argument("--n-deep", type=int, default=24)
    p_h.add_argument("--n-fast", type=int, default=16)
    p_h.add_argument("--min-cap", type=int, default=1024)
    p_h.add_argument("--max-cap", type=int, default=4096)
    p_h.add_argument("--pilot-n", type=int, default=6)
    p_h.add_argument("--cap-mult", type=float, default=2.0)
    p_h.add_argument("--min-unit-tokens", type=int, default=16)
    p_h.add_argument("--T", type=int, default=4)
    p_h.add_argument("--halt-thr", type=float, default=0.98)
    p_h.add_argument("--omega", type=float, default=0.15)
    p_h.add_argument("--skip-thr", type=float, default=0.85)
    p_h.add_argument("--skip-thr-think", type=float, default=0.99)
    p_h.add_argument("--device", default="cuda")

    p_t = sub.add_parser("train")
    p_t.add_argument("--features-dir", required=True)
    p_t.add_argument("--bundle-out", required=True)
    p_t.add_argument("--val-frac", type=float, default=0.25)
    p_t.add_argument("--epochs-olympus", type=int, default=18)
    p_t.add_argument("--epochs-spec", type=int, default=12)
    p_t.add_argument("--epochs-done", type=int, default=18)
    p_t.add_argument("--depth-loss-weight", type=float, default=0.25)
    p_t.add_argument("--export-gguf", action="store_true")
    p_t.add_argument("--device", default="cuda")

    p_e = sub.add_parser("eval")
    p_e.add_argument("--model", required=True)
    p_e.add_argument("--adapter", required=True)
    p_e.add_argument("--bundle", required=True)
    p_e.add_argument("--set", required=True)
    p_e.add_argument("--mode", default="think")
    p_e.add_argument("--eval-root", default="/mnt/md0/evals")
    p_e.add_argument("--mmlu-slice", type=int, default=500)
    p_e.add_argument("--lb-length", default="short")
    p_e.add_argument("--lb-max-ctx-chars", type=int, default=64000)
    p_e.add_argument("--limit", type=int, default=32)
    p_e.add_argument("--max-tokens", type=int, default=4096)
    p_e.add_argument("--effort", default="medium")
    p_e.add_argument("--temp", type=float, default=0.0)
    p_e.add_argument("--presence-penalty", type=float, default=0.0)
    p_e.add_argument("--T", type=int, default=4)
    p_e.add_argument("--halt-thr", type=float, default=0.98)
    p_e.add_argument("--omega", type=float, default=0.15)
    p_e.add_argument("--skip-thr", type=float, default=0.85)
    p_e.add_argument("--skip-thr-think", type=float, default=0.995)
    p_e.add_argument("--no-depth-head", action="store_true", help="force deterministic depth_back=0 (latest thought unit)")
    p_e.add_argument("--seed", type=int, default=0)
    p_e.add_argument("--out", required=True)
    p_e.add_argument("--device", default="cuda")

    a = ap.parse_args()
    if a.cmd == "harvest":
        cmd_harvest(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "eval":
        cmd_eval(a)


if __name__ == "__main__":
    main()
