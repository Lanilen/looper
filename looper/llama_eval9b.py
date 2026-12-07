#!/usr/bin/env python3
"""Prompt exporter & grader bridging `eval/eval9b.py` with `llama-pantheon-eval` (llama.cpp).

Provides exact 1:1 prompt formatting (HF `apply_chat_template` with `enable_thinking`)
and exact 1:1 grading (`eval.eval9b.grade_one_task`) so GGUF `llama-pantheon-eval` runs
are directly comparable to PyTorch `looper.pantheon9b` runs.

Subcommands:
  export-prompts  Write `llama-pantheon-eval` input JSONL for a benchmark slice.
  grade           Grade `llama-pantheon-eval` raw JSONL and emit `.graded.jsonl` + summary.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from pathlib import Path


def cmd_export_prompts(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from eval.eval9b import load_benchmark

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

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    thinking = (a.mode == "think")

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_trunc = 0
    max_ptok = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for idx, p in enumerate(probs):
            prompt_str = tok.apply_chat_template(
                p["messages"],
                add_generation_prompt=True,
                enable_thinking=thinking,
                tokenize=False,
            )
            if a.max_prompt_tokens > 0:
                ids = tok.encode(prompt_str, add_special_tokens=False)
                if len(ids) > a.max_prompt_tokens:
                    # Exact 50/50 middle-out truncation (matches official LongBench-v2 protocol
                    # while preserving chat header at start and question/choices/think open at end).
                    sep_ids = tok.encode("\n...\n", add_special_tokens=False)
                    budget = a.max_prompt_tokens - len(sep_ids)
                    head_keep = budget // 2
                    tail_keep = budget - head_keep
                    ids = ids[:head_keep] + sep_ids + ids[-tail_keep:]
                    prompt_str = tok.decode(ids, skip_special_tokens=False)
                    n_trunc += 1
                max_ptok = max(max_ptok, len(ids))
            rec = {
                "id": p["id"],
                "suite": a.set,
                "idx": idx,
                "prompt": prompt_str,
                "thinking": thinking,
                "max_new": a.max_tokens,
                "temp": a.temp,
                "top_p": a.top_p,
                "top_k": a.top_k,
                "presence_penalty": a.presence_penalty,
                "seed": a.seed + idx,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"[EXPORT] {a.set}/{a.mode} n={len(probs)} max_new={a.max_tokens} "
        f"max_ptok={max_ptok} trunc={n_trunc} -> {out_path}",
        flush=True,
    )


def cmd_grade(a: argparse.Namespace) -> None:
    from eval.eval9b import grade_one_task, load_benchmark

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
    prob_by_id = {str(p["id"]): p for p in probs}

    raw_path = Path(a.raw)
    raw_rows: list[dict] = []
    seen: set[str] = set()
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rid = str(r["id"])
            if rid in seen or rid not in prob_by_id:
                continue
            seen.add(rid)
            raw_rows.append(r)

    tasks = []
    prepared = []
    for r in raw_rows:
        rid = str(r["id"])
        prob = prob_by_id[rid]
        txt = r.get("text") or ""
        if "</think>" in txt:
            reasoning, content = txt.rsplit("</think>", 1)
        else:
            reasoning, content = (txt, "") if a.mode == "think" else ("", txt)

        total_fwd = int(r.get("total_fwd", r.get("n_tokens", 0)) or 0)
        t1_skips = int(r.get("t1_skips", 0) or 0)
        skip_rate = (t1_skips / total_fwd) if total_fwd > 0 else 0.0

        rec = {
            "id": r["id"],
            "sample": 0,
            "content": content,
            "reasoning": reasoning,
            "tokens": int(r.get("n_tokens", 0) or 0),
            "prompt_tokens": int(r.get("prompt_tokens", 0) or 0),
            "forward_steps": total_fwd,
            "peak_kv": int(r.get("peak_kv", 0) or 0),
            "finish": r.get("finish_reason", "length"),
            "mean_T": round(float(r.get("avg_passes", 1.0) or 1.0), 3),
            "t1_skip_rate": round(skip_rate, 4),
            "rewinds": int(r.get("n_rewinds", 0) or 0),
            "closed_think": bool(r.get("closed_think", False)),
            "closed_by_delphi": bool(r.get("closed_by_delphi", False)),
            "top_domain": r.get("top_domain", ""),
            "elapsed_s": round(float(r.get("elapsed_ms", 0.0) or 0.0) / 1000.0, 2),
            "tok_per_s": round(float(r.get("tok_per_s", 0.0) or 0.0), 2),
        }
        prepared.append(rec)
        tasks.append((a.set, rec, prob))

    if a.jobs > 1 and len(tasks) > 1:
        with cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
            graded = list(ex.map(grade_one_task, tasks))
    else:
        graded = [grade_one_task(t) for t in tasks]

    out_path = Path(a.out) if a.out else raw_path.with_suffix(".graded.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        for rec, (ok, detail) in zip(prepared, graded):
            rec["ok"] = bool(ok)
            rec["detail"] = detail
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n = len(prepared)
    if n == 0:
        print(f"LLAMA_EVAL9B_SUMMARY[{raw_path.name}]: 0/0 (empty)", flush=True)
        return

    n_ok = sum(1 for r in prepared if r["ok"])
    fin_rows = [r for r in prepared if r["finish"] == "stop"]
    fin_ok = sum(1 for r in fin_rows if r["ok"])
    fin_wrong = len(fin_rows) - fin_ok
    n_cut = n - len(fin_rows)
    n_rw = sum(r["rewinds"] for r in prepared)
    rw_fin_wrong = sum(r["rewinds"] for r in fin_rows if not r["ok"])
    n_dl = sum(1 for r in prepared if r["closed_by_delphi"])
    tot_tok = sum(r["tokens"] for r in prepared)
    tot_fwd = sum(r["forward_steps"] for r in prepared)
    tot_s = sum(r["elapsed_s"] for r in prepared)
    mean_tok = tot_tok / n
    max_tok = max(r["tokens"] for r in prepared)
    mean_T = sum(r["mean_T"] for r in prepared) / n
    mean_sk = sum(r["t1_skip_rate"] for r in prepared) / n
    agg_tps = (tot_fwd / tot_s) if tot_s > 0 else 0.0

    print(
        f"LLAMA_EVAL9B_SUMMARY[{raw_path.name}]: {n_ok}/{n} = {100*n_ok/n:.1f}% | "
        f"fin_ok={fin_ok}/{len(fin_rows)} (fin_wrong={fin_wrong}, rw_on_fw={rw_fin_wrong}) | "
        f"cut={n_cut} | tok={mean_tok:.0f} (max={max_tok}) | "
        f"passes={mean_T:.2f} (skip={100*mean_sk:.1f}%) | "
        f"rewinds={n_rw} | delphi={n_dl} | {agg_tps:.1f} tok/s ({tot_s:.0f}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("export-prompts", "grade"):
        p = sub.add_parser(name)
        p.add_argument("--set", required=True)
        p.add_argument("--mode", default="think", choices=("think", "direct"))
        p.add_argument("--eval-root", default="/mnt/md0/evals")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--mmlu-slice", type=int, default=500)
        p.add_argument("--lb-length", default="all")
        p.add_argument("--lb-max-ctx-chars", type=int, default=0)
        if name == "export-prompts":
            p.add_argument("--model", default="/mnt/md0/models/qwen3.5-9b")
            p.add_argument("--max-tokens", type=int, default=32768)
            p.add_argument("--max-prompt-tokens", type=int, default=0)
            p.add_argument("--temp", type=float, default=0.0)
            p.add_argument("--top-p", type=float, default=0.95)
            p.add_argument("--top-k", type=int, default=20)
            p.add_argument("--presence-penalty", type=float, default=0.0)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--raw", required=True)
            p.add_argument("--out", default="")
            p.add_argument("--jobs", type=int, default=4)

    a = ap.parse_args()
    if a.cmd == "export-prompts":
        cmd_export_prompts(a)
    else:
        cmd_grade(a)


if __name__ == "__main__":
    main()
