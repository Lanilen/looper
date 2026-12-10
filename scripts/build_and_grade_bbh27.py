#!/usr/bin/env python3
"""Build official 27-subtask BIG-Bench Hard (lukaemon/bbh, 6,511 items) prompts and grade outputs.

Usage:
  # Build bbh27_16k.jsonl from /mnt/md0/evals/bbh/
  python3 build_and_grade_bbh27.py build --bbh-dir /mnt/md0/evals/bbh --out bbh27_16k.jsonl

  # Grade one or more output JSONL files (e.g., bbh27_16k.gpu*.jsonl)
  python3 build_and_grade_bbh27.py grade --bbh-dir /mnt/md0/evals/bbh --preds out/bbh27_16k.gpu*.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re
from collections import defaultdict

import pyarrow.parquet as pq

# Task-specific concise formatting hints matching exact official lukaemon/bbh targets
TASK_HINTS: dict[str, str] = {
    "boolean_expressions": "Respond with `True` or `False` inside `\\boxed{...}`.",
    "causal_judgement": "Respond with `Yes` or `No` inside `\\boxed{...}`.",
    "formal_fallacies": "Respond with `valid` or `invalid` inside `\\boxed{...}`.",
    "navigate": "Respond with `Yes` or `No` inside `\\boxed{...}`.",
    "sports_understanding": "Respond with `yes` or `no` inside `\\boxed{...}`.",
    "web_of_lies": "Respond with `Yes` or `No` inside `\\boxed{...}`.",
    "multistep_arithmetic_two": "Put your final integer answer inside `\\boxed{...}`.",
    "object_counting": "Put your final integer count inside `\\boxed{...}`.",
    "dyck_languages": "Put the exact space-separated sequence of closing brackets needed to complete the string inside `\\boxed{...}`.",
    "word_sorting": "Put the exact space-separated alphabetically sorted list of words inside `\\boxed{...}`.",
}

MC_DEFAULT_HINT = "Put the final answer option in parentheses (e.g., `(A)`) inside `\\boxed{...}`."


def load_all_27(bbh_dir: pathlib.Path) -> list[dict]:
    parquets = sorted(bbh_dir.glob("*/test-00000-of-00001.parquet"))
    if len(parquets) != 27:
        raise RuntimeError(f"Expected 27 BBH subtasks in {bbh_dir}, found {len(parquets)}")
    items: list[dict] = []
    idx = 0
    for p in parquets:
        subtask = p.parent.name
        tbl = pq.read_table(p)
        ins = tbl["input"].to_pylist()
        tgts = tbl["target"].to_pylist()
        for local_i, (inp, tgt) in enumerate(zip(ins, tgts)):
            items.append({
                "id": f"bbh27:{subtask}:{local_i:04d}",
                "suite": "bbh27",
                "subtask": subtask,
                "idx": idx,
                "local_idx": local_i,
                "input": str(inp).strip(),
                "target": str(tgt).strip(),
            })
            idx += 1
    return items


def format_prompt(item: dict) -> str:
    hint = TASK_HINTS.get(item["subtask"], MC_DEFAULT_HINT)
    user_msg = f"{item['input']}\n\nReason step by step. {hint}"
    return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def extract_last_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip()


def _clean_latex(s: str) -> str:
    s = s.strip().replace("$", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.strip("`\"' ")
    return s


def grade_item(pred_text: str, subtask: str, target: str, require_think_close: bool = True) -> bool:
    if "</think>" in pred_text:
        tail = pred_text.split("</think>")[-1].replace("<|im_end|>", "").strip()
    else:
        if require_think_close:
            return False
        tail = pred_text.replace("<|im_end|>", "").strip()
    if not tail:
        return False

    boxed = _clean_latex(extract_last_boxed(tail))
    cand = boxed if boxed else tail
    tgt = target.strip()

    # 1. Multiple-choice target like (A) .. (R)
    if re.fullmatch(r"\([A-Z]\)", tgt):
        letter = tgt[1]
        if boxed:
            m = re.search(r"\(?([A-Z])\)?", boxed.upper())
            if m:
                return m.group(1) == letter
        choices = re.findall(r"\(([A-Z])\)", tail.upper())
        if choices:
            return choices[-1] == letter
        return False

    # 2. Binary / lexical label tasks (True/False, Yes/No, yes/no, valid/invalid)
    if subtask in ("boolean_expressions", "causal_judgement", "formal_fallacies",
                   "navigate", "sports_understanding", "web_of_lies"):
        c_norm = re.sub(r"[^a-z]", "", cand.lower())
        t_norm = tgt.lower()
        if c_norm == t_norm:
            return True
        # Fallback: last word matching allowed labels
        allowed = {
            "boolean_expressions": ("true", "false"),
            "formal_fallacies": ("valid", "invalid"),
        }.get(subtask, ("yes", "no"))
        matches = re.findall(r"\b(" + "|".join(allowed) + r")\b", tail.lower())
        return bool(matches) and matches[-1] == t_norm

    # 3. Integer tasks
    if subtask in ("multistep_arithmetic_two", "object_counting"):
        src = boxed if boxed else tail
        nums = re.findall(r"-?\d+", src.replace(",", ""))
        return bool(nums) and nums[-1] == tgt

    # 4. Exact whitespace-normalized sequence (dyck_languages, word_sorting, edge string targets)
    def norm_seq(s: str) -> str:
        return " ".join(s.strip().rstrip(".").split())

    if norm_seq(cand) == norm_seq(tgt):
        return True
    if subtask == "dyck_languages":
        # Allow bracket sequence without spaces if exact bracket order matches
        b_cand = re.sub(r"[^()\[\]{}<>]", "", cand)
        b_tgt = re.sub(r"[^()\[\]{}<>]", "", tgt)
        return bool(b_tgt) and b_cand == b_tgt
    if subtask == "word_sorting":
        return norm_seq(cand.lower()) == norm_seq(tgt.lower())
    return norm_seq(cand.lower()) == norm_seq(tgt.lower())


def cmd_build(args: argparse.Namespace) -> int:
    items = load_all_27(pathlib.Path(args.bbh_dir))
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for it in items:
            rec = {
                "id": it["id"],
                "suite": "bbh27",
                "subtask": it["subtask"],
                "idx": it["idx"],
                "thinking": True,
                "max_new": args.max_new,
                "temp": 0.0,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 0.0,
                "seed": 42,
                "prompt": format_prompt(it),
            }
            f.write(json.dumps(rec) + "\n")
    print(f"Wrote {len(items)} items across 27 BBH subtasks -> {out_path} ({out_path.stat().st_size/1024/1024:.2f} MiB)")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    items = load_all_27(pathlib.Path(args.bbh_dir))
    gold = {it["id"]: it for it in items}

    preds: dict[str, dict] = {}
    for pat in args.preds:
        for fp in sorted(glob.glob(pat)):
            for line in pathlib.Path(fp).read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    preds[d["id"]] = d

    by_st: dict[str, list[int]] = defaultdict(list)
    cuts = tot_tok = tot_rw = 0
    for cid, it in gold.items():
        if cid not in preds:
            continue
        r = preds[cid]
        ok = int(grade_item(r.get("text", ""), it["subtask"], it["target"], require_think_close=True))
        by_st[it["subtask"]].append(ok)
        if r.get("finish_reason") == "length" or not r.get("closed_think", True):
            cuts += 1
        tot_tok += r.get("n_tokens", 0)
        tot_rw += r.get("n_rewinds", 0)

    n_done = sum(len(v) for v in by_st.values())
    n_ok = sum(sum(v) for v in by_st.values())
    macro = sum(sum(v) / len(v) for v in by_st.values()) / len(by_st) if by_st else 0.0
    micro = n_ok / n_done if n_done else 0.0

    print(f"BBH-27 graded: {n_done}/{len(gold)} items ({len(by_st)}/27 subtasks)")
    print(f"  Macro-avg (official 27-task): {100*macro:.2f}%")
    print(f"  Micro-avg ({n_ok}/{n_done}):       {100*micro:.2f}%")
    print(f"  Cuts: {cuts} | Rewinds: {tot_rw} | Mean tok: {tot_tok/max(1,n_done):.0f}\n")
    for st in sorted(by_st):
        v = by_st[st]
        print(f"  {st:42s}: {sum(v):3d}/{len(v):3d} ({100*sum(v)/len(v):5.1f}%)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bbh-dir", default="/mnt/md0/evals/bbh")
    b.add_argument("--out", required=True)
    b.add_argument("--max-new", type=int, default=16384)
    g = sub.add_parser("grade")
    g.add_argument("--bbh-dir", default="/mnt/md0/evals/bbh")
    g.add_argument("--preds", nargs="+", required=True)
    args = ap.parse_args()
    return cmd_build(args) if args.cmd == "build" else cmd_grade(args)


if __name__ == "__main__":
    raise SystemExit(main())
