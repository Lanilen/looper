#!/usr/bin/env python3
"""Full 10-benchmark evaluation harness for Qwen3.5-9B (stock & looped).

Supports BOTH backends with identical prompts, exact HF chat templates, and identical graders:
  1) --backend server --port P      (fast llama-server /completion for GGUF stock or ported loop)
  2) --backend hf --model DIR       (PyTorch LoopedQwen35 with --adapter, --T, --mode, --omega, --halt-thr)

Benchmarks (--set):
  aime24       HuggingFaceH4/aime_2024 (30 problems; default --samples 4)
  aime25       MathArena/aime_2025 (30 problems; default --samples 4)
  math500      MATH-500 (500 problems)
  gsm8k        GSM8K test (1,319 problems)
  lcb          LiveCodeBench v6 (175 problems, stdin + functional private tests)
  humanevalp   HumanEval+ (164 problems, full EvalPlus base+plus tests; think or direct)
  mbppp        MBPP+ (378 problems, full EvalPlus base+plus tests; think or direct)
  humanevalfix HumanEvalPack Python bug-fix (164 problems; think or direct)
  mmlu_pro     MMLU-Pro (stratified 500 slice by default via --mmlu-slice 500, or 0 for all 12,032)
  gpqa         QUARANTINED GPQA Diamond (198 problems; strictly isolated!)

GPQA QUARANTINE ENFORCEMENT:
  - Refuses to write --out anywhere outside /mnt/md0/evals-quarantine/
  - Never writes raw questions, choices, reasoning, or model text to disk or stdout
  - Sets mode 0600 on all output files; logs opaque IDs (gpqa-000..197) + aggregate metrics only.

Usage:
  eval9b.py run --set math500 --backend server --port 8099 --model /mnt/md0/models/qwen3.5-9b \
                --out /mnt/md0/evals/runs/q35q4/math500.jsonl [--mode think|direct] [--par 16]
  eval9b.py grade --set math500 --out /mnt/md0/evals/runs/q35q4/math500.jsonl [--jobs 8]
  eval9b.py summary FILE1.graded.jsonl [FILE2.graded.jsonl ...]
"""
import argparse
import base64
import concurrent.futures as cf
import csv
import glob
import io
import json
import multiprocessing as mp
import os
import pickle
import signal
import random
import re
import resource
import statistics as st
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from collections import defaultdict

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MATH_THINK = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
MATH_DIRECT = "{problem}\n\nGive your final answer within \\boxed{{}}."

LCB_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)
LCB_STARTER = (
    "### Format: You will use the following starter code to write the solution to the problem and enclose "
    "your code within delimiters.\n```python\n{starter}\n```\n\n"
)
LCB_STDIN = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
    "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n"
    "# YOUR CODE HERE\n```\n\n"
)

CODE_SYSTEM = "You are an expert Python programmer. Write clean, correct, self-contained Python code."

QUARANTINE_PREFIX = "/mnt/md0/evals-quarantine/"


class _NoClasses(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def lcb_private(s: str):
    try:
        return json.loads(s)
    except Exception:
        raw = zlib.decompress(base64.b64decode(s.encode()))
        return json.loads(_NoClasses(io.BytesIO(raw)).load())


def load_benchmark(
    set_: str,
    eval_root: str,
    gpqa_path: str,
    mode: str,
    mmlu_slice: int = 500,
    lb_length: str = "all",
    lb_max_ctx_chars: int = 0,
) -> list[dict]:
    import pyarrow.parquet as pq
    mtmpl = MATH_DIRECT if mode == "direct" else MATH_THINK

    if set_ == "aime24":
        rows = pq.read_table(f"{eval_root}/aime_2024/data/train-00000-of-00001.parquet").to_pylist()
        return [{
            "id": f"aime24-{r['id']}",
            "messages": [{"role": "user", "content": mtmpl.format(problem=r["problem"])}],
            "answer": int(str(r["answer"]).strip()),
        } for r in rows]

    if set_ in ("aime25", "aime26"):
        yr = "2025" if set_ == "aime25" else "2026"
        rows = pq.read_table(f"{eval_root}/aime_{yr}/data/train-00000-of-00001.parquet").to_pylist()
        return [{
            "id": f"{set_}-{r['problem_idx']}",
            "messages": [{"role": "user", "content": mtmpl.format(problem=r["problem"])}],
            "answer": int(str(r["answer"]).strip()),
        } for r in rows]

    if set_ == "math500":
        out = []
        with open(f"{eval_root}/math500/test.jsonl") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                out.append({
                    "id": f"math500-{r.get('unique_id', i)}",
                    "messages": [{"role": "user", "content": mtmpl.format(problem=r["problem"])}],
                    "answer": str(r["answer"]).strip(),
                    "difficulty": f"L{r.get('level', '?')}",
                })
        return out

    if set_ == "gsm8k":
        rows = pq.read_table(f"{eval_root}/gsm8k/main/test-00000-of-00001.parquet").to_pylist()
        out = []
        for i, r in enumerate(rows):
            m = re.search(r"####\s*(.+)$", (r["answer"] or "").strip())
            ans = m.group(1).strip().replace(",", "") if m else ""
            out.append({
                "id": f"gsm8k-{i}",
                "messages": [{"role": "user", "content": mtmpl.format(problem=r["question"])}],
                "answer": ans,
            })
        return out

    if set_ == "lcb":
        out = []
        with open(f"{eval_root}/lcb/test6.jsonl") as f:
            for line in f:
                r = json.loads(line)
                user = f"### Question:\n{r['question_content']}\n\n"
                user += LCB_STARTER.format(starter=r["starter_code"]) if r["starter_code"].strip() else LCB_STDIN
                user += "### Answer: (use the provided format with backticks)\n\n"
                out.append({
                    "id": f"lcb-{r['question_id']}",
                    "messages": [{"role": "system", "content": LCB_SYSTEM}, {"role": "user", "content": user}],
                    "difficulty": r["difficulty"],
                    "row": r,
                })
        return out

    if set_ == "humanevalp":
        p = sorted(glob.glob(f"{eval_root}/humanevalplus/data/*.parquet"))[0]
        rows = pq.read_table(p).to_pylist()
        out = []
        for r in rows:
            user = (
                "Complete the following Python function so it satisfies the docstring and passes all tests. "
                "Provide the complete Python function (including imports and signature) inside a single "
                "```python ... ``` code block.\n\n"
                f"```python\n{r['prompt']}```"
            )
            out.append({
                "id": r["task_id"].replace("/", "-"),
                "messages": [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": user}],
                "row": r,
            })
        return out

    if set_ == "mbppp":
        p = sorted(glob.glob(f"{eval_root}/mbppplus/data/*.parquet"))[0]
        rows = pq.read_table(p).to_pylist()
        out = []
        for r in rows:
            tlist = "\n".join(r.get("test_list") or [])
            user = (
                f"{r['prompt']}\n\nYour code should pass these tests:\n```python\n{tlist}\n```\n\n"
                "Provide your complete Python solution inside a single ```python ... ``` code block."
            )
            out.append({
                "id": f"mbppp-{r['task_id']}",
                "messages": [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": user}],
                "row": r,
            })
        return out

    if set_ == "humanevalfix":
        p = f"{eval_root}/humanevalpack/python/test-00000-of-00001.parquet"
        rows = pq.read_table(p).to_pylist()
        out = []
        for r in rows:
            buggy = (r.get("declaration") or "") + (r.get("buggy_solution") or "")
            user = (
                "The following Python function contains a subtle bug. Identify the bug and return the "
                "complete corrected Python function (including imports and signature) inside a single "
                "```python ... ``` code block.\n\n"
                f"```python\n{buggy}\n```"
            )
            out.append({
                "id": f"hefix-{r['task_id'].replace('/', '-')}",
                "messages": [{"role": "system", "content": CODE_SYSTEM}, {"role": "user", "content": user}],
                "difficulty": r.get("bug_type"),
                "row": r,
            })
        return out

    if set_ == "mmlu_pro":
        rows = pq.read_table(f"{eval_root}/mmlu_pro/data/test-00000-of-00001.parquet").to_pylist()
        if mmlu_slice > 0 and mmlu_slice < len(rows):
            by_cat = defaultdict(list)
            for r in rows:
                by_cat[r["category"]].append(r)
            rng = random.Random(2026)
            cats = sorted(by_cat.keys())
            for c in cats:
                rng.shuffle(by_cat[c])
            picked = []
            # Round-robin across categories for deterministic exact stratification
            idx = 0
            while len(picked) < mmlu_slice:
                added = False
                for c in cats:
                    if idx < len(by_cat[c]) and len(picked) < mmlu_slice:
                        picked.append(by_cat[c][idx])
                        added = True
                if not added:
                    break
                idx += 1
            rows = picked
        letters = "ABCDEFGHIJ"
        out = []
        for r in rows:
            opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(r["options"]))
            if mode == "direct":
                user = f"{r['question']}\n\n{opts}\n\nPut the letter of the correct choice inside \\boxed{{}}."
            else:
                user = f"{r['question']}\n\n{opts}\n\nReason step by step and put the letter of the correct choice inside \\boxed{{}}."
            out.append({
                "id": f"mmlupro-{r['question_id']}",
                "messages": [{"role": "user", "content": user}],
                "answer": str(r["answer"]).strip().upper(),
                "difficulty": r["category"],
            })
        return out

    if set_ == "gpqa":
        out = []
        with open(gpqa_path, newline="", encoding="utf-8") as f:
            for i, r in enumerate(csv.DictReader(f)):
                choices = [
                    (True, (r["Correct Answer"] or "").strip()),
                    (False, (r["Incorrect Answer 1"] or "").strip()),
                    (False, (r["Incorrect Answer 2"] or "").strip()),
                    (False, (r["Incorrect Answer 3"] or "").strip()),
                ]
                rng = random.Random(2026000 + i)
                rng.shuffle(choices)
                letters = "ABCD"
                gold = ""
                lines = []
                for li, (is_c, txt) in enumerate(choices):
                    lines.append(f"{letters[li]}. {txt}")
                    if is_c:
                        gold = letters[li]
                opts = "\n".join(lines)
                q = (r["Question"] or "").strip()
                if mode == "direct":
                    user = f"{q}\n\n{opts}\n\nPut the letter of the correct choice (A, B, C, or D) inside \\boxed{{}}."
                else:
                    user = f"{q}\n\n{opts}\n\nReason carefully step by step and put the letter of the correct choice (A, B, C, or D) inside \\boxed{{}}."
                out.append({
                    "id": f"gpqa-{i:03d}",
                    "messages": [{"role": "user", "content": user}],
                    "answer": gold,
                    "difficulty": (r.get("High-level domain") or "science").strip(),
                })
        return out

    if set_ == "longbench_v2":
        rows = json.load(open(f"{eval_root}/longbench_v2/data.json", encoding="utf-8"))
        allowed = None
        if lb_length == "short_medium":
            allowed = {"short", "medium"}
        elif lb_length in ("short", "medium", "long"):
            allowed = {lb_length}
        out = []
        for r in rows:
            if allowed is not None and r.get("length") not in allowed:
                continue
            ctx = r.get("context") or ""
            if lb_max_ctx_chars > 0 and len(ctx) > lb_max_ctx_chars:
                half = lb_max_ctx_chars // 2
                ctx = ctx[:half] + "\n...\n" + ctx[-half:]
            opts = (
                f"A. {r['choice_A']}\n"
                f"B. {r['choice_B']}\n"
                f"C. {r['choice_C']}\n"
                f"D. {r['choice_D']}"
            )
            q = (r.get("question") or "").strip()
            if mode == "direct":
                instr = "Based only on the text above, put the letter of the correct choice (A, B, C, or D) inside \\boxed{}."
            else:
                instr = "Based on the text above, reason carefully step by step and put the letter of the correct choice (A, B, C, or D) inside \\boxed{}."
            user = f"Please read the following text and answer the question below.\n\n<text>\n{ctx}\n</text>\n\nQuestion: {q}\n\n{opts}\n\n{instr}"
            out.append({
                "id": f"lbv2-{r['_id']}",
                "messages": [{"role": "user", "content": user}],
                "answer": str(r["answer"]).strip().upper(),
                "difficulty": f"{r.get('length','?')}/{r.get('difficulty','?')}/{r.get('domain','?')}",
            })
        return out

    raise ValueError(f"unknown benchmark set: {set_}")


# --- Graders ---

def extract_boxed(text: str) -> str | None:
    if not text:
        return None
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        c = text[k]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
        k += 1
    return None


def aime_int(s: str | None) -> int | None:
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}|\\,|\\!|\$|\s", "", s).replace("^\\circ", "").replace("^{\\circ}", "")
    m = re.fullmatch(r"0*(\d{1,3})(?:\.0*)?", s)
    return int(m.group(1)) if m else None


def extract_code_block(text: str) -> str | None:
    if not text:
        return None
    blocks = re.findall(r"```(?:python|py|Python3|python3)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else None


def _norm_math(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\left|\\right|\\,|\\!|\\;|\\:|\\quad|\\qquad|\s+", "", s)
    return s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")


def grade_math(content: str, reasoning: str, gold: str) -> tuple[bool, str]:
    got = extract_boxed(content) or extract_boxed(reasoning)
    if got is None:
        return False, "no_boxed"
    if _norm_math(got) == _norm_math(gold):
        return True, "exact_norm"
    try:
        fg, fw = float(got.replace(",", "")), float(gold.replace(",", ""))
        if abs(fg - fw) <= 1e-6 * max(1.0, abs(fw)):
            return True, "float_eq"
    except Exception:
        pass
    try:
        from math_verify import parse as mv_parse, verify as mv_verify
        pg = mv_parse(f"\\boxed{{{got}}}", parsing_timeout=4)
        pw = mv_parse(f"\\boxed{{{gold}}}", parsing_timeout=4)
        if pg and pw and mv_verify(pw, pg, timeout_seconds=4):
            return True, "math_verify"
    except Exception as e:
        return False, f"mv_err:{type(e).__name__}"
    return False, f"got={got[:32]}!=want={gold[:32]}"


def extract_mcq_letter(content: str, reasoning: str, valid: str = "ABCDEFGHIJ") -> str | None:
    for txt in (content, reasoning):
        b = extract_boxed(txt)
        if b is not None:
            m = re.search(rf"\b([{valid}])\b", b.upper())
            if m:
                return m.group(1)
            c = re.sub(rf"[^{valid}]", "", b.upper())
            if len(c) == 1:
                return c
    for txt in (content, reasoning):
        if not txt:
            continue
        ms = re.findall(rf"(?:answer|choice)\s*(?:is|:)\s*\(?([{valid}])\)?\b", txt, re.I)
        if ms:
            return ms[-1].upper()
    return None


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    os.setsid()


def _same_out(got: str, want: str) -> bool:
    g = [l.rstrip() for l in got.strip().splitlines()]
    w = [l.rstrip() for l in want.strip().splitlines()]
    if g == w:
        return True
    gt, wt = " ".join(g).split(), " ".join(w).split()
    if len(gt) != len(wt):
        return False
    for x, y in zip(gt, wt):
        if x == y:
            continue
        try:
            if abs(float(x) - float(y)) > 1e-6 * max(1.0, abs(float(y))):
                return False
        except ValueError:
            return False
    return True


FUNC_DRIVER = """
import json as _j, sys as _s
_lines = [l for l in _s.stdin.read().split("\\n") if l.strip()]
_args = [_j.loads(l) for l in _lines]
_r = getattr(Solution(), {name!r})(*_args)
print(_j.dumps(_r))
"""


def _run_py_script(src: str, timeout: int = 12, stdin_text: str | None = None) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix="eval9b-") as d:
        with open(os.path.join(d, "sol.py"), "w") as f:
            f.write(src)
        try:
            p = subprocess.run(
                [sys.executable, "sol.py"],
                input=stdin_text, capture_output=True, text=True, timeout=timeout,
                cwd=d, preexec_fn=_limits,
                env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
            )
            return p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            return -99, "", "timeout"


def grade_one_task(args: tuple[str, dict, dict]) -> tuple[bool, str]:
    set_, rec, prob = args
    content = rec.get("content") or ""
    reasoning = rec.get("reasoning") or ""

    if set_ in ("aime24", "aime25", "aime26"):
        got = aime_int(extract_boxed(content))
        if got is None:
            got = aime_int(extract_boxed(reasoning))
        want = prob["answer"]
        return (got == want), f"got={got},want={want}"

    if set_ in ("math500", "gsm8k"):
        return grade_math(content, reasoning, prob["answer"])

    if set_ == "mmlu_pro":
        got = extract_mcq_letter(content, reasoning, "ABCDEFGHIJ")
        want = prob["answer"]
        return (got == want), f"got={got},want={want}"

    if set_ == "longbench_v2":
        got = extract_mcq_letter(content, reasoning, "ABCD")
        want = prob["answer"]
        return (got == want), f"got={got},want={want}"

    if set_ == "gpqa":
        got = rec.get("pred_letter") or extract_mcq_letter(content, reasoning, "ABCD")
        want = prob["answer"]
        # Quarantine: never echo question/choice text, only opaque verdict
        return (got == want), ("ok" if got == want else f"pred={got}")

    code = extract_code_block(content) or extract_code_block(reasoning)
    if not code:
        return False, "no_code"
    row = prob["row"]

    if set_ == "lcb":
        meta = json.loads(row["metadata"] or "{}")
        tests = json.loads(row["public_test_cases"]) + lcb_private(row["private_test_cases"])
        func = meta.get("func_name") if any(t.get("testtype") == "functional" for t in tests) else None
        with tempfile.TemporaryDirectory(prefix="lcb-") as d:
            src = code if func is None else code + "\n" + FUNC_DRIVER.format(name=func)
            if func is not None and "from typing" not in src:
                src = "from typing import *\nimport collections, heapq, bisect, math, itertools, functools\n" + src
            open(f"{d}/sol.py", "w").write(src)
            for k, t in enumerate(tests):
                try:
                    p = subprocess.run(
                        [sys.executable, "sol.py"], input=t["input"], capture_output=True, text=True,
                        timeout=10, cwd=d, preexec_fn=_limits,
                        env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
                    )
                except subprocess.TimeoutExpired:
                    return False, f"t{k}:timeout"
                if p.returncode != 0:
                    return False, f"t{k}:rc={p.returncode}"
                if func is None:
                    if not _same_out(p.stdout, t["output"]):
                        return False, f"t{k}:wa"
                else:
                    try:
                        got = json.loads(p.stdout.strip().splitlines()[-1])
                        want = json.loads(t["output"])
                    except Exception:
                        return False, f"t{k}:parse"
                    if json.loads(json.dumps(got)) != json.loads(json.dumps(want)):
                        return False, f"t{k}:wa"
            return True, f"{len(tests)} tests"

    if set_ == "humanevalp":
        ep = row["entry_point"]
        if f"def {ep}" not in code:
            full_code = row["prompt"] + code
        else:
            # Ensure typing imports from prompt are available if the model omitted them
            header = "\n".join(l for l in row["prompt"].splitlines() if l.startswith(("import ", "from ")))
            full_code = (header + "\n" if header else "") + code
        src = full_code + "\n\n" + row["test"] + f"\n\ncheck({ep})\n"
        rc, _, err = _run_py_script(src, timeout=15)
        if rc == 0:
            return True, "pass"
        tail = err.strip().splitlines()[-1][:80] if err else ""
        return False, f"rc={rc}:{tail}"

    if set_ == "mbppp":
        preamble = "from typing import *\nimport math, collections, itertools, functools, heapq, bisect, re\n"
        src = preamble + code + "\n\n" + row["test"] + "\n"
        rc, _, err = _run_py_script(src, timeout=15)
        if rc == 0:
            return True, "pass"
        tail = err.strip().splitlines()[-1][:80] if err else ""
        return False, f"rc={rc}:{tail}"

    if set_ == "humanevalfix":
        ep = row["entry_point"]
        if f"def {ep}" not in code:
            full_code = (row.get("declaration") or "") + code
        else:
            header = "\n".join(l for l in (row.get("declaration") or "").splitlines() if l.startswith(("import ", "from ")))
            full_code = (header + "\n" if header else "") + code
        setup = (row.get("import") or "") + "\n" + (row.get("test_setup") or "")
        src = setup + "\n" + full_code + "\n\n" + row["test"] + "\n"
        rc, _, err = _run_py_script(src, timeout=12)
        if rc == 0:
            return True, "pass"
        tail = err.strip().splitlines()[-1][:80] if err else ""
        return False, f"rc={rc}:{tail}"

    return False, f"unknown_set:{set_}"


def enforce_quarantine(set_: str, out_path: str):
    if set_ == "gpqa":
        ap = os.path.abspath(out_path)
        if not ap.startswith(QUARANTINE_PREFIX):
            raise SystemExit(
                f"QUARANTINE BLOCK: --set gpqa output MUST be under {QUARANTINE_PREFIX}, got {ap}"
            )
        os.makedirs(os.path.dirname(ap), mode=0o700, exist_ok=True)


def post_completion(port: int, prompt: str, max_tokens: int, temp: float, top_p: float, top_k: int, seed: int,
                    stop_tok: str = "<|im_end|>", presence_penalty: float = 0.0) -> dict:
    body = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "stop": [stop_tok],
        "cache_prompt": False,
    }
    if presence_penalty != 0.0:
        body["presence_penalty"] = float(presence_penalty)
        body["penalty_last_n"] = -1
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    return json.loads(OPENER.open(req, timeout=4 * 3600).read())


def cmd_run(a):
    enforce_quarantine(a.set, a.out)
    probs = load_benchmark(
        a.set, a.eval_root, a.gpqa, a.mode, a.mmlu_slice, a.lb_length, a.lb_max_ctx_chars
    )
    if a.limit > 0:
        probs = probs[:a.limit]

    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                x = json.loads(l)
                done.add((x["id"], x["sample"]))
            except Exception:
                pass
    todo = [(i, p, s) for s in range(a.samples) for i, p in enumerate(probs) if (p["id"], s) not in done]
    print(f"[{a.set}/{a.mode}] {len(todo)} requests to go ({len(done)} already done)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    if todo:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        thinking = (a.mode == "think")
        if a.stop_tok:
            stop_str = a.stop_tok
        else:
            cand = tok.convert_tokens_to_ids("<|im_end|>")
            stop_str = "<|im_end|>" if (cand is not None and cand != tok.unk_token_id) else (tok.eos_token or "<|im_end|>")
        think_end_str = a.think_end_tok

        if a.backend == "server":
            import threading
            lock = threading.Lock()
            t0 = time.time()
            n_done = [0]

            def one(i, p, s):
                prompt_str = tok.apply_chat_template(
                    p["messages"], add_generation_prompt=True, enable_thinking=thinking, tokenize=False
                )
                ts = time.time()
                resp = post_completion(
                    a.port, prompt_str, a.max_tokens, a.temp, a.top_p, a.top_k, 1000 * s + i,
                    stop_tok=stop_str, presence_penalty=a.presence_penalty,
                )
                raw = resp.get("content") or ""
                stop_type = resp.get("stop_type", "")
                finish = "length" if (resp.get("stopped_limit") or stop_type == "limit") else "stop"
                if thinking and think_end_str in raw:
                    reasoning, content = raw.rsplit(think_end_str, 1)
                    think_tok = len(tok.encode(reasoning, add_special_tokens=False))
                elif thinking:
                    reasoning, content = raw, ""
                    think_tok = int(resp.get("tokens_predicted") or 0)
                else:
                    reasoning, content, think_tok = "", raw, 0
                tok_pred = int(resp.get("tokens_predicted") or len(tok.encode(raw, add_special_tokens=False)))
                rec = {
                    "id": p["id"], "sample": s, "mode": a.mode,
                    "finish": finish, "tokens": tok_pred, "think_tokens": think_tok,
                    "wall_s": round(time.time() - ts, 1),
                }
                if a.set == "gpqa":
                    # Strict quarantine: NEVER persist raw GPQA question/reasoning/answer text
                    rec["pred_letter"] = extract_mcq_letter(content, reasoning, "ABCD")
                else:
                    rec["content"] = content
                    rec["reasoning"] = reasoning
                with lock:
                    with open(a.out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    if a.set == "gpqa":
                        os.chmod(a.out, 0o600)
                    n_done[0] += 1
                    if n_done[0] % 10 == 0 or n_done[0] == len(todo):
                        print(
                            f"[{a.set}] {n_done[0]}/{len(todo)} {p['id']} s{s} {tok_pred} tok "
                            f"({think_tok} think) {finish} {rec['wall_s']}s | elapsed {time.time()-t0:.0f}s",
                            flush=True,
                        )

            with cf.ThreadPoolExecutor(max_workers=a.par) as ex:
                for fut in cf.as_completed([ex.submit(one, *t) for t in todo]):
                    fut.result()

        elif a.backend == "hf":
            import torch
            from looper.backbones import load_base_model, detect_backbone
            from looper.model import LoopConfig, LoopedQwen35
            from looper.generate import generate

            base = load_base_model(a.model, dtype=torch.bfloat16).to("cuda").eval()
            bb = detect_backbone(base)
            if a.adapter:
                cfg_path = a.adapter.rsplit(".", 1)[0] + ".json"
                cfg = LoopConfig.from_dict(json.load(open(cfg_path)))
                lm = LoopedQwen35(base, cfg).to("cuda").eval()
                lm.load(a.adapter)
            else:
                lm = LoopedQwen35(base, LoopConfig.for_model(bb.n_layers, interval=bb.macro_block_size)).to("cuda").eval()
            omega = a.omega
            if isinstance(omega, str) and not omega.startswith(("aitken", "step:")):
                if "," in omega:
                    omega = [float(x) for x in omega.split(",")]
                else:
                    omega = float(omega)
            if isinstance(a.momentum, str) and "," in a.momentum:
                mom = [float(x) for x in a.momentum.split(",")]
            else:
                mom = float(a.momentum)

            t0 = time.time()
            preempted = [False]

            def _on_sigterm(_sig, _frame):
                if not preempted[0]:
                    preempted[0] = True
                    print("[PREEMPT] SIGTERM received; will flush current batch and exit cleanly", flush=True)

            signal.signal(signal.SIGTERM, _on_sigterm)

            # Group todo by sample index and flush every batch of a.par items so preemption loses at most 1 batch
            by_s = defaultdict(list)
            for i, p, s in todo:
                by_s[s].append((i, p))
            n_written = 0
            for s in sorted(by_s):
                pairs_s = by_s[s]
                for b0 in range(0, len(pairs_s), a.par):
                    if preempted[0]:
                        print(f"[PREEMPT] exiting cleanly after flushing {n_written}/{len(todo)} items", flush=True)
                        sys.exit(143)
                    chunk = pairs_s[b0:b0 + a.par]
                    items_c = [p for _, p in chunk]
                    gen_stats = {} if (a.exit_tau is not None or a.halt_thr is not None or a.skip_thr is not None or a.skip_thr_think is not None) else None
                    res = generate(
                        lm, tok, items_c, mode=a.hf_mode, T=a.T,
                        max_new=a.max_tokens, batch=len(items_c), temp=a.temp, top_p=a.top_p, top_k=a.top_k,
                        presence_penalty=a.presence_penalty,
                        seed=1000 * s + chunk[0][0], thinking=thinking, omega=omega, momentum=mom,
                        exit_tau=a.exit_tau, halt_thr=a.halt_thr,
                        skip_thr=a.skip_thr, skip_thr_think=a.skip_thr_think, stats=gen_stats,
                        log=lambda m, _b0=b0, _n=len(pairs_s): print(f"[{a.set} s{s} {_b0+len(items_c)}/{_n}] {m}", flush=True),
                    )
                    batch_mp = round(float(st.mean(gen_stats["exit"])), 3) if (gen_stats and gen_stats.get("exit")) else None
                    batch_skip = round(float(st.mean(gen_stats["t1_skip"])), 4) if (gen_stats and gen_stats.get("t1_skip")) else None
                    with open(a.out, "a") as f:
                        for (_, p), r in zip(chunk, res):
                            raw = r["text"]
                            if thinking and think_end_str in raw:
                                reasoning, content = raw.rsplit(think_end_str, 1)
                            elif thinking:
                                reasoning, content = raw, ""
                            else:
                                reasoning, content = "", raw
                            rec = {
                                "id": p["id"], "sample": s, "mode": a.mode,
                                "finish": r["finish"], "tokens": r["tokens"], "think_tokens": r["think_tokens"],
                                "wall_s": round(time.time() - t0, 1),
                            }
                            mp_val = r.get("mean_passes") if r.get("mean_passes") is not None else batch_mp
                            if mp_val is not None:
                                rec["mean_passes"] = round(float(mp_val), 3)
                            if batch_skip is not None:
                                rec["t1_skip_rate"] = batch_skip
                            if a.set == "gpqa":
                                rec["pred_letter"] = extract_mcq_letter(content, reasoning, "ABCD")
                            else:
                                rec["content"] = content
                                rec["reasoning"] = reasoning
                            f.write(json.dumps(rec) + "\n")
                        f.flush()
                    if a.set == "gpqa":
                        os.chmod(a.out, 0o600)
                    n_written += len(chunk)
                if preempted[0]:
                    print(f"[PREEMPT] exiting cleanly after flushing {n_written}/{len(todo)} items", flush=True)
                    sys.exit(143)

    if not a.no_grade:
        cmd_grade(a)


def cmd_grade(a):
    enforce_quarantine(a.set, a.out)
    probs = {
        p["id"]: p
        for p in load_benchmark(
            a.set, a.eval_root, a.gpqa, a.mode, a.mmlu_slice, a.lb_length, a.lb_max_ctx_chars
        )
    }
    recs = [json.loads(l) for l in open(a.out)]
    outp = a.out.replace(".jsonl", "") + ".graded.jsonl"

    tasks = [(a.set, r, probs[r["id"]]) for r in recs if r["id"] in probs]
    with cf.ProcessPoolExecutor(max_workers=a.jobs, mp_context=mp.get_context("spawn")) as ex:
        results = list(ex.map(grade_one_task, tasks, chunksize=1))

    with open(outp, "w") as f:
        for (_, r, p), (ok, why) in zip(tasks, results):
            clean = {k: v for k, v in r.items() if k not in ("content", "reasoning")}
            clean.update(ok=ok, why=why, difficulty=p.get("difficulty"))
            f.write(json.dumps(clean) + "\n")
    if a.set == "gpqa":
        os.chmod(outp, 0o600)
    cmd_summary([outp])


def cmd_summary(files: list[str]):
    for fn in files:
        rs = [json.loads(l) for l in open(fn)]
        if not rs:
            print(f"{fn}: empty")
            continue
        acc = sum(r["ok"] for r in rs) / len(rs)
        cut = sum(r["finish"] == "length" for r in rs)
        ok_t = [r["tokens"] for r in rs if r["ok"]]
        mp_vals = [r["mean_passes"] for r in rs if r.get("mean_passes") is not None]
        mp_s = f" | passes {st.mean(mp_vals):.2f}" if mp_vals else ""
        sk_vals = [r["t1_skip_rate"] for r in rs if r.get("t1_skip_rate") is not None]
        sk_s = f" (skip {100*st.mean(sk_vals):.1f}%)" if sk_vals else ""
        line = (
            f"{os.path.basename(fn)}: {sum(r['ok'] for r in rs)}/{len(rs)} = {100*acc:.1f}% | "
            f"tok mean {st.mean(r['tokens'] for r in rs):.0f} (think {st.mean(r['think_tokens'] for r in rs):.0f}), "
            f"med {st.median(r['tokens'] for r in rs):.0f}, solved {st.mean(ok_t) if ok_t else 0:.0f} | "
            f"cut {cut}{mp_s}{sk_s}"
        )
        print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "grade", "summary"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--set", choices=[
        "aime24", "aime25", "aime26", "math500", "gsm8k", "lcb",
        "humanevalp", "mbppp", "humanevalfix", "mmlu_pro", "gpqa", "longbench_v2",
    ])
    ap.add_argument("--eval-root", default="/mnt/md0/evals")
    ap.add_argument("--gpqa", default="/mnt/md0/evals-quarantine/gpqa/gpqa_diamond.csv")
    ap.add_argument("--mode", choices=["think", "direct"], default="think")
    ap.add_argument("--mmlu-slice", type=int, default=500)
    ap.add_argument("--lb-length", choices=["all", "short", "medium", "long", "short_medium"], default="all")
    ap.add_argument("--lb-max-ctx-chars", type=int, default=0, help="Middle-truncate LongBench-v2 context to this many chars (0=no truncation)")
    ap.add_argument("--backend", choices=["server", "hf"], default="server")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--model", default="/mnt/md0/models/qwen3.5-9b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--hf-mode", choices=["loop", "control"], default="loop")
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--omega", default="0.0")
    ap.add_argument("--momentum", default="0.0", help="float or comma-separated per-pass schedule e.g. 0.01,0.02,0.04,0.08")
    ap.add_argument("--exit-tau", type=float, default=None)
    ap.add_argument("--halt-thr", type=float, default=None)
    ap.add_argument("--skip-thr", type=float, default=None, help="Pass-0 T=1 SkipGateHead threshold (outside <think>, or overall if --skip-thr-think unset)")
    ap.add_argument("--skip-thr-think", type=float, default=None, help="Optional separate SkipGateHead threshold inside <think> (>1.0 disables T=1 skip inside <think>)")
    ap.add_argument("--out", default="")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--par", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=0.0, help="Flat logit penalty on generated tokens already seen (e.g. 1.5 per Qwen3.5 card)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--stop-tok", default="", help="override stop/EOS token string (auto-detected if empty)")
    ap.add_argument("--think-end-tok", default="</think>", help="closing think tag string")
    ap.add_argument("--no-grade", action="store_true")
    a = ap.parse_args()

    if a.cmd == "summary":
        cmd_summary(a.files)
    elif a.cmd == "grade":
        cmd_grade(a)
    else:
        cmd_run(a)


if __name__ == "__main__":
    main()
