"""On-policy self-distillation for Qwen3.5-9B using a local llama-server (/completion).

Renders every prompt with the exact HF Qwen3.5-9B AutoTokenizer chat template, streams
generations from llama-server (both <think> and ~10% Direct mode), strictly verifies every
candidate (math_verify / exact MCQ / sandboxed Python asserts / sandboxed TACO stdin &
functional tests), and writes exact HF token IDs (`prompt_ids`, `gen_ids`, `think_tokens`)
ready for `looper.train --traces`.

Supports deterministic sharding (`--shard i/N`) and resumable append-only state so two
R9700 cards on perseus can distill in parallel and merge cleanly.

Usage:
  python -m looper.distill9b \
    --pool /mnt/md0/looper-train/pool9b.jsonl \
    --model /mnt/md0/models/qwen3.5-9b \
    --port 8091 \
    --out /mnt/md0/looper-train/traces9b.shard0.jsonl \
    --state /mnt/md0/looper-train/traces9b.shard0.state.jsonl \
    --shard 0/2 --par 12 --max-tokens 4096 --max-total-len 4096
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import re
import resource
import statistics as st
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MATH_THINK_PROMPT = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
MATH_DIRECT_PROMPT = "{problem}\n\nGive your final answer concisely within \\boxed{{}}."

ACE_SYSTEM = (
    "You are an expert Python programmer. Write clean, correct, self-contained Python code "
    "that satisfies the specification and passes all tests."
)
ACE_USER = "{problem}\n\nProvide your complete Python solution inside a single ```python ... ``` code block."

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


def choose_mode(item: dict, direct_frac: float) -> str:
    """Deterministically assign ~direct_frac of suitable items (AceCode, ARC, GSM8K) to direct mode."""
    if direct_frac <= 0.0:
        return "think"
    eligible = (
        item.get("verify") in ("python_assert", "mcq_letter")
        or item.get("source") == "gsm8k_train"
    )
    if not eligible:
        return "think"
    h = int(hashlib.blake2b(item["id"].encode(), digest_size=4).hexdigest(), 16) / float(1 << 32)
    return "direct" if h < direct_frac else "think"


def build_messages(item: dict, mode: str) -> list[dict]:
    v = item["verify"]
    if v == "math_boxed":
        tmpl = MATH_DIRECT_PROMPT if mode == "direct" else MATH_THINK_PROMPT
        return [{"role": "user", "content": tmpl.format(problem=item["prompt"])}]
    if v == "python_assert":
        return [
            {"role": "system", "content": ACE_SYSTEM},
            {"role": "user", "content": ACE_USER.format(problem=item["prompt"])},
        ]
    if v == "taco_io":
        user = f"### Question:\n{item['prompt']}\n\n"
        st_code = (item.get("starter_code") or "").strip()
        user += LCB_STARTER.format(starter=st_code) if st_code else LCB_STDIN
        user += "### Answer: (use the provided format with backticks)\n\n"
        return [{"role": "system", "content": LCB_SYSTEM}, {"role": "user", "content": user}]
    if v == "mcq_letter":
        ch = "\n".join(f"{c['label']}. {c['text']}" for c in item["choices"])
        if mode == "direct":
            user = f"{item['prompt']}\n\n{ch}\n\nPut the letter of the correct choice inside \\boxed{{}}."
        else:
            user = f"{item['prompt']}\n\n{ch}\n\nReason carefully and put the letter of the correct choice inside \\boxed{{}}."
        return [{"role": "user", "content": user}]
    raise ValueError(f"unknown verify type: {v}")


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


def extract_code_block(text: str) -> str | None:
    if not text:
        return None
    blocks = re.findall(r"```(?:python|py|Python3|python3)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else None


def _norm_math_str(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\left|\\right|\\,|\\!|\\;|\\:|\\quad|\\qquad|\s+", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s


def verify_math(ans_text: str, gold: str) -> tuple[bool, str]:
    got = extract_boxed(ans_text)
    if got is None:
        return False, "no_boxed"
    if _norm_math_str(got) == _norm_math_str(gold):
        return True, "exact_norm"
    # Numeric fast path
    try:
        fg = float(got.replace(",", ""))
        fw = float(gold.replace(",", ""))
        if abs(fg - fw) <= 1e-6 * max(1.0, abs(fw)):
            return True, "float_eq"
    except Exception:
        pass
    # Symbolic equivalence via math_verify (runs in worker process main thread -> signal safe)
    try:
        from math_verify import parse as mv_parse, verify as mv_verify
        pg = mv_parse(f"\\boxed{{{got}}}", parsing_timeout=3)
        pw = mv_parse(f"\\boxed{{{gold}}}", parsing_timeout=3)
        if pg and pw and mv_verify(pw, pg, timeout_seconds=3):
            return True, "math_verify"
    except Exception as e:
        return False, f"mv_err:{type(e).__name__}"
    return False, f"mismatch:{got[:40]}!={gold[:40]}"


def verify_mcq(ans_text: str, gold: str) -> tuple[bool, str]:
    gold = gold.strip().upper()
    got = extract_boxed(ans_text)
    if got is not None:
        m = re.search(r"\b([A-J])\b", got.upper())
        if m:
            ok = m.group(1) == gold
            return ok, f"boxed:{m.group(1)}"
        c = re.sub(r"[^A-J]", "", got.upper())
        if len(c) == 1:
            return c == gold, f"boxed_char:{c}"
    # Fallback: final "answer is X"
    m = re.search(r"(?:answer|choice)\s*(?:is|:)\s*\(?([A-J])\)?\b", ans_text, re.I)
    if m:
        got_c = m.group(1).upper()
        return got_c == gold, f"regex:{got_c}"
    return False, "no_choice"


def _subproc_limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 << 20, 32 << 20))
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


def verify_python_assert(ans_text: str, test_cases: list[str]) -> tuple[bool, str]:
    code = extract_code_block(ans_text)
    if not code:
        return False, "no_code"
    with tempfile.TemporaryDirectory(prefix="ace-") as d:
        preamble = "from typing import *\nimport math, collections, itertools, functools, heapq, bisect, re, string\n"
        full = preamble + code + "\n\n" + "\n".join(test_cases) + "\n"
        path = os.path.join(d, "sol.py")
        with open(path, "w") as f:
            f.write(full)
        try:
            p = subprocess.run(
                [sys.executable, "sol.py"],
                capture_output=True, text=True, timeout=8, cwd=d,
                preexec_fn=_subproc_limits,
                env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if p.returncode != 0:
            err = p.stderr.strip().splitlines()[-1][:80] if p.stderr else ""
            return False, f"rc={p.returncode}:{err}"
        return True, f"pass:{len(test_cases)}"


TACO_FUNC_DRIVER = """
import json as _j, sys as _s
_args = _j.loads(_s.stdin.read())
if not isinstance(_args, list):
    _args = [_args]
if 'Solution' in globals() and hasattr(Solution(), {name!r}):
    _fn = getattr(Solution(), {name!r})
else:
    _fn = globals()[{name!r}]
_r = _fn(*_args)
print(_j.dumps(_r))
"""


def verify_taco_io(ans_text: str, tests: list[dict], fn_name: str | None) -> tuple[bool, str]:
    code = extract_code_block(ans_text)
    if not code:
        return False, "no_code"
    with tempfile.TemporaryDirectory(prefix="taco-") as d:
        if fn_name:
            src = "from typing import *\nimport collections, heapq, bisect, math, itertools, functools\n" + code + "\n" + TACO_FUNC_DRIVER.format(name=fn_name)
        else:
            src = code
        with open(os.path.join(d, "sol.py"), "w") as f:
            f.write(src)
        for k, t in enumerate(tests):
            tin, tout = t["input"], t["output"]
            inp_str = tin if (not fn_name and isinstance(tin, str)) else json.dumps(tin)
            try:
                p = subprocess.run(
                    [sys.executable, "sol.py"],
                    input=inp_str, capture_output=True, text=True, timeout=6, cwd=d,
                    preexec_fn=_subproc_limits,
                    env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
                )
            except subprocess.TimeoutExpired:
                return False, f"t{k}:timeout"
            if p.returncode != 0:
                return False, f"t{k}:rc={p.returncode}"
            if not fn_name:
                want = tout if isinstance(tout, str) else json.dumps(tout)
                if not _same_out(p.stdout, want):
                    return False, f"t{k}:wa"
            else:
                try:
                    got = json.loads(p.stdout.strip().splitlines()[-1])
                    want = tout[0] if (isinstance(tout, list) and len(tout) == 1 and not isinstance(got, list)) else tout
                    if isinstance(want, str):
                        try:
                            want = json.loads(want)
                        except Exception:
                            pass
                except Exception:
                    return False, f"t{k}:parse"
                if got != want:
                    return False, f"t{k}:wa"
        return True, f"pass:{len(tests)}"


def grade_one(payload: tuple[dict, str]) -> tuple[bool, str]:
    item, ans_text = payload
    v = item["verify"]
    if v == "math_boxed":
        return verify_math(ans_text, item["answer"])
    if v == "mcq_letter":
        return verify_mcq(ans_text, item["answer"])
    if v == "python_assert":
        return verify_python_assert(ans_text, item["test_cases"])
    if v == "taco_io":
        return verify_taco_io(ans_text, item["tests"], item.get("fn_name"))
    return False, f"unknown_verify:{v}"


def post_completion(port: int, prompt: str, max_tokens: int, temp: float, top_p: float, top_k: int, seed: int,
                    stop_tok: str = "<|im_end|>") -> dict:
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
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    return json.loads(OPENER.open(req, timeout=1800).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", required=True, help="append-only status log for resume")
    ap.add_argument("--shard", default="0/1", help="shard index/total, e.g. 0/2")
    ap.add_argument("--limit", type=int, default=0, help="optional max items in this shard")
    ap.add_argument("--par", type=int, default=12, help="concurrent requests to llama-server")
    ap.add_argument("--grade-jobs", type=int, default=6, help="worker processes for verification")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-direct-tokens", type=int, default=1024)
    ap.add_argument("--max-total-len", type=int, default=4096, help="drop traces exceeding this prompt+gen token len")
    ap.add_argument("--direct-frac", type=float, default=0.10)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--stop-tok", default="", help="override stop/EOS token string (auto-detected if empty)")
    ap.add_argument("--think-end-tok", default="</think>", help="closing think tag string")
    a = ap.parse_args()

    sh_idx, sh_tot = (int(x) for x in a.shard.split("/"))
    assert 0 <= sh_idx < sh_tot

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.stop_tok:
        stop_str = a.stop_tok
    else:
        cand = tok.convert_tokens_to_ids("<|im_end|>")
        stop_str = "<|im_end|>" if (cand is not None and cand != tok.unk_token_id) else (tok.eos_token or "<|im_end|>")
    im_end_id = int(tok.convert_tokens_to_ids(stop_str) if tok.convert_tokens_to_ids(stop_str) is not None else tok.eos_token_id)
    think_end_str = a.think_end_tok

    # Verify HF tokenizer and llama-server tokenize Qwen3.5 chat special tokens identically
    probe_s = tok.apply_chat_template(
        [{"role": "user", "content": "What is 2+2?"}],
        add_generation_prompt=True, enable_thinking=True, tokenize=False,
    )
    hf_ids = tok.encode(probe_s, add_special_tokens=False)
    req = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/tokenize",
        json.dumps({"content": probe_s, "add_special": False, "parse_special": True}).encode(),
        {"Content-Type": "application/json"},
    )
    srv_ids = json.loads(OPENER.open(req, timeout=60).read())["tokens"]
    if hf_ids != srv_ids:
        raise RuntimeError(f"Tokenizer mismatch! HF={hf_ids} vs llama-server={srv_ids}")
    print(f"Tokenizer parity verified ({len(hf_ids)} tokens exact match).", flush=True)

    all_items = [json.loads(l) for l in open(a.pool)]
    shard_items = [it for i, it in enumerate(all_items) if i % sh_tot == sh_idx]
    if a.limit > 0:
        shard_items = shard_items[:a.limit]

    done_ids = set()
    if os.path.exists(a.state):
        for l in open(a.state):
            try:
                done_ids.add(json.loads(l)["id"])
            except Exception:
                pass
    todo = [(i, it) for i, it in enumerate(shard_items) if it["id"] not in done_ids]
    print(f"shard {a.shard}: {len(shard_items)} total, {len(done_ids)} already done, {len(todo)} to go", flush=True)
    if not todo:
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)

    counts = Counter()
    think_lens = []
    t0 = time.time()
    n_done = 0

    def gen_one(idx: int, item: dict):
        mode = choose_mode(item, a.direct_frac)
        msgs = build_messages(item, mode)
        prompt_str = tok.apply_chat_template(
            msgs, add_generation_prompt=True, enable_thinking=(mode == "think"), tokenize=False
        )
        prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
        rem_budget = a.max_total_len - len(prompt_ids) - 16
        if rem_budget < 256:
            return item, mode, prompt_ids, None, "prompt_too_long", 0.0
        n_pred = min(a.max_direct_tokens if mode == "direct" else a.max_tokens, rem_budget)
        ts = time.time()
        resp = post_completion(a.port, prompt_str, n_pred, a.temp, a.top_p, a.top_k, a.seed + idx, stop_tok=stop_str)
        dt = time.time() - ts
        return item, mode, prompt_ids, resp, None, dt

    with cf.ThreadPoolExecutor(max_workers=a.par) as gen_ex, \
         cf.ProcessPoolExecutor(max_workers=a.grade_jobs, mp_context=mp.get_context("spawn")) as gr_ex, \
         open(a.out, "a") as fout, \
         open(a.state, "a") as fstate:

        # Submit with bounded queue (2 * par) so memory stays small and progress streams steadily
        it_iter = iter(todo)
        in_flight = set()

        def fill():
            while len(in_flight) < a.par * 2:
                try:
                    idx, item = next(it_iter)
                except StopIteration:
                    break
                in_flight.add(gen_ex.submit(gen_one, idx, item))

        fill()
        while in_flight:
            done_futs, in_flight = cf.wait(in_flight, return_when=cf.FIRST_COMPLETED)
            fill()
            for fut in done_futs:
                item, mode, prompt_ids, resp, err, dt = fut.result()
                n_done += 1
                if err is not None:
                    status, why, keep = "skip", err, False
                    think_tok, gen_tok = 0, 0
                else:
                    stop_type = resp.get("stop_type", "")
                    stopped_limit = bool(resp.get("stopped_limit")) or stop_type == "limit"
                    raw = resp.get("content") or ""
                    if stopped_limit:
                        status, why, keep = "limit", f"stop_type={stop_type}", False
                        think_tok, gen_tok = 0, int(resp.get("tokens_predicted") or 0)
                    elif mode == "think" and think_end_str not in raw:
                        status, why, keep = "no_think_end", f"missing_{think_end_str}", False
                        think_tok, gen_tok = 0, int(resp.get("tokens_predicted") or 0)
                    else:
                        if mode == "think":
                            think_part, ans_part = raw.rsplit(think_end_str, 1)
                        else:
                            think_part, ans_part = "", raw
                        ok, why = gr_ex.submit(grade_one, (item, ans_part)).result()
                        gen_ids = tok.encode(raw, add_special_tokens=False) + [im_end_id]
                        think_tok = len(tok.encode(think_part, add_special_tokens=False)) if think_part else 0
                        gen_tok = len(gen_ids)
                        if not ok:
                            status, keep = "wrong", False
                        elif len(prompt_ids) + gen_tok > a.max_total_len:
                            status, why, keep = "too_long", f"total={len(prompt_ids)+gen_tok}", False
                        else:
                            status, keep = "ok", True
                            trace = {
                                "id": item["id"],
                                "domain": item["domain"],
                                "source": item["source"],
                                "difficulty": item.get("difficulty"),
                                "mode": mode,
                                "prompt_ids": prompt_ids,
                                "gen_ids": gen_ids,
                                "think_tokens": think_tok,
                                "total_tokens": len(prompt_ids) + gen_tok,
                            }
                            fout.write(json.dumps(trace) + "\n")
                            fout.flush()
                            if mode == "think":
                                think_lens.append(think_tok)

                counts[status] += 1
                counts[f"{item['domain']}:{status}"] += 1
                fstate.write(json.dumps({
                    "id": item["id"], "domain": item["domain"], "source": item["source"],
                    "mode": mode, "status": status, "why": why,
                    "gen_tok": gen_tok, "think_tok": think_tok, "wall_s": round(dt, 1),
                }) + "\n")
                fstate.flush()

                if n_done % 25 == 0 or n_done == len(todo):
                    el = time.time() - t0
                    rate = n_done / max(el, 1e-6) * 3600
                    med_th = st.median(think_lens) if think_lens else 0
                    print(
                        f"[{a.shard}] {n_done}/{len(todo)} ok={counts['ok']} wrong={counts['wrong']} "
                        f"limit={counts['limit']} skip={counts['skip']+counts['no_think_end']+counts['too_long']} "
                        f"| med_think={med_th:.0f} | {rate:.0f} items/hr | elapsed={el/60:.1f}m",
                        flush=True,
                    )

    print(f"\n=== DISTILL SHARD {a.shard} DONE in {(time.time()-t0)/60:.1f}m ===", flush=True)
    print(json.dumps(dict(counts), indent=2), flush=True)


if __name__ == "__main__":
    main()
