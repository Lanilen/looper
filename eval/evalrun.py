#!/usr/bin/env python3
"""The looped 9B's baseline evals against a running llama-server (stdlib only, plus pyarrow for AIME's parquet).

  evalrun.py gen   --port P --set aime|lcb --data PATH --out OUT.jsonl [--samples K] [--par N] [--max-tokens T]
                   [--temp 0.6 --top-p 0.95 --top-k 20] [--limit N]
  evalrun.py grade --set aime|lcb --data PATH --out OUT.jsonl [--jobs J]     -> OUT.graded.jsonl + a summary line
  evalrun.py summary OUT.graded.jsonl...

gen: every (problem, sample) not yet in OUT (so a stopped run resumes), --par requests at a time (the server's -np),
seed 1000*sample + problem index. Each line keeps the answer, the thinking, finish reason, completion tokens, thinking
tokens (the server's /tokenize of the reasoning text), and the server's timings.
AIME 2025 (MathArena/aime_2025, 30 problems): Qwen's math prompt, the answer is the last \\boxed{} of the answer text
(the thinking if the answer has none), as an integer.
LiveCodeBench v6 (code_generation_lite test6.jsonl): LCB's own prompt for chat models; the last ```python block of the
answer runs against the public and private tests (stdin programs: output lines compared, numbers with 1e-6;
functional: Solution().<func_name>(*args) with each argument a JSON line, the result compared as JSON). Tests run in a
temp dir with CPU, memory and file limits, one process a test, 10 s each, stopping at the first failure. The private
tests are base64(zlib(pickle(json))): unpickled with a loader that refuses every class, so only plain strings come out.
"""
import argparse, base64, concurrent.futures as cf, json, os, pickle, re, resource, statistics as st, subprocess, sys
import tempfile, threading, time, urllib.request, zlib

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

AIME_PROMPT = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
              "generate a correct Python program that matches the specification and passes all tests.")
LCB_STARTER = ("### Format: You will use the following starter code to write the solution to the problem and enclose "
               "your code within delimiters.\n```python\n{starter}\n```\n\n")
LCB_STDIN = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
             "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
             "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n"
             "# YOUR CODE HERE\n```\n\n")


class _NoClasses(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def lcb_private(s):
    try:
        return json.loads(s)
    except Exception:
        raw = zlib.decompress(base64.b64decode(s.encode()))
        import io
        return json.loads(_NoClasses(io.BytesIO(raw)).load())


def load(set_, path):
    if set_ == "aime":
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
        return [{"id": f"aime-{r['problem_idx']}", "messages": [{"role": "user", "content": AIME_PROMPT.format(problem=r["problem"])}],
                 "answer": int(r["answer"])} for r in rows]
    out = []
    for l in open(path):
        r = json.loads(l)
        user = f"### Question:\n{r['question_content']}\n\n"
        user += LCB_STARTER.format(starter=r["starter_code"]) if r["starter_code"].strip() else LCB_STDIN
        user += "### Answer: (use the provided format with backticks)\n\n"
        out.append({"id": f"lcb-{r['question_id']}", "messages": [{"role": "system", "content": LCB_SYSTEM}, {"role": "user", "content": user}],
                    "difficulty": r["difficulty"], "date": r["contest_date"], "row": r})
    return out


def post(port, path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(OPENER.open(req, timeout=timeout).read())


def gen(a):
    probs = load(a.set, a.data)[: a.limit or None]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                x = json.loads(l); done.add((x["id"], x["sample"]))
            except Exception:
                pass
    todo = [(i, p, s) for s in range(a.samples) for i, p in enumerate(probs) if (p["id"], s) not in done]
    print(f"{len(todo)} requests to go ({len(done)} done)", flush=True)
    lock = threading.Lock()
    t0 = time.time()
    n = [0]

    def one(i, p, s):
        body = {"messages": p["messages"], "max_tokens": a.max_tokens, "temperature": a.temp, "top_p": a.top_p,
                "top_k": a.top_k, "seed": 1000 * s + i}
        t = time.time()
        x = post(a.port, "/v1/chat/completions", body, 4 * 3600)
        m, c = x["choices"][0]["message"], x["choices"][0]
        reasoning = m.get("reasoning_content") or ""
        think = len(post(a.port, "/tokenize", {"content": reasoning}, 600)["tokens"]) if reasoning else 0
        rec = {"id": p["id"], "sample": s, "content": m.get("content") or "", "reasoning": reasoning,
               "finish": c.get("finish_reason"), "tokens": x["usage"]["completion_tokens"], "think_tokens": think,
               "prompt_tokens": x["usage"]["prompt_tokens"], "wall_s": round(time.time() - t, 1), "timings": x.get("timings")}
        with lock:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            n[0] += 1
            print(f"{n[0]}/{len(todo)} {p['id']} s{s} {rec['tokens']} tok ({think} think) {rec['finish']} "
                  f"{rec['wall_s']} s, elapsed {time.time() - t0:.0f} s", flush=True)

    with cf.ThreadPoolExecutor(a.par) as ex:
        for f in cf.as_completed([ex.submit(one, *t) for t in todo]):
            f.result()


def boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
        k += 1
    return None


def aime_int(s):
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}|\\,|\\!|\$|\s", "", s).replace("^\\circ", "").replace("^{\\circ}", "")
    m = re.fullmatch(r"0*(\d{1,3})(?:\.0*)?", s)
    return int(m.group(1)) if m else None


def code_block(text):
    blocks = re.findall(r"```(?:python|py|Python3|python3)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else None


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    os.setsid()


def same_out(got, want):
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


def run_tests(code, tests, func_name):
    with tempfile.TemporaryDirectory(prefix="lcb-") as d:
        src = code if func_name is None else code + "\n" + FUNC_DRIVER.format(name=func_name)
        if func_name is not None and "from typing" not in src:
            src = "from typing import *\nimport collections, heapq, bisect, math, itertools, functools\n" + src
        open(f"{d}/sol.py", "w").write(src)
        for k, t in enumerate(tests):
            try:
                p = subprocess.run([sys.executable, "sol.py"], input=t["input"], capture_output=True, text=True,
                                   timeout=10, cwd=d, preexec_fn=limits, env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"})
            except subprocess.TimeoutExpired:
                return False, f"test {k}: timeout"
            if p.returncode != 0:
                return False, f"test {k}: exit {p.returncode}: {p.stderr.strip().splitlines()[-1:] if p.stderr else ''}"
            if func_name is None:
                if not same_out(p.stdout, t["output"]):
                    return False, f"test {k}: wrong answer"
            else:
                try:
                    got, want = json.loads(p.stdout.strip().splitlines()[-1]), json.loads(t["output"])
                except Exception:
                    return False, f"test {k}: unreadable output"
                if json.loads(json.dumps(got)) != json.loads(json.dumps(want)):
                    return False, f"test {k}: wrong answer"
        return True, f"{len(tests)} tests"


def grade_lcb(args):
    rec, row = args
    code = code_block(rec["content"]) or code_block(rec["reasoning"] or "")
    if code is None:
        return False, "no code block"
    meta = json.loads(row["metadata"] or "{}")
    tests = json.loads(row["public_test_cases"]) + lcb_private(row["private_test_cases"])
    func = meta.get("func_name") if any(t.get("testtype") == "functional" for t in tests) else None
    return run_tests(code, tests, func)


def grade(a):
    probs = {p["id"]: p for p in load(a.set, a.data)}
    recs = [json.loads(l) for l in open(a.out)]
    outp = a.out.replace(".jsonl", "") + ".graded.jsonl"
    if a.set == "aime":
        res = []
        for r in recs:
            got = aime_int(boxed(r["content"])) if boxed(r["content"]) else aime_int(boxed(r["reasoning"] or ""))
            res.append((got == probs[r["id"]]["answer"], f"got {got}, want {probs[r['id']]['answer']}"))
    else:
        with cf.ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(grade_lcb, [(r, probs[r["id"]]["row"]) for r in recs], chunksize=1))
    with open(outp, "w") as f:
        for r, (ok, why) in zip(recs, res):
            r = {k: v for k, v in r.items() if k not in ("content", "reasoning")}
            r.update(ok=ok, why=why, difficulty=probs[r["id"]].get("difficulty"))
            f.write(json.dumps(r) + "\n")
    summary([outp])


def summary(files):
    for fn in files:
        rs = [json.loads(l) for l in open(fn)]
        if not rs:
            print(f"{fn}: empty"); continue
        acc = sum(r["ok"] for r in rs) / len(rs)
        cut = sum(r["finish"] == "length" for r in rs)
        ok_t = [r["tokens"] for r in rs if r["ok"]]
        line = (f"{os.path.basename(fn)}: {sum(r['ok'] for r in rs)}/{len(rs)} = {100 * acc:.1f}% | tokens mean "
                f"{st.mean(r['tokens'] for r in rs):.0f} (thinking {st.mean(r['think_tokens'] for r in rs):.0f}), "
                f"median {st.median(r['tokens'] for r in rs):.0f}, solved {st.mean(ok_t) if ok_t else 0:.0f} | cut at "
                f"the cap {cut}")
        diffs = sorted({r.get("difficulty") for r in rs if r.get("difficulty")})
        if diffs:
            line += " | " + ", ".join(f"{d} {sum(r['ok'] for r in rs if r.get('difficulty') == d)}/"
                                     f"{sum(1 for r in rs if r.get('difficulty') == d)}" for d in diffs)
        print(line, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "grade", "summary"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--set", choices=["aime", "lcb"])
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--par", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    {"gen": gen, "grade": grade, "summary": lambda a: summary(a.files)}[a.cmd](a)
