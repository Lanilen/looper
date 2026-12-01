"""Accuracy and thinking length from generated answers, by depth: a loop adapter at T = 1..t_max (T=1 = the stock
model) and a no-loop control adapter, on test-split tasks with thinking on.

  python -m looper.evalgen --model DIR --loop A.safetensors [--control C.safetensors] [--n 50] [--steps 3,16]
"""
import argparse, json, statistics as st

import torch

from looper.model import LoopConfig, LoopedQwen35
from looper import tasks as T_
from looper.generate import generate, final_answer
from looper import bench


def table(name, items, res, check=None):
    """acc: strict, an answer counts only if the model finished (stop) and closed its thinking; acc_loose: the last
    integer of whatever was written (a truncated answer's last number can match by luck: the answer spaces are small).
    rows: per item (task, steps, answer, got, finish, thinking tokens) for later analysis."""
    if check:      # a looper.bench source: its own checker on the text after the thinking
        got = [bench.answer_text(r["text"])[-80:] for r in res]
        loose = [check(it, r["text"]) for it, r in zip(items, res)]
    else:
        got = [final_answer(r["text"]) for r in res]
        loose = [g == it["answer"] for g, it in zip(got, items)]
    done = [r["finish"] == "stop" and "</think>" in r["text"] for r in res]
    ok = [l and d for l, d in zip(loose, done)]
    th = [r["think_tokens"] for r in res]
    cut = sum(r["finish"] == "length" for r in res)
    by = {}
    for it, o in zip(items, ok):
        by.setdefault(it["task"], []).append(o)
    line = (f"  {name:9s} acc {100 * sum(ok) / len(ok):5.1f}% (loose {100 * sum(loose) / len(loose):5.1f}%) | thinking mean "
            f"{st.mean(th):6.0f} median {st.median(th):6.0f} | cut {cut:3d} | "
            + " ".join(f"{t} {100 * sum(v) / len(v):4.1f}" for t, v in sorted(by.items())))
    print(line, flush=True)
    rows = [{"task": it["task"], "steps": it.get("steps", it.get("level")), "answer": it["answer"], "got": g,
             "ok": bool(l and d), "finish": r["finish"], "think": r["think_tokens"], "tokens": r["tokens"]}
            for it, r, g, l, d in zip(items, res, got, loose, done)]
    return {"acc": sum(ok) / len(ok), "acc_loose": sum(loose) / len(loose), "think_mean": st.mean(th),
            "think_median": st.median(th), "cut": cut, "by_task": {t: sum(v) / len(v) for t, v in by.items()},
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--loop", required=True)
    ap.add_argument("--control")
    ap.add_argument("--n", type=int, default=50, help="items per task")
    ap.add_argument("--steps", default="3,16")
    ap.add_argument("--max-new", type=int, default=3072)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--depths", default="", help="loop depths to run, e.g. 1,2,3,4,5,6,7 (default 1..t_max; beyond "
                    "t_max the last pass slot is reused: extrapolation)")
    ap.add_argument("--source", default="tasks", help="tasks (our puzzles, --n a task) or looper.bench sources joined "
                    "by + (gsm8k:test, math500, bbh_track; --n items in all per source, 0 = every one)")
    ap.add_argument("--out")
    a = ap.parse_args()
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.source == "tasks":
        items, check = T_.build(a.n, T_.SPLITS["test"] + 5, tuple(int(x) for x in a.steps.split(","))), None
    else:
        items, check = [], bench.check
        for src in a.source.split("+"):
            items += bench.load(src, a.n)
    out = {}
    runs = [(a.loop, "loop")] + ([(a.control, "control")] if a.control else [])
    for path, kind in runs:
        cfg = LoopConfig.from_dict(json.load(open(path.rsplit(".", 1)[0] + ".json")))
        base = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
        lm = LoopedQwen35(base, cfg).to("cuda")
        lm.load(path)
        depths = [int(x) for x in a.depths.split(",")] if a.depths else list(range(1, cfg.t_max + 1))
        variants = [("T%d" % T, "loop", T) for T in depths] if kind == "loop" else [("T1L", "control", 1)]
        for name, mode, T in variants:
            res = generate(lm, tok, items, mode=mode, T=T, max_new=a.max_new, batch=a.batch, seed=7)
            out[name] = table(name, items, res, check)
        del lm, base
        torch.cuda.empty_cache()
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
