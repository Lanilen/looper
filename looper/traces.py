"""Self-distilled thinking traces: the stock model (T=1) thinks through train-split tasks; keep, per prompt, the
shortest correct trace that stopped on its own (the recipe's self-distillation, biased to short).

  python -m looper.traces --model DIR --out traces.jsonl [--n 1000] [--samples 2] [--max-new 3072] [--steps 3,10]
Lines: {"task", "steps", "answer", "prompt_ids", "gen_ids", "think_tokens"}; the stock accuracy and thinking length
are printed (the T=1 row of the table).
"""
import argparse, json, statistics as st

import torch

from looper.model import LoopConfig, LoopedQwen35
from looper import tasks as T_
from looper.generate import generate, final_answer, _prompt_ids
from looper import bench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000, help="prompts per task")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=3072)
    ap.add_argument("--steps", default="3,10")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--source", default="tasks", help="tasks (our puzzles) or a looper.bench source, e.g. gsm8k:train, "
                    "math:train (--n = prompts in all, 0 = every one)")
    a = ap.parse_args()
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model)
    base = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    lm = LoopedQwen35(base, LoopConfig.for_model(base.config.num_hidden_layers)).to("cuda")
    if a.source == "tasks":
        items = T_.build(a.n, T_.SPLITS["train"] + 7, tuple(int(x) for x in a.steps.split(",")))
        right = lambda it, r: final_answer(r["text"]) == it["answer"]
    else:
        items = []
        for src in a.source.split("+"):
            items += bench.load(src, a.n)
        right = lambda it, r: bench.check(it, r["text"])
    for i, it in enumerate(items):
        it["id"] = i
    best, n_ok, n_all, thinks = {}, 0, 0, []
    for s in range(a.samples):
        res = generate(lm, tok, items, mode="loop", T=1, max_new=a.max_new, batch=a.batch, seed=1000 * s,
                       log=lambda m: print(m, flush=True))
        for it, r in zip(items, res):
            ok = r["finish"] == "stop" and right(it, r)
            n_ok += ok; n_all += 1; thinks.append(r["think_tokens"])
            if ok and (it["id"] not in best or r["tokens"] < len(best[it["id"]]["gen_ids"])):
                best[it["id"]] = {"task": it["task"], "steps": it.get("steps", it.get("level")), "answer": it["answer"],
                                  "prompt_ids": _prompt_ids(tok, it, True), "gen_ids": r["gen_ids"],
                                  "think_tokens": r["think_tokens"]}
        print(f"sample {s}: stock accuracy {n_ok}/{n_all}, thinking mean {st.mean(thinks):.0f} median "
              f"{st.median(thinks):.0f} tokens", flush=True)
    with open(a.out, "w") as f:
        for v in best.values():
            f.write(json.dumps(v) + "\n")
    kept = list(best.values())
    print(f"kept {len(kept)} traces of {len(items)} prompts; their thinking mean "
          f"{st.mean(k['think_tokens'] for k in kept):.0f}, median {st.median(k['think_tokens'] for k in kept):.0f}", flush=True)


if __name__ == "__main__":
    main()
