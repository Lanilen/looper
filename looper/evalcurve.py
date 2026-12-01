"""The depth curve of saved adapters, split by task length (in range and beyond the training range).

  python -m looper.evalcurve --model DIR --adapter A.safetensors [--adapter B.safetensors ...] [--n 60]
         [--buckets 3-5,6-8,9-10,11-13,14-16] [--t-max 5]

For each adapter: teacher-forced answer exact-match at T = 1..t_max and the no-loop row T1L, per task and per bucket
of program length (steps). The config is read from the adapter's .json. Items come from the test split's seed.
"""
import argparse, json, random

import torch

from looper.model import LoopConfig, LoopedQwen35
from looper import tasks as T_
from looper.train import depth_curve


def items_for(lo, hi, n, seed):
    rng = random.Random(seed)
    out = []
    for name, gen in T_.GENS.items():
        for _ in range(n):
            k = rng.randint(lo, hi)
            p, a = gen(rng, k)
            out.append({"task": name, "prompt": p, "answer": a, "steps": k})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", required=True)
    ap.add_argument("--n", type=int, default=60, help="items per task per bucket")
    ap.add_argument("--buckets", default="3-5,6-8,9-10,11-13,14-16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model)
    buckets = [tuple(int(x) for x in b.split("-")) for b in a.buckets.split(",")]
    results = {}
    for ad in a.adapter:
        cfg = LoopConfig.from_dict(json.load(open(ad.rsplit(".", 1)[0] + ".json")))
        base = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
        lm = LoopedQwen35(base, cfg).to(a.device)
        lm.load(ad)
        lm.eval()
        res = {}
        for i, (lo, hi) in enumerate(buckets):
            its = items_for(lo, hi, a.n, T_.SPLITS["test"] + 1000 * i)
            res[f"{lo}-{hi}"] = depth_curve(lm, tok, its, a.device, cfg.t_max, 0.0)
        results[ad] = res
        print(ad)
        names = list(next(iter(res.values())).keys())
        print("  steps  " + " ".join(f"{n:>6s}" for n in names))
        for b, c in res.items():
            print(f"  {b:6s} " + " ".join(f"{c[n]['all']:6.3f}" for n in names), flush=True)
        del lm, base
        torch.cuda.empty_cache()
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
