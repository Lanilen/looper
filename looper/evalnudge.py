"""The nudging variants on a trained loop adapter, with thinking on (generated answers):
  readout at a fixed depth with LoopCD (omega 0 / 0.15 / 0.3 at T3, T5),
  a simulated per-token exit (read out at the first pass whose step is under tau, nudged or not; tau from the
  adapter's own step distribution), and fixed momentum at every transition (inference only).
  python -m looper.evalnudge --model DIR --loop A.safetensors [--n 30] [--steps 3,16] [--out F.json]
"""
import argparse, json, statistics as st

import torch

from looper.model import LoopConfig, LoopedQwen35
from looper import tasks as T_
from looper.generate import generate
from looper.evalgen import table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--loop", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--steps", default="3,16")
    ap.add_argument("--max-new", type=int, default=3072)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--variants", default="", help="comma name prefixes to run after the T_max run (e.g. exit,T2); "
                    "default all")
    ap.add_argument("--out")
    a = ap.parse_args()
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model)
    items = T_.build(a.n, T_.SPLITS["test"] + 9, tuple(int(x) for x in a.steps.split(",")))
    cfg = LoopConfig(**json.load(open(a.loop.rsplit(".", 1)[0] + ".json")))
    base = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    lm = LoopedQwen35(base, cfg).to("cuda")
    lm.load(a.loop)
    Tm = cfg.t_max
    run = lambda **k: generate(lm, tok, items, mode="loop", max_new=a.max_new, batch=a.batch, seed=11, **k)
    out = {}
    # the step distribution at T_max (never exits: tau 0)
    stats = {}
    res = run(T=Tm, exit_tau=0.0, stats=stats)
    out[f"T{Tm}"] = table(f"T{Tm}", items, res)
    steps = torch.cat(stats["steps"], 1)   # (T-1, tokens)
    qs = {p + 2: [round(float(steps[p].quantile(q)), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)] for p in range(steps.shape[0])}
    print("  step ||m_p - m_p-1|| / ||m_p|| quantiles (10/25/50/75/90%) by passes used:", json.dumps(qs), flush=True)
    pooled = steps[:-1].flatten() if steps.shape[0] > 1 else steps.flatten()
    taus = [round(float(pooled.quantile(q)), 4) for q in (0.3, 0.6)]
    out["step_quantiles"] = qs
    variants = [("T2", dict(T=2))]
    for T in (3, Tm):
        for om in (0.15, 0.3):
            variants.append((f"T{T}+cd{om}", dict(T=T, omega=om)))
    for tau in taus:
        for om in (0.0, 0.15):
            variants.append((f"exit{tau}" + (f"+cd{om}" if om else ""), dict(T=Tm, exit_tau=tau, omega=om)))
    for mo in (0.15, 0.3):
        variants.append((f"T{Tm}+mom{mo}", dict(T=Tm, momentum=mo)))
    # the user 12-01: 0.15 spread as 1 + 2 + 4 + 8 over the transitions (a doubling schedule summing to 0.15)
    dbl = [0.15 * 2 ** i / (2 ** (Tm - 1) - 1) for i in range(Tm - 1)]
    variants.append((f"T{Tm}+dbl0.15", dict(T=Tm, momentum=dbl)))
    # an adjusted readout nudge per token from the observed convergence ratio (Aitken): free, no training
    for mx in (0.3, 1.0):
        variants.append((f"T{Tm}+aitken{mx}", dict(T=Tm, omega=f"aitken:{mx}")))
    for tau in taus:
        variants.append((f"exit{tau}+aitken0.3", dict(T=Tm, exit_tau=tau, omega="aitken:0.3")))
    if a.variants:
        keep = tuple(a.variants.split(","))
        variants = [(n, k) for n, k in variants if n.startswith(keep)]
    for name, kw in variants:
        stats = {}
        res = run(stats=stats, **kw)
        r = table(name, items, res)
        if "exit" in stats:
            r["passes_mean"] = st.mean(stats["exit"])
            print(f"      passes used per token: mean {r['passes_mean']:.2f}", flush=True)
        out[name] = r
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
