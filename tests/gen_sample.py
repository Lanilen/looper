"""Sampled thinking generation on a few GSM8K test items at T=1 (stock), as the trace stage runs it: finish reasons,
thinking lengths, accuracy, and the start and the tail of some answers (12-02: p_think_bench's traces on 1920X + R9700 got
29/3000 right with the median at the 4,096 cap; is the ROCm decode path sane?).
  LOOPER_N=16 LOOPER_MAX_NEW=4096 python tests/gen_sample.py
"""
import os, sys, statistics as st
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from looper.model import LoopConfig, LoopedQwen35
from looper.generate import generate
from looper import bench

PATH = os.environ.get("LOOPER_MODEL", "/mnt/md0/models/qwen3.5-0.8b")
N = int(os.environ.get("LOOPER_N", "16"))
MAX_NEW = int(os.environ.get("LOOPER_MAX_NEW", "4096"))


def main():
    tok = AutoTokenizer.from_pretrained(PATH)
    base = Qwen3_5ForCausalLM.from_pretrained(PATH, dtype=torch.bfloat16).cuda().eval()
    lm = LoopedQwen35(base, LoopConfig.for_model(base.config.num_hidden_layers)).cuda()
    items = bench.load("gsm8k:test", N)
    # greedy, short: does the start read as sensible thinking?
    res = generate(lm, tok, items[:2], mode="loop", T=1, max_new=160, batch=2, temp=0.0)
    for r in res:
        print("  greedy start:", repr(r["text"][:600]), flush=True)
    res = generate(lm, tok, items, mode="loop", T=1, max_new=MAX_NEW, batch=N, seed=0)
    ok = [r["finish"] == "stop" and bench.check(it, r["text"]) for it, r in zip(items, res)]
    fin = [r["finish"] for r in res]
    th = [r["think_tokens"] for r in res]
    print(f"  sampled: right {sum(ok)}/{N}, stopped {fin.count('stop')}, cut {fin.count('length')}, thinking median "
          f"{st.median(th):.0f} mean {st.mean(th):.0f}, closed </think> {sum('</think>' in r['text'] for r in res)}",
          flush=True)
    for it, r in list(zip(items, res))[:3]:
        print(f"  [{r['finish']}, {r['think_tokens']} thinking] answer {it['answer']!r}; tail:", repr(r["text"][-500:]),
              flush=True)


if __name__ == "__main__":
    main()
