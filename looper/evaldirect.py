"""Direct-answer depth curves on a looper.bench source (teacher-forced exact match of the whole answer), per task and
per difficulty level, for each adapter (loop: T = 1..t_max, plus T1L for a control).

  python -m looper.evaldirect --model DIR --adapter A.safetensors [--adapter C.safetensors] --source rg:test+bbh_track
         [--n 300] [--out OUT.json]

The shortcut floors of each task (looper.bench.RG) are printed beside the stock row; BBH is multiple choice (chance
1/3, 1/5, 1/7).
"""
import argparse, json
from collections import defaultdict

import torch

from looper import bench
from looper.model import LoopConfig, LoopedQwen35
from looper.train import depth_curve, collate, encode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", required=True)
    ap.add_argument("--source", default="v2:test+rg_chain:test")
    ap.add_argument("--n", type=int, default=300, help="items a task for rg/v2 (bbh: all 750)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    a = ap.parse_args()
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model)
    items = []
    for src in a.source.split("+"):
        items += bench.load(src, a.n if (src.startswith(("rg", "v2"))) else 0)
    groups = defaultdict(list)
    for it in items:
        groups[f"{it['task']}@{it['level']}"].append(it)
    results = {}
    pad = tok.pad_token_id or 0
    probe_x, _, _ = collate([encode(tok, it, 1024) for it in items[:8]], pad, a.device)
    for ad in a.adapter:
        cfg = LoopConfig.from_dict(json.load(open(ad.rsplit(".", 1)[0] + ".json")))
        base = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
        lm = LoopedQwen35(base, cfg).to(a.device)
        lm.load(ad)
        lm.eval()
        with torch.no_grad():
            pkw, panchor, pm0 = lm.stem(probe_x)
            tel = lm.gate_telemetry(pkw, panchor, pm0, T=cfg.t_max, include_logits=True)
        res = {"all": depth_curve(lm, tok, items, a.device, cfg.t_max, 0.0, max_len=2048), "telemetry": tel}
        for g, its in sorted(groups.items()):
            res[g] = {k: v["all"] for k, v in depth_curve(lm, tok, its, a.device, cfg.t_max, 0.0, max_len=2048).items()}
        results[ad] = res
        names = list(res["all"].keys())
        print(ad)
        print("  telemetry:", json.dumps(tel))
        print("  " + "task".ljust(14) + " ".join(f"{n:>7s}" for n in names))
        tasks = sorted({it["task"] for it in items})
        for t in tasks:
            print("  " + t[:14].ljust(14) + " ".join(f"{res['all'][n].get(t, 0):7.3f}" for n in names))
        print("  " + "all".ljust(14) + " ".join(f"{res['all'][n]['all']:7.3f}" for n in names))
        print("  " + "ce".ljust(14) + " ".join(f"{res['all'][n]['ce']:7.3f}" for n in names), flush=True)
        del lm, base
        torch.cuda.empty_cache()
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
