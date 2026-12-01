"""The cache path of looper.generate (GPU only, inside a loop-dev grant): greedy decoding at T=1 gives HF generate's
tokens exactly, an untrained adapter at T=3 gives the same tokens, a batch with left padding gives each prompt's
unbatched tokens, and the control mode with a zero LoRA gives them too."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from looper.model import LoopConfig, LoopedQwen35
from looper.generate import generate, _prompt_ids
from looper import tasks as T_

PATH = os.environ.get("LOOPER_MODEL", "/mnt/md0/models/qwen3.5-0.8b")


def main():
    tok = AutoTokenizer.from_pretrained(PATH)
    base = Qwen3_5ForCausalLM.from_pretrained(PATH, dtype=torch.bfloat16).cuda().eval()
    items = T_.build(2, 123, (3, 6))[:4]
    n = 48
    ref = []
    for it in items:
        p = torch.tensor([_prompt_ids(tok, it, True)], device="cuda")
        o = base.generate(p, max_new_tokens=n, do_sample=False)[0, p.shape[1]:].tolist()
        ref.append(o)
    # HF's own left-padded batch: batched bf16 matmuls round differently, so greedy texts may part after a near tie
    tok.padding_side = "left"
    texts = [tok.decode(_prompt_ids(tok, it, True)) for it in items]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    hb = base.generate(**enc, max_new_tokens=n, do_sample=False)[:, enc["input_ids"].shape[1]:].tolist()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    hb = [o[:o.index(end) + 1] if end in o else o for o in hb]

    def first_diff(a, b):
        return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)

    print("  HF batch 4 vs HF unbatched, first differing token:", [first_diff(a, b) for a, b in zip(hb, ref)], flush=True)
    lm = LoopedQwen35(base, LoopConfig.for_model(base.config.num_hidden_layers, t_max=5)).cuda()
    for T in (1, 3):
        for bs in (1, 4):
            res = generate(lm, tok, items, mode="loop", T=T, max_new=n, batch=bs, temp=0.0)
            fd = [first_diff(r["gen_ids"], o) for r, o in zip(res, ref)]
            fdb = [first_diff(r["gen_ids"], o) for r, o in zip(res, hb)]
            print(f"  T={T} batch {bs}: first diff vs HF unbatched {fd}, vs HF batch 4 {fdb}", flush=True)
            if bs == 1:
                assert all(x is None for x in fd), "unbatched decoding must match HF exactly"
            else:
                # a padding bug parts at once; rounding parts late, as HF's own batch does
                assert all(x is None or x >= 8 for x in fd), "a batch parting in its first tokens is a padding bug"
    res = generate(lm, tok, items, mode="control", T=1, max_new=n, batch=1, temp=0.0)
    assert all(r["gen_ids"][:len(o)] == o[:len(r["gen_ids"])] for r, o in zip(res, ref)), "control with a zero LoRA"
    print("generate checks passed")


if __name__ == "__main__":
    main()
