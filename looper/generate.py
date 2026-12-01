"""Batched sampling from a looped Qwen3.5 with a cache per pass (left padding, thinking on or off).

`generate(lm, tok, items, mode, T, ...)` -> one dict per item: the generated token ids, the text, the thinking token
count (tokens before </think>), finish ("stop" at <|im_end|>, "length" at max_new). mode "loop" runs passes 1..T-1 on
their own caches (T=1: the stock model); "control" runs the core once with its LoRA (slot 0) and the coda's LoRA.
Every pass reads the same positions; pass p keeps its own attention KV and DeltaNet states (caches[p]).
"""
import torch

import transformers.models.qwen3_5.modeling_qwen3_5 as M
from transformers.cache_utils import DynamicCache

from looper.model import loopcd


def _prompt_ids(tok, item, thinking):
    msgs = [{"role": "user", "content": item["prompt"]}]
    p = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=thinking, tokenize=True)
    return list(p["input_ids"] if hasattr(p, "keys") else p)


def _forward(lm, ids, mask, pos2d, caches, mode, T, omega):
    tm = lm.base.model
    emb = tm.embed_tokens(ids)
    pos = pos2d[None].expand(4, -1, -1)
    text_pos, pos3 = pos[0], pos[1:]
    mk = {"config": tm.config, "inputs_embeds": emb, "attention_mask": mask, "cache": caches[0], "position_ids": text_pos}
    kw = {"pe": tm.rotary_emb(emb, pos3), "text_pos": text_pos,
          "masks": {"full_attention": M.create_causal_mask(**mk), "linear_attention": M.create_recurrent_attention_mask(**mk)}}
    cs, ce = lm.cfg.core_start, lm.cfg.core_end
    h = emb
    for il in range(cs):
        h = lm._layer(il, h, kw, cache=caches[0])
    anchor = h
    if mode == "control":
        for il in range(cs, ce):
            h = lm._layer(il, h, kw, pi=0, ri=0, cache=caches[0])
        out, coda_lora = h, True
    else:
        for il in range(cs, ce):
            h = lm._layer(il, h, kw, cache=caches[0])
        ms = [h]
        S = lm.cfg.slots
        for p in range(1, T):
            pi, ri = min(p - 1, S - 1), min(T - 1 - p, S - 1)
            x = lm.entry(ms[-1], anchor, pi, ri)
            for k, il in enumerate(range(cs, ce)):
                x = lm.mixers[k](x, ms[-1], pi, ri)
                x = lm._layer(il, x, kw, pi=pi, ri=ri, cache=caches[p])
            ms.append(x)
        out = loopcd(ms[-1], ms[-2], omega) if omega and T >= 2 else ms[-1]
        coda_lora = T > 1
    for il in range(ce, len(tm.layers)):
        out = lm._layer(il, out, kw, coda=coda_lora, cache=caches[0])
    return lm.base.lm_head(tm.norm(out[:, -1:]))[:, 0].float()


def _sample(logits, temp, top_p, top_k, gen):
    if temp <= 0:
        return logits.argmax(-1)
    logits = logits / temp
    if top_k:
        v, _ = logits.topk(top_k, -1)
        logits = logits.masked_fill(logits < v[:, -1:], float("-inf"))
    probs = logits.softmax(-1)
    sp, si = probs.sort(-1, descending=True)
    keep = sp.cumsum(-1) - sp < top_p
    sp = sp * keep
    choice = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen)[:, 0]
    return si.gather(-1, choice[:, None])[:, 0]


@torch.no_grad()
def generate(lm, tok, items, mode="loop", T=1, omega=0.0, thinking=True, max_new=4096, batch=16,
             temp=0.6, top_p=0.95, top_k=20, seed=0, device="cuda", log=None):
    lm.eval()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    think_end = tok.convert_tokens_to_ids("</think>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else end
    n_caches = 1 if mode == "control" else max(1, T)
    results = []
    for b0 in range(0, len(items), batch):
        chunk = items[b0:b0 + batch]
        prompts = [_prompt_ids(tok, it, thinking) for it in chunk]
        L = max(len(p) for p in prompts)
        B = len(chunk)
        ids = torch.full((B, L), pad, dtype=torch.long, device=device)
        mask = torch.zeros(B, L, dtype=torch.long, device=device)
        for b, p in enumerate(prompts):
            ids[b, L - len(p):] = torch.tensor(p, device=device)
            mask[b, L - len(p):] = 1
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        caches = [DynamicCache(config=lm.base.model.config) for _ in range(n_caches)]
        gen = torch.Generator(device=device).manual_seed(seed + b0)
        outs = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=device)
        logits = _forward(lm, ids, mask, pos, caches, mode, T, omega)
        last_pos = pos[:, -1]
        for step in range(max_new):
            nxt = _sample(logits, temp, top_p, top_k, gen)
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            for b in range(B):
                if not done[b]:
                    outs[b].append(int(nxt[b]))
            done |= nxt == end
            if bool(done.all()):
                break
            mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=device)], -1)
            last_pos = last_pos + 1
            logits = _forward(lm, nxt[:, None], mask, last_pos[:, None], caches, mode, T, omega)
        for it, o in zip(chunk, outs):
            text = tok.decode(o, skip_special_tokens=False)
            think = o.index(think_end) if think_end in o else (len(o) if thinking else 0)
            results.append({"id": it.get("id"), "task": it.get("task"), "steps": it.get("steps"), "answer": it.get("answer"),
                            "gen_ids": o, "text": text, "tokens": len(o), "think_tokens": think,
                            "finish": "stop" if o and o[-1] == end else "length"})
        if log:
            log(f"  batch {b0 // batch + 1}: {len(results)}/{len(items)} done")
    return results


def final_answer(text):
    """The answer after the thinking: the last integer in it (the tasks ask for a number only)."""
    import re
    tail = text.split("</think>")[-1].replace("<|im_end|>", "")
    nums = re.findall(r"-?\d+", tail)
    return nums[-1] if nums else None
