"""Train a loop adapter on a frozen Qwen3.5 (the loopedqwen recipe, PyTorch).

  python -m looper.train --model DIR --out RUN [--t-max 5] [--steps 1000] [--batch 8] [--accum 2] [--tasks N] ...

A step: the prelude and pass 0 run without gradient (the detached stem); the stock model (the coda without its LoRA,
from pass 0) is the teacher; a depth T is drawn from 2..t_max (weights --depth-weights, default favouring the small
ones); passes 1..T-1 and the coda run with gradient (checkpointed a layer at a time). Loss = CE on the answer tokens at
depth T + lam_kl * KL(teacher || student) over every position (top-k teacher log-probs plus a tail bucket). AdamW (two
groups: gates/entry/mixers at --lr, LoRA at --lora-lr), clip 1.0, 5% warm-up then cosine to 0.1x.
Every --eval-every steps: the depth curve on held-out tasks: teacher-forced answer exact-match and answer CE at
T = 1..t_max (and T >= 3 with LoopCD at --omega). RUN/log.jsonl, RUN/adapter-STEP.safetensors.
"""
import argparse, json, math, os, random, sys, time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from looper.model import LoopConfig, LoopedQwen35, loopcd
from looper import tasks as T_


def encode(tok, item, max_len):
    if "prompt_ids" in item:   # a self-distilled trace: the prompt as rendered, the stock model's own tokens after it
        return (item["prompt_ids"] + item["gen_ids"])[:max_len], len(item["prompt_ids"])
    msgs = [{"role": "user", "content": item["prompt"]}]
    p = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True)
    p = list(p["input_ids"] if hasattr(p, "keys") else p)
    a = tok.encode(item["answer"], add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]
    ids = (p + a)[:max_len]
    return ids, len(p)


def batches(tok, items, batch, max_len, rng):
    while True:
        rng.shuffle(items)
        for i in range(0, len(items) - batch + 1, batch):
            yield [encode(tok, it, max_len) for it in items[i:i + batch]]


def split_tokens(enc, budget):
    """Micro-batches of one batch whose padded size (items x longest) stays within budget tokens; an item longer
    than the budget goes alone. Sorted by length so the padding stays small."""
    if not budget:
        return [enc]
    out, cur = [], []
    for e in sorted(enc, key=lambda e: len(e[0])):
        if cur and (len(cur) + 1) * len(e[0]) > budget:
            out.append(cur)
            cur = []
        cur.append(e)
    return out + [cur]


def collate(enc, pad, dev):
    L = max(len(ids) for ids, _ in enc)
    x = torch.full((len(enc), L), pad, dtype=torch.long)
    tgt = torch.full((len(enc), L), -100, dtype=torch.long)   # tgt[b, t] = token at t+1 if it is an answer token
    valid = torch.zeros(len(enc), L, dtype=torch.bool)        # positions that predict a real next token
    for b, (ids, P) in enumerate(enc):
        x[b, :len(ids)] = torch.tensor(ids)
        tgt[b, P - 1:len(ids) - 1] = torch.tensor(ids[P:])
        valid[b, :len(ids) - 1] = True
    return x.to(dev), tgt.to(dev), valid.to(dev)


def topk_teacher(logits, k):
    lp = logits.float().log_softmax(-1)
    v, i = lp.topk(k, -1)
    return v, i


def kl_topk(t_v, t_i, s_logits):
    """KL(teacher || student) over the teacher's top-k plus one tail bucket, per position."""
    s_lp = s_logits.float().log_softmax(-1)
    s_k = s_lp.gather(-1, t_i)
    p = t_v.exp()
    p_tail = (1 - p.sum(-1)).clamp_min(1e-7)
    q_tail = (1 - s_k.exp().sum(-1)).clamp_min(1e-7)
    return (p * (t_v - s_k)).sum(-1) + p_tail * (p_tail.log() - q_tail.log())


CHUNK = 512   # positions a chunk: logits over the 248k vocabulary are ~0.5 GB a chunk in fp32


def chunked_losses(lm, h, tgt, t_v, t_i):
    """CE (answer tokens) and KL (every position), a chunk of positions at a time, each chunk's logits recomputed in
    backward (never all of them alive at once)."""
    n_ce = (tgt != -100).sum().clamp_min(1)

    def part(hc, tc, vc, ic):
        lg = lm.base.lm_head(hc).float()
        ce_sum = F.cross_entropy(lg, tc, ignore_index=-100, reduction="sum")
        return ce_sum, kl_topk(vc, ic, lg).sum()

    ce, kl = 0.0, 0.0
    for i in range(0, len(h), CHUNK):
        c, k = checkpoint(part, h[i:i + CHUNK], tgt[i:i + CHUNK], t_v[i:i + CHUNK], t_i[i:i + CHUNK], use_reentrant=False)
        ce, kl = ce + c, kl + k
    return ce / n_ce, kl / len(h)


def sample_depth(rng, t_max, weights):
    ts = list(range(2, t_max + 1))
    w = weights[:len(ts)] if weights else [1.0 / (t - 1) for t in ts]
    return rng.choices(ts, weights=w)[0]


def _score(rows, lm, normed, tgt, chunk, T, om):
    mask = tgt != -100
    logits = lm.base.lm_head(normed[mask]).float()        # the answer positions only (the vocabulary is 248k)
    ce = F.cross_entropy(logits, tgt[mask], reduction="none")
    right = torch.ones_like(mask)
    right[mask] = logits.argmax(-1) == tgt[mask]
    exact = right.all(-1)
    for b, it in enumerate(chunk):
        r = rows.setdefault((T, om, it["task"]), [0, 0, 0.0, 0])
        r[0] += int(exact[b]); r[1] += 1
    r_all = rows.setdefault((T, om, "all"), [0, 0, 0.0, 0])
    r_all[0] += int(exact.sum()); r_all[1] += len(chunk); r_all[2] += ce.sum().item(); r_all[3] += int(mask.sum())


@torch.no_grad()
def depth_curve(lm, tok, items, dev, t_max, omega, batch=16, max_len=1024):
    lm.eval()
    rows = {}
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        x, tgt, _ = collate([encode(tok, it, max_len) for it in chunk], tok.pad_token_id or 0, dev)
        kw, anchor, m0 = lm.stem(x)
        variants = [(T, 0.0) for T in range(1, t_max + 1)] + [(T, omega) for T in range(3, t_max + 1) if omega]
        variants.append(("1L", 0.0))
        cache = {}
        for T, om in variants:
            if T == "1L":
                normed, _ = lm.coda(kw, lm.core_with_lora(kw, anchor), lora=True)
                _score(rows, lm, normed, tgt, chunk, T, om)
                continue
            # the slot indices depend on T (remaining passes), so each depth runs its own passes
            if T not in cache:
                cache[T] = lm.passes(kw, anchor, m0, T)
            ms = cache[T]
            h = loopcd(ms[-1], ms[-2], om) if om and T >= 2 else ms[-1]
            normed, _ = lm.coda(kw, h, lora=T > 1)
            _score(rows, lm, normed, tgt, chunk, T, om)
    lm.train()
    out = {}
    for (T, om, task), (ok, n, ce, nt) in sorted(rows.items(), key=lambda kv: (kv[0][1], str(kv[0][0]), kv[0][2])):
        name = f"T{T}" + (f"+cd{om}" if om else "")
        out.setdefault(name, {})[task] = round(ok / n, 4)
        if task == "all":
            out[name]["ce"] = round(ce / max(nt, 1), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-max", type=int, default=5)
    ap.add_argument("--depth-weights", default="", help="comma weights for T=2..t_max (default 1/(T-1))")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=0, help="split each batch so a micro-batch pads to at most this many tokens")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lam-kl", type=float, default=0.15)
    ap.add_argument("--kl-topk", type=int, default=128)
    ap.add_argument("--omega", type=float, default=0.15)
    ap.add_argument("--tasks", type=int, default=4000, help="training items per task")
    ap.add_argument("--val", type=int, default=100, help="held-out items per task for the depth curve")
    ap.add_argument("--steps-range", default="3,10")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--anytime", action="store_true", help="CE + KL at every depth 2..T and a monotone margin "
                    "(each depth's CE below (1 - mono_rel) x the one before; depth 1 = stock): every pass a valid exit")
    ap.add_argument("--lam-mono", type=float, default=0.8)
    ap.add_argument("--mono-rel", type=float, default=0.02)
    ap.add_argument("--momentum", action="store_true", help="a learned per-pass over-relaxation gate (zero init)")
    ap.add_argument("--traces", help="train on self-distilled traces (looper.traces) instead of the direct tasks")
    ap.add_argument("--source", default="tasks", help="direct-answer items: tasks (our puzzles) or rg (looper.bench's "
                    "Reasoning Gym tasks: --tasks items a task from rg:train, --val from rg:val)")
    ap.add_argument("--control", action="store_true",
                    help="no loop: the same LoRA on the core (once) and the coda at depth 1, to separate fine-tuning from depth")
    a = ap.parse_args()

    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    tok = AutoTokenizer.from_pretrained(a.model)
    base = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev)
    cfg = LoopConfig.for_model(base.config.num_hidden_layers, t_max=a.t_max, momentum=a.momentum)
    lm = LoopedQwen35(base, cfg).to(dev)
    lm.train()
    base.eval()   # no dropout in the frozen model
    sr = tuple(int(x) for x in a.steps_range.split(","))
    if a.source == "rg":
        from looper import bench
        train = [json.loads(l) for l in open(a.traces)] if a.traces else bench.load("rg:train", a.tasks)
        val = bench.load("rg:val", a.val)
    else:
        train = [json.loads(l) for l in open(a.traces)] if a.traces else T_.build(a.tasks, T_.SPLITS["train"], sr)
        val = T_.build(a.val, T_.SPLITS["val"], sr)
    weights = [float(x) for x in a.depth_weights.split(",")] if a.depth_weights else None

    params = lm.adapter_state()
    lora = [p for k, p in params.items() if "lora_" in k or "pass_delta" in k or "rem_delta" in k]
    rest = [p for k, p in params.items() if not ("lora_" in k or "pass_delta" in k or "rem_delta" in k)]
    decay = lambda ps: [p for p in ps if p.ndim == 2]
    nodecay = lambda ps: [p for p in ps if p.ndim != 2]
    opt = torch.optim.AdamW([
        {"params": decay(rest), "lr": a.lr, "weight_decay": 0.01},
        {"params": nodecay(rest), "lr": a.lr, "weight_decay": 0.0},
        {"params": decay(lora), "lr": a.lora_lr, "weight_decay": 0.01},
        {"params": nodecay(lora), "lr": a.lora_lr, "weight_decay": 0.0},
    ])
    base_lrs = [g["lr"] for g in opt.param_groups]
    warm = max(1, int(0.05 * a.steps))
    log = open(f"{a.out}/log.jsonl", "a")
    json.dump({"args": vars(a), "cfg": cfg.__dict__, "adapter_params": sum(p.numel() for p in params.values())},
              log); log.write("\n"); log.flush()
    print(f"core [{cfg.core_start}, {cfg.core_end}), t_max {cfg.t_max}, adapter "
          f"{sum(p.numel() for p in params.values()) / 1e6:.2f}M, {len(train)} train items", flush=True)

    curve = depth_curve(lm, tok, val, dev, a.t_max, a.omega)
    print("step 0 depth curve:", json.dumps(curve), flush=True)
    log.write(json.dumps({"step": 0, "curve": curve}) + "\n"); log.flush()

    it = batches(tok, train, a.batch, a.max_len, rng)
    pad = tok.pad_token_id or 0
    t0 = time.time()
    for step in range(1, a.steps + 1):
        f = step / warm if step <= warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm)))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * f
        stats = {"ce": 0.0, "kl": 0.0, "T": []}
        for _ in range(a.accum):
            batch = next(it)
            T = 1 if a.control else sample_depth(rng, a.t_max, weights)
            stats["T"].append(T)
            for sub in split_tokens(batch, a.max_tokens):
                share = len(sub) / len(batch) / a.accum
                x, tgt, valid = collate(sub, pad, dev)
                tg = tgt[valid]
                with torch.no_grad():
                    kw, anchor, m0 = lm.stem(x)
                    t_norm, _ = lm.coda(kw, m0, lora=False)
                    t_flat = t_norm[valid]
                    tops, ce0 = [], 0.0
                    for i in range(0, len(t_flat), CHUNK):
                        lg = lm.base.lm_head(t_flat[i:i + CHUNK])
                        tops.append(topk_teacher(lg, a.kl_topk))
                        ce0 += F.cross_entropy(lg.float(), tg[i:i + CHUNK], ignore_index=-100, reduction="sum")
                    ce0 = ce0 / (tg != -100).sum().clamp_min(1)          # the stock model's CE (depth 1)
                    t_v, t_i = torch.cat([v for v, _ in tops]), torch.cat([i for _, i in tops])
                    del t_norm, t_flat, tops
                if a.control:
                    s_norm, _ = lm.coda(kw, lm.core_with_lora(kw, anchor, ckpt=True), lora=True, ckpt=True)
                    ce, kl = chunked_losses(lm, s_norm[valid], tg, t_v, t_i)
                    loss = ce + a.lam_kl * kl
                elif a.anytime:
                    # every depth 2..T is a readout (the earlier ones with passes still to come: the exit's view);
                    # each must beat the one before by mono_rel of its CE (depth 1 = the stock model)
                    ms = lm.passes(kw, anchor, m0, T, ckpt=True)
                    loss, prev, ces = 0.0, ce0, []
                    for p_ in range(1, T):
                        s_norm, _ = lm.coda(kw, ms[p_], lora=True, ckpt=True)
                        ce_p, kl_p = chunked_losses(lm, s_norm[valid], tg, t_v, t_i)
                        loss = loss + (ce_p + a.lam_kl * kl_p) / (T - 1)
                        loss = loss + a.lam_mono * F.relu(ce_p - (1 - a.mono_rel) * prev)
                        prev = ce_p
                        ces.append(round(ce_p.item(), 4))
                    stats.setdefault("ce_d", []).append([round(ce0.item(), 4)] + ces)
                    ce, kl = ce_p, kl_p
                    del ms
                else:
                    ms = lm.passes(kw, anchor, m0, T, ckpt=True)
                    s_norm, _ = lm.coda(kw, ms[-1], lora=True, ckpt=True)
                    del ms
                    ce, kl = chunked_losses(lm, s_norm[valid], tg, t_v, t_i)
                    loss = ce + a.lam_kl * kl
                (loss * share).backward()
                stats["ce"] += ce.item() * share
                stats["kl"] += kl.item() * share
                del s_norm, ce, kl, kw, anchor, m0, loss
        gn = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        rec = {"step": step, "ce": round(stats["ce"], 4), "kl": round(stats["kl"], 5), "T": stats["T"],
               **({"ce_d": stats["ce_d"]} if "ce_d" in stats else {}),
               "gnorm": round(gn, 3), "lr_f": round(f, 4), "s": round(time.time() - t0, 1),
               "mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None}
        log.write(json.dumps(rec) + "\n")
        if step % 20 == 0:
            print(json.dumps(rec), flush=True); log.flush()
        if step % a.eval_every == 0 or step == a.steps:
            curve = depth_curve(lm, tok, val, dev, a.t_max, a.omega)
            print(f"step {step} depth curve:", json.dumps(curve), flush=True)
            log.write(json.dumps({"step": step, "curve": curve}) + "\n"); log.flush()
        if step % a.ckpt_every == 0 or step == a.steps:
            lm.save(f"{a.out}/adapter-{step}.safetensors")
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
