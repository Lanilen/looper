"""Train a loop adapter on a frozen Qwen3.5 (the loopedqwen recipe, PyTorch).

  python -m looper.train --model DIR --out RUN [--t-max 4] [--steps 1000] [--batch 8] [--accum 2] ...

A step:
- Prelude + pass 0 run without gradient (detached stem); stock T=1 (coda LoRA off) is the KL teacher.
- Supervised microbatches: CE on answer tokens at depth T + (0.5 * lam_kl) * KL(teacher || student) on the
  tail `kl_window` (default 256) answer tokens only (never prompt tokens!), plus optional one-sided
  `</think>` stop guard (`--lam-stop`).
- Optional general retention microbatches (`--ret-frac`, default 0.25): KL-only on the last `kl_window`
  tokens at full `lam_kl`, across the same sampled depth T.
- AdamW with name-based no-weight-decay on all norms, gates, and pass/rem tables; separate gradient clipping
  for gate/entry/mixer params vs LoRA params; optional `--no-lora` (Pure-Loop) or `--freeze-lora-steps N`
  (Staged-Loop); gate-opening telemetry logged every `--telemetry-every` steps.
"""
import argparse, json, math, os, random, signal, sys, time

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


def encode_retention(tok, prompt_text, max_len):
    msgs = [{"role": "user", "content": prompt_text}]
    p = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True)
    p = list(p["input_ids"] if hasattr(p, "keys") else p)
    return p[-max_len:]


def batches(tok, items, batch, max_len, rng):
    while True:
        rng.shuffle(items)
        for i in range(0, len(items) - batch + 1, batch):
            yield [encode(tok, it, max_len) for it in items[i:i + batch]]


def ret_batches(tok, prompts, batch, max_len, rng):
    while True:
        yield [encode_retention(tok, rng.choice(prompts), max_len) for _ in range(batch)]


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


def collate(enc, pad, dev, kl_window=256):
    """Collate supervised items into (x, tgt, kl_mask).
    - tgt[b, t] = next token id at answer positions (P-1 .. len(ids)-2), else -100.
    - kl_mask[b, t] = True ONLY on the last `kl_window` answer positions per item (strict subset of tgt != -100).
      Prompt tokens are NEVER included in supervised KL (matching upstream train_loop.py)."""
    L = max(len(ids) for ids, _ in enc)
    x = torch.full((len(enc), L), pad, dtype=torch.long)
    tgt = torch.full((len(enc), L), -100, dtype=torch.long)
    kl_mask = torch.zeros(len(enc), L, dtype=torch.bool)
    for b, (ids, P) in enumerate(enc):
        n = len(ids)
        x[b, :n] = torch.tensor(ids)
        if P < n:
            start = P - 1
            end = n - 1
            tgt[b, start:end] = torch.tensor(ids[P:n])
            kl_start = max(start, end - kl_window) if kl_window > 0 else start
            kl_mask[b, kl_start:end] = True
    return x.to(dev), tgt.to(dev), kl_mask.to(dev)


def collate_retention(enc_ids, pad, dev, kl_window=256):
    """Collate retention prompt token sequences into (x, kl_mask) covering the last `kl_window` positions."""
    L = max(len(ids) for ids in enc_ids)
    x = torch.full((len(enc_ids), L), pad, dtype=torch.long)
    kl_mask = torch.zeros(len(enc_ids), L, dtype=torch.bool)
    for b, ids in enumerate(enc_ids):
        n = len(ids)
        x[b, :n] = torch.tensor(ids)
        end = max(1, n - 1)
        kl_start = max(0, end - kl_window) if kl_window > 0 else 0
        kl_mask[b, kl_start:end] = True
    return x.to(dev), kl_mask.to(dev)


def topk_teacher(logits, k, stop_token_id=None):
    lp = logits.float().log_softmax(-1)
    v, i = lp.topk(min(k, lp.shape[-1]), -1)
    stop_lp = lp[..., stop_token_id] if stop_token_id is not None else None
    return v, i, stop_lp


def kl_topk(t_v, t_i, s_logits, stop_token_id=None, t_stop_lp=None, lam_stop=0.0):
    """KL(teacher || student) over teacher's top-k plus clamped residual tail bucket,
    plus optional one-sided </think> stopping-token KL guard (upstream v3.1 Fix 1)."""
    s_f = s_logits.float()
    s_lse = s_f.logsumexp(-1, keepdim=True)
    s_k = s_f.gather(-1, t_i) - s_lse
    p = t_v.exp()
    kl_top = (p * (t_v - s_k)).sum(-1)
    p_tail = (1.0 - p.sum(-1)).clamp_min(1e-7)
    s_prob_sum = s_k.exp().sum(-1).clamp_max(1.0 - 1e-7)
    q_tail = (1.0 - s_prob_sum).clamp_min(1e-7)
    kl_tail = (p_tail * (p_tail.log() - q_tail.log())).clamp_min(0.0)
    kl = kl_top + kl_tail
    if stop_token_id is not None and t_stop_lp is not None and lam_stop > 0.0:
        s_stop_lp = s_f[..., stop_token_id] - s_lse[..., 0]
        excess = F.relu(s_stop_lp - t_stop_lp)
        kl = kl + lam_stop * (excess * excess)
    return kl


CHUNK = 256   # positions a chunk: logits over the 248k vocabulary are ~0.25 GB a chunk in fp32


def compute_skip_targets(
    pr_t1: torch.Tensor,
    pr_fin: torch.Tensor,
    ce_t1: torch.Tensor,
    ce_fin: torch.Tensor,
    halt_eps: float,
    m0_ans: torch.Tensor | None = None,
    mf_ans: torch.Tensor | None = None,
    max_rel_shift: float = 0.0,
    tg_ans: torch.Tensor | None = None,
    forbidden_ids: tuple[int | None, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Binary Pass-0 T=1 SkipGateHead supervision targets with optional state-drift & boundary guards.

    A token is labeled safe to skip (`1.0`) iff:
      1. Next-token argmax agrees (`pr_t1 == pr_fin`) and CE is within `halt_eps` nats.
      2. If `max_rel_shift > 0` and `(m0_ans, mf_ans)` are provided, relative hidden-state shift
         `||m_{T-1} - m_0|| / ||m_{T-1}|| <= max_rel_shift` (stops skipping low-CE boundary tokens
         whose recurrent GDN state update actually diverges from Pass-0).
      3. Target token is not a forbidden closure boundary (e.g. `</think>` or EOS).
    """
    ok = (pr_t1 == pr_fin) & (ce_t1 <= ce_fin + halt_eps)
    rel_shift = None
    if m0_ans is not None and mf_ans is not None:
        mf = mf_ans.float()
        rel_shift = (mf - m0_ans.float()).norm(dim=-1) / mf.norm(dim=-1).clamp_min(1e-6)
        if max_rel_shift > 0.0:
            ok = ok & (rel_shift <= max_rel_shift)
    if tg_ans is not None:
        for fid in forbidden_ids:
            if fid is not None:
                ok = ok & (tg_ans != fid)
    return ok.float(), rel_shift


def chunked_supervised_losses(lm, h_ans, tg_ans, kl_in_ans, t_v, t_i,
                              stop_token_id=None, t_stop_lp=None, lam_stop=0.0,
                              return_tok_stats=False):
    """Compute CE on all answer positions `h_ans` and KL only where `kl_in_ans` is True,
    running lm_head once per chunk (checkpointed so full-vocab logits are never all alive at once).
    If `return_tok_stats=True`, also returns detached per-token `(ce_tok, pred_tok)` for HaltingHead supervision."""
    n_ce = max(1, len(h_ans))
    n_kl = int(kl_in_ans.sum().item()) if (kl_in_ans is not None and t_v is not None) else 0

    def part_ce_only(hc, tc):
        lg = lm.base.lm_head(hc).float()
        ce_vec = F.cross_entropy(lg, tc, reduction="none")
        if return_tok_stats:
            return ce_vec.sum(), ce_vec.detach(), lg.detach().argmax(-1)
        return ce_vec.sum()

    def part_ce_kl(hc, tc, km, vc, ic, slp):
        lg = lm.base.lm_head(hc).float()
        ce_vec = F.cross_entropy(lg, tc, reduction="none")
        kl_sum = kl_topk(vc, ic, lg[km], stop_token_id=stop_token_id, t_stop_lp=slp, lam_stop=lam_stop).sum()
        if return_tok_stats:
            return ce_vec.sum(), kl_sum, ce_vec.detach(), lg.detach().argmax(-1)
        return ce_vec.sum(), kl_sum

    ce_tot = torch.zeros((), device=h_ans.device, dtype=torch.float32)
    kl_tot = torch.zeros((), device=h_ans.device, dtype=torch.float32)
    ce_vecs, pred_vecs = [], []
    kl_off = 0
    for i in range(0, len(h_ans), CHUNK):
        hc = h_ans[i:i + CHUNK]
        tc = tg_ans[i:i + CHUNK]
        if n_kl > 0:
            km = kl_in_ans[i:i + CHUNK]
            k_cnt = int(km.sum().item())
        else:
            km, k_cnt = None, 0
        if k_cnt > 0:
            vc = t_v[kl_off:kl_off + k_cnt]
            ic = t_i[kl_off:kl_off + k_cnt]
            slp = t_stop_lp[kl_off:kl_off + k_cnt] if t_stop_lp is not None else None
            kl_off += k_cnt
            res = checkpoint(part_ce_kl, hc, tc, km, vc, ic, slp, use_reentrant=False)
            if return_tok_stats:
                c, k, cv, pv = res
                ce_vecs.append(cv); pred_vecs.append(pv)
            else:
                c, k = res
            ce_tot = ce_tot + c
            kl_tot = kl_tot + k
        else:
            res = checkpoint(part_ce_only, hc, tc, use_reentrant=False)
            if return_tok_stats:
                c, cv, pv = res
                ce_vecs.append(cv); pred_vecs.append(pv)
            else:
                c = res
            ce_tot = ce_tot + c
    ce_m = ce_tot / n_ce
    kl_m = kl_tot / n_kl if n_kl > 0 else kl_tot
    if return_tok_stats:
        return ce_m, kl_m, torch.cat(ce_vecs), torch.cat(pred_vecs)
    return ce_m, kl_m


def chunked_kl_only(lm, h_kl, t_v, t_i):
    """Checkpointed KL-only loss for retention batches."""
    n_kl = max(1, len(h_kl))

    def part(hc, vc, ic):
        lg = lm.base.lm_head(hc).float()
        return kl_topk(vc, ic, lg).sum()

    kl_tot = torch.zeros((), device=h_kl.device, dtype=torch.float32)
    for i in range(0, len(h_kl), CHUNK):
        kl_tot = kl_tot + checkpoint(part, h_kl[i:i + CHUNK], t_v[i:i + CHUNK], t_i[i:i + CHUNK], use_reentrant=False)
    return kl_tot / n_kl


def sample_depth(rng, t_max, weights):
    ts = list(range(2, t_max + 1))
    if weights:
        w = weights[:len(ts)]
    elif t_max == 4:
        w = [0.45, 0.385, 0.165]   # upstream jasontitus Stage 1A distribution
    else:
        w = [1.0 / (t - 1) for t in ts]
    return rng.choices(ts, weights=w)[0]


def _score(rows, lm, normed, tgt, chunk, T, om):
    mask = tgt != -100
    h_ans = normed[mask]
    tg_ans = tgt[mask]
    n_tok = len(tg_ans)
    ce_sum = 0.0
    preds = []
    for i in range(0, n_tok, CHUNK):
        lg = lm.base.lm_head(h_ans[i:i + CHUNK]).float()
        ce_sum += F.cross_entropy(lg, tg_ans[i:i + CHUNK], reduction="sum").item()
        preds.append(lg.argmax(-1))
    pred_all = torch.cat(preds) if preds else tg_ans.new_empty(0)
    right = torch.ones_like(mask)
    if n_tok:
        right[mask] = pred_all == tg_ans
    exact = right.all(-1)
    # Per-item token counts & CE for domain breakdown on long traces
    offset = 0
    for b, it in enumerate(chunk):
        tk = it.get("task", it.get("domain", "trace"))
        nb = int(mask[b].sum().item())
        r = rows.setdefault((T, om, tk), [0, 0, 0.0, 0])
        r[0] += int(exact[b]); r[1] += 1; r[3] += nb
        offset += nb
    r_all = rows.setdefault((T, om, "all"), [0, 0, 0.0, 0])
    r_all[0] += int(exact.sum()); r_all[1] += len(chunk); r_all[2] += ce_sum; r_all[3] += n_tok


@torch.no_grad()
def depth_curve(lm, tok, items, dev, t_max, omega, batch=16, max_len=1024):
    lm.eval()
    rows = {}
    is_trace = bool(items and "prompt_ids" in items[0])
    eff_batch = 1 if is_trace else batch
    for i in range(0, len(items), eff_batch):
        chunk = items[i:i + eff_batch]
        x, tgt, _ = collate([encode(tok, it, max_len) for it in chunk], tok.pad_token_id or 0, dev)
        kw, anchor, m0 = lm.stem(x)
        variants = [(T, 0.0) for T in range(1, t_max + 1)] + [(T, omega) for T in range(3, t_max + 1) if omega]
        if lm.has_lora:
            variants.append(("1L", 0.0))
        cache = {}
        for T, om in variants:
            if T == "1L":
                normed, _ = lm.coda(kw, lm.core_with_lora(kw, anchor), lora=True)
                _score(rows, lm, normed, tgt, chunk, T, om)
                continue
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
        if not is_trace:
            out.setdefault(name, {})[task] = round(ok / n, 4)
        if task == "all":
            out.setdefault(name, {})["ce"] = round(ce / max(nt, 1), 4)
            out[name]["ntok"] = nt
    return out


def _load_direct_source(source, split, n, sr):
    if source == "tasks":
        return T_.build(n, T_.SPLITS[split], sr)
    if source == "v2":
        return T_.build_v2(n, T_.SPLITS[split], sr)
    if source == "v3":
        return T_.build_v3(n, T_.SPLITS[split], sr)
    from looper import bench
    items = []
    for part in source.split("+"):
        if part in ("rg", "rg_chain", "v2", "v3"):
            items += bench.load(f"{part}:{split}", n)
        else:
            items += bench.load(part, n)
    return items


def _lr_mult(step, total_steps, start_step=1):
    if step < start_step:
        return 0.0
    rel = step - start_step + 1
    span = max(1, total_steps - start_step + 1)
    warm = max(1, int(0.05 * span))
    if rel <= warm:
        return rel / warm
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (rel - warm) / max(1, span - warm)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-max", type=int, default=4)
    ap.add_argument("--depth-weights", default="", help="comma weights for T=2..t_max (default upstream [0.45,0.385,0.165] at t_max=4)")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=0, help="split each batch so a micro-batch pads to at most this many tokens")
    ap.add_argument("--lr", type=float, default=1e-4, help="learning rate for gates, workspace entry, and cross-pass mixers")
    ap.add_argument("--lora-lr", type=float, default=3e-5, help="learning rate for core and coda LoRA")
    ap.add_argument("--lam-kl", type=float, default=0.10, help="KL weight (0.5x on supervised answer tail, 1.0x on retention)")
    ap.add_argument("--kl-window", type=int, default=256, help="max tail answer/retention tokens for KL")
    ap.add_argument("--kl-topk", type=int, default=128)
    ap.add_argument("--lam-stop", type=float, default=0.0, help="one-sided </think> stop guard weight (0.50 for thinking SFT)")
    ap.add_argument("--ret-frac", type=float, default=0.25, help="fraction of microbatches using KL-only general retention prompts")
    ap.add_argument("--omega", type=float, default=0.0, help="LoopCD omega for direct eval curve (0.0 for direct tasks)")
    ap.add_argument("--tasks", type=int, default=4000, help="training items per task")
    ap.add_argument("--val", type=int, default=100, help="held-out items per task for the depth curve")
    ap.add_argument("--steps-range", default="3,8")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--telemetry-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    # Architecture overrides
    ap.add_argument("--core-start", type=int, default=None)
    ap.add_argument("--core-end", type=int, default=None)
    ap.add_argument("--coda-lora-layers", type=int, default=None)
    ap.add_argument("--lora-rank", type=int, default=None)
    ap.add_argument("--lora-alpha", type=float, default=None)
    ap.add_argument("--entry-rank", type=int, default=None)
    ap.add_argument("--mixer-rank", type=int, default=None)
    ap.add_argument("--scale-ranks", action="store_true", help="scale adapter ranks proportionally to hidden_size vs 27B (d=5120)")
    ap.add_argument("--no-lora", action="store_true", help="Pure-Loop ablation: disable core and coda LoRA (lora_rank=0)")
    ap.add_argument("--freeze-lora-steps", type=int, default=0, help="Staged-Loop: freeze LoRA for first N steps so gates open first")
    ap.add_argument("--no-separate-clip", action="store_true", help="disable separate grad clipping for gates vs LoRA")
    ap.add_argument("--no-rem", action="store_true", help="disable remaining-passes (rem_*) conditioning so each pass p is invariant to T (for early exit)")
    ap.add_argument("--halt-head", action="store_true", help="add learned per-token early-exit HaltingHead (trained under --anytime)")
    ap.add_argument("--halt-hidden", type=int, default=64, help="hidden width of HaltingHead bottleneck")
    ap.add_argument("--lam-halt", type=float, default=0.5, help="BCE loss weight for HaltingHead")
    ap.add_argument("--halt-eps", type=float, default=0.05, help="CE tolerance (nats) for oracle 'settled at pass p' halting label")
    ap.add_argument("--skip-gate", action="store_true", help="add Pass-0 T=1 SkipGateHead (trained detached with coda_lora=True labels under --anytime)")
    ap.add_argument("--skip-only", action="store_true", help="freeze all loop/LoRA/halt weights and train ONLY SkipGateHead (fast no-grad backbone, preserves Stage-1 weights bit-for-bit)")
    ap.add_argument("--skip-hidden", type=int, default=64, help="hidden width of SkipGateHead bottleneck")
    ap.add_argument("--lam-skip", type=float, default=1.0, help="BCE loss weight for SkipGateHead")
    ap.add_argument("--skip-lr", type=float, default=1.5e-3, help="learning rate for SkipGateHead")
    ap.add_argument("--skip-max-rel-shift", type=float, default=0.0, help="if > 0, require ||m_{T-1}-m_0||/||m_{T-1}|| <= thr for SkipGateHead positive labels (prevents GDN state dilution)")
    ap.add_argument("--shared-gdn", action="store_true", help="enable Single Committed GDN State across passes (trains with parallel skip-dropout for exact B=1 T=1 skipping)")
    ap.add_argument("--skip-drop-max", type=float, default=-1.0, help="max token skip-dropout prob during --shared-gdn training (-1 = 0.35 if --shared-gdn else 0.0)")
    ap.add_argument("--skip-drop-frac", type=float, default=0.40, help="fraction of supervised microbatches applying skip-dropout (keep >=0.50 pure un-skipped)")
    ap.add_argument("--skip-drop-ce", type=float, default=0.25, help="only skip-drop easy tokens with stock Pass-0 CE < threshold (0 = uniform across all tokens)")
    # Stage-2 polish & watchdog
    ap.add_argument("--init-adapter", default="", help="optional Stage-1 adapter .safetensors to initialize weights from (inherits its .json cfg)")
    ap.add_argument("--patience", type=int, default=0, help="watchdog: early-stop if held-out val CE fails to improve for N evals (0=off)")
    ap.add_argument("--max-lora-share", type=float, default=0.0, help="watchdog: early-stop if lora_logit_share exceeds this ceiling (0=off)")
    # Training modes
    ap.add_argument("--anytime", action="store_true", help="CE + KL at every depth 2..T and a monotone hinge margin (detached prev)")
    ap.add_argument("--lam-mono", type=float, default=0.8)
    ap.add_argument("--mono-rel", type=float, default=0.02)
    ap.add_argument("--momentum", action="store_true", help="a learned per-pass over-relaxation gate (zero init)")
    ap.add_argument("--traces", help="train on self-distilled traces (looper.traces) instead of direct tasks")
    ap.add_argument("--val-traces", type=int, default=0, help="hold out N traces from --traces for held-out CE depth_curve")
    ap.add_argument("--mix-source", default="", help="optional direct latent source to mix with --traces (e.g. v3+rg_chain, matching upstream Stage 1)")
    ap.add_argument("--trace-frac", type=float, default=0.40, help="share of supervised microbatches from --traces when --mix-source is set")
    ap.add_argument("--mix-batch", type=int, default=8, help="microbatch size for short direct latent items in --mix-source")
    ap.add_argument("--eval-direct", action="store_true", help="also run direct depth_curve when --traces is set")
    ap.add_argument("--source", default="v2", help="direct-answer items: tasks, v2, v3 (pointer+machine_v2+py_trace), rg, rg_chain, or +-joined")
    ap.add_argument("--control", action="store_true",
                    help="no loop: the same LoRA on the core (once) and the coda at depth 1, to separate fine-tuning from depth")
    ap.add_argument("--resume", action="store_true",
                    help="resume from {out}/train_state.pt + adapter-{step}.safetensors if present")
    ap.add_argument("--skip-init-eval", action="store_true",
                    help="skip step-0 baseline depth_curve eval when stock T1 is already known")
    a = ap.parse_args()

    if a.control and a.no_lora:
        raise SystemExit("--control requires LoRA; cannot combine with --no-lora")
    if a.halt_head and not a.anytime:
        raise SystemExit("--halt-head requires --anytime (needs per-pass targets to supervise halting)")
    if a.skip_only:
        a.skip_gate = True
        if not a.init_adapter:
            raise SystemExit("--skip-only requires --init-adapter")
    if a.skip_gate and not (a.anytime or a.skip_only):
        raise SystemExit("--skip-gate requires --anytime (or --skip-only)")
    eff_skip_drop = (0.35 if (a.shared_gdn and not a.skip_only) else 0.0) if a.skip_drop_max < 0 else float(a.skip_drop_max)

    from transformers import AutoTokenizer
    from looper.backbones import load_base_model, detect_backbone, resolve_special_tokens
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    tok = AutoTokenizer.from_pretrained(a.model)
    base = load_base_model(a.model, dtype=torch.bfloat16).to(dev)
    bb = detect_backbone(base)
    sp_toks = resolve_special_tokens(tok)
    if a.init_adapter:
        init_cfg_path = a.init_adapter.rsplit(".", 1)[0] + ".json"
        cfg = LoopConfig.from_dict(json.load(open(init_cfg_path)))
        if a.skip_gate:
            cfg.skip_gate = True
            cfg.skip_hidden = a.skip_hidden
        if a.halt_head:
            cfg.halt_head = True
            cfg.halt_hidden = a.halt_hidden
        if a.shared_gdn:
            cfg.shared_gdn = True
        if a.t_max != cfg.t_max:
            cfg.t_max = a.t_max
    else:
        cfg_kw = {
            "t_max": a.t_max, "momentum": a.momentum,
            "use_rem": not a.no_rem, "halt_head": a.halt_head, "halt_hidden": a.halt_hidden,
            "skip_gate": a.skip_gate, "skip_hidden": a.skip_hidden, "shared_gdn": a.shared_gdn,
        }
        if a.coda_lora_layers is not None:
            cfg_kw["coda_lora_layers"] = a.coda_lora_layers
        if a.lora_rank is not None:
            cfg_kw["lora_rank"] = a.lora_rank
        if a.lora_alpha is not None:
            cfg_kw["lora_alpha"] = a.lora_alpha
        if a.entry_rank is not None:
            cfg_kw["entry_rank"] = a.entry_rank
        if a.mixer_rank is not None:
            cfg_kw["mixer_rank"] = a.mixer_rank
        if a.no_lora:
            cfg_kw["lora_rank"] = 0
            cfg_kw["coda_lora_layers"] = 0
        cfg = LoopConfig.for_model(
            bb.n_layers,
            interval=bb.macro_block_size,
            hidden_size=bb.hidden_size,
            scale_ranks=a.scale_ranks,
            **cfg_kw,
        )
        if a.core_start is not None:
            cfg.core_start = a.core_start
        if a.core_end is not None:
            cfg.core_end = a.core_end
    lm = LoopedQwen35(base, cfg).to(dev)
    if a.init_adapter:
        lm.load(a.init_adapter, allow_missing_prefixes=("skip.", "halt."))
        print(f"Initialized adapter weights from {a.init_adapter}", flush=True)
    lm.train()
    base.eval()   # no dropout in the frozen model
    sr = tuple(int(x) for x in a.steps_range.split(","))
    mix_train, val_mix = [], []
    if a.traces:
        all_tr = [json.loads(l) for l in open(a.traces)]
        if a.val_traces > 0 and len(all_tr) > a.val_traces:
            # Deterministic split independent of --seed so Control and Loop share exact same held-out val traces
            split_rng = random.Random(2026)
            idx = list(range(len(all_tr)))
            split_rng.shuffle(idx)
            val_set = set(idx[:a.val_traces])
            val = [all_tr[i] for i in idx[:a.val_traces]]
            train = [all_tr[i] for i in range(len(all_tr)) if i not in val_set]
        else:
            train = all_tr
            val = _load_direct_source(a.source, "val", a.val, sr) if a.eval_direct else []
        if a.mix_source:
            mix_train = _load_direct_source(a.mix_source, "train", a.tasks, sr)
            val_mix = _load_direct_source(a.mix_source, "val", a.val, sr)
    else:
        train = _load_direct_source(a.source, "train", a.tasks, sr)
        val = _load_direct_source(a.source, "val", a.val, sr)
    weights = [float(x) for x in a.depth_weights.split(",")] if a.depth_weights else None

    params = lm.adapter_state()
    gate_wd, gate_nowd, lora_wd, lora_nowd, halt_wd, halt_nowd, skip_wd, skip_nowd = [], [], [], [], [], [], [], []
    for k, p in params.items():
        no_wd = LoopedQwen35.is_no_weight_decay_key(k)
        if k.startswith("skip."):
            (skip_nowd if no_wd else skip_wd).append(p)
        elif k.startswith("halt."):
            (halt_nowd if no_wd else halt_wd).append(p)
        elif LoopedQwen35.is_lora_key(k):
            (lora_nowd if no_wd else lora_wd).append(p)
        else:
            (gate_nowd if no_wd else gate_wd).append(p)
    groups = []
    if gate_wd:
        groups.append({"name": "gate_wd", "kind": "gate", "params": gate_wd, "lr": a.lr, "weight_decay": 0.01})
    if gate_nowd:
        groups.append({"name": "gate_nowd", "kind": "gate", "params": gate_nowd, "lr": a.lr, "weight_decay": 0.0})
    if lora_wd:
        groups.append({"name": "lora_wd", "kind": "lora", "params": lora_wd, "lr": a.lora_lr, "weight_decay": 0.01})
    if lora_nowd:
        groups.append({"name": "lora_nowd", "kind": "lora", "params": lora_nowd, "lr": a.lora_lr, "weight_decay": 0.0})
    if halt_wd:
        groups.append({"name": "halt_wd", "kind": "halt", "params": halt_wd, "lr": a.lr, "weight_decay": 0.01})
    if halt_nowd:
        groups.append({"name": "halt_nowd", "kind": "halt", "params": halt_nowd, "lr": a.lr, "weight_decay": 0.0})
    if skip_wd:
        groups.append({"name": "skip_wd", "kind": "skip", "params": skip_wd, "lr": a.skip_lr, "weight_decay": 0.01})
    if skip_nowd:
        groups.append({"name": "skip_nowd", "kind": "skip", "params": skip_nowd, "lr": a.skip_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    base_lrs = [g["lr"] for g in opt.param_groups]
    gate_params = gate_wd + gate_nowd
    lora_params = lora_wd + lora_nowd
    halt_params = halt_wd + halt_nowd
    skip_params = skip_wd + skip_nowd

    if a.skip_only:
        for k, p in params.items():
            p.requires_grad_(k.startswith("skip."))
    elif a.freeze_lora_steps > 0 and lm.has_lora and not a.control:
        lm.set_lora_requires_grad(False)

    stop_token_id = sp_toks["think_end_id"] if a.lam_stop > 0.0 else None
    skip_forbidden_ids = (sp_toks.get("think_end_id"), sp_toks.get("stop_id"))

    log = open(f"{a.out}/log.jsonl", "a")
    meta = {
        "args": vars(a), "cfg": cfg.__dict__,
        "adapter_params": sum(p.numel() for p in params.values()),
        "gate_params": sum(p.numel() for p in gate_params),
        "lora_params": sum(p.numel() for p in lora_params),
        "stop_token_id": stop_token_id,
    }
    json.dump(meta, log); log.write("\n"); log.flush()
    print(f"core [{cfg.core_start}, {cfg.core_end}), coda_lora {cfg.coda_lora_layers}, t_max {cfg.t_max}, "
          f"ranks (lora={cfg.lora_rank}, entry={cfg.entry_rank}, mix={cfg.mixer_rank}), "
          f"adapter {meta['adapter_params']/1e6:.2f}M (gate {meta['gate_params']/1e6:.2f}M, lora {meta['lora_params']/1e6:.2f}M), "
          f"{len(train)} train items" + (f" + {len(mix_train)} latent items (trace_frac={a.trace_frac})" if mix_train else ""), flush=True)

    pad = tok.pad_token_id or 0
    if val_mix and val:
        probe_items = val_mix[:2] + val[:2]
    elif val_mix:
        probe_items = val_mix[:4]
    else:
        probe_items = (val[:4] if val else train[:4])
    probe_x, _, _ = collate([encode(tok, it, min(a.max_len, 1024)) for it in probe_items], pad, dev, a.kl_window)
    with torch.no_grad():
        probe_kw, probe_anchor, probe_m0 = lm.stem(probe_x)

    start_step = 1
    best_val_ce = float("inf")
    bad_evals = 0
    state_path = f"{a.out}/train_state.pt"
    if a.resume and os.path.exists(state_path):
        ck = torch.load(state_path, map_location="cpu", weights_only=False)
        resumed = int(ck["step"])
        best_val_ce = float(ck.get("best_val_ce", float("inf")))
        bad_evals = int(ck.get("bad_evals", 0))
        ad_path = f"{a.out}/adapter-{resumed}.safetensors"
        if os.path.exists(ad_path):
            lm.load(ad_path)
            opt.load_state_dict(ck["opt"])
            rng.setstate(ck["rng"])
            torch.set_rng_state(ck["torch_rng"])
            start_step = resumed + 1
            if a.freeze_lora_steps > 0 and not a.control and start_step > a.freeze_lora_steps and lm.has_lora:
                lm.set_lora_requires_grad(True)
            print(f"Resumed from step {resumed} ({ad_path}); continuing at step {start_step}/{a.steps}", flush=True)

    if start_step == 1 and not a.skip_init_eval:
        if val:
            curve = depth_curve(lm, tok, val, dev, a.t_max, a.omega, max_len=a.max_len)
            print("step 0 depth curve:", json.dumps(curve), flush=True)
            log.write(json.dumps({"step": 0, "curve": curve}) + "\n"); log.flush()
        if val_mix:
            lcurve = depth_curve(lm, tok, val_mix, dev, a.t_max, a.omega, batch=a.mix_batch, max_len=1024)
            print("step 0 latent curve:", json.dumps(lcurve), flush=True)
            log.write(json.dumps({"step": 0, "latent_curve": lcurve}) + "\n"); log.flush()

    it = batches(tok, train, a.batch, a.max_len, rng)
    mix_it = batches(tok, mix_train, a.mix_batch, min(a.max_len, 1024), rng) if mix_train else None
    ret_it = ret_batches(tok, T_.RETENTION_PROMPTS, min(a.batch, 4), min(a.max_len, 512), rng)
    t0 = time.time()
    lora_start = (a.freeze_lora_steps + 1) if (a.freeze_lora_steps > 0 and not a.control) else 1
    preempted = [False]

    def _on_sigterm(_sig, _frame):
        if not preempted[0]:
            preempted[0] = True
            print("[PREEMPT] SIGTERM received; will save checkpoint at end of current step and exit cleanly", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)

    for step in range(start_step, a.steps + 1):
        if a.freeze_lora_steps > 0 and not a.control and step == lora_start and lm.has_lora:
            lm.set_lora_requires_grad(True)
            if dev == "cuda":
                torch.cuda.empty_cache()
            print(f"step {step}: unfroze LoRA parameters", flush=True)

        f_gate = _lr_mult(step, a.steps, 1)
        f_lora = _lr_mult(step, a.steps, lora_start)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * (f_lora if g["kind"] == "lora" else f_gate)

        stats = {"ce": 0.0, "kl": 0.0, "ret_kl": 0.0, "halt": 0.0, "skip": 0.0, "skip_pos": 0.0, "skip_rs": 0.0, "T": [], "n_ret": 0}
        sup_weight_sum = 0.0
        ret_weight_sum = 0.0
        halt_weight_sum = 0.0
        skip_weight_sum = 0.0
        for _ in range(a.accum):
            T = 1 if a.control else sample_depth(rng, a.t_max, weights)
            stats["T"].append(T)
            is_ret = (a.ret_frac > 0.0 and a.lam_kl > 0.0 and rng.random() < a.ret_frac)
            if is_ret:
                stats["n_ret"] += 1
                rb = next(ret_it)
                share = 1.0 / a.accum
                x, kl_mask = collate_retention(rb, pad, dev, a.kl_window)
                with torch.no_grad():
                    kw, anchor, m0 = lm.stem(x)
                    t_norm, _ = lm.coda(kw, m0, lora=False)
                    t_flat = t_norm[kl_mask]
                    tops = []
                    for i in range(0, len(t_flat), CHUNK):
                        lg = lm.base.lm_head(t_flat[i:i + CHUNK])
                        v, idx, _ = topk_teacher(lg, a.kl_topk)
                        tops.append((v, idx))
                    t_v = torch.cat([v for v, _ in tops])
                    t_i = torch.cat([idx for _, idx in tops])
                    del t_norm, t_flat, tops
                if a.control:
                    s_norm, _ = lm.coda(kw, lm.core_with_lora(kw, anchor, ckpt=True), lora=True, ckpt=True)
                else:
                    ms = lm.passes(kw, anchor, m0, T, ckpt=True)
                    s_norm, _ = lm.coda(kw, ms[-1], lora=True, ckpt=True)
                    del ms
                rkl = chunked_kl_only(lm, s_norm[kl_mask], t_v, t_i)
                loss = a.lam_kl * rkl
                (loss * share).backward()
                stats["ret_kl"] += rkl.item() * share
                ret_weight_sum += share
                del s_norm, rkl, kw, anchor, m0, loss
                continue

            if mix_it is not None and rng.random() >= a.trace_frac:
                batch = next(mix_it)
            else:
                batch = next(it)
            for sub in split_tokens(batch, a.max_tokens):
                share = len(sub) / len(batch) / a.accum
                x, tgt, kl_mask = collate(sub, pad, dev, a.kl_window)
                ce_mask = tgt != -100
                if not bool(ce_mask.any()):
                    continue
                tg_ans = tgt[ce_mask]
                kl_in_ans = kl_mask[ce_mask]
                need_kl = a.lam_kl > 0.0 and bool(kl_in_ans.any())
                with torch.no_grad():
                    kw, anchor, m0 = lm.stem(x)
                    t_v = t_i = t_stop_lp = None
                    ce0 = None
                    ce0_tok = None
                    if need_kl or a.anytime:
                        t_norm, _ = lm.coda(kw, m0, lora=False)
                        if a.anytime:
                            t_ans = t_norm[ce_mask]
                            ce0_parts = []
                            for i in range(0, len(t_ans), CHUNK):
                                lg = lm.base.lm_head(t_ans[i:i + CHUNK]).float()
                                ce0_parts.append(F.cross_entropy(lg, tg_ans[i:i + CHUNK], reduction="none"))
                            ce0_tok = torch.cat(ce0_parts) if ce0_parts else tg_ans.new_empty(0, dtype=torch.float32)
                            ce0 = ce0_tok.mean() if ce0_tok.numel() else torch.zeros((), device=dev, dtype=torch.float32)
                        if need_kl:
                            t_kl = t_norm[kl_mask]
                            tops = []
                            for i in range(0, len(t_kl), CHUNK):
                                lg = lm.base.lm_head(t_kl[i:i + CHUNK])
                                tops.append(topk_teacher(lg, a.kl_topk, stop_token_id=stop_token_id))
                            t_v = torch.cat([v for v, _, _ in tops])
                            t_i = torch.cat([idx for _, idx, _ in tops])
                            if stop_token_id is not None:
                                t_stop_lp = torch.cat([slp for _, _, slp in tops])
                            del t_kl, tops
                        del t_norm

                sup_kl_w = 0.5 * a.lam_kl   # matches upstream train_loop.py (0.5 * lam_kl on supervised answer tail)
                if a.skip_only:
                    # Frozen-adapter SkipGateHead training: zero backbone backward, bit-exact Stage-1 weights!
                    with torch.no_grad():
                        ms = lm.passes(kw, anchor, m0, a.t_max)
                        s0_norm, _ = lm.coda(kw, m0, lora=True)
                        sf_norm, _ = lm.coda(kw, ms[-1], lora=True)
                        s0_ans, sf_ans = s0_norm[ce_mask], sf_norm[ce_mask]
                        c0_p, p0_p, cf_p, pf_p = [], [], [], []
                        for i in range(0, len(s0_ans), CHUNK):
                            lg0 = lm.base.lm_head(s0_ans[i:i + CHUNK]).float()
                            lgf = lm.base.lm_head(sf_ans[i:i + CHUNK]).float()
                            c0_p.append(F.cross_entropy(lg0, tg_ans[i:i + CHUNK], reduction="none"))
                            p0_p.append(lg0.argmax(-1))
                            cf_p.append(F.cross_entropy(lgf, tg_ans[i:i + CHUNK], reduction="none"))
                            pf_p.append(lgf.argmax(-1))
                        ce_t1, pr_t1 = torch.cat(c0_p), torch.cat(p0_p)
                        ce_fin, pr_fin = torch.cat(cf_p), torch.cat(pf_p)
                        y_skip, rs_tok = compute_skip_targets(
                            pr_t1, pr_fin, ce_t1, ce_fin, a.halt_eps,
                            m0_ans=m0[ce_mask], mf_ans=ms[-1][ce_mask],
                            max_rel_shift=a.skip_max_rel_shift,
                            tg_ans=tg_ans, forbidden_ids=skip_forbidden_ids,
                        )
                        skip_pos_val = y_skip.mean().item()
                        skip_rs_val = (
                            rs_tok[y_skip > 0.5].mean().item()
                            if (rs_tok is not None and bool((y_skip > 0.5).any())) else 0.0
                        )
                        ce_fin_mean = ce_fin.mean().item()
                        del ms, s0_norm, sf_norm, s0_ans, sf_ans, c0_p, p0_p, cf_p, pf_p, ce_t1, pr_t1, ce_fin, pr_fin, rs_tok
                    s_lg = lm.skip(m0.detach(), anchor.detach())[ce_mask]
                    s_loss = F.binary_cross_entropy_with_logits(s_lg, y_skip)
                    (a.lam_skip * s_loss * share).backward()
                    stats["ce"] += ce_fin_mean * share
                    stats["skip"] += s_loss.item() * share
                    stats["skip_pos"] += skip_pos_val * share
                    stats["skip_rs"] += skip_rs_val * share
                    sup_weight_sum += share
                    skip_weight_sum += share
                    del s_lg, s_loss, y_skip, kw, anchor, m0
                elif a.control:
                    s_norm, _ = lm.coda(kw, lm.core_with_lora(kw, anchor, ckpt=True), lora=True, ckpt=True)
                    ce, kl = chunked_supervised_losses(
                        lm, s_norm[ce_mask], tg_ans, kl_in_ans if need_kl else None, t_v, t_i,
                        stop_token_id=stop_token_id, t_stop_lp=t_stop_lp, lam_stop=a.lam_stop,
                    )
                    loss = ce + sup_kl_w * kl
                    (loss * share).backward()
                    stats["ce"] += ce.item() * share
                    stats["kl"] += kl.item() * share
                    sup_weight_sum += share
                    del s_norm, ce, kl, kw, anchor, m0, loss
                elif a.anytime:
                    # Two-stage exact backward: run coda+lm_head backward one pass at a time so only ONE
                    # coda autograd graph is ever alive in VRAM (saves ~4-5 GiB at L=4096, T=4 on 9B),
                    # then propagate exact accumulated dL/d(ms[1:]) through lm.passes in one call.
                    if dev == "cuda" and x.shape[1] >= 2048 and torch.cuda.memory_reserved() > 28 * 2**30:
                        torch.cuda.empty_cache()
                    skip_mask = None
                    if eff_skip_drop > 0.0 and rng.random() < a.skip_drop_frac:
                        p_skip = rng.uniform(0.05, eff_skip_drop)
                        elig = ce_mask.clone()
                        if a.skip_drop_ce > 0.0 and ce0_tok is not None and ce0_tok.numel():
                            easy_2d = torch.zeros_like(ce_mask)
                            easy_2d[ce_mask] = ce0_tok < a.skip_drop_ce
                            elig &= easy_2d
                        if stop_token_id is not None:
                            elig &= (tgt != stop_token_id)
                        sm = (torch.rand(ce_mask.shape, device=dev) < p_skip) & elig
                        if bool(sm.any()) and bool((ce_mask & (~sm)).any()):
                            skip_mask = sm
                    ms = lm.passes(kw, anchor, m0, T, ckpt=True, skip_mask=skip_mask)
                    keep_ans = (~skip_mask)[ce_mask] if skip_mask is not None else None
                    prev, ces = ce0, []
                    need_halt = (lm.halt is not None and T >= 3 and a.lam_halt > 0.0)
                    need_skip = (lm.skip is not None and T >= 2 and a.lam_skip > 0.0)
                    need_tok_stats = need_halt or need_skip
                    tok_ces, tok_preds = [], []
                    ms_grads = []
                    ce_val = kl_val = 0.0
                    for p_ in range(1, T):
                        if dev == "cuda" and torch.cuda.memory_reserved() > 29 * 2**30:
                            torch.cuda.empty_cache()
                        mp_leaf = ms[p_].detach().requires_grad_(True)
                        s_norm, _ = lm.coda(kw, mp_leaf, lora=True, ckpt=True)
                        res = chunked_supervised_losses(
                            lm, s_norm[ce_mask], tg_ans, kl_in_ans if need_kl else None, t_v, t_i,
                            stop_token_id=stop_token_id, t_stop_lp=t_stop_lp, lam_stop=a.lam_stop,
                            return_tok_stats=need_tok_stats,
                        )
                        if need_tok_stats:
                            ce_p, kl_p, cv, pv = res
                            tok_ces.append(cv); tok_preds.append(pv)
                        else:
                            ce_p, kl_p = res
                        loss_p = (ce_p + sup_kl_w * kl_p) / (T - 1)
                        # Detach `prev` so hinge improves pass p_ instead of pushing earlier pass p_-1 upward!
                        loss_p = loss_p + a.lam_mono * F.relu(ce_p - (1.0 - a.mono_rel) * prev.detach())
                        (loss_p * share).backward()
                        ms_grads.append(mp_leaf.grad)
                        prev = ce_p.detach()
                        ce_val, kl_val = ce_p.item(), kl_p.item()
                        ces.append(round(ce_val, 4))
                        del s_norm, ce_p, kl_p, loss_p, mp_leaf
                    if need_halt:
                        # Detached self-supervised halting head: predict whether pass p_ already settled to final pass
                        # Mask strictly to non-skipped positions (keep_ans) when skip-dropout is active!
                        ce_fin, pr_fin = tok_ces[-1], tok_preds[-1]
                        h_loss = torch.zeros((), device=dev, dtype=torch.float32)
                        for p_ in range(1, T - 1):
                            y_exit = ((tok_preds[p_ - 1] == pr_fin) & (tok_ces[p_ - 1] <= ce_fin + a.halt_eps)).float()
                            pi = min(p_ - 1, cfg.slots - 1)
                            h_lg = lm.halt(ms[p_].detach(), ms[p_ - 1].detach(), pi)[ce_mask]
                            if keep_ans is not None:
                                h_lg, y_exit = h_lg[keep_ans], y_exit[keep_ans]
                            if h_lg.numel() > 0:
                                h_loss = h_loss + F.binary_cross_entropy_with_logits(h_lg, y_exit) / (T - 2)
                        (a.lam_halt * h_loss * share).backward()
                        stats["halt"] += h_loss.item() * share
                        halt_weight_sum += share
                        del h_loss
                    if need_skip:
                        # Detached Pass-0 T=1 SkipGateHead supervised with coda_lora=True (matching decode fast-path!)
                        ce_fin, pr_fin = tok_ces[-1], tok_preds[-1]
                        with torch.no_grad():
                            s0_norm, _ = lm.coda(kw, m0, lora=True)
                            s0_ans = s0_norm[ce_mask]
                            c0_parts, p0_parts = [], []
                            for i in range(0, len(s0_ans), CHUNK):
                                lg0 = lm.base.lm_head(s0_ans[i:i + CHUNK]).float()
                                c0_parts.append(F.cross_entropy(lg0, tg_ans[i:i + CHUNK], reduction="none"))
                                p0_parts.append(lg0.argmax(-1))
                            ce_t1 = torch.cat(c0_parts)
                            pr_t1 = torch.cat(p0_parts)
                            y_skip, rs_tok = compute_skip_targets(
                                pr_t1, pr_fin, ce_t1, ce_fin, a.halt_eps,
                                m0_ans=m0[ce_mask], mf_ans=ms[-1][ce_mask],
                                max_rel_shift=a.skip_max_rel_shift,
                                tg_ans=tg_ans, forbidden_ids=skip_forbidden_ids,
                            )
                            del s0_norm, s0_ans, c0_parts, p0_parts, ce_t1, pr_t1
                        s_lg = lm.skip(m0.detach(), anchor.detach())[ce_mask]
                        if keep_ans is not None:
                            s_lg, y_skip = s_lg[keep_ans], y_skip[keep_ans]
                            if rs_tok is not None:
                                rs_tok = rs_tok[keep_ans]
                        if s_lg.numel() > 0:
                            s_loss = F.binary_cross_entropy_with_logits(s_lg, y_skip)
                            (a.lam_skip * s_loss * share).backward()
                            stats["skip"] += s_loss.item() * share
                            stats["skip_pos"] += y_skip.mean().item() * share
                            if rs_tok is not None and bool((y_skip > 0.5).any()):
                                stats["skip_rs"] += rs_tok[y_skip > 0.5].mean().item() * share
                            skip_weight_sum += share
                            del s_loss
                        del s_lg, y_skip, rs_tok
                    torch.autograd.backward(ms[1:], ms_grads)
                    stats.setdefault("ce_d", []).append([round(ce0.item(), 4)] + ces)
                    stats["ce"] += ce_val * share
                    stats["kl"] += kl_val * share
                    sup_weight_sum += share
                    del ms, ms_grads, kw, anchor, m0
                else:
                    ms = lm.passes(kw, anchor, m0, T, ckpt=True)
                    s_norm, _ = lm.coda(kw, ms[-1], lora=True, ckpt=True)
                    del ms
                    ce, kl = chunked_supervised_losses(
                        lm, s_norm[ce_mask], tg_ans, kl_in_ans if need_kl else None, t_v, t_i,
                        stop_token_id=stop_token_id, t_stop_lp=t_stop_lp, lam_stop=a.lam_stop,
                    )
                    loss = ce + sup_kl_w * kl
                    (loss * share).backward()
                    stats["ce"] += ce.item() * share
                    stats["kl"] += kl.item() * share
                    sup_weight_sum += share
                    del s_norm, ce, kl, kw, anchor, m0, loss

        if a.no_separate_clip:
            active = [p for p in params.values() if p.requires_grad and p.grad is not None]
            gn = torch.nn.utils.clip_grad_norm_(active, 1.0).item() if active else 0.0
            gn_gate, gn_lora, gn_halt, gn_skip = gn, 0.0, 0.0, 0.0
        else:
            active_g = [p for p in gate_params if p.requires_grad and p.grad is not None]
            active_l = [p for p in lora_params if p.requires_grad and p.grad is not None]
            active_h = [p for p in halt_params if p.requires_grad and p.grad is not None]
            active_s = [p for p in skip_params if p.requires_grad and p.grad is not None]
            gn_gate = torch.nn.utils.clip_grad_norm_(active_g, 1.0).item() if active_g else 0.0
            gn_lora = torch.nn.utils.clip_grad_norm_(active_l, 1.0).item() if active_l else 0.0
            gn_halt = torch.nn.utils.clip_grad_norm_(active_h, 1.0).item() if active_h else 0.0
            gn_skip = torch.nn.utils.clip_grad_norm_(active_s, 1.0).item() if active_s else 0.0
            gn = math.hypot(gn_gate, gn_lora)

        opt.step()
        opt.zero_grad(set_to_none=True)
        rec = {
            "step": step,
            "ce": round(stats["ce"] / sup_weight_sum, 4) if sup_weight_sum > 0 else None,
            "kl": round(stats["kl"] / sup_weight_sum, 5) if sup_weight_sum > 0 else None,
            **({"ret_kl": round(stats["ret_kl"] / ret_weight_sum, 5)} if ret_weight_sum > 0 else {}),
            **({"halt": round(stats["halt"] / halt_weight_sum, 4)} if halt_weight_sum > 0 else {}),
            **({"skip": round(stats["skip"] / skip_weight_sum, 4),
                "skip_pos": round(stats["skip_pos"] / skip_weight_sum, 4),
                "skip_rs": round(stats["skip_rs"] / skip_weight_sum, 4)} if skip_weight_sum > 0 else {}),
            "T": stats["T"],
            **({"ce_d": stats["ce_d"]} if "ce_d" in stats else {}),
            "gn_gate": round(gn_gate, 3),
            "gn_lora": round(gn_lora, 3),
            **({"gn_halt": round(gn_halt, 3)} if halt_params else {}),
            **({"gn_skip": round(gn_skip, 3)} if skip_params else {}),
            "lr_g": round(f_gate, 4),
            "lr_l": round(f_lora, 4),
            "s": round(time.time() - t0, 1),
            "mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None,
        }
        is_eval_step = bool((val or val_mix) and (step % a.eval_every == 0 or step == a.steps))
        want_tel = bool(a.telemetry_every > 0 and (step % a.telemetry_every == 0 or step == a.steps))
        tel = None
        if want_tel or (is_eval_step and a.max_lora_share > 0):
            tel = lm.gate_telemetry(
                probe_kw, probe_anchor, probe_m0, T=a.t_max,
                include_logits=(step == a.steps or (is_eval_step and a.max_lora_share > 0)),
            )
            rec["tel"] = tel
            if not a.control and step >= 200 and tel.get("entry_rel_shift", 0.0) < 0.05:
                print(f"[WARN] step {step}: entry_rel_shift={tel['entry_rel_shift']} < 0.05 (loop gates near closed!)",
                      flush=True)
        log.write(json.dumps(rec) + "\n")
        if step % 20 == 0 or "tel" in rec:
            print(json.dumps(rec), flush=True); log.flush()
        watchdog_stop = False
        if is_eval_step:
            if val:
                curve = depth_curve(lm, tok, val, dev, a.t_max, a.omega, max_len=a.max_len)
                print(f"step {step} depth curve:", json.dumps(curve), flush=True)
                log.write(json.dumps({"step": step, "curve": curve}) + "\n"); log.flush()
                cand_ces = [curve[f"T{t}"]["ce"] for t in range(2, a.t_max + 1) if f"T{t}" in curve]
                if a.control and "T1L" in curve:
                    cand_ces = [curve["T1L"]["ce"]]
                if cand_ces:
                    cur_ce = min(cand_ces)
                    if cur_ce < best_val_ce - 1e-5:
                        best_val_ce = cur_ce
                        bad_evals = 0
                        lm.save(f"{a.out}/adapter-best.safetensors")
                        print(f"[WATCHDOG] step {step}: NEW BEST val_ce={best_val_ce:.5f}", flush=True)
                    else:
                        bad_evals += 1
                        print(f"[WATCHDOG] step {step}: val_ce={cur_ce:.5f} >= best {best_val_ce:.5f} (bad_evals={bad_evals})", flush=True)
                        if a.patience > 0 and step >= 200 and bad_evals >= a.patience:
                            print(f"[WATCHDOG] early-stopping at step {step} (patience={a.patience})", flush=True)
                            watchdog_stop = True
            if val_mix:
                lcurve = depth_curve(lm, tok, val_mix, dev, a.t_max, a.omega, batch=a.mix_batch, max_len=1024)
                print(f"step {step} latent curve:", json.dumps(lcurve), flush=True)
                log.write(json.dumps({"step": step, "latent_curve": lcurve}) + "\n"); log.flush()
            if a.max_lora_share > 0 and tel is not None and not a.control:
                lshare = tel.get("lora_logit_share", 0.0)
                if lshare > a.max_lora_share:
                    print(f"[WATCHDOG] early-stopping at step {step}: lora_logit_share={lshare:.4f} > {a.max_lora_share}", flush=True)
                    watchdog_stop = True
        if step % a.ckpt_every == 0 or step == a.steps or preempted[0] or watchdog_stop:
            lm.save(f"{a.out}/adapter-{step}.safetensors")
            tmp_st = f"{a.out}/train_state.pt.tmp"
            torch.save({
                "step": step,
                "best_val_ce": best_val_ce,
                "bad_evals": bad_evals,
                "opt": opt.state_dict(),
                "rng": rng.getstate(),
                "torch_rng": torch.get_rng_state(),
            }, tmp_st)
            os.replace(tmp_st, state_path)
            if preempted[0] and step < a.steps:
                print(f"[PREEMPT] checkpoint saved at step {step}; exiting cleanly (143)", flush=True)
                log.flush()
                sys.exit(143)
            if watchdog_stop:
                break
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
