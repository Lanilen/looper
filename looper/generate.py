"""Batched sampling from a looped Qwen3.5 with a cache per pass (left padding, thinking on or off).

`generate(lm, tok, items, mode, T, ...)` -> one dict per item: the generated token ids, the text, the thinking token
count (tokens before </think>), finish ("stop" at <|im_end|>, "length" at max_new). mode "loop" runs passes 1..T-1 on
their own caches (T=1: the stock model); "control" runs the core once with its LoRA (slot 0) and the coda's LoRA.
Every pass reads the same positions; pass p keeps its own attention KV and DeltaNet states (caches[p]).
"""
import torch
from transformers.cache_utils import DynamicCache

from looper.backbones import resolve_special_tokens
from looper.model import loopcd


def _prompt_ids(tok, item, thinking):
    msgs = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
    p = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=thinking, tokenize=True)
    return list(p["input_ids"] if hasattr(p, "keys") else p)


def _nudged(ms, p, omega, anchor=None):
    """The readout at pass p (ms index), LoopCD-nudged.
    omega supports:
      - float: fixed LoopCD factor on all tokens
      - list/tuple of floats: per-exit-pass schedule (pass p >= 1 uses omega[min(p-1, len-1)], e.g. 0.0,0.05,0.15
        keeps omega=0 for tokens that already settled at T=2 and ramps only for deeper unresolved tokens)
      - "step:MAX:REF": per-token relative-step-gated omega = clamp(MAX * (||m_p - m_{p-1}|| / ||m_p||) / REF, 0, MAX),
        keeping omega near 0 for already-settled tokens without Aitken's small/small ratio saturation
      - "aitken:MAX": per-token contraction extrapolation r/(1-r) clamped to [0, MAX]; no nudge where p < 2."""
    if isinstance(omega, (list, tuple)):
        w = omega[min(max(p - 1, 0), len(omega) - 1)] if omega else 0.0
        return loopcd(ms[p], ms[p - 1], w) if w else ms[p]
    if isinstance(omega, str) and omega.startswith("step:"):
        parts = omega.split(":")
        mx = float(parts[1])
        ref = float(parts[2]) if len(parts) > 2 else 0.05
        rel = (ms[p].float() - ms[p - 1].float()).norm(dim=-1, keepdim=True) / ms[p].float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        w = (mx * (rel / max(ref, 1e-6))).clamp(0.0, mx)
        return loopcd(ms[p], ms[p - 1], w)
    if isinstance(omega, str) and omega.startswith("aitken"):
        if p < 2:
            return ms[p]
        mx = float(omega.split(":")[1])
        d1 = (ms[p].float() - ms[p - 1].float()).norm(dim=-1, keepdim=True)
        d0 = (ms[p - 1].float() - ms[p - 2].float()).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        r = (d1 / d0).clamp(max=0.95)
        return loopcd(ms[p], ms[p - 1], (r / (1 - r)).clamp(0, mx))
    return loopcd(ms[p], ms[p - 1], omega) if omega else ms[p]


def _apply_omega(ms, p, omega, think_mask=None):
    """Apply LoopCD readout nudge at pass p only where `think_mask` (shape [B]) is True.
    If `think_mask` is None or all-False, returns `ms[p]` unmodified."""
    if not omega or think_mask is None or not bool(think_mask.any()):
        return ms[p]
    nudged = _nudged(ms, p, omega)
    if bool(think_mask.all()):
        return nudged
    return torch.where(think_mask[:, None, None], nudged, ms[p])


def _is_linear_layer(layer) -> bool:
    return hasattr(layer, "recurrent_states") and hasattr(layer, "conv_states")


def _is_kv_layer(layer) -> bool:
    return hasattr(layer, "keys") and hasattr(layer, "values") and not _is_linear_layer(layer)


@torch.no_grad()
def _copy_state_dict_or_tensor(src, dst):
    """Copy GDN conv/recurrent state (either dict[int, Tensor|None] or bare Tensor) in-place or by clone."""
    if isinstance(src, dict) and isinstance(dst, dict):
        for k, v in src.items():
            if v is None:
                continue
            if k in dst and dst[k] is not None:
                dst[k].copy_(v)
            else:
                dst[k] = v.clone()
    elif src is not None and dst is not None:
        dst.copy_(src)


@torch.no_grad()
def snapshot_gdn_states(cache, core_start: int, core_end: int) -> dict[int, tuple]:
    """Snapshot `(conv_states, recurrent_states)` for all GDN linear layers in `[core_start, core_end)`."""
    snap: dict[int, tuple] = {}
    layers = getattr(cache, "layers", None)
    if layers is None:
        return snap
    for il in range(core_start, min(core_end, len(layers))):
        ls = layers[il]
        if not _is_linear_layer(ls):
            continue
        cs = ({k: (v.clone() if v is not None else None) for k, v in ls.conv_states.items()}
              if isinstance(ls.conv_states, dict)
              else (ls.conv_states.clone() if ls.conv_states is not None else None))
        rs = ({k: (v.clone() if v is not None else None) for k, v in ls.recurrent_states.items()}
              if isinstance(ls.recurrent_states, dict)
              else (ls.recurrent_states.clone() if ls.recurrent_states is not None else None))
        snap[il] = (cs, rs)
    return snap


@torch.no_grad()
def restore_gdn_states(cache, snap: dict[int, tuple], core_start: int, core_end: int) -> None:
    """Restore snapshotted GDN `(conv_states, recurrent_states)` into `cache` in-place."""
    layers = getattr(cache, "layers", None)
    if layers is None:
        return
    for il, (cs, rs) in snap.items():
        if il < core_start or il >= core_end or il >= len(layers):
            continue
        lp = layers[il]
        if not _is_linear_layer(lp):
            continue
        if isinstance(cs, dict) and isinstance(lp.conv_states, dict):
            _copy_state_dict_or_tensor(cs, lp.conv_states)
            _copy_state_dict_or_tensor(rs, lp.recurrent_states)
            if hasattr(lp, "has_previous_state"):
                for k, v in cs.items():
                    if v is not None:
                        lp.has_previous_state[k] = True
                        if hasattr(lp, "is_conv_states_initialized"):
                            lp.is_conv_states_initialized[k] = True
            if hasattr(lp, "is_recurrent_states_initialized") and isinstance(rs, dict):
                for k, v in rs.items():
                    if v is not None:
                        lp.is_recurrent_states_initialized[k] = True
        else:
            if cs is not None:
                if lp.conv_states is not None:
                    lp.conv_states.copy_(cs)
                else:
                    lp.conv_states = cs.clone()
            if rs is not None:
                if lp.recurrent_states is not None:
                    lp.recurrent_states.copy_(rs)
                else:
                    lp.recurrent_states = rs.clone()


@torch.no_grad()
def commit_gdn_per_item(caches: list, picked_p: torch.Tensor, core_start: int, core_end: int) -> None:
    """Single Committed GDN State: commit each batch item `b`'s winning pass `picked_p[b]` into `caches[0]`."""
    if not caches:
        return
    c0 = caches[0]
    l0s = getattr(c0, "layers", None)
    if l0s is None:
        return
    B = int(picked_p.shape[0])
    for il in range(core_start, min(core_end, len(l0s))):
        dst = l0s[il]
        if not _is_linear_layer(dst):
            continue
        if B == 1:
            p = int(picked_p[0].item())
            if p != 0 and p < len(caches):
                src = caches[p].layers[il]
                _copy_state_dict_or_tensor(src.conv_states, dst.conv_states)
                _copy_state_dict_or_tensor(src.recurrent_states, dst.recurrent_states)
            continue
        for p in range(1, len(caches)):
            mask = picked_p == p
            if not bool(mask.any()):
                continue
            idx = mask.nonzero(as_tuple=False).flatten()
            src = caches[p].layers[il]
            if isinstance(dst.conv_states, dict) and isinstance(src.conv_states, dict):
                for k in dst.conv_states:
                    if dst.conv_states[k] is not None and src.conv_states.get(k) is not None:
                        dst.conv_states[k][idx] = src.conv_states[k][idx]
                for k in dst.recurrent_states:
                    if dst.recurrent_states[k] is not None and src.recurrent_states.get(k) is not None:
                        dst.recurrent_states[k][idx] = src.recurrent_states[k][idx]
            else:
                if dst.conv_states is not None and src.conv_states is not None:
                    dst.conv_states[idx] = src.conv_states[idx]
                if dst.recurrent_states is not None and src.recurrent_states is not None:
                    dst.recurrent_states[idx] = src.recurrent_states[idx]


@torch.no_grad()
def sync_kv_only(caches: list, src_idx: int, dst_start: int, core_start: int, core_end: int) -> None:
    """Append `caches[src_idx]`'s newest single-token `(k_t, v_t)` slice to KV layers only (never touches GDN)."""
    if dst_start >= len(caches) or src_idx >= len(caches):
        return
    csrc = caches[src_idx]
    for p in range(dst_start, len(caches)):
        cp = caches[p]
        for il in range(core_start, core_end):
            if il >= len(csrc.layers) or il >= len(cp.layers):
                continue
            ls = csrc.layers[il]
            lp = cp.layers[il]
            if _is_kv_layer(ls) and ls.keys is not None and ls.keys.numel() > 0:
                k_new = ls.keys[:, :, -1:, :]
                v_new = ls.values[:, :, -1:, :]
                if getattr(lp, "keys", None) is None or lp.keys.numel() == 0:
                    lp.keys = k_new.clone()
                    lp.values = v_new.clone()
                else:
                    lp.keys = torch.cat([lp.keys, k_new], dim=2)
                    lp.values = torch.cat([lp.values, v_new], dim=2)


@torch.no_grad()
def sync_kv_per_item(caches: list, picked_p: torch.Tensor, core_start: int, core_end: int) -> None:
    """For batched decode under `shared_gdn=True`, overwrite newest KV slice on skipped passes `p > picked_p[b]`
    so batched decode produces 100% identical KV caches to true `B=1` early exit."""
    T = len(caches)
    if T <= 1:
        return
    c0 = caches[0]
    l0s = getattr(c0, "layers", None)
    if l0s is None:
        return
    for il in range(core_start, min(core_end, len(l0s))):
        if not _is_kv_layer(l0s[il]):
            continue
        for src_p in range(T - 1):
            mask = picked_p == src_p
            if not bool(mask.any()):
                continue
            idx = mask.nonzero(as_tuple=False).flatten()
            ls = caches[src_p].layers[il]
            if ls.keys is None or ls.keys.numel() == 0:
                continue
            for dst_p in range(src_p + 1, T):
                ld = caches[dst_p].layers[il]
                if ld.keys is not None and ld.keys.numel() > 0:
                    ld.keys[idx, :, -1:, :] = ls.keys[idx, :, -1:, :]
                    ld.values[idx, :, -1:, :] = ls.values[idx, :, -1:, :]


@torch.no_grad()
def sync_pass_caches(caches: list, src_idx: int, dst_start: int, core_start: int, core_end: int) -> None:
    """Keep skipped pass caches exact-length aligned with `caches[src_idx]` after early exit or T=1 skip.
    - Full-attention KV layers inside `[core_start, core_end)`: append `caches[src_idx]`'s newest single-token
      `(k_t, v_t)` slice to each skipped pass cache.
    - Hybrid linear-attention (GDN) layers inside `[core_start, core_end)`: in-place copy `conv_states` and
      `recurrent_states` so subsequent deeper tokens see exact aligned recurrent state."""
    if dst_start >= len(caches) or src_idx >= len(caches):
        return
    csrc = caches[src_idx]
    for p in range(dst_start, len(caches)):
        cp = caches[p]
        for il in range(core_start, core_end):
            if il >= len(csrc.layers) or il >= len(cp.layers):
                continue
            ls = csrc.layers[il]
            lp = cp.layers[il]
            if _is_kv_layer(ls) and ls.keys is not None and ls.keys.numel() > 0:
                k_new = ls.keys[:, :, -1:, :]
                v_new = ls.values[:, :, -1:, :]
                if getattr(lp, "keys", None) is None or lp.keys.numel() == 0:
                    lp.keys = k_new.clone()
                    lp.values = v_new.clone()
                else:
                    lp.keys = torch.cat([lp.keys, k_new], dim=2)
                    lp.values = torch.cat([lp.values, v_new], dim=2)
            elif _is_linear_layer(ls) and _is_linear_layer(lp):
                if isinstance(ls.conv_states, dict) and isinstance(lp.conv_states, dict):
                    for k, v in ls.conv_states.items():
                        if k in lp.conv_states and lp.conv_states[k] is not None and v is not None:
                            lp.conv_states[k].copy_(v)
                    for k, v in ls.recurrent_states.items():
                        if k in lp.recurrent_states and lp.recurrent_states[k] is not None and v is not None:
                            lp.recurrent_states[k].copy_(v)
                else:
                    if ls.conv_states is not None and lp.conv_states is not None:
                        lp.conv_states.copy_(ls.conv_states)
                    if ls.recurrent_states is not None and lp.recurrent_states is not None:
                        lp.recurrent_states.copy_(ls.recurrent_states)


def _forward(lm, ids, mask, pos2d, caches, mode, T, omega, momentum=0.0, exit_tau=None, stats=None,
             is_prefill=False, think_mask=None, halt_thr=None, skip_thr=None, skip_thr_think=None):
    """Logits for the last position.
    - Never applies LoopCD (`omega`), `skip_thr`, `exit_tau`, or `halt_thr` during prompt prefill (`is_prefill=True`
      or `ids.shape[1] > 1`), keeping coda KV/DeltaNet prompt caches uncorrupted.
    - During decode, LoopCD (`omega`) is gated strictly by `think_mask` (True only while inside <think>).
    - `skip_thr` / `skip_thr_think`: if `lm.skip` is present, skips core passes 1..T-1 when
      `sigmoid(skip(m0, anchor)) >= thr` (using `skip_thr_think` inside <think> if provided, else `skip_thr`;
      pass `skip_thr_think > 1.0` to keep LoopCD active inside <think> while skipping aggressively outside).
      Always keeps `coda_lora=True` on T=1 skip to preserve </think> closure alignment.
    - `halt_thr`: if `lm.halt` is present, reads each decode token out at the first pass p >= 1 whose learned
      `sigmoid(halt(m_p, m_{p-1}, pi)) >= halt_thr` (true early-exit `break` + cache sync when batch size == 1).
    - `exit_tau`: step-norm fallback rule (`||m_p - m_{p-1}|| / ||m_p|| < exit_tau`)."""
    emb, kw = lm.backbone.prepare_decode(ids, mask, pos2d, caches[0])
    cs, ce = lm.cfg.core_start, lm.cfg.core_end
    prefill = bool(is_prefill or ids.shape[1] > 1)
    eff_think_mask = None if prefill else think_mask
    B = ids.shape[0]
    h = emb
    for il in range(cs):
        h = lm._layer(il, h, kw, cache=caches[0])
    anchor = h
    if mode == "control":
        for il in range(cs, ce):
            h = lm._layer(il, h, kw, pi=0, ri=0, cache=caches[0])
        out, coda_lora = h, True
    else:
        shared_gdn = bool(getattr(lm.cfg, "shared_gdn", False)) and T >= 2
        gdn_prev = snapshot_gdn_states(caches[0], cs, ce) if (shared_gdn and not prefill) else None
        for il in range(cs, ce):
            h = lm._layer(il, h, kw, cache=caches[0])
        m0 = h
        use_skip = (
            lm.skip is not None and not prefill and T >= 2
            and (skip_thr is not None or skip_thr_think is not None)
        )
        skipped = None
        if use_skip:
            sp = torch.sigmoid(lm.skip(m0, anchor))  # (B, L)
            thr_o = float(skip_thr) if skip_thr is not None else 2.0
            thr_t = float(skip_thr_think) if skip_thr_think is not None else thr_o
            if eff_think_mask is not None:
                thr_b = torch.where(
                    eff_think_mask[:, None],
                    torch.full((B, 1), thr_t, device=sp.device, dtype=sp.dtype),
                    torch.full((B, 1), thr_o, device=sp.device, dtype=sp.dtype),
                )
            else:
                thr_b = thr_o
            skipped = sp >= thr_b  # (B, L)
            if stats is not None:
                stats.setdefault("skip_probs", []).append(sp[:, -1].float().cpu())

        if skipped is not None and bool(skipped.all()):
            # True Pass-0 T=1 fast-path: zero extra core passes!
            if shared_gdn:
                # caches[0] already holds committed S_t^(0); only sync KV lengths!
                sync_kv_only(caches, src_idx=0, dst_start=1, core_start=cs, core_end=ce)
            else:
                sync_pass_caches(caches, src_idx=0, dst_start=1, core_start=cs, core_end=ce)
            out = m0
            coda_lora = True  # preserve looped </think> closure alignment
            if stats is not None:
                stats.setdefault("exit", []).extend([1] * B)
                stats.setdefault("t1_skip", []).extend([1] * B)
        else:
            use_halt = (halt_thr is not None and lm.halt is not None and not prefill and T >= 2)
            use_tau = (not use_halt and exit_tau is not None and not prefill and T >= 2)
            rem_as = lm.cfg.t_max if ((use_halt or use_tau) and lm.cfg.use_rem) else None
            eff_mom = 0.0 if prefill else momentum

            if B == 1 and (use_halt or use_tau):
                # True single-stream early-exit break + exact pass-cache sync
                ms = [m0]
                exit_p = T - 1
                halt_ps, step_vs = [], []
                for p in range(1, T):
                    if shared_gdn and gdn_prev is not None:
                        restore_gdn_states(caches[p], gdn_prev, cs, ce)
                    mp = lm.step_pass(kw, anchor, ms, p, T, cache=caches[p], momentum=eff_mom, rem_as=rem_as)
                    ms.append(mp)
                    if use_halt:
                        hp = torch.sigmoid(lm.halt(ms[p], ms[p - 1], min(p - 1, lm.cfg.slots - 1)))
                        halt_ps.append(hp[:, -1].float().cpu())
                        if p < T - 1 and float(hp[0, -1].item()) >= halt_thr:
                            if shared_gdn:
                                commit_gdn_per_item(caches, torch.tensor([p], device=ids.device), cs, ce)
                                sync_kv_only(caches, src_idx=p, dst_start=p + 1, core_start=cs, core_end=ce)
                            else:
                                sync_pass_caches(caches, src_idx=p, dst_start=p + 1, core_start=cs, core_end=ce)
                            exit_p = p
                            break
                    else:
                        sn = ((ms[p].float() - ms[p - 1].float()).norm(dim=-1) /
                              ms[p].float().norm(dim=-1).clamp_min(1e-6))
                        step_vs.append(sn[:, -1].float().cpu())
                        if p < T - 1 and float(sn[0, -1].item()) < exit_tau:
                            if shared_gdn:
                                commit_gdn_per_item(caches, torch.tensor([p], device=ids.device), cs, ce)
                                sync_kv_only(caches, src_idx=p, dst_start=p + 1, core_start=cs, core_end=ce)
                            else:
                                sync_pass_caches(caches, src_idx=p, dst_start=p + 1, core_start=cs, core_end=ce)
                            exit_p = p
                            break
                if shared_gdn and exit_p == T - 1:
                    commit_gdn_per_item(caches, torch.tensor([exit_p], device=ids.device), cs, ce)
                out = _apply_omega(ms, exit_p, omega, eff_think_mask)
                if stats is not None:
                    stats.setdefault("exit", []).append(exit_p + 1)
                    if use_skip:
                        stats.setdefault("t1_skip", []).append(0)
                    if halt_ps:
                        stats.setdefault("halt_probs", []).append(torch.stack(halt_ps))
                    if step_vs:
                        stats.setdefault("steps", []).append(torch.stack(step_vs))
            else:
                if shared_gdn and not prefill and gdn_prev is not None:
                    ms = [m0]
                    for p in range(1, T):
                        restore_gdn_states(caches[p], gdn_prev, cs, ce)
                        ms.append(lm.step_pass(kw, anchor, ms, p, T, cache=caches[p], momentum=eff_mom, rem_as=rem_as))
                else:
                    ms = lm.passes(kw, anchor, m0, T, caches=caches, momentum=eff_mom, rem_as=rem_as)
                if use_halt:
                    probs = torch.stack([
                        torch.sigmoid(lm.halt(ms[p], ms[p - 1], min(p - 1, lm.cfg.slots - 1)))
                        for p in range(1, T)
                    ])   # (T-1, B, L)
                    settled = probs >= halt_thr
                    first = torch.where(settled.any(0), settled.float().argmax(0) + 1, torch.full_like(probs[0], T - 1).long())
                    cand = torch.stack([_apply_omega(ms, p, omega, eff_think_mask) for p in range(1, T)])
                    idx = (first - 1)[None, ..., None].expand(1, *cand.shape[1:])
                    out = cand.gather(0, idx)[0]
                    passes_used = first[:, -1] + 1
                    if stats is not None:
                        stats.setdefault("halt_probs", []).append(probs[:, :, -1].float().cpu())
                elif use_tau:
                    steps = torch.stack([((ms[p].float() - ms[p - 1].float()).norm(dim=-1) /
                                          ms[p].float().norm(dim=-1).clamp_min(1e-6)) for p in range(1, T)])   # (T-1, B, L)
                    settled = steps < exit_tau
                    first = torch.where(settled.any(0), settled.float().argmax(0) + 1, torch.full_like(steps[0], T - 1).long())
                    cand = torch.stack([_apply_omega(ms, p, omega, eff_think_mask) for p in range(1, T)])
                    idx = (first - 1)[None, ..., None].expand(1, *cand.shape[1:])
                    out = cand.gather(0, idx)[0]
                    passes_used = first[:, -1] + 1
                    if stats is not None:
                        stats.setdefault("steps", []).append(steps[:, :, -1].float().cpu())
                else:
                    out = _apply_omega(ms, T - 1, omega, eff_think_mask) if T >= 2 else ms[-1]
                    passes_used = torch.full((B,), T, device=ids.device, dtype=torch.long)

                if skipped is not None and bool(skipped.any()):
                    out = torch.where(skipped[..., None], m0, out)
                    passes_used = torch.where(skipped[:, -1], torch.ones_like(passes_used), passes_used)

                if shared_gdn:
                    picked_p = (
                        torch.full((B,), T - 1, device=ids.device, dtype=torch.long)
                        if prefill
                        else (passes_used - 1)
                    )
                    commit_gdn_per_item(caches, picked_p, cs, ce)
                    if not prefill:
                        sync_kv_per_item(caches, picked_p, cs, ce)

                if stats is not None and (use_halt or use_tau or use_skip):
                    stats.setdefault("exit", []).extend(passes_used.tolist())
                    if use_skip:
                        stats.setdefault("t1_skip", []).extend(skipped[:, -1].long().tolist())
            coda_lora = T > 1
    for il in range(ce, lm.backbone.n_layers):
        out = lm._layer(il, out, kw, coda=coda_lora, cache=caches[0])
    return lm.backbone.lm_head(lm.backbone.final_norm(out[:, -1:]))[:, 0].float()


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
             temp=0.6, top_p=0.95, top_k=20, presence_penalty=0.0, seed=0, device="cuda", log=None,
             momentum=0.0, exit_tau=None, halt_thr=None, skip_thr=None, skip_thr_think=None, stats=None):
    lm.eval()
    sp = resolve_special_tokens(tok)
    end = sp["stop_id"]
    think_end = sp["think_end_id"]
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
        in_think = torch.full((B,), bool(thinking), dtype=torch.bool, device=device)
        logits = _forward(lm, ids, mask, pos, caches, mode, T, omega, momentum, exit_tau, None,
                          is_prefill=True, think_mask=None, halt_thr=halt_thr,
                          skip_thr=skip_thr, skip_thr_think=skip_thr_think)
        seen = (
            torch.zeros((B, logits.shape[-1]), dtype=torch.bool, device=device)
            if presence_penalty != 0.0
            else None
        )
        batch_arange = torch.arange(B, device=device) if seen is not None else None
        last_pos = pos[:, -1]
        for step in range(max_new):
            step_logits = (
                logits - seen.to(logits.dtype) * float(presence_penalty)
                if seen is not None
                else logits
            )
            nxt = _sample(step_logits, temp, top_p, top_k, gen)
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            if seen is not None:
                seen[batch_arange, nxt] |= ~done
            for b in range(B):
                if not done[b]:
                    outs[b].append(int(nxt[b]))
            done |= nxt == end
            if bool(done.all()):
                break
            in_think = in_think & (nxt != think_end)
            mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=device)], -1)
            last_pos = last_pos + 1
            live = ~done
            st = {} if stats is not None else None
            logits = _forward(lm, nxt[:, None], mask, last_pos[:, None], caches, mode, T, omega, momentum, exit_tau, st,
                              is_prefill=False, think_mask=in_think, halt_thr=halt_thr,
                              skip_thr=skip_thr, skip_thr_think=skip_thr_think)
            if st and "exit" in st:
                stats.setdefault("exit", []).extend(e for e, l in zip(st["exit"], live.tolist()) if l)
                if "t1_skip" in st:
                    stats.setdefault("t1_skip", []).extend(s for s, l in zip(st["t1_skip"], live.tolist()) if l)
                if "steps" in st:
                    stats.setdefault("steps", []).append(st["steps"][0][:, live.cpu()])
                if "halt_probs" in st:
                    stats.setdefault("halt_probs", []).append(st["halt_probs"][0][:, live.cpu()])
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
