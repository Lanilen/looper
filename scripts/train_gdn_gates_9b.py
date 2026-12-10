#!/usr/bin/env python3
"""Train 768 per-head GDN carry-over gates (24 GDN layers x 32 value heads) for Qwen3.5-9B shared_gdn Looper,
then export updated Pantheon v2.1 GGUF with `pantheon.has_gdn_gates = true`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from looper.pantheon9b import load_9b_model
from pantheon import LooperBackend
from pantheon.cache import is_kv_layer, snapshot_cache
from pantheon.export_gguf import export_pantheon_gguf
from pantheon.gdn_gates import GDNHeadGates


class _DiffLayerProxy:
    def __init__(self, parent: "_DiffHybridCache", il: int, orig):
        self._p = parent
        self._il = il
        self.is_sliding = getattr(orig, "is_sliding", False)
        self.is_initialized = True

    def get_seq_length(self) -> int:
        return self._p._seq_len

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self._p._seq_len + query_length, 0


class _DiffHybridCache:
    """Non-mutating hybrid cache view allowing exact autograd into blended GDN initial states."""

    def __init__(self, base_cache: DynamicCache, seq_len: int, custom_recurrent: dict[int, torch.Tensor], conv_snaps: dict[int, torch.Tensor]):
        self._base = base_cache
        self._seq_len = seq_len
        self._rec = dict(custom_recurrent)
        self._conv = {il: t.clone() for il, t in conv_snaps.items()}
        self._kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for il, layer in enumerate(base_cache.layers):
            if is_kv_layer(layer) and getattr(layer, "is_initialized", False) and layer.keys is not None:
                self._kv[il] = (
                    layer.keys[..., :seq_len, :].detach(),
                    layer.values[..., :seq_len, :].detach(),
                )
        self.layers = [_DiffLayerProxy(self, il, l) for il, l in enumerate(base_cache.layers)]

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seq_len

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> tuple[int, int]:
        return self._seq_len + int(cache_position.shape[0]), 0

    def is_recording_past(self, layer_idx: int) -> bool:
        return False

    def get_conv_state(self, layer_idx: int, state_idx: int = 0):
        return self._conv.get(layer_idx)

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
        return self._rec.get(layer_idx)

    def update_conv_state(self, conv_states: torch.Tensor, layer_idx: int, state_idx: int = 0, conv_kernel_size: int = 4, **kw):
        prev = self._conv[layer_idx].to(device=conv_states.device, dtype=conv_states.dtype)
        full = torch.cat([prev, conv_states], dim=-1)
        self._conv[layer_idx] = full[..., -conv_kernel_size:]
        return full

    def update_recurrent_state(self, recurrent_states: torch.Tensor, layer_idx: int, state_idx: int = 0, **kw):
        self._rec[layer_idx] = recurrent_states
        return recurrent_states

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args, **kw):
        k0, v0 = self._kv[layer_idx]
        k = torch.cat([k0.to(key_states.device, key_states.dtype), key_states], dim=-2)
        v = torch.cat([v0.to(value_states.device, value_states.dtype), value_states], dim=-2)
        self._kv[layer_idx] = (k, v)
        return k, v


def format_math_prompt(question: str) -> str:
    return f"Solve the following math problem step by step. Put your final numeric answer after ####.\n\n{question}"


@torch.no_grad()
def precompute_shared_gdn_states(lm, tok, cases: list[dict], *, T: int = 4, device: str = "cuda") -> list[dict]:
    be = LooperBackend(
        lm, tok, T=T, halt_thr=0.98, omega=0.15,
        skip_thr=0.995, skip_thr_answer=0.85, device=device,
    )
    prepared = []
    for case in cases:
        prompt = format_math_prompt(case["question"])
        prompt_ids = be.encode_prompt(prompt, thinking=True)
        prefix_ids = be.encode_text(case["prefix"])
        wrong_ids = be.encode_text(case["wrong_branch"])
        real_ids = be.encode_text(case["realization"])
        corr_ids = be.encode_text(case["correct_cont"])

        head_ids = prompt_ids + prefix_ids[:-1]
        reentry_tok = prefix_ids[-1]
        t0_pos = len(head_ids)

        sess = be.new_session(T=T, halt_thr=0.98, omega=0.15, skip_thr=0.995, skip_thr_answer=0.85)
        be.step(sess, torch.tensor([head_ids], dtype=torch.long, device=device), is_prefill=True, in_think=True)
        c0 = sess.state["caches"][0]
        snap_t0 = snapshot_cache(c0, store_device="cpu")

        kv_t0 = {}
        for il, layer in enumerate(c0.layers):
            if is_kv_layer(layer) and getattr(layer, "is_initialized", True) and layer.keys is not None:
                kv_t0[il] = (layer.keys.detach().cpu().clone(), layer.values.detach().cpu().clone())

        for tid in [reentry_tok, *wrong_ids, *real_ids]:
            be.step(sess, torch.tensor([[tid]], dtype=torch.long, device=device), is_prefill=False, in_think=True)
        snap_t2 = snapshot_cache(sess.state["caches"][0], store_device="cpu")

        prepared.append({
            "id": case["id"],
            "t0_pos": t0_pos,
            "reentry_tok": reentry_tok,
            "corr_ids": corr_ids,
            "snap_t0": snap_t0,
            "snap_t2": snap_t2,
            "kv_t0": kv_t0,
        })
    return prepared


def differentiable_nll_looped(lm, rec: dict, gates: GDNHeadGates, *, T: int = 3, device: str = "cuda", norm_preserve: bool = True) -> torch.Tensor:
    t0_pos = rec["t0_pos"]
    seq_ids = [rec["reentry_tok"]] + rec["corr_ids"][:-1]
    targets = torch.tensor(rec["corr_ids"], dtype=torch.long, device=device)
    L = len(seq_ids)

    base_cache = DynamicCache(config=lm.base.model.config)
    for il, (k, v) in rec["kv_t0"].items():
        base_cache.layers[il].update(k.to(device), v.to(device))

    alphas = gates.alphas()
    custom_rec: dict[int, torch.Tensor] = {}
    conv_snaps: dict[int, torch.Tensor] = {}
    for idx, il in enumerate(gates.gdn_layer_indices):
        s0 = rec["snap_t0"].recurrent_states[il][0].to(device=device, dtype=torch.float32)
        s2 = rec["snap_t2"].recurrent_states[il][0].to(device=device, dtype=torch.float32)
        a_h = alphas[idx].view(1, -1, 1, 1)
        s_new = (1.0 - a_h) * s0 + a_h * s2
        if norm_preserve:
            orig_n = s0.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
            new_n = s_new.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
            scale = torch.where(orig_n > 1e-6, orig_n / new_n.clamp_min(1e-6), torch.ones_like(orig_n))
            s_new = s_new * scale
        custom_rec[il] = s_new
        conv_snaps[il] = rec["snap_t0"].conv_states[il][0].to(device=device)

    ids = torch.tensor([seq_ids], dtype=torch.long, device=device)
    mask = torch.ones((1, t0_pos + L), dtype=torch.long, device=device)
    pos2d = torch.arange(t0_pos, t0_pos + L, dtype=torch.long, device=device).unsqueeze(0)
    emb, kw = lm.backbone.prepare_decode(ids, mask, pos2d, base_cache)

    cs, ce = lm.cfg.core_start, lm.cfg.core_end
    diff_c0 = _DiffHybridCache(base_cache, t0_pos, custom_rec, conv_snaps)
    h = emb
    for il in range(cs):
        h = lm._layer(il, h, kw, cache=diff_c0)
    anchor = h
    for il in range(cs, ce):
        h = lm._layer(il, h, kw, cache=diff_c0)
    m0 = h

    ms = [m0]
    for p in range(1, T):
        diff_cp = _DiffHybridCache(base_cache, t0_pos, custom_rec, conv_snaps)
        mp = lm.step_pass(kw, anchor, ms, p, T, cache=diff_cp, momentum=0.0, rem_as=None)
        ms.append(mp)

    out = ms[-1]
    for il in range(ce, lm.backbone.n_layers):
        out = lm._layer(il, out, kw, coda=True, cache=diff_c0)
    logits = lm.backbone.lm_head(lm.backbone.final_norm(out))[0].float()
    return F.cross_entropy(logits, targets)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/md0/models/qwen3.5-9b")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out-gguf", required=True)
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.25)
    ap.add_argument("--init-alpha", type=float, default=0.50)
    ap.add_argument("--l2-reg", type=float, default=0.005)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    cases = json.loads(Path(a.cases).read_text())
    lm, tok = load_9b_model(a.model, a.adapter, a.device)
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)

    gdn_indices = [il for il, lt in enumerate(lm.backbone.layer_types) if "linear" in str(lt).lower()]
    print(f"Precomputing shared_gdn states on {len(cases['train'])} train + {len(cases['val'])} val cases ({len(gdn_indices)} GDN layers)...", flush=True)
    tr_recs = precompute_shared_gdn_states(lm, tok, cases["train"], T=4, device=a.device)
    va_recs = precompute_shared_gdn_states(lm, tok, cases["val"], T=4, device=a.device)

    n_heads = int(tr_recs[0]["snap_t0"].recurrent_states[gdn_indices[0]][0].shape[1])
    print(f"Detected GDN state n_heads={n_heads} -> training {len(gdn_indices)*n_heads} scalar GDNHeadGates", flush=True)

    @torch.no_grad()
    def _eval_nll(recs: list[dict], g: GDNHeadGates) -> float:
        return sum(float(differentiable_nll_looped(lm, r, g, T=a.T, device=a.device).item()) for r in recs) / max(1, len(recs))

    baselines = {}
    for label, av in (("hard_0.00", 1e-4), ("u_0.25", 0.25), ("u_0.50", 0.50), ("u_0.85", 0.85), ("full_1.00", 1.0 - 1e-4)):
        g_b = GDNHeadGates(gdn_indices, n_heads=n_heads, init_alpha=av).to(a.device)
        baselines[label] = round(_eval_nll(va_recs, g_b), 4)
    print(f"  [val baselines] {json.dumps(baselines)}", flush=True)

    gates = GDNHeadGates(gdn_indices, n_heads=n_heads, init_alpha=a.init_alpha).to(a.device)
    opt = torch.optim.Adam(gates.parameters(), lr=a.lr)
    init_logits = gates.alpha_logits.detach().clone()

    best_val = baselines.get(f"u_{a.init_alpha:.2f}", _eval_nll(va_recs, gates))
    best_logits = gates.alpha_logits.detach().clone()

    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for rec in tr_recs:
            nll = differentiable_nll_looped(lm, rec, gates, T=a.T, device=a.device)
            loss = nll / len(tr_recs) + (a.l2_reg / len(tr_recs)) * (gates.alpha_logits - init_logits).pow(2).mean()
            loss.backward()
            tot += float(nll.item()) / len(tr_recs)
        opt.step()
        if step in (1, 5, 10, 15, 20, 25, a.steps):
            vn = _eval_nll(va_recs, gates)
            al = gates.alphas().detach()
            print(
                f"  step {step:2d}/{a.steps} | train_nll={tot:.4f} val_nll={vn:.4f} | "
                f"alpha mean={al.mean():.3f} min={al.min():.3f} max={al.max():.3f} std={al.std():.3f}",
                flush=True,
            )
            if vn < best_val:
                best_val = vn
                best_logits = gates.alpha_logits.detach().clone()

    with torch.no_grad():
        gates.alpha_logits.copy_(best_logits)
    gates.eval()
    al = gates.alphas().detach()
    per_layer = [round(float(x), 3) for x in al.mean(dim=1)]

    bundle_dir = Path(a.bundle)
    gates_path = bundle_dir / "gdn_gates.safetensors"
    gates.save(gates_path)
    print(f"Saved {gates_path} | per-layer mean alpha: {per_layer}", flush=True)

    info = export_pantheon_gguf(bundle_dir, Path(a.out_gguf), anchor_layer=11, monitor_layer=19, base_name="Qwen3.5-9B")
    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_layers": len(gdn_indices),
        "n_heads": n_heads,
        "baselines": baselines,
        "val_best_nll": round(best_val, 4),
        "alpha_stats": {
            "mean": round(float(al.mean()), 4),
            "min": round(float(al.min()), 4),
            "p25": round(float(al.quantile(0.25)), 4),
            "median": round(float(al.median()), 4),
            "p75": round(float(al.quantile(0.75)), 4),
            "max": round(float(al.max()), 4),
            "per_layer_mean": per_layer,
        },
        "gguf_export": info,
    }
    (bundle_dir / "gdn_gates_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("GDN_GATES_9B_DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
