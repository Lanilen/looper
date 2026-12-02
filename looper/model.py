"""A looped Qwen3.5 (qwen3_5 text model) for training: the recipe of jasontitus/loopedqwen (MIT) in PyTorch.

The base model stays frozen. Layers [core_start, core_end) run T times a token: pass 0 is the stock core, passes
1..T-1 enter through a gated workspace (the previous pass's output, rms-matched to the anchor, blended into the anchor)
and each core layer gets a low-rank cross-pass mixer before it and rank-r LoRA on its projections, with per-pass gains.
The coda's first `coda_lora_layers` layers get LoRA (on when T > 1). Every gate starts at zero, so an untrained adapter
gives the stock model at any T. The anchor is the prelude's output.

    m_prev = the previous pass's output, pi = min(p-1, S-1), ri = min(T-1-p, S-1), S = t_max - 1
    entry:  ns = rmsnorm(m_prev) * norm_s ; na = rmsnorm(anchor) * norm_a ; s_hat = ns * rms(anchor) / rms(ns)
            x = anchor + tanh(gs) * (s_hat - anchor) + gm * (entry_b @ entry_a @ [ns, na])
    mixer:  x = x + dk * x + g * (mix_b @ mix_a @ (rmsnorm(m_prev) * norm))        (before each core layer)
    LoRA:   y = W x + (alpha / r) * B diag(1 + pass_delta[pi] + rem_delta[ri]) A x
    LoopCD: h = m_{T-1} + omega (m_{T-1} - m_{T-2}), rescaled to rms(m_{T-1})           (inference, thinking only)
gs, gm, g, dk are base vectors plus per-slot rows (pass and remaining-passes tables).
"""
from __future__ import annotations

import dataclasses
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import transformers.models.qwen3_5.modeling_qwen3_5 as M

TARGETS = {
    "linear_attn": ("in_proj_qkv", "in_proj_b", "in_proj_a", "out_proj"),
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("up_proj", "down_proj"),
}


@dataclasses.dataclass
class LoopConfig:
    core_start: int
    core_end: int
    t_max: int = 4
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    coda_lora_rank: int | None = None
    coda_lora_layers: int = 6
    momentum: bool = False      # a learned per-pass over-relaxation gate (zero init = no momentum)
    use_rem: bool = True        # remaining-passes conditioning; False for early-exit models (pass p invariant to T)
    halt_head: bool = False     # learned per-token early-exit halting head on pass p >= 1
    halt_hidden: int = 64       # bottleneck width for HaltingHead

    @property
    def slots(self) -> int:
        return max(1, self.t_max - 1)

    @property
    def eff_coda_lora_rank(self) -> int:
        return self.lora_rank if self.coda_lora_rank is None else self.coda_lora_rank

    @classmethod
    def from_dict(cls, d: dict) -> "LoopConfig":
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})

    @classmethod
    def for_model(cls, n_layers: int, interval: int = 4, hidden_size: int | None = None,
                  scale_ranks: bool = False, **kw) -> "LoopConfig":
        """The 27B's split scaled: core = middle macro-blocks (whole attention blocks),
        coda LoRA = whole macro-blocks (~half the coda, aligned to `interval`).
        If `scale_ranks=True` and `hidden_size` is given, scale LoRA/entry/mixer ranks
        proportionally to hidden_size vs 27B's d=5120 so small models don't get LoRA-hijacked."""
        start = round(n_layers * 24 / 64 / interval) * interval
        end = round(n_layers * 40 / 64 / interval) * interval
        coda_blocks = (n_layers - end) // interval
        aligned_coda = max(1, coda_blocks // 2) * interval if coda_blocks > 0 else 0
        kw.setdefault("coda_lora_layers", aligned_coda)
        if scale_ranks and hidden_size is not None:
            r_lora = max(4, round(16 * hidden_size / 5120 / 4) * 4)
            r_mix = max(32, round(128 * hidden_size / 5120 / 32) * 32)
            kw.setdefault("lora_rank", r_lora)
            kw.setdefault("lora_alpha", float(2 * kw["lora_rank"]))
            kw.setdefault("mixer_rank", r_mix)
            kw.setdefault("entry_rank", r_mix)
        return cls(core_start=start, core_end=end, **kw)


class _Ctx:
    """Which pass the core's LoRA serves (None: off) and whether the coda's LoRA is on."""
    def __init__(self):
        self.pi = None
        self.ri = None
        self.coda = False


def _rms(x, eps=1e-6):
    return torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)


def _rmsnorm(x, w, eps=1e-5):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, slots: int | None, ctx: _Ctx, coda: bool,
                 use_rem: bool = True):
        super().__init__()
        self.base = base
        self.ctx, self.coda, self.use_rem = ctx, coda, use_rem
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        if slots:
            self.pass_delta = nn.Parameter(torch.zeros(slots, rank))
            if use_rem:
                self.rem_delta = nn.Parameter(torch.zeros(slots, rank))

    def forward(self, x):
        y = self.base(x)
        c = self.ctx
        if self.coda:
            if not c.coda:
                return y
            r = F.linear(x.float(), self.lora_a)
        else:
            if c.pi is None:
                return y
            gate = 1.0 + self.pass_delta[c.pi]
            if self.use_rem:
                gate = gate + self.rem_delta[c.ri]
            r = F.linear(x.float(), self.lora_a) * gate
        return y + (self.scale * F.linear(r, self.lora_b)).to(y.dtype)


class WorkspaceEntry(nn.Module):
    def __init__(self, d: int, rank: int, slots: int, use_rem: bool = True):
        super().__init__()
        self.use_rem = use_rem
        self.norm_s = nn.Parameter(torch.ones(d))
        self.norm_a = nn.Parameter(torch.ones(d))
        self.entry_a = nn.Parameter(torch.randn(rank, 2 * d) / math.sqrt(2 * d))
        self.entry_b = nn.Parameter(torch.randn(d, rank) * 1e-3)
        self.g_state_base = nn.Parameter(torch.zeros(d))
        self.g_mix_base = nn.Parameter(torch.zeros(d))
        self.g_state_pass = nn.Parameter(torch.zeros(slots, d))
        self.g_mix_pass = nn.Parameter(torch.zeros(slots, d))
        if use_rem:
            self.g_state_rem = nn.Parameter(torch.zeros(slots, d))
            self.g_mix_rem = nn.Parameter(torch.zeros(slots, d))

    def forward(self, m_prev, anchor, pi, ri):
        ns = _rmsnorm(m_prev, self.norm_s)
        na = _rmsnorm(anchor, self.norm_a)
        a = anchor.float()
        s_hat = ns * _rms(a) / _rms(ns)
        delta = F.linear(F.linear(torch.cat([ns, na], -1), self.entry_a), self.entry_b)
        gs = self.g_state_base + self.g_state_pass[pi]
        gm = self.g_mix_base + self.g_mix_pass[pi]
        if self.use_rem:
            gs = gs + self.g_state_rem[ri]
            gm = gm + self.g_mix_rem[ri]
        return (a + torch.tanh(gs) * (s_hat - a) + gm * delta).to(anchor.dtype)


class Mixer(nn.Module):
    def __init__(self, d: int, rank: int, slots: int, use_rem: bool = True):
        super().__init__()
        self.use_rem = use_rem
        self.norm = nn.Parameter(torch.ones(d))
        self.mix_a = nn.Parameter(torch.randn(rank, d) / math.sqrt(d))
        self.mix_b = nn.Parameter(torch.randn(d, rank) * 1e-3)
        self.gamma = nn.Parameter(torch.zeros(d))
        self.delta_kappa = nn.Parameter(torch.zeros(d))
        self.gamma_pass = nn.Parameter(torch.zeros(slots, d))
        self.dkappa_pass = nn.Parameter(torch.zeros(slots, d))
        if use_rem:
            self.gamma_rem = nn.Parameter(torch.zeros(slots, d))
            self.dkappa_rem = nn.Parameter(torch.zeros(slots, d))

    def forward(self, x, m_prev, pi, ri):
        dlt = F.linear(F.linear(_rmsnorm(m_prev, self.norm), self.mix_a), self.mix_b)
        g = self.gamma + self.gamma_pass[pi]
        dk = self.delta_kappa + self.dkappa_pass[pi]
        if self.use_rem:
            g = g + self.gamma_rem[ri]
            dk = dk + self.dkappa_rem[ri]
        xf = x.float()
        return (xf + dk * xf + g * dlt).to(x.dtype)


class HaltingHead(nn.Module):
    """Tiny learned per-token early-exit head evaluated on pass p >= 1 (zero overhead at T=1).
    Reads RMSNorm(m_p), RMSNorm(m_p - m_{p-1}), scalar log(step_norm), plus per-pass bias -> exit logit.
    sigmoid(logit) estimates P(token has already settled to final pass, safe to exit at pass p)."""
    def __init__(self, d: int, hidden: int, slots: int):
        super().__init__()
        self.norm_m = nn.Parameter(torch.ones(d))
        self.norm_d = nn.Parameter(torch.ones(d))
        self.fc1 = nn.Linear(2 * d + 1, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, 1, bias=True)
        self.pass_bias = nn.Parameter(torch.zeros(slots))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, m_p, m_prev, pi):
        mp = m_p.float()
        dm = mp - m_prev.float()
        sn = dm.norm(dim=-1, keepdim=True) / mp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        feat = torch.cat([_rmsnorm(mp, self.norm_m), _rmsnorm(dm, self.norm_d), torch.log(sn + 1e-4)], dim=-1)
        h = F.silu(self.fc1(feat))
        return self.fc2(h).squeeze(-1) + self.pass_bias[pi]


def loopcd(m_last, m_ref, omega):
    h = m_last.float() + omega * (m_last.float() - m_ref.float())
    return (h * _rms(m_last) / _rms(h)).to(m_last.dtype)


class LoopedQwen35(nn.Module):
    """base: a Qwen3_5ForCausalLM (frozen). Only the adapter's parameters train."""

    def __init__(self, base, cfg: LoopConfig):
        super().__init__()
        self.base, self.cfg = base, cfg
        for p in base.parameters():
            p.requires_grad_(False)
        tm = base.model
        d = tm.config.hidden_size
        interval = getattr(tm.config, "full_attention_interval", 4)
        self.ctx = _Ctx()
        types = tm.config.layer_types
        n_layers = len(tm.layers)
        assert 0 < cfg.core_start < cfg.core_end < n_layers, (
            f"require 0 < core_start < core_end < {n_layers} (got {cfg.core_start}..{cfg.core_end})"
        )
        assert cfg.core_start % interval == 0 and cfg.core_end % interval == 0, (
            f"core_start/core_end must be multiples of full_attention_interval={interval} "
            f"(got {cfg.core_start}..{cfg.core_end})"
        )
        self.entry = WorkspaceEntry(d, cfg.entry_rank, cfg.slots, use_rem=cfg.use_rem)
        self.mixers = nn.ModuleList(
            Mixer(d, cfg.mixer_rank, cfg.slots, use_rem=cfg.use_rem) for _ in range(cfg.core_start, cfg.core_end)
        )
        self.halt = HaltingHead(d, cfg.halt_hidden, cfg.slots) if cfg.halt_head else None
        if cfg.momentum:
            # pass p starts from m_{p-1} + w (m_{p-1} - m_{p-2}) (m_{-1} = the anchor), w = base + per-slot rows
            self.mom_base = nn.Parameter(torch.zeros(d))
            self.mom_pass = nn.Parameter(torch.zeros(cfg.slots, d))
        coda_end = min(n_layers, cfg.core_end + cfg.coda_lora_layers)
        self.loras = nn.ModuleDict()
        core_layers = list(range(cfg.core_start, cfg.core_end)) if cfg.lora_rank > 0 else []
        coda_layers = list(range(cfg.core_end, coda_end)) if cfg.eff_coda_lora_rank > 0 else []
        for il in core_layers + coda_layers:
            layer, coda = tm.layers[il], il >= cfg.core_end
            r = cfg.eff_coda_lora_rank if coda else cfg.lora_rank
            for mod_name, projs in TARGETS.items():
                mod = getattr(layer, mod_name, None)
                if mod is None:
                    continue
                for pn in projs:
                    lin = LoRALinear(getattr(mod, pn), r, cfg.lora_alpha, None if coda else cfg.slots,
                                     self.ctx, coda, use_rem=cfg.use_rem)
                    setattr(mod, pn, lin)
                    self.loras[f"{'coda' if coda else 'core'}.{il}.{mod_name}.{pn}".replace(".", "__")] = lin
        self.layer_types = types
        self._adapter_keys = [k for k, v in self.named_parameters() if v.requires_grad]

    @staticmethod
    def is_lora_key(key: str) -> bool:
        return ("lora_" in key) or ("pass_delta" in key) or ("rem_delta" in key)

    @staticmethod
    def is_no_weight_decay_key(key: str) -> bool:
        """Norms, biases, gates, pass/rem tables, and momentum scales must never receive AdamW weight decay
        (matches upstream looped_qwen38.py; notably *_pass / *_rem tables are 2D but are gates, not projections)."""
        no_wd = (".norm", "norm_", ".bias", "pass_bias", "gamma", "delta_kappa", "dkappa_", "g_state", "g_mix",
                 "pass_delta", "rem_delta", "mom_")
        return any(part in key for part in no_wd)

    def set_lora_requires_grad(self, flag: bool):
        for k, v in self.adapter_state().items():
            if self.is_lora_key(k):
                v.requires_grad_(flag)

    @property
    def has_lora(self) -> bool:
        return len(self.loras) > 0

    # -- the adapter's own parameters (the LoRA modules hold the frozen base too)
    def adapter_state(self):
        named = dict(self.named_parameters())
        return {k: named[k] for k in self._adapter_keys}

    def save(self, path):
        from safetensors.torch import save_file
        save_file({k: v.detach().float().contiguous().cpu() for k, v in self.adapter_state().items()}, path)
        json.dump(dataclasses.asdict(self.cfg), open(path.rsplit(".", 1)[0] + ".json", "w"), indent=1)

    def load(self, path):
        from safetensors.torch import load_file
        sd = load_file(path)
        missing = set(self.adapter_state()) - set(sd)
        assert not missing, f"missing {sorted(missing)[:5]}"
        self.load_state_dict(sd, strict=False)

    @torch.no_grad()
    def gate_telemetry(self, kw=None, anchor=None, m0=None, T=None, include_logits=False):
        """Weight magnitudes of recurrent gates/LoRA and (when stem outputs are provided) live activation shifts."""
        e = self.entry
        gs_parts = [e.g_state_base.detach().float().flatten(), e.g_state_pass.detach().float().flatten()]
        gm_parts = [e.g_mix_base.detach().float().flatten(), e.g_mix_pass.detach().float().flatten()]
        if e.use_rem:
            gs_parts.append(e.g_state_rem.detach().float().flatten())
            gm_parts.append(e.g_mix_rem.detach().float().flatten())
        g_state_all = torch.cat(gs_parts)
        g_mix_all = torch.cat(gm_parts)
        gammas = torch.cat([torch.cat([m.gamma.detach().float().flatten(), m.gamma_pass.detach().float().flatten()]
                                      + ([m.gamma_rem.detach().float().flatten()] if m.use_rem else []))
                            for m in self.mixers])
        dks = torch.cat([torch.cat([m.delta_kappa.detach().float().flatten(), m.dkappa_pass.detach().float().flatten()]
                                   + ([m.dkappa_rem.detach().float().flatten()] if m.use_rem else []))
                         for m in self.mixers])
        out = {
            "g_state_base_mean": round(e.g_state_base.detach().float().abs().mean().item(), 5),
            "g_state_base_max": round(e.g_state_base.detach().float().abs().max().item(), 5),
            "g_state_all_mean": round(g_state_all.abs().mean().item(), 5),
            "g_mix_mean": round(g_mix_all.abs().mean().item(), 5),
            "gamma_mean": round(gammas.abs().mean().item(), 5),
            "dk_mean": round(dks.abs().mean().item(), 5),
        }
        if self.has_lora:
            lbs = [p.detach().float().abs().mean().item() for k, p in self.adapter_state().items() if k.endswith(".lora_b")]
            out["lora_b_mean"] = round(sum(lbs) / max(1, len(lbs)), 5)
        if kw is not None and anchor is not None and m0 is not None:
            T_eval = T or self.cfg.t_max
            was_train = self.training
            self.eval()
            try:
                pi0, ri0 = 0, min(max(T_eval - 2, 0), self.cfg.slots - 1)
                x1 = self.entry(m0, anchor, pi0, ri0)
                a_norm = anchor.float().norm(dim=-1).clamp_min(1e-6)
                out["entry_rel_shift"] = round(((x1.float() - anchor.float()).norm(dim=-1) / a_norm).mean().item(), 5)
                ms = self.passes(kw, anchor, m0, T_eval)
                m0_norm = m0.float().norm(dim=-1).clamp_min(1e-6)
                out["pass1_rel_shift"] = round(((ms[1].float() - m0.float()).norm(dim=-1) / m0_norm).mean().item(), 5)
                out["passT_rel_shift"] = round(((ms[-1].float() - m0.float()).norm(dim=-1) / m0_norm).mean().item(), 5)
                if T_eval >= 3:
                    out["step_norms"] = [
                        round(((ms[p].float() - ms[p - 1].float()).norm(dim=-1) /
                               ms[p].float().norm(dim=-1).clamp_min(1e-6)).mean().item(), 5)
                        for p in range(1, T_eval)
                    ]
                if self.halt is not None and T_eval >= 2:
                    out["halt_p_mean"] = [
                        round(torch.sigmoid(self.halt(ms[p], ms[p - 1], min(p - 1, self.cfg.slots - 1))).mean().item(), 4)
                        for p in range(1, T_eval)
                    ]
                if self.has_lora:
                    m1L = self.core_with_lora(kw, anchor)
                    m1L_norm = m1L.float().norm(dim=-1).clamp_min(1e-6)
                    out["non_lora_rel_shift"] = round(((ms[1].float() - m1L.float()).norm(dim=-1) / m1L_norm).mean().item(), 5)
                if include_logits:
                    n0, _ = self.coda(kw, m0, lora=False)
                    nT, _ = self.coda(kw, ms[-1], lora=True)
                    lg0 = self.base.lm_head(n0[:, -1:]).float()
                    lgT = self.base.lm_head(nT[:, -1:]).float()
                    dT = (lgT - lg0).abs().mean().item()
                    out["logit_diff_T"] = round(dT, 4)
                    if self.has_lora:
                        n1L, _ = self.coda(kw, m1L, lora=True)
                        lg1L = self.base.lm_head(n1L[:, -1:]).float()
                        d1L = (lg1L - lg0).abs().mean().item()
                        out["logit_diff_1L"] = round(d1L, 4)
                        out["lora_logit_share"] = round(d1L / max(dT, 1e-6), 4)
                        out["logit_diff_T_vs_1L"] = round((lgT - lg1L).abs().mean().item(), 4)
            finally:
                if was_train:
                    self.train()
        return out

    # -- forward pieces
    def prepare(self, input_ids):
        """Embeddings and the per-layer arguments, as Qwen3_5TextModel.forward builds them (no cache)."""
        tm = self.base.model
        emb = tm.embed_tokens(input_ids)
        pos = torch.arange(emb.shape[1], device=emb.device).view(1, 1, -1).expand(4, emb.shape[0], -1)
        text_pos, pos = pos[0], pos[1:]
        mk = {"config": tm.config, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": text_pos}
        masks = {"full_attention": M.create_causal_mask(**mk), "linear_attention": M.create_recurrent_attention_mask(**mk)}
        pe = tm.rotary_emb(emb, pos)
        return emb, {"pe": pe, "masks": masks, "text_pos": text_pos}

    def _layer(self, il, h, kw, pi=None, ri=None, coda=False, ckpt=False, cache=None):
        layer = self.base.model.layers[il]

        def run(x):
            c = self.ctx
            c.pi, c.ri, c.coda = pi, ri, coda
            try:
                return layer(x, position_embeddings=kw["pe"], attention_mask=kw["masks"][self.layer_types[il]],
                             position_ids=kw["text_pos"], cache=cache, use_cache=cache is not None)
            finally:
                c.pi = c.ri = None
                c.coda = False

        return checkpoint(run, h, use_reentrant=False) if ckpt else run(h)

    def stem(self, input_ids):
        """Prelude + pass 0 (the stock core): (kw, anchor, m0)."""
        h, kw = self.prepare(input_ids)
        for il in range(self.cfg.core_start):
            h = self._layer(il, h, kw)
        anchor = h
        for il in range(self.cfg.core_start, self.cfg.core_end):
            h = self._layer(il, h, kw)
        return kw, anchor, h

    def passes(self, kw, anchor, m0, T, ckpt=False, caches=None, momentum=0.0, rem_as=None):
        """Passes 1..T-1 from the stem: [m0, m1, ..., m_{T-1}] (the passes' own outputs, never nudged).

        caches: one per pass (caches[p] for pass p) when generating. momentum: a fixed over-relaxation at every
        transition (inference only, rms-matched like LoopCD); a learned one (cfg.momentum) applies by itself.
        rem_as: the total passes the slot index "remaining" assumes (default T; an exit runs as if t_max)."""
        cfg, S = self.cfg, self.cfg.slots
        total = rem_as or T
        ms = [m0]
        for p in range(1, T):
            pi, ri = min(p - 1, S - 1), min(max(total - 1 - p, 0), S - 1)
            prev, before = ms[-1], (ms[-2] if len(ms) >= 2 else anchor)
            if cfg.momentum:
                w = self.mom_base + self.mom_pass[pi]
                start = (prev.float() + w * (prev.float() - before.float())).to(prev.dtype)
            elif momentum:   # a float, or one weight a transition (a schedule: transition p uses momentum[p - 1])
                mo = momentum[min(p - 1, len(momentum) - 1)] if isinstance(momentum, (list, tuple)) else momentum
                start = loopcd(prev, before, mo) if mo else prev
            else:
                start = prev
            x = self.entry(start, anchor, pi, ri)
            for k, il in enumerate(range(cfg.core_start, cfg.core_end)):
                x = self.mixers[k](x, start, pi, ri)
                x = self._layer(il, x, kw, pi=pi, ri=ri, ckpt=ckpt, cache=caches[p] if caches else None)
            ms.append(x)
        return ms

    def core_with_lora(self, kw, anchor, ckpt=False):
        """The control without a loop: the core once, with its LoRA at slot (0, 0) (same capacity, depth 1)."""
        h = anchor
        for il in range(self.cfg.core_start, self.cfg.core_end):
            h = self._layer(il, h, kw, pi=0, ri=0, ckpt=ckpt)
        return h

    def coda(self, kw, h, lora=True, ckpt=False):
        """The layers after the core and the final norm: (normed, pre_norm)."""
        for il in range(self.cfg.core_end, len(self.base.model.layers)):
            h = self._layer(il, h, kw, coda=lora, ckpt=ckpt)
        return self.base.model.norm(h), h

    def forward(self, input_ids, T=1, omega=0.0):
        """Logits at depth T (LoopCD with omega > 0 and T >= 2). T=1 is the stock model."""
        kw, anchor, m0 = self.stem(input_ids)
        ms = self.passes(kw, anchor, m0, T)
        h = loopcd(ms[-1], ms[-2], omega) if omega and T >= 2 else ms[-1]
        normed, _ = self.coda(kw, h, lora=T > 1)
        return self.base.lm_head(normed)
