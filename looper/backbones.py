"""Thin model-family abstraction so LoopedQwen35 / train / generate / eval9b work across
Qwen3.5 (hybrid GDN + FullAttn, M-RoPE), standard dense CausalLMs (Qwen2/3/Llama), and
upcoming Qwen 4 (4B/etc.) with minimal architecture-specific glue.

To onboard a new model family whose attention/RoPE signature differs from Qwen3.5 and
standard HuggingFace CausalLMs, add a ~25-line BackboneAdapter subclass and register it
in `detect_backbone()`.
"""
from __future__ import annotations

import torch


# Candidate projection submodules searched per decoder layer (only those present on the layer are wrapped)
DEFAULT_LORA_TARGETS: dict[str, tuple[str, ...]] = {
    "linear_attn": ("in_proj_qkv", "in_proj_b", "in_proj_a", "out_proj"),
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("up_proj", "down_proj"),
}


class BackboneAdapter:
    """Model-family hook isolating base-model attribute access, macro-block alignment,
    attention/recurrent mask construction, RoPE inputs, and single-layer invocation."""

    name: str = "generic"

    def __init__(self, base):
        self.base = base
        self.tm = base.model
        self.cfg = base.config

    @property
    def layers(self):
        return self.tm.layers

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def hidden_size(self) -> int:
        return int(self.cfg.hidden_size)

    @property
    def macro_block_size(self) -> int:
        return int(getattr(self.cfg, "full_attention_interval", 1) or 1)

    @property
    def layer_types(self) -> list[str]:
        lt = getattr(self.cfg, "layer_types", None)
        if lt is not None:
            return list(lt)
        return ["full_attention"] * self.n_layers

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.tm.embed_tokens(input_ids)

    def final_norm(self, h: torch.Tensor) -> torch.Tensor:
        return self.tm.norm(h)

    def lm_head(self, normed_h: torch.Tensor) -> torch.Tensor:
        return self.base.lm_head(normed_h)

    def lora_targets_for_layer(self, layer) -> list[tuple[str, str, object]]:
        """Return [(mod_name, proj_name, nn.Linear), ...] present on `layer`."""
        found = []
        for mod_name, projs in DEFAULT_LORA_TARGETS.items():
            mod = getattr(layer, mod_name, None)
            if mod is None:
                continue
            for pn in projs:
                lin = getattr(mod, pn, None)
                if lin is not None and isinstance(lin, torch.nn.Linear):
                    found.append((mod_name, pn, lin))
        return found

    def prepare_train(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Build embeddings and layer kwargs for uncached teacher-forced forward."""
        raise NotImplementedError

    def prepare_decode(self, ids: torch.Tensor, mask: torch.Tensor, pos2d: torch.Tensor,
                       cache0) -> tuple[torch.Tensor, dict]:
        """Build embeddings and layer kwargs for cached prefill/decode step."""
        raise NotImplementedError

    def call_layer(self, il: int, h: torch.Tensor, kw: dict, cache=None) -> torch.Tensor:
        """Invoke decoder layer `il` and return the hidden-state tensor."""
        raise NotImplementedError


class Qwen35Backbone(BackboneAdapter):
    """Qwen3.5 hybrid Gated DeltaNet + Full Attention with 4-row M-RoPE."""

    name = "qwen3_5"

    def __init__(self, base):
        super().__init__(base)
        import transformers.models.qwen3_5.modeling_qwen3_5 as M
        self._M = M

    @property
    def macro_block_size(self) -> int:
        return int(getattr(self.cfg, "full_attention_interval", 4) or 4)

    @property
    def layer_types(self) -> list[str]:
        lt = getattr(self.cfg, "layer_types", None)
        if lt is not None:
            return list(lt)
        iv = self.macro_block_size
        return ["full_attention" if (i + 1) % iv == 0 else "linear_attention" for i in range(self.n_layers)]

    def prepare_train(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
        emb = self.embed(input_ids)
        pos = torch.arange(emb.shape[1], device=emb.device).view(1, 1, -1).expand(4, emb.shape[0], -1)
        text_pos, pos3 = pos[0], pos[1:]
        mk = {"config": self.cfg, "inputs_embeds": emb, "attention_mask": None,
              "cache": None, "position_ids": text_pos}
        masks = {
            "full_attention": self._M.create_causal_mask(**mk),
            "linear_attention": self._M.create_recurrent_attention_mask(**mk),
        }
        pe = self.tm.rotary_emb(emb, pos3)
        return emb, {"pe": pe, "masks": masks, "text_pos": text_pos}

    def prepare_decode(self, ids: torch.Tensor, mask: torch.Tensor, pos2d: torch.Tensor,
                       cache0) -> tuple[torch.Tensor, dict]:
        emb = self.embed(ids)
        pos = pos2d[None].expand(4, -1, -1)
        text_pos, pos3 = pos[0], pos[1:]
        mk = {"config": self.cfg, "inputs_embeds": emb, "attention_mask": mask,
              "cache": cache0, "position_ids": text_pos}
        masks = {
            "full_attention": self._M.create_causal_mask(**mk),
            "linear_attention": self._M.create_recurrent_attention_mask(**mk),
        }
        pe = self.tm.rotary_emb(emb, pos3)
        return emb, {"pe": pe, "masks": masks, "text_pos": text_pos}

    def call_layer(self, il: int, h: torch.Tensor, kw: dict, cache=None) -> torch.Tensor:
        layer = self.layers[il]
        ltype = self.layer_types[il]
        out = layer(
            h,
            position_embeddings=kw["pe"],
            attention_mask=kw["masks"][ltype],
            position_ids=kw["text_pos"],
            cache=cache,
            use_cache=cache is not None,
        )
        return out[0] if isinstance(out, tuple) else out


class StandardCausalBackbone(BackboneAdapter):
    """Generic HuggingFace CausalLM backbone (Qwen2/3, Llama, Mistral, standard dense/hybrid Qwen 4)."""

    name = "standard_causal"

    def __init__(self, base):
        super().__init__(base)
        try:
            from transformers.masking_utils import create_causal_mask
            self._create_causal_mask = create_causal_mask
        except Exception:
            self._create_causal_mask = None

    def _build_mask(self, emb: torch.Tensor, mask: torch.Tensor | None, pos2d: torch.Tensor, cache):
        if self._create_causal_mask is None:
            return None
        try:
            return self._create_causal_mask(
                config=self.cfg, inputs_embeds=emb, attention_mask=mask,
                cache=cache, position_ids=pos2d,
            )
        except TypeError:
            cache_pos = pos2d[0] if pos2d.shape[0] > 0 else torch.arange(emb.shape[1], device=emb.device)
            return self._create_causal_mask(
                config=self.cfg, inputs_embeds=emb, attention_mask=mask,
                cache_position=cache_pos, past_key_values=cache, position_ids=pos2d,
            )

    def prepare_train(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
        emb = self.embed(input_ids)
        pos2d = torch.arange(emb.shape[1], device=emb.device).unsqueeze(0).expand(emb.shape[0], -1)
        pe = self.tm.rotary_emb(emb, pos2d) if hasattr(self.tm, "rotary_emb") else None
        cm = self._build_mask(emb, None, pos2d, None)
        return emb, {"pe": pe, "masks": {"full_attention": cm}, "text_pos": pos2d}

    def prepare_decode(self, ids: torch.Tensor, mask: torch.Tensor, pos2d: torch.Tensor,
                       cache0) -> tuple[torch.Tensor, dict]:
        emb = self.embed(ids)
        pe = self.tm.rotary_emb(emb, pos2d) if hasattr(self.tm, "rotary_emb") else None
        cm = self._build_mask(emb, mask, pos2d, cache0)
        return emb, {"pe": pe, "masks": {"full_attention": cm}, "text_pos": pos2d}

    def call_layer(self, il: int, h: torch.Tensor, kw: dict, cache=None) -> torch.Tensor:
        layer = self.layers[il]
        ltype = self.layer_types[il]
        attn_mask = kw["masks"].get(ltype, kw["masks"].get("full_attention"))
        call_kw = {
            "attention_mask": attn_mask,
            "position_ids": kw["text_pos"],
            "use_cache": cache is not None,
        }
        if kw["pe"] is not None:
            call_kw["position_embeddings"] = kw["pe"]
        if cache is not None:
            call_kw["cache"] = cache
        try:
            out = layer(h, **call_kw)
        except TypeError:
            if "cache" in call_kw:
                c = call_kw.pop("cache")
                call_kw["past_key_values"] = c
            out = layer(h, **call_kw)
        return out[0] if isinstance(out, tuple) else out


def detect_backbone(base) -> BackboneAdapter:
    mtype = str(getattr(base.config, "model_type", "")).lower()
    if mtype.startswith("qwen3_5"):
        return Qwen35Backbone(base)
    return StandardCausalBackbone(base)


def load_base_model(model_dir: str, dtype=torch.bfloat16):
    """Model-agnostic HuggingFace base loader (prefers AutoModelForCausalLM, falls back to Qwen3_5ForCausalLM)."""
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    except Exception:
        from transformers import Qwen3_5ForCausalLM
        return Qwen3_5ForCausalLM.from_pretrained(model_dir, dtype=dtype)


def resolve_special_tokens(tok, stop_tok: str | None = None, think_end_tok: str = "</think>") -> dict:
    """Resolve stop/EOS and </think> token strings and IDs cleanly across Qwen3.5, Qwen 4, and other tokenizers."""
    if stop_tok:
        stop_str = stop_tok
    else:
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if im_end is not None and im_end != tok.unk_token_id:
            stop_str = "<|im_end|>"
        else:
            stop_str = tok.eos_token or "<|im_end|>"
    stop_id = tok.convert_tokens_to_ids(stop_str)
    if stop_id is None or stop_id == tok.unk_token_id:
        stop_id = tok.eos_token_id

    think_ids = tok.encode(think_end_tok, add_special_tokens=False) if think_end_tok else []
    think_end_id = int(think_ids[-1]) if think_ids else None
    return {
        "stop_str": stop_str,
        "stop_id": int(stop_id) if stop_id is not None else None,
        "think_end_str": think_end_tok,
        "think_end_id": think_end_id,
    }
