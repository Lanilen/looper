"""Backend workarounds, switched on by environment variables (off by default):

  LOOPER_SHIFT_CONV=1   the DeltaNet short causal conv (kernel 4, depthwise) as a sum of shifted products instead of
                        F.conv1d, which on ROCm goes to MIOpen (its bf16 depthwise conv failed on an R9700, 12-01).
  LOOPER_NO_FLA=1       hide flash-linear-attention so transformers uses its torch DeltaNet (set before transformers
                        is imported: looper.model imports this module first).
"""
import os
import sys

if os.environ.get("LOOPER_NO_FLA") == "1":
    sys.modules["fla"] = None

import torch
import torch.nn.functional as F


def _shift_conv(x, weight, bias=None, activation=None, **kwargs):
    """causal_conv1d_fn: x (B, C, L), weight (C, K): out[t] = sum_k w[k] x[t - K + 1 + k] (+ bias), then activation."""
    from transformers.activations import ACT2FN
    K, L = weight.shape[-1], x.shape[-1]
    xp = F.pad(x.to(weight.dtype), (K - 1, 0))
    out = sum(xp[:, :, k:k + L] * weight[:, k, None] for k in range(K))
    if bias is not None:
        out = out + bias[:, None]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(x.dtype)


def _shift_conv_update(x, conv_state, weight, bias=None, activation=None):
    """causal_conv1d_update with the same arithmetic (the decode step)."""
    from transformers.activations import ACT2FN
    L = x.shape[-1]
    full = torch.cat([conv_state, x], dim=-1).to(weight.dtype)
    conv_state.copy_(full[:, :, -conv_state.shape[-1]:])
    K = weight.shape[-1]
    out = sum(full[:, :, full.shape[-1] - L - K + 1 + k:full.shape[-1] - K + 1 + k] * weight[:, k, None] for k in range(K))
    if bias is not None:
        out = out + bias[:, None]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(x.dtype)


def apply():
    if os.environ.get("LOOPER_SHIFT_CONV") == "1":
        import transformers.models.qwen3_5.modeling_qwen3_5 as M
        M.causal_conv1d_fn = _shift_conv
        M.causal_conv1d_update = _shift_conv_update


apply()
