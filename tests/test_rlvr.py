"""CPU unit tests for looper/rlvr.py (Dr.GRPO v2)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from looper.rlvr import (
    chunked_lm_head_logprobs,
    compute_drgrpo_advantages,
    grade_math_verifiable,
)


def test_chunked_lm_head_matches_unchunked_value_and_grad():
    torch.manual_seed(0)
    d, V, G = 32, 128, 37
    head = nn.Linear(d, V, bias=False)
    h1 = torch.randn(1, G, d, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    tgt = torch.randint(0, V, (G,))

    # Unchunked reference
    logits = head(h1)[0].float()
    ref_lp = F.log_softmax(logits, dim=-1).gather(1, tgt.unsqueeze(-1)).squeeze(-1)
    ref_lp.sum().backward()
    ref_h_grad = h1.grad.clone()
    ref_w_grad = head.weight.grad.clone()

    head.zero_grad()
    chk_lp = chunked_lm_head_logprobs(head, h2, tgt, chunk_size=11, use_ckpt=True)
    chk_lp.sum().backward()

    assert torch.allclose(ref_lp, chk_lp, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref_h_grad, h2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref_w_grad, head.weight.grad, atol=1e-5, rtol=1e-5)


def test_drgrpo_advantages_and_zero_variance_filter():
    # Prompt 0: mixed 1,0,1,0 -> mean 0.5 -> +0.5,-0.5,+0.5,-0.5
    # Prompt 1: all 1s -> filtered out (std=0)
    # Prompt 2: mixed 1,0,0,0 but rollout 1 too short (<4) -> only valid ones active
    rewards = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    lens = [100, 100, 100, 100, 100, 100, 100, 100, 100, 2, 100, 100]
    adv, active = compute_drgrpo_advantages(rewards, lens, prompts_per_step=3, group_size=4, dr_grpo=True)
    assert adv[:4] == [0.5, -0.5, 0.5, -0.5]
    assert adv[4:8] == [0.0, 0.0, 0.0, 0.0]
    assert adv[8] == 0.75 and adv[9] == 0.0 and adv[10] == -0.25 and adv[11] == -0.25
    assert active == [0, 1, 2, 3, 8, 10, 11]


def test_grade_math_verifiable_strict_think_close():
    # Must fail when </think> is missing
    ok, why = grade_math_verifiable("thinking \\boxed{42}", "42", require_think_close=True)
    assert not ok and why == "unclosed_think"
    # Must pass when </think> closes and boxed answer matches
    ok, why = grade_math_verifiable("reasoning</think>Therefore $\\boxed{\\dfrac{1}{2}}$.", "\\frac{1}{2}", require_think_close=True)
    assert ok and why == "exact_norm"
    # Numeric equivalence
    ok, why = grade_math_verifiable("done</think>\\boxed{1,250.0}", "1250", require_think_close=True)
    assert ok and why == "float_eq"
    # Wrong answer
    ok, why = grade_math_verifiable("done</think>\\boxed{7}", "8", require_think_close=True)
    assert not ok


if __name__ == "__main__":
    test_chunked_lm_head_matches_unchunked_value_and_grad()
    test_drgrpo_advantages_and_zero_variance_filter()
    test_grade_math_verifiable_strict_think_close()
    print("ALL RLVR TESTS PASSED")
