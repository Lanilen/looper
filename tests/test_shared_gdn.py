"""CPU unit tests for Single Committed GDN State + Parallel Skip-Dropout in looper."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

# Ensure repo root is on sys.path even without PYTHONPATH=.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Reuse the tiny hybrid KV+GDN mock backbone from sibling repo for zero-download CPU tests
sys.path.insert(0, str(Path("/srv/work/src/loopexit")))
from tests.mock_backbone import MockCausalLM, MockCache, MockTokenizer  # noqa: E402

from looper.model import LoopConfig, LoopedQwen35  # noqa: E402
from looper.generate import generate  # noqa: E402
import looper.generate as LGEN  # noqa: E402
from looper.backbones import BackboneAdapter  # noqa: E402


class _LooperMockBackbone(BackboneAdapter):
    name = "mock_looper"

    def prepare_train(self, input_ids):
        return self.embed(input_ids), {}

    def prepare_decode(self, ids, mask, pos2d, cache0):
        return self.embed(ids), {}

    def call_layer(self, il, h, kw, cache=None):
        cl = cache.layers[il] if cache is not None else None
        return self.layers[il](h, cache_layer=cl)


def test_looper_shared_gdn_exact_b1_vs_b3_parity():
    torch.manual_seed(23)
    base = MockCausalLM(n_layers=12, d=32, vocab=64, hybrid=True).eval()
    cfg = LoopConfig(
        core_start=4, core_end=8, t_max=4, lora_rank=4, entry_rank=8, mixer_rank=8,
        coda_lora_layers=4, use_rem=False, halt_head=True, skip_gate=True, shared_gdn=True,
    )
    # Monkey-patch detect_backbone + DynamicCache for tiny CPU mock
    import looper.model as LMOD
    orig_detect = LMOD.detect_backbone
    orig_dc = LGEN.DynamicCache
    LMOD.detect_backbone = lambda b: _LooperMockBackbone(b)
    LGEN.DynamicCache = lambda config=None: MockCache(base.config.layer_types, base.config.hidden_size)
    try:
        lm = LoopedQwen35(base, cfg).eval()
        with torch.no_grad():
            lm.entry.g_state_base.normal_(0, 0.4)
            lm.entry.g_mix_base.normal_(0, 0.3)
            for m in lm.mixers:
                m.gamma.normal_(0, 0.3)
                m.delta_kappa.normal_(0, 0.1)
            for p in lm.adapter_state().values():
                if p.ndim >= 2:
                    p.add_(torch.randn_like(p) * 0.05)
            lm.skip.fc2.weight.normal_(0, 0.5)
            lm.skip.fc2.bias.zero_()
            lm.halt.fc2.weight.normal_(0, 0.5)
            lm.halt.pass_bias.zero_()

        # 1) All-True skip_mask in parallel passes() matches m0 bit-for-bit
        ids = torch.randint(4, 60, (2, 10))
        kw, anc, m0 = lm.stem(ids)
        ms_skip = lm.passes(kw, anc, m0, 4, skip_mask=torch.ones_like(ids, dtype=torch.bool))
        for p in range(1, 4):
            assert torch.allclose(ms_skip[p], m0, atol=1e-5)

        # 2) True B=1 vs B=3 parity with active SkipGate + HaltingHead!
        tok = MockTokenizer(vocab=64)
        items = [{"id": f"p{i}", "prompt": s} for i, s in enumerate(["alpha", "bravo", "delta"])]
        st_b1: dict = {}
        outs_b1 = [
            generate(lm, tok, [it], mode="loop", T=4, omega=0.15, thinking=True, max_new=10,
                     batch=1, temp=0.0, halt_thr=0.50, skip_thr=0.50, skip_thr_think=0.50,
                     device="cpu", stats=st_b1)[0]
            for it in items
        ]
        st_b3: dict = {}
        outs_b3 = generate(lm, tok, items, mode="loop", T=4, omega=0.15, thinking=True, max_new=10,
                           batch=3, temp=0.0, halt_thr=0.50, skip_thr=0.50, skip_thr_think=0.50,
                           device="cpu", stats=st_b3)
        assert any(e == 1 for e in st_b1["exit"]) and any(e >= 2 for e in st_b1["exit"]), f"exits={st_b1['exit']}"
        for i in range(len(items)):
            assert outs_b1[i]["gen_ids"] == outs_b3[i]["gen_ids"], (
                f"looper item {i} B=1 vs B=3 diverged!\n  B=1: {outs_b1[i]['gen_ids']}\n  B=3: {outs_b3[i]['gen_ids']}"
            )
    finally:
        LMOD.detect_backbone = orig_detect
        LGEN.DynamicCache = orig_dc
    print("LOOPER SHARED_GDN EXACT B=1 vs B=3 PARITY PASS! exits:", st_b1["exit"])


def test_compute_skip_targets_state_drift_and_boundaries():
    from looper.train import compute_skip_targets

    pr_t1 = torch.tensor([10, 20, 30, 40, 50])
    pr_fin = torch.tensor([10, 20, 99, 40, 50])
    ce_t1 = torch.tensor([0.02, 0.02, 0.02, 0.02, 0.20])
    ce_fin = torch.tensor([0.01, 0.01, 0.01, 0.01, 0.01])
    # Token 0: small shift (0.05), Token 1: large shift (0.50), Token 2: argmax mismatch,
    # Token 3: forbidden </think> id=40, Token 4: CE gap > 0.05
    mf = torch.tensor([
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
    ])
    m0 = torch.tensor([
        [0.95, 0.0],
        [0.50, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
    ])
    tg = torch.tensor([10, 20, 30, 40, 50])

    # Without state-drift guard: tokens 0 & 1 are positive (token 3 blocked by forbidden_ids)
    y_no_rs, rs = compute_skip_targets(pr_t1, pr_fin, ce_t1, ce_fin, 0.05, m0, mf, max_rel_shift=0.0, tg_ans=tg, forbidden_ids=(40, 999))
    assert y_no_rs.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0], f"got {y_no_rs.tolist()}"
    assert abs(float(rs[0]) - 0.05) < 1e-5 and abs(float(rs[1]) - 0.50) < 1e-5

    # With state-drift guard (0.18): token 1 (shift=0.50) is ALSO blocked -> only token 0 is skippable!
    y_rs, _ = compute_skip_targets(pr_t1, pr_fin, ce_t1, ce_fin, 0.05, m0, mf, max_rel_shift=0.18, tg_ans=tg, forbidden_ids=(40, 999))
    assert y_rs.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0], f"got {y_rs.tolist()}"
    print("COMPUTE_SKIP_TARGETS STATE-DRIFT & BOUNDARY GUARD PASS!")


if __name__ == "__main__":
    test_looper_shared_gdn_exact_b1_vs_b3_parity()
    test_compute_skip_targets_state_drift_and_boundaries()
