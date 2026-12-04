"""Checks of the looped wrapper, trainer utilities, and LoopCD gating on a small Qwen3.5
(default Qwen3.5-0.8B; LOOPER_MODEL to change), CPU by default (LOOPER_DEVICE=cuda on a granted card):
  1 LoopConfig.for_model macro-block alignment & rank scaling across 24L/32L/48L/64L
  2 T=1 gives stock logits; untrained adapter gives stock logits at T=2..t_max (standard, pure-loop, momentum)
  3 Weight decay split: all norms, gates, and 2D *_pass/*_rem tables excluded from weight decay
  4 Gradient flow: standard, Pure-Loop (lora_rank=0), and Staged-Loop (set_lora_requires_grad(False))
  5 Save / load round trip (including with frozen LoRA) & gate_telemetry
  6 Supervised KL mask excludes all prompt tokens & respects kl_window; one-sided </think> stop guard
  7 LoopCD & early-exit gating: zero effect during prefill & post-</think> decode, active during <think> decode
"""
import os, sys, tempfile
DEV = os.environ.get("LOOPER_DEVICE", "cpu")
if DEV == "cpu":
    # transformers takes fla's Triton kernels whenever fla imports, whatever the device: hide it (and the GPU)
    sys.modules["fla"] = None
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transformers import Qwen3_5ForCausalLM
from transformers.cache_utils import DynamicCache
from looper.model import LoopConfig, LoopedQwen35, loopcd
from looper.train import collate, collate_retention, kl_topk, topk_teacher
from looper.generate import _forward

PATH = os.environ.get("LOOPER_MODEL", "/mnt/md0/models/qwen3.5-0.8b")
DT = torch.float32 if DEV == "cpu" else torch.bfloat16


def test_partitions():
    for n, d, exp_cs, exp_ce, exp_coda, exp_r, exp_m in [
        (24, 1024, 8, 16, 4, 4, 32),
        (32, 4096, 12, 20, 4, 12, 96),
        (48, 2560, 16, 32, 8, 8, 64),
        (64, 5120, 24, 40, 12, 16, 128),
    ]:
        c = LoopConfig.for_model(n, interval=4, hidden_size=d, scale_ranks=True)
        assert (c.core_start, c.core_end, c.coda_lora_layers) == (exp_cs, exp_ce, exp_coda), (n, c)
        assert c.core_start % 4 == 0 and c.core_end % 4 == 0 and c.coda_lora_layers % 4 == 0
        assert (c.lora_rank, c.mixer_rank, c.entry_rank) == (exp_r, exp_m, exp_m), (d, c)
    print("  partitions & rank scaling: OK")


def test_kl_and_stop_guard():
    enc = [([10, 11, 12, 13, 14, 15, 16, 17], 4), ([20, 21, 22, 23, 24], 3)]
    x, tgt, kl_mask = collate(enc, pad=0, dev="cpu", kl_window=2)
    # Prompt tokens must NEVER be in kl_mask or tgt
    assert not bool((kl_mask & (tgt == -100)).any()), "prompt token leaked into supervised KL mask!"
    # Item 0 has answer positions 3,4,5,6 (4 tokens) -> kl_window=2 picks only 5,6
    assert kl_mask[0].tolist() == [False, False, False, False, False, True, True, False], kl_mask[0].tolist()
    # Item 1 has answer positions 2,3 (2 tokens) -> kl_window=2 picks 2,3
    assert kl_mask[1].tolist() == [False, False, True, True, False, False, False, False], kl_mask[1].tolist()
    # Retention collate covers last kl_window real positions
    rx, rkm = collate_retention([[1, 2, 3, 4, 5], [1, 2, 3]], pad=0, dev="cpu", kl_window=2)
    assert rkm[0].tolist() == [False, False, True, True, False], rkm[0].tolist()
    assert rkm[1].tolist() == [True, True, False, False, False], rkm[1].tolist()
    # One-sided stop guard
    t_lg = torch.tensor([[0.0, 2.0, -3.0, 0.5]])
    v, idx, t_slp = topk_teacher(t_lg, k=4, stop_token_id=2)
    s_lower = torch.tensor([[0.0, 2.0, -5.0, 0.5]])   # lower P(</think>) than teacher -> 0 stop penalty
    s_higher = torch.tensor([[0.0, 2.0, 1.0, 0.5]])   # higher P(</think>) than teacher -> positive stop penalty
    kl_lo_0 = kl_topk(v, idx, s_lower, stop_token_id=2, t_stop_lp=t_slp, lam_stop=0.0)
    kl_lo_s = kl_topk(v, idx, s_lower, stop_token_id=2, t_stop_lp=t_slp, lam_stop=0.5)
    kl_hi_0 = kl_topk(v, idx, s_higher, stop_token_id=2, t_stop_lp=t_slp, lam_stop=0.0)
    kl_hi_s = kl_topk(v, idx, s_higher, stop_token_id=2, t_stop_lp=t_slp, lam_stop=0.5)
    assert torch.allclose(kl_lo_0, kl_lo_s), "lower stop prob must incur 0 stop guard penalty"
    assert (kl_hi_s > kl_hi_0 + 0.5).all(), "excess stop prob must incur positive stop guard penalty"
    print("  KL masking & one-sided </think> stop guard: OK")


def main():
    torch.manual_seed(0)
    test_partitions()
    test_kl_and_stop_guard()

    base = Qwen3_5ForCausalLM.from_pretrained(PATH, dtype=DT).to(DEV).eval()
    n = base.config.num_hidden_layers
    d = base.config.hidden_size
    ids = torch.randint(0, 20000, (2, 32), device=DEV)
    with torch.no_grad():
        ref = base(ids).logits.float()

    cfg = LoopConfig.for_model(n, hidden_size=d, scale_ranks=True, t_max=4)
    print(f"{n} layers (d={d}): core [{cfg.core_start}, {cfg.core_end}), coda LoRA {cfg.coda_lora_layers}, "
          f"ranks ({cfg.lora_rank}/{cfg.entry_rank}/{cfg.mixer_rank}), slots {cfg.slots}")
    lm = LoopedQwen35(base, cfg).to(DEV)
    n_ad = sum(p.numel() for p in lm.adapter_state().values())
    print(f"adapter: {n_ad / 1e6:.2f}M params in {len(lm.adapter_state())} tensors, {len(lm.loras)} LoRA projections")

    # Check weight decay split: NO 2D gate/pass/rem table may receive weight decay!
    wd_keys = [k for k in lm.adapter_state() if not LoopedQwen35.is_no_weight_decay_key(k)]
    nowd_keys = [k for k in lm.adapter_state() if LoopedQwen35.is_no_weight_decay_key(k)]
    for k in wd_keys:
        assert any(k.endswith(s) for s in (".entry_a", ".entry_b", ".mix_a", ".mix_b", ".lora_a", ".lora_b")), f"unexpected wd key: {k}"
    for must_nowd in ("entry.g_state_pass", "entry.g_state_rem", "entry.g_mix_pass", "mixers.0.gamma_pass", "mixers.0.dkappa_rem"):
        assert must_nowd in nowd_keys, f"{must_nowd} must be in no_wd!"
    assert any(k.endswith(".pass_delta") for k in nowd_keys) and any(k.endswith(".rem_delta") for k in nowd_keys)
    print(f"  weight decay split: {len(wd_keys)} projection matrices wd=0.01, {len(nowd_keys)} norms/gates/tables wd=0.0: OK")

    with torch.no_grad():
        for T in range(1, cfg.t_max + 1):
            out = lm(ids, T=T).float()
            diff = (out - ref).abs().max().item()
            assert diff < (1e-4 if DEV == "cpu" else 5e-2), f"untrained T={T} diff {diff}"
    print("  untrained identity T=1..4: OK")

    # Random adapter + gradient check
    with torch.no_grad():
        for k, p in lm.adapter_state().items():
            p.add_(torch.randn_like(p) * (0.05 if "lora_b" not in k else 0.005))
    out3 = lm(ids, T=3)
    assert (out3.float() - ref).abs().max().item() > 1e-3
    out3.float().logsumexp(-1).mean().backward()
    dead = [k for k, p in lm.adapter_state().items() if p.grad is None or p.grad.abs().max().item() == 0]
    real_dead = [k for k in dead if not k.endswith(("_pass", "_rem", "pass_delta", "rem_delta"))]
    assert not real_dead, real_dead[:5]

    # Staged-Loop: freeze LoRA -> LoRA gets None grad, gates get grad, save/load still keeps all tensors
    lm.zero_grad(set_to_none=True)
    lm.set_lora_requires_grad(False)
    lm(ids, T=3).float().logsumexp(-1).mean().backward()
    for k, p in lm.adapter_state().items():
        if LoopedQwen35.is_lora_key(k):
            assert p.grad is None, f"frozen LoRA {k} should have grad=None"
    assert lm.entry.g_state_base.grad is not None and lm.entry.g_state_base.grad.abs().max().item() > 0
    with torch.no_grad():
        a = lm(ids, T=4).float()
        with tempfile.TemporaryDirectory() as td:
            lm.save(f"{td}/a.safetensors")
            for p in lm.adapter_state().values():
                p.zero_()
            lm.load(f"{td}/a.safetensors")
        b = lm(ids, T=4).float()
        assert torch.equal(a, b), "save/load mismatch with frozen LoRA"
    lm.set_lora_requires_grad(True)
    print("  Staged-Loop freeze + save/load: OK")

    # Gate telemetry check
    with torch.no_grad():
        kw, anchor, m0 = lm.stem(ids)
        tel = lm.gate_telemetry(kw, anchor, m0, T=cfg.t_max, include_logits=True)
        for req in ("g_state_base_mean", "entry_rel_shift", "pass1_rel_shift", "non_lora_rel_shift", "lora_logit_share"):
            assert req in tel, f"missing telemetry key {req}"
    print("  gate_telemetry:", tel)

    # LoopCD + early-exit gating in generate._forward: prefill must ignore omega & exit_tau; decode must respect think_mask
    with torch.no_grad():
        lm.eval()
        mask = torch.ones_like(ids)
        pos = torch.arange(ids.shape[1], device=DEV)[None].expand(2, -1)
        c_a = [DynamicCache(config=lm.base.model.config) for _ in range(3)]
        c_b = [DynamicCache(config=lm.base.model.config) for _ in range(3)]
        lg_a = _forward(lm, ids, mask, pos, c_a, "loop", 3, omega=0.0, exit_tau=None, is_prefill=True, think_mask=None)
        lg_b = _forward(lm, ids, mask, pos, c_b, "loop", 3, omega=0.5, exit_tau=10.0, is_prefill=True, think_mask=torch.tensor([True, True], device=DEV))
        assert torch.equal(lg_a, lg_b), "prefill must ignore omega and exit_tau!"
        # Next decode step with think_mask=[True, False]: row 0 changes with omega=0.5, row 1 stays identical!
        nxt = torch.tensor([[100], [200]], device=DEV)
        m2 = torch.cat([mask, torch.ones(2, 1, dtype=mask.dtype, device=DEV)], -1)
        p2 = pos[:, -1:] + 1
        d_no = _forward(lm, nxt, m2, p2, c_a, "loop", 3, omega=0.0, is_prefill=False, think_mask=torch.tensor([True, False], device=DEV))
        d_cd = _forward(lm, nxt, m2, p2, c_b, "loop", 3, omega=0.5, is_prefill=False, think_mask=torch.tensor([True, False], device=DEV))
        assert (d_cd[0] - d_no[0]).abs().max().item() > 1e-3, "LoopCD should apply when think_mask[0]=True"
        assert torch.equal(d_cd[1], d_no[1]), "LoopCD must NOT apply when think_mask[1]=False (post-</think>)"
    print("  LoopCD prefill & think_mask isolation: OK")

    # Pure-Loop (zero LoRA) check
    base2 = Qwen3_5ForCausalLM.from_pretrained(PATH, dtype=DT).to(DEV).eval()
    cfg_pure = LoopConfig.for_model(n, hidden_size=d, scale_ranks=True, t_max=4, lora_rank=0, coda_lora_layers=0)
    lm_pure = LoopedQwen35(base2, cfg_pure).to(DEV)
    assert not lm_pure.has_lora and len(lm_pure.loras) == 0
    with torch.no_grad():
        for T in (1, 3, 4):
            diff = (lm_pure(ids, T=T).float() - ref).abs().max().item()
            assert diff < (1e-4 if DEV == "cpu" else 5e-2), f"pure-loop untrained T={T} diff {diff}"
    lm_pure(ids, T=3).float().logsumexp(-1).mean().backward()
    assert lm_pure.entry.g_state_base.grad is not None and lm_pure.entry.g_state_base.grad.abs().max().item() > 0
    print(f"  Pure-Loop (zero LoRA, {sum(p.numel() for p in lm_pure.adapter_state().values())/1e6:.2f}M params): OK")

    # Early-exit architecture check: use_rem=False (pass invariance across T) + HaltingHead (init, grad, decode)
    base3 = Qwen3_5ForCausalLM.from_pretrained(PATH, dtype=DT).to(DEV).eval()
    cfg_ee = LoopConfig.for_model(n, hidden_size=d, scale_ranks=True, t_max=4, use_rem=False, halt_head=True, halt_hidden=64)
    lm_ee = LoopedQwen35(base3, cfg_ee).to(DEV)
    assert lm_ee.halt is not None
    assert not any("_rem" in k or "rem_delta" in k for k in lm_ee.adapter_state()), "use_rem=False must omit rem_* params!"
    for k in ("halt.norm_m", "halt.norm_d", "halt.fc1.bias", "halt.fc2.bias", "halt.pass_bias"):
        assert LoopedQwen35.is_no_weight_decay_key(k), f"{k} must be no_wd"
    for k in ("halt.fc1.weight", "halt.fc2.weight"):
        assert not LoopedQwen35.is_no_weight_decay_key(k), f"{k} must be wd"
    with torch.no_grad():
        # Perturb all adapter weights -> verify pass 1 is BIT-IDENTICAL between T=2 and T=4 (rem-invariance!)
        for k, p in lm_ee.adapter_state().items():
            p.add_(torch.randn_like(p) * (0.05 if "lora_b" not in k else 0.005))
        kw3, anc3, m0_3 = lm_ee.stem(ids)
        ms2 = lm_ee.passes(kw3, anc3, m0_3, 2)
        ms4 = lm_ee.passes(kw3, anc3, m0_3, 4)
        assert torch.equal(ms2[1], ms4[1]), "use_rem=False must make pass 1 bit-identical across T=2 and T=4!"
        tel_ee = lm_ee.gate_telemetry(kw3, anc3, m0_3, T=4)
        assert "halt_p_mean" in tel_ee and len(tel_ee["halt_p_mean"]) == 3
    # Verify HaltingHead receives gradients with detached core states and core receives zero grad from halt loss
    lm_ee.zero_grad(set_to_none=True)
    h_lg = lm_ee.halt(ms4[1].detach(), ms4[0].detach(), 0)
    torch.nn.functional.binary_cross_entropy_with_logits(h_lg, torch.ones_like(h_lg)).backward()
    assert lm_ee.halt.fc1.weight.grad is not None and lm_ee.halt.pass_bias.grad is not None
    assert lm_ee.entry.g_state_base.grad is None, "detached halt loss must not leak grad to core!"
    # Verify chunked_supervised_losses return_tok_stats under checkpointing
    from looper.train import chunked_supervised_losses
    lm_ee.zero_grad(set_to_none=True)
    kw3, anc3, m0_3 = lm_ee.stem(ids)
    ms_tr = lm_ee.passes(kw3, anc3, m0_3, 2, ckpt=True)
    sn_tr, _ = lm_ee.coda(kw3, ms_tr[1], lora=True, ckpt=True)
    ce_m, kl_m, ce_v, pr_v = chunked_supervised_losses(
        lm_ee, sn_tr[:, -4:].reshape(-1, d), ids[:, -4:].reshape(-1), None, None, None, return_tok_stats=True
    )
    ce_m.backward()
    assert ce_v.shape == (8,) and pr_v.shape == (8,) and not ce_v.requires_grad
    print("  Early-exit (use_rem=False invariance + HaltingHead + return_tok_stats): OK")

    # StandardCausalBackbone (dense Qwen2/3/4-style CausalLM) end-to-end check
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from looper.model import LoopedLM
    q2_cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
    )
    q2_base = Qwen2ForCausalLM(q2_cfg).to(DEV).eval()
    q2_ids = torch.randint(0, 256, (2, 12), device=DEV)
    with torch.no_grad():
        q2_ref = q2_base(q2_ids).logits.float()
    q2_lcfg = LoopConfig.for_model(6, interval=1, hidden_size=64, scale_ranks=True, t_max=4, use_rem=False, halt_head=True)
    q2_lm = LoopedLM(q2_base, q2_lcfg).to(DEV)
    assert q2_lm.backbone.name == "standard_causal"
    with torch.no_grad():
        for T in (1, 2, 3, 4):
            diff = (q2_lm(q2_ids, T=T).float() - q2_ref).abs().max().item()
            assert diff < 1e-4, f"StandardCausalBackbone untrained T={T} diff {diff}"
        # Cached prefill + 1-token decode parity vs uncached
        c_list = [DynamicCache(config=q2_base.config) for _ in range(3)]
        m_pre = torch.ones_like(q2_ids[:, :-1])
        p_pre = torch.arange(q2_ids.shape[1] - 1, device=DEV).unsqueeze(0).expand(2, -1)
        _ = _forward(q2_lm, q2_ids[:, :-1], m_pre, p_pre, c_list, "loop", 3, 0.0, is_prefill=True)
        m_dec = torch.ones_like(q2_ids)
        p_dec = torch.full((2, 1), q2_ids.shape[1] - 1, device=DEV)
        lg_dec = _forward(q2_lm, q2_ids[:, -1:], m_dec, p_dec, c_list, "loop", 3, 0.0, is_prefill=False)
        assert (lg_dec - q2_ref[:, -1]).abs().max().item() < 1e-4, "StandardCausalBackbone cached decode mismatch"
    q2_lm(q2_ids, T=3).float().logsumexp(-1).mean().backward()
    assert q2_lm.entry.g_state_base.grad is not None
    print("  StandardCausalBackbone (dense CausalLM identity + cached decode + grads): OK")

    # SkipGateHead + sync_pass_caches + B=1 true early-exit break + skip_thr vs skip_thr_think check
    q2_s_base = Qwen2ForCausalLM(q2_cfg).to(DEV).eval()
    q2_s_cfg = LoopConfig.for_model(
        6, interval=1, hidden_size=64, scale_ranks=True, t_max=4,
        use_rem=False, halt_head=True, skip_gate=True,
    )
    q2_slm = LoopedLM(q2_s_base, q2_s_cfg).to(DEV)
    assert q2_slm.skip is not None
    for k in ("skip.norm_m", "skip.norm_d", "skip.fc1.bias", "skip.fc2.bias"):
        assert LoopedQwen35.is_no_weight_decay_key(k), f"{k} must be no_wd"
    assert not LoopedQwen35.is_no_weight_decay_key("skip.fc1.weight")
    with torch.no_grad():
        kw_s, anc_s, m0_s = q2_slm.stem(q2_ids)
        # Zero-init fc2 -> sigmoid(0) == 0.5
        sp0 = torch.sigmoid(q2_slm.skip(m0_s, anc_s))
        assert (sp0 - 0.5).abs().max().item() < 1e-6, "SkipGateHead must zero-init to p=0.5"
        # Save Stage-1 (no skip) and load into Stage-2 (with skip) via allow_missing_prefixes
        with tempfile.TemporaryDirectory() as td:
            p1 = f"{td}/stage1.safetensors"
            q2_lm.save(p1)
            q2_slm.load(p1, allow_missing_prefixes=("skip.",))
        # Perturb weights so coda_lora != base and passes differ
        for k, p in q2_slm.adapter_state().items():
            if not k.startswith(("skip.", "halt.")):
                p.add_(torch.randn_like(p) * 0.05)
        # B=1 decode: step 1 skips at T=1 (sync_pass_caches!), step 2 runs full loop (must not crash on cache len!)
        c_b1 = [DynamicCache(config=q2_s_base.config) for _ in range(4)]
        b1_pre = q2_ids[:1, :-2]
        m_b1 = torch.ones_like(b1_pre)
        p_b1 = torch.arange(b1_pre.shape[1], device=DEV).unsqueeze(0)
        _ = _forward(q2_slm, b1_pre, m_b1, p_b1, c_b1, "loop", 4, 0.15, is_prefill=True, halt_thr=0.98, skip_thr=0.4)
        st1 = {}
        m_b1 = torch.cat([m_b1, torch.ones(1, 1, dtype=m_b1.dtype, device=DEV)], -1)
        p_b1 = torch.full((1, 1), b1_pre.shape[1], device=DEV)
        # Outside <think> with skip_thr=0.4 (< 0.5) -> must skip at T=1 and sync caches[1..3]
        _ = _forward(q2_slm, q2_ids[:1, -2:-1], m_b1, p_b1, c_b1, "loop", 4, 0.15, stats=st1,
                     is_prefill=False, think_mask=torch.tensor([False], device=DEV),
                     halt_thr=0.98, skip_thr=0.4, skip_thr_think=2.0)
        assert st1["exit"] == [1] and st1["t1_skip"] == [1], f"expected T=1 skip, got {st1}"
        # Inside <think> with skip_thr_think=2.0 (>1.0) -> must NOT skip at T=1, and must break cleanly on halt_thr=0.4
        st2 = {}
        m_b1 = torch.cat([m_b1, torch.ones(1, 1, dtype=m_b1.dtype, device=DEV)], -1)
        p_b1 = p_b1 + 1
        _ = _forward(q2_slm, q2_ids[:1, -1:], m_b1, p_b1, c_b1, "loop", 4, 0.15, stats=st2,
                     is_prefill=False, think_mask=torch.tensor([True], device=DEV),
                     halt_thr=0.4, skip_thr=0.4, skip_thr_think=2.0)
        assert st2["exit"] == [2] and st2["t1_skip"] == [0], f"expected T=2 early exit break inside <think>, got {st2}"
        # Verify all 4 pass caches stayed exact-length synchronized!
        lens = [c.layers[q2_s_cfg.core_start].keys.shape[2] for c in c_b1]
        assert len(set(lens)) == 1 and lens[0] == q2_ids.shape[1], f"pass caches desynced: {lens}"
    print("  SkipGateHead + sync_pass_caches + B=1 early-exit break + think/post-think gating: OK")

    print("all checks passed")


if __name__ == "__main__":
    main()
