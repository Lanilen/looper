"""Checks of the looped wrapper on a small Qwen3.5 (default Qwen3.5-0.8B; LOOPER_MODEL to change), CPU by default
(LOOPER_DEVICE=cuda on a granted card):
  1 T=1 gives the stock model's logits exactly
  2 an untrained adapter gives the stock logits at T = 2..t_max
  3 a trained-looking adapter (random gates) changes them, and a backward pass reaches every adapter tensor
  4 save / load round trip
  5 LoopCD with omega 0 is the identity, and keeps the final pass's rms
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
from looper.model import LoopConfig, LoopedQwen35, loopcd

PATH = os.environ.get("LOOPER_MODEL", "/mnt/md0/models/qwen3.5-0.8b")
DT = torch.float32 if DEV == "cpu" else torch.bfloat16


def main():
    torch.manual_seed(0)
    base = Qwen3_5ForCausalLM.from_pretrained(PATH, dtype=DT).to(DEV).eval()
    n = base.config.num_hidden_layers
    ids = torch.randint(0, 20000, (2, 96), device=DEV)
    with torch.no_grad():
        ref = base(ids).logits.float()
    cfg = LoopConfig.for_model(n, t_max=5)
    print(f"{n} layers: core [{cfg.core_start}, {cfg.core_end}), coda LoRA {cfg.coda_lora_layers}, slots {cfg.slots}")
    lm = LoopedQwen35(base, cfg).to(DEV)
    n_ad = sum(p.numel() for p in lm.adapter_state().values())
    print(f"adapter: {n_ad / 1e6:.2f}M params in {len(lm.adapter_state())} tensors, {len(lm.loras)} LoRA projections")
    with torch.no_grad():
        for T in range(1, cfg.t_max + 1):
            out = lm(ids, T=T).float()
            diff = (out - ref).abs().max().item()
            print(f"  untrained T={T}: max |logit - stock| {diff:.3g}")
            assert diff < (1e-4 if DEV == "cpu" else 5e-2), "an untrained adapter must give the stock model"
    # random gates: every zero-init table gets noise
    with torch.no_grad():
        for k, p in lm.adapter_state().items():
            p.add_(torch.randn_like(p) * (0.02 if "lora_b" not in k else 0.002))
    out3 = lm(ids, T=3)
    moved = (out3.float() - ref).abs().max().item()
    print(f"  random adapter T=3: max |logit - stock| {moved:.3g}")
    assert moved > 1e-3
    out3.float().logsumexp(-1).mean().backward()
    dead = [k for k, p in lm.adapter_state().items() if p.grad is None or p.grad.abs().max().item() == 0]
    # at T=3 the slot tables reach rows 0..1 only; rows beyond are untouched by design
    real_dead = [k for k in dead if not k.endswith(("_pass", "_rem", "pass_delta", "rem_delta"))]
    print(f"  gradients: {len(lm.adapter_state()) - len(dead)} tensors reached, none-zero only in slot tables: {not real_dead}")
    assert not real_dead, real_dead[:5]
    with torch.no_grad():
        a = lm(ids, T=4).float()
        with tempfile.TemporaryDirectory() as d:
            lm.save(f"{d}/a.safetensors")
            before = {k: v.clone() for k, v in lm.adapter_state().items()}
            for p in lm.adapter_state().values():
                p.zero_()
            lm.load(f"{d}/a.safetensors")
        b = lm(ids, T=4).float()
        print(f"  save/load T=4: max diff {(a - b).abs().max().item():.3g}")
        assert torch.equal(a, b)
        m1, m2 = torch.randn(2, 5, 64), torch.randn(2, 5, 64)
        assert torch.equal(loopcd(m2, m1, 0.0), m2) or (loopcd(m2, m1, 0.0) - m2).abs().max() < 1e-6
        h = loopcd(m2, m1, 0.15)
        assert ((h.pow(2).mean(-1) - m2.pow(2).mean(-1)).abs() < 1e-4).all()
    # a learned momentum gate at zero, and a fixed momentum of 0, leave the stock model
    base2 = Qwen3_5ForCausalLM.from_pretrained(PATH, dtype=DT).to(DEV).eval()
    lm2 = LoopedQwen35(base2, LoopConfig.for_model(n, t_max=5, momentum=True)).to(DEV)
    with torch.no_grad():
        for T in (3, 5):
            diff = (lm2(ids, T=T).float() - ref).abs().max().item()
            print(f"  learned momentum at zero, T={T}: max |logit - stock| {diff:.3g}")
            assert diff < (1e-4 if DEV == "cpu" else 5e-2)
    print("all checks passed")


if __name__ == "__main__":
    main()
