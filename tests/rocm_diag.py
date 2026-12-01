"""Which kernel breaks training on ROCm (12-01): run inside a grant through bin/looper-env, once per backend switch
(LOOPER_SHIFT_CONV, LOOPER_NO_FLA; see looper.compat). Prints one line per check:
  1 stock forward on a padded batch of 16 traces (max 1024 tokens) three times: NaN count, answer CE, max |diff| run to run
  2 three training micro-steps at T=5 (passes + coda + chunked losses, backward): loss, grad norm, NaN
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import looper  # noqa: F401  (backend switches)
import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM
import transformers.models.qwen3_5.modeling_qwen3_5 as M
from looper.model import LoopConfig, LoopedQwen35
from looper.train import collate, encode, chunked_losses, topk_teacher, CHUNK

PATH = os.environ.get("LOOPER_MODEL", "/mnt/md0/models/qwen3.5-0.8b")
TR = os.environ.get("LOOPER_TRACES", "/mnt/md0/loop08/t3/traces.jsonl")
tag = (f"shift_conv={os.environ.get('LOOPER_SHIFT_CONV', '0')} no_fla={os.environ.get('LOOPER_NO_FLA', '0')} "
       f"alloc={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')}")
print(f"[{tag}] gdr={M.torch_chunk_gated_delta_rule.__module__} conv={M.causal_conv1d_fn.__module__}", flush=True)
items = [json.loads(l) for l in open(TR)][:16]
base = Qwen3_5ForCausalLM.from_pretrained(PATH, dtype=torch.bfloat16).cuda().eval()
lm = LoopedQwen35(base, LoopConfig.for_model(base.config.num_hidden_layers, t_max=5)).cuda()
print(f"  norm module: {type(base.model.layers[0].linear_attn.norm).__module__}", flush=True)

x, tgt, valid = collate([encode(None, it, 1024) for it in items], 0, "cuda")
outs = []
for r in range(3):
    t = time.time()
    with torch.no_grad():      # the path depth_curve takes (where the NaN showed): stem + coda at T=1, no mask
        kw, anchor, m0 = lm.stem(x)
        tn, _ = lm.coda(kw, m0, lora=False)
        m = tgt != -100
        lg = base.lm_head(tn[m]).float()             # the answer positions only (the vocabulary is 248k)
    torch.cuda.synchronize()
    ce = F.cross_entropy(lg, tgt[m]).item()
    outs.append(lg[:256].cpu())
    del kw, anchor, m0, tn
    print(f"  forward {r}: NaN {int(torch.isnan(lg).sum())}, answer CE {ce:.4f}, {time.time() - t:.1f} s", flush=True)
print(f"  run-to-run max |diff| {max((outs[0] - o).abs().max().item() for o in outs[1:]):.3g}", flush=True)
del lg, outs

params = [p for p in lm.parameters() if p.requires_grad]
with torch.no_grad():
    for p in params:
        p.add_(torch.randn_like(p) * 1e-3)    # a trained-ish adapter (zero gates otherwise keep it the stock model)
for s in range(3):
    batch = [encode(None, it, 4608) for it in items[4 * s:4 * s + 4]]
    batch = sorted(batch, key=lambda e: len(e[0]))[:2]
    x, tgt, valid = collate(batch, 0, "cuda")
    t = time.time()
    with torch.no_grad():
        kw, anchor, m0 = lm.stem(x)
        tn, _ = lm.coda(kw, m0, lora=False)
        tf = tn[valid]
        tops = [topk_teacher(base.lm_head(tf[i:i + CHUNK]), 128) for i in range(0, len(tf), CHUNK)]
        t_v, t_i = torch.cat([v for v, _ in tops]), torch.cat([i for _, i in tops])
    ms = lm.passes(kw, anchor, m0, 5, ckpt=True)
    sn, _ = lm.coda(kw, ms[-1], lora=True, ckpt=True)
    ce, kl = chunked_losses(lm, sn[valid], tgt[valid], t_v, t_i)
    (ce + 0.15 * kl).backward()
    gn = torch.nn.utils.clip_grad_norm_(params, 1e9).item()
    for p in params:
        p.grad = None
    torch.cuda.synchronize()
    print(f"  train step {s} ({x.shape[0]}x{x.shape[1]}): ce {ce.item():.4f} kl {kl.item():.5f} grad norm {gn:.3g}, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, {time.time() - t:.1f} s", flush=True)
print(f"[{tag}] OK", flush=True)
