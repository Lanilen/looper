#!/usr/bin/env python3
"""Surgical Olympus v2.2 router-only refit for Qwen3.5-9B Pantheon.

Keeps ALL 12 Dodekatheon specialists, Olympus GRU, Delphi, 768 GDNHeadGates,
and calibrated thresholds (pre_thr=0.45, onset_thr=0.50) 100% FROZEN.
Replaces ONLY the 6 decoupled prompt-router tensors (router_norm, router.weight,
router.bias in strict_pre and onset) using the decontaminated 3,567-prompt v2.2 pool
(90 pre-2024 TACO competitive coding prompts in artemis + ~17% balanced system
headers across all 10 non-code domains), runs a full 9-suite v2.1 -> v2.2 routing
audit, and writes qwen35-9b-pantheon-v2_2-gates-p45.gguf.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _strided(rows: list[dict], limit: int) -> list[dict]:
    if len(rows) <= limit:
        return rows
    step = len(rows) / limit
    return [rows[int(i * step)] for i in range(limit)]


@torch.no_grad()
def extract_pool_anchors(backend, pool_rows: list[dict], *, max_prompt_tokens: int = 2048) -> dict[str, torch.Tensor]:
    from pantheon.domains import DODEKATHEON_SPEC

    by_god_rows: dict[str, list[dict]] = collections.defaultdict(list)
    for r in pool_rows:
        by_god_rows[r["god"]].append(r)

    anchors_by_god: dict[str, torch.Tensor] = {}
    t0 = time.time()
    done = 0
    total = len(pool_rows)
    for god, dom, _ in DODEKATHEON_SPEC:
        vecs = []
        for it in by_god_rows[god]:
            msgs = []
            if (it.get("system") or "").strip():
                msgs.append({"role": "system", "content": it["system"].strip()})
            msgs.append({"role": "user", "content": it["prompt"]})
            pids = backend.encode_prompt(it["prompt"], thinking=True, messages=msgs)
            if len(pids) > max_prompt_tokens:
                pids = pids[:max_prompt_tokens]
            sess = backend.new_session(T=1)
            ids = torch.tensor([pids], dtype=torch.long, device=backend.device)
            _, telem = backend.step(sess, ids, is_prefill=True)
            vecs.append(telem.anchor[0].detach().to(torch.float16).cpu())
            done += 1
            if done % 500 == 0 or done == total:
                print(f"[POOL_ANCHORS] {done}/{total} ({time.time() - t0:.1f}s)", flush=True)
        anchors_by_god[god] = torch.stack(vecs)
        print(f"  [GOD] {god:12s} ({dom:16s}): {len(vecs):4d} anchors", flush=True)
    return anchors_by_god


@torch.no_grad()
def extract_eval_anchors(backend, eval_root: Path, *, max_prompt_tokens: int = 2048) -> dict[str, torch.Tensor]:
    p_local = eval_root / "prompts"
    p_vast = eval_root / "vast_bundle_slim" / "prompts"

    def _find(name: str) -> Path:
        for d in (p_vast, p_local):
            fp = d / name
            if fp.exists():
                return fp
        raise FileNotFoundError(f"Could not find prompt file {name} in {p_vast} or {p_local}")

    suite_specs = [
        ("lcb_v6", _find("lcb_v6_16k.jsonl"), 9999),
        ("humaneval_plus", _find("humaneval_plus_16k.jsonl"), 9999),
        ("humaneval_pack", _find("humaneval_pack_16k.jsonl"), 9999),
        ("aime_24_25_26", _find("aime_24_25_26_32k.jsonl"), 9999),
        ("mbpp_plus", _find("full_mbpp_16k.jsonl"), 9999),
        ("gsm8k_200", _find("full_gsm8k_16k.jsonl"), 200),
        ("math500_200", _find("full_math500_32k.jsonl"), 200),
        ("bbh27_270", _find("bbh27_16k.jsonl"), 270),
        ("mmlu_pro_280", _find("mmlu_pro_16k.jsonl"), 280),
    ]

    out: dict[str, torch.Tensor] = {}
    t0 = time.time()
    for sname, fp, limit in suite_specs:
        rows = _strided(_load_jsonl(fp), limit)
        vecs = []
        for r in rows:
            pids = backend.tokenizer.encode(r["prompt"], add_special_tokens=False)
            if len(pids) > max_prompt_tokens:
                pids = pids[:max_prompt_tokens]
            sess = backend.new_session(T=1)
            ids = torch.tensor([pids], dtype=torch.long, device=backend.device)
            _, telem = backend.step(sess, ids, is_prefill=True)
            vecs.append(telem.anchor[0].detach().to(torch.float16).cpu())
        out[sname] = torch.stack(vecs)
        print(f"  [EVAL_ANCHORS] {sname:16s}: {len(vecs):4d} prompts ({time.time() - t0:.1f}s)", flush=True)
    return out


def patch_gguf_router(in_gguf: Path, out_gguf: Path, replacements: dict[str, np.ndarray], gguf_py: Path) -> None:
    sys.path.insert(0, str(gguf_py))
    import gguf

    r = gguf.GGUFReader(str(in_gguf))
    w = gguf.GGUFWriter(str(out_gguf), "pantheon")

    skip_keys = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    for k, f in r.fields.items():
        if k in skip_keys:
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.STRING:
            w.add_string(k, bytes(f.parts[f.data[0]]).decode("utf-8"))
        elif vt == gguf.GGUFValueType.UINT32:
            w.add_uint32(k, int(f.parts[f.data[0]][0]))
        elif vt == gguf.GGUFValueType.INT32:
            w.add_int32(k, int(f.parts[f.data[0]][0]))
        elif vt == gguf.GGUFValueType.FLOAT32:
            w.add_float32(k, float(f.parts[f.data[0]][0]))
        elif vt == gguf.GGUFValueType.BOOL:
            w.add_bool(k, bool(f.parts[f.data[0]][0]))
        elif vt == gguf.GGUFValueType.ARRAY:
            et = f.types[1]
            if et == gguf.GGUFValueType.STRING:
                w.add_array(k, [bytes(f.parts[i]).decode("utf-8") for i in f.data])
            elif et == gguf.GGUFValueType.INT32:
                w.add_array(k, [int(f.parts[i][0]) for i in f.data])
            elif et == gguf.GGUFValueType.FLOAT32:
                w.add_array(k, [float(f.parts[i][0]) for i in f.data])
            else:
                raise ValueError(f"Unsupported array elem type {et} for key {k}")
        else:
            raise ValueError(f"Unsupported KV type {vt} for key {k}")

    replaced = set()
    for t in r.tensors:
        if t.name in replacements:
            arr = np.ascontiguousarray(replacements[t.name], dtype=np.float32)
            assert arr.shape == t.data.shape, f"Shape mismatch for {t.name}: {arr.shape} vs {t.data.shape}"
            w.add_tensor(t.name, arr)
            replaced.add(t.name)
        else:
            w.add_tensor(t.name, np.array(t.data, copy=True))

    assert replaced == set(replacements.keys()), f"Missing replacements: {set(replacements.keys()) - replaced}"
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    # Round-trip verify tensor count, thresholds, and non-router bit-exactness
    r2 = gguf.GGUFReader(str(out_gguf))
    assert len(r2.tensors) == len(r.tensors), f"Tensor count mismatch: {len(r2.tensors)} vs {len(r.tensors)}"
    p_v = float(r2.fields["pantheon.strict_pre.thr"].parts[r2.fields["pantheon.strict_pre.thr"].data[0]][0])
    o_v = float(r2.fields["pantheon.onset.thr"].parts[r2.fields["pantheon.onset.thr"].data[0]][0])
    t_old = {t.name: t.data for t in r.tensors}
    t_new = {t.name: t.data for t in r2.tensors}
    unchanged = 0
    for name in t_old:
        if name in replaced:
            continue
        assert np.array_equal(t_old[name], t_new[name]), f"Non-router tensor changed: {name}"
        unchanged += 1
    print(
        f"[GGUF_PATCH] Wrote {out_gguf} ({out_gguf.stat().st_size/(1024*1024):.2f} MiB, "
        f"{len(r2.tensors)} tensors, {len(replaced)} router patched, {unchanged} bit-exact frozen, "
        f"pre_thr={p_v:.4f}, onset_thr={o_v:.4f})",
        flush=True,
    )


def fit_surgical_warmstart_router(
    pan,
    names: list[str],
    anchors_by_god: dict[str, torch.Tensor],
    *,
    val_frac: float = 0.20,
    steps: int = 120,
    lr: float = 1e-3,
    anchor_l2: float = 10.0,
    device: str = "cuda",
) -> dict:
    """Warm-start router refit anchored to v2.1 weights via L2 regularization."""
    import torch.nn.functional as F

    torch.manual_seed(0)
    tr_xs, tr_ys, va_xs, va_ys = [], [], [], []
    for i, god in enumerate(names):
        mat = anchors_by_god[god].float()
        perm = torch.randperm(mat.shape[0])
        n_va = max(1, int(round(mat.shape[0] * val_frac)))
        va_idx, tr_idx = perm[:n_va], perm[n_va:]
        tr_xs.append(mat[tr_idx])
        tr_ys.append(torch.full((len(tr_idx),), i, dtype=torch.long))
        va_xs.append(mat[va_idx])
        va_ys.append(torch.full((len(va_idx),), i, dtype=torch.long))

    X_tr = torch.cat(tr_xs, dim=0).to(device)
    y_tr = torch.cat(tr_ys, dim=0).to(device)
    X_va = torch.cat(va_xs, dim=0).to(device)
    y_va = torch.cat(va_ys, dim=0).to(device)
    counts = torch.bincount(y_tr, minlength=len(names)).float().clamp_min(1.0)
    cls_w = (counts.mean() / counts).to(device)

    for p in pan.experts.parameters():
        p.requires_grad_(False)
    if pan.shared_expert is not None:
        for p in pan.shared_expert.parameters():
            p.requires_grad_(False)

    rn0 = pan.router_norm.detach().float().to(device).clone()
    rw0 = pan.router.weight.detach().float().to(device).clone()
    rb0 = pan.router.bias.detach().float().to(device).clone()

    pan.router_norm.requires_grad_(True)
    for p in pan.router.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW([pan.router_norm, *pan.router.parameters()], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    best_acc = -1.0
    best_rn = rn0.cpu().clone()
    best_rw = rw0.cpu().clone()
    best_rb = rb0.cpu().clone()
    numel = float(rw0.numel())

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        normed = X_tr * torch.rsqrt(X_tr.pow(2).mean(-1, keepdim=True) + 1e-5) * pan.router_norm
        loss = F.cross_entropy(pan.router(normed), y_tr, weight=cls_w, label_smoothing=0.05)
        reg = ((pan.router_norm - rn0).pow(2).sum() + (pan.router.weight - rw0).pow(2).sum() + (pan.router.bias - rb0).pow(2).sum()) / numel
        (loss + anchor_l2 * reg).backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            vn = X_va * torch.rsqrt(X_va.pow(2).mean(-1, keepdim=True) + 1e-5) * pan.router_norm
            acc = float((pan.router(vn).argmax(-1) == y_va).float().mean().item())
            if acc > best_acc:
                best_acc = acc
                best_rn = pan.router_norm.detach().cpu().clone()
                best_rw = pan.router.weight.detach().cpu().clone()
                best_rb = pan.router.bias.detach().cpu().clone()

    with torch.no_grad():
        pan.router_norm.copy_(best_rn.to(device))
        pan.router.weight.copy_(best_rw.to(device))
        pan.router.bias.copy_(best_rb.to(device))
        vn = X_va * torch.rsqrt(X_va.pow(2).mean(-1, keepdim=True) + 1e-5) * pan.router_norm
        preds = pan.router(vn).argmax(-1)
        per_dom = {
            god: round(float((preds[y_va == i] == y_va[y_va == i]).float().mean().item()), 4)
            for i, god in enumerate(names)
        }
    pan.eval()
    return {
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "val_top1": round(best_acc, 4),
        "anchor_l2": anchor_l2,
        "steps": steps,
        "lr": lr,
        "per_domain_val_recall": per_dom,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/md0/models/qwen3.5-9b")
    ap.add_argument("--adapter", default="/mnt/md0/looper-runs/qwen35-9b/rlvr_drgrpo_sgdn_v2_skip/adapter-best.safetensors")
    ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--v21-anchors", default="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/router_anchors_aug.pt", type=Path)
    ap.add_argument("--eval-root", default="/mnt/md0/evals/runs/q35_9b_official_bf16", type=Path)
    ap.add_argument("--v21-bundle", default="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle", type=Path)
    ap.add_argument("--v21-gguf", default="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1/bundle/qwen35-9b-pantheon-v2_1-gates-p45.gguf", type=Path)
    ap.add_argument("--work-dir", default="/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_2", type=Path)
    ap.add_argument("--gguf-py", default=Path.home() / "src/llama-loop-9b-v2/gguf-py", type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from looper.pantheon9b import load_9b_model
    from pantheon import LooperBackend
    from pantheon.model import PantheonMoE

    a.work_dir.mkdir(parents=True, exist_ok=True)
    bundle_out = a.work_dir / "bundle"
    pool_anc_pt = a.work_dir / "router_anchors_9b_v2_2.pt"
    eval_anc_pt = a.work_dir / "eval_anchors_9b_v2_2.pt"

    need_extract = (not pool_anc_pt.exists()) or (not eval_anc_pt.exists())
    if need_extract:
        print("=== Loading Qwen3.5-9B + shared_gdn Looper (T=1) for L11 anchor extraction ===", flush=True)
        lm, tok = load_9b_model(a.model, a.adapter, a.device)
        backend = LooperBackend(lm, tok, T=1, halt_thr=0.98, omega=0.15, skip_thr=None, skip_thr_answer=None, device=a.device)

        if not pool_anc_pt.exists():
            pool_rows = _load_jsonl(a.pool)
            print(f"=== Extracting {len(pool_rows)} pool anchors from {a.pool} ===", flush=True)
            anchors_v22_raw = extract_pool_anchors(backend, pool_rows)
            tmp = pool_anc_pt.with_suffix(".pt.tmp")
            torch.save({"anchors": anchors_v22_raw}, str(tmp))
            os.replace(tmp, pool_anc_pt)
        else:
            anchors_v22_raw = torch.load(str(pool_anc_pt), map_location="cpu", weights_only=False)["anchors"]

        if not eval_anc_pt.exists():
            print(f"=== Extracting 9-suite official eval anchors from {a.eval_root} ===", flush=True)
            eval_anchors = extract_eval_anchors(backend, a.eval_root)
            tmp = eval_anc_pt.with_suffix(".pt.tmp")
            torch.save(eval_anchors, str(tmp))
            os.replace(tmp, eval_anc_pt)
        else:
            eval_anchors = torch.load(str(eval_anc_pt), map_location="cpu", weights_only=False)

        del backend, lm, tok
        torch.cuda.empty_cache()
    else:
        print("Reusing cached pool & eval anchors.", flush=True)
        anchors_v22_raw = torch.load(str(pool_anc_pt), map_location="cpu", weights_only=False)["anchors"]
        eval_anchors = torch.load(str(eval_anc_pt), map_location="cpu", weights_only=False)

    # Surgical S2 pool: exact v2.1 9B anchors + append ONLY the 90 pre-2024 TACO-verified competitive coding anchors into artemis!
    pool_rows = _load_jsonl(a.pool)
    art22_rows = [r for r in pool_rows if r["god"] == "artemis"]
    taco_mask = torch.tensor(["taco" in r.get("source", "") for r in art22_rows], dtype=torch.bool)
    assert int(taco_mask.sum()) == 90, f"Expected 90 TACO rows, got {int(taco_mask.sum())}"

    anchors_v21 = torch.load(str(a.v21_anchors), map_location="cpu", weights_only=False)["anchors"]
    anchors_by_god = dict(anchors_v21)
    anchors_by_god["artemis"] = torch.cat([anchors_v21["artemis"], anchors_v22_raw["artemis"][taco_mask]], dim=0)
    print(f"[SURGICAL_POOL] v2.1 base ({sum(v.shape[0] for v in anchors_v21.values())}) + 90 TACO in artemis -> {sum(v.shape[0] for v in anchors_by_god.values())} anchors", flush=True)

    # Clone v2.1 bundle directory (keeping specialists, Delphi, 768 GDNHeadGates 100% frozen)
    if bundle_out.exists():
        shutil.rmtree(bundle_out)
    shutil.copytree(a.v21_bundle, bundle_out, ignore=shutil.ignore_patterns("*.gguf"))

    pan_v21 = PantheonMoE.load_bundle(a.v21_bundle / "strict_pre", device=a.device)
    names = list(pan_v21.expert_names)

    replacements: dict[str, np.ndarray] = {}
    router_stats = None
    for tag in ("strict_pre", "onset"):
        pan = PantheonMoE.load_bundle(bundle_out / tag, device=a.device)
        r_stats = fit_surgical_warmstart_router(pan, names, anchors_by_god, anchor_l2=10.0, lr=1e-3, steps=120, device=a.device)
        if router_stats is None:
            router_stats = r_stats
            print(f"[ROUTER_REFIT_V22] val_top1={r_stats['val_top1']:.4f} (n_tr={r_stats['n_train']}, n_va={r_stats['n_val']}, L2=10.0)", flush=True)
            print(f"[ROUTER_PER_DOMAIN] {json.dumps(r_stats['per_domain_val_recall'])}", flush=True)
        pan.save_bundle(bundle_out / tag, tag=tag, extra_meta={"router_top1": r_stats["val_top1"], "router_version": "v2.2_surgical_s2"})
        replacements[f"{tag}.router_norm"] = pan.router_norm.detach().cpu().float().numpy()
        replacements[f"{tag}.router.weight"] = pan.router.weight.detach().cpu().float().numpy()
        replacements[f"{tag}.router.bias"] = pan.router.bias.detach().cpu().float().numpy()

    # Sanity check strict_pre == onset router weights
    diff_w = float(np.max(np.abs(replacements["strict_pre.router.weight"] - replacements["onset.router.weight"])))
    print(f"[ROUTER_SYNC] max_abs_diff(strict_pre, onset) = {diff_w:.6e}", flush=True)

    # Full 9-suite v2.1 -> v2.2 routing diagnostic
    pan_v22 = PantheonMoE.load_bundle(bundle_out / "strict_pre", device=a.device)
    diag: dict = {}
    print("\n=== 9-SUITE OFFICIAL ROUTING DIAGNOSTIC (v2.1 -> v2.2) ===", flush=True)
    with torch.no_grad():
        for sname, mat in eval_anchors.items():
            xs = mat.float().to(a.device)
            p21 = pan_v21.route(xs).argmax(-1).tolist()
            p22 = pan_v22.route(xs).argmax(-1).tolist()
            flips = sum(1 for x, y in zip(p21, p22) if x != y)
            c21 = collections.Counter(names[i] for i in p21)
            c22 = collections.Counter(names[i] for i in p22)
            code21 = sum(1 for i in p21 if names[i] in ("artemis", "hephaestus"))
            code22 = sum(1 for i in p22 if names[i] in ("artemis", "hephaestus"))
            diag[sname] = {
                "n": len(p21),
                "flips": flips,
                "flip_pct": round(flips / len(p21) * 100, 2),
                "v2_1": dict(c21.most_common(5)),
                "v2_2": dict(c22.most_common(5)),
                "code_guard_v2_1": code21,
                "code_guard_v2_2": code22,
            }
            print(
                f"ROUTE_DIAG[{sname:14s} n={len(p21):3d}] flips={flips:3d} ({flips/len(p21)*100:5.1f}%) | "
                f"v2.1={dict(c21.most_common(3))} -> v2.2={dict(c22.most_common(3))}",
                flush=True,
            )

    summary = {"router_stats": router_stats, "routing_diagnostic": diag}
    (a.work_dir / "router_v22_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    out_gguf = bundle_out / "qwen35-9b-pantheon-v2_2-gates-p45.gguf"
    patch_gguf_router(a.v21_gguf, out_gguf, replacements, a.gguf_py)
    print("OLYMPUS_V22_REFIT_DONE", flush=True)


if __name__ == "__main__":
    main()
