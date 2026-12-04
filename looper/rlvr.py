"""Verifiable-Reward RL (Dr.GRPO v2) for LoopedQwen35 adapters (0.8B & 9B).

Design & scientific guardrails (crystallized from 0.8B & 9B Stage-1 findings):
  - Trains ONLY the recurrent-loop adapter (entry + mixers + gates + LoRA) on a frozen
    base model, frozen HaltingHead, and frozen SkipGateHead.
  - Pure binary 0/1 verifiable reward (require clean </think> + \\boxed{} match via
    exact normalization, numeric equality, or math_verify/SymPy) — zero format/length
    shaping to prevent reward-hacking length collapse.
  - Unbiased Dr.GRPO advantage (r - mean(r), no std division) + fixed-length token
    denominator (--norm-len) to eliminate short-sequence bias.
  - Unbiased Schulman KL penalty (beta_kl) to the frozen Stage-1 reference adapter
    (swaps only adapter tensors in-place; zero extra base-model VRAM).
  - 9B R9700 (32 GiB) memory safety:
      * Chunked, checkpointed LM-head log-probs (--lm-chunk 512) cuts V=248k FP32
        logit VRAM from ~6.1 GiB down to ~1.0 GiB.
      * Per-sequence stem + ref_lp computation with CPU offload of cached stems.
      * ROCm caching-allocator defrag guard (empty_cache() above 27.5 GiB reserved).
  - Strictly decontaminated hendrycks_math train prompts (0 exact or 13-shingle
    overlap with MATH-500, GSM8K test, or AIME 2024/2025/2026).
  - Preemption-safe (SIGTERM handler saves adapter-latest + rlvr_state.pt and exits 143).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .backbones import detect_backbone, load_base_model
from .generate import _prompt_ids, generate
from .model import LoopConfig, LoopedQwen35

MATH_THINK_TMPL = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def extract_boxed(text: str) -> str | None:
    if not text:
        return None
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        c = text[k]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k].strip()
        k += 1
    return None


def _norm_math(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\left|\\right|\\,|\\!|\\;|\\:|\\quad|\\qquad|\s+", "", s)
    return s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")


def grade_math_verifiable(
    pred_text: str,
    gold_answer: str,
    *,
    require_think_close: bool = True,
    think_end_tok: str = "</think>",
) -> tuple[bool, str]:
    """Strict verifiable math grader: exact norm -> float -> math_verify."""
    if require_think_close:
        if think_end_tok not in pred_text:
            return False, "unclosed_think"
        tail = pred_text.rsplit(think_end_tok, 1)[-1].replace("<|im_end|>", "").strip()
    else:
        tail = pred_text.rsplit(think_end_tok, 1)[-1] if think_end_tok in pred_text else pred_text

    got = extract_boxed(tail)
    if got is None:
        return False, "no_boxed"
    if _norm_math(got) == _norm_math(gold_answer):
        return True, "exact_norm"
    try:
        fg = float(got.replace(",", ""))
        fw = float(gold_answer.replace(",", ""))
        if abs(fg - fw) <= 1e-6 * max(1.0, abs(fw)):
            return True, "float_eq"
    except Exception:
        pass
    try:
        from math_verify import parse as mv_parse, verify as mv_verify

        pg = mv_parse(f"\\boxed{{{got}}}", parsing_timeout=4)
        pw = mv_parse(f"\\boxed{{{gold_answer}}}", parsing_timeout=4)
        if pg and pw and mv_verify(pw, pg, timeout_seconds=4):
            return True, "math_verify"
    except Exception:
        pass
    return False, f"wrong:{got[:24]}"


def _norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def _shingles(words: list[str], k: int = 13) -> set[tuple[str, ...]]:
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def load_decontaminated_math_train(
    eval_root: str = "/mnt/md0/evals",
    levels: tuple[int, ...] = (3, 4, 5),
    seed: int = 42,
) -> list[dict]:
    """Load hendrycks_math train strictly decontaminated vs MATH-500, GSM8K test, AIME 24/25/26."""
    import pyarrow.parquet as pq

    eval_exact: set[str] = set()
    eval_sh13: set[tuple[str, ...]] = set()

    def _add_eval(text: str) -> None:
        w = _norm_words(text)
        if w:
            eval_exact.add(" ".join(w))
            eval_sh13.update(_shingles(w, 13))

    m500_path = Path(eval_root) / "math500" / "test.jsonl"
    if m500_path.exists():
        with open(m500_path) as f:
            for line in f:
                _add_eval(json.loads(line)["problem"])

    gsm_path = Path(eval_root) / "gsm8k" / "main" / "test-00000-of-00001.parquet"
    if gsm_path.exists():
        for r in pq.read_table(gsm_path).to_pylist():
            _add_eval(r["question"])

    for yr in ("2024", "2025", "2026"):
        ap = Path(eval_root) / f"aime_{yr}" / "data" / "train-00000-of-00001.parquet"
        if ap.exists():
            for r in pq.read_table(ap).to_pylist():
                _add_eval(r["problem"])

    items: list[dict] = []
    leaked = 0
    for p in sorted(glob.glob(f"{eval_root}/hendrycks_math/*/train-*.parquet")):
        subj = Path(p).parent.name
        for idx, r in enumerate(pq.read_table(p).to_pylist()):
            lv_s = str(r.get("level", "")).split()[-1]
            lv = int(lv_s) if lv_s.isdigit() else 9
            if lv not in levels:
                continue
            sol = str(r.get("solution", ""))
            ans = extract_boxed(sol)
            if not ans:
                continue
            prob = str(r["problem"])
            w = _norm_words(prob)
            if " ".join(w) in eval_exact or (_shingles(w, 13) & eval_sh13):
                leaked += 1
                continue
            items.append({
                "id": f"math_train_{subj}_{idx:04d}",
                "subject": subj,
                "level": lv,
                "messages": [{"role": "user", "content": MATH_THINK_TMPL.format(problem=prob)}],
                "answer": ans,
            })
    rng = random.Random(seed)
    rng.shuffle(items)
    print(
        f"[RLVR] Loaded {len(items)} decontaminated MATH train items "
        f"(levels={levels}, filtered={leaked} overlaps).",
        flush=True,
    )
    return items


def load_eval_slice(eval_root: str, set_: str, limit: int) -> list[dict]:
    """Load MATH-500 or GSM8K eval slice with exact eval9b.py prompt format."""
    import pyarrow.parquet as pq

    if set_ == "math500":
        out = []
        with open(f"{eval_root}/math500/test.jsonl") as f:
            for i, line in enumerate(f):
                if limit > 0 and len(out) >= limit:
                    break
                r = json.loads(line)
                out.append({
                    "id": f"math500-{r.get('unique_id', i)}",
                    "messages": [{"role": "user", "content": MATH_THINK_TMPL.format(problem=r["problem"])}],
                    "answer": str(r["answer"]).strip(),
                })
        return out
    if set_ == "gsm8k":
        rows = pq.read_table(f"{eval_root}/gsm8k/main/test-00000-of-00001.parquet").to_pylist()
        if limit > 0:
            rows = rows[:limit]
        out = []
        for i, r in enumerate(rows):
            m = re.search(r"####\s*(.+)$", (r["answer"] or "").strip())
            ans = m.group(1).strip().replace(",", "") if m else ""
            out.append({
                "id": f"gsm8k-{i}",
                "messages": [{"role": "user", "content": MATH_THINK_TMPL.format(problem=r["question"])}],
                "answer": ans,
            })
        return out
    raise ValueError(f"Unsupported eval slice: {set_}")


def swap_adapter_state(lm: LoopedQwen35, target_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Swap adapter parameters in-place and return previous CPU snapshot."""
    prev: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, p in lm.named_parameters():
            if name in target_sd:
                prev[name] = p.detach().cpu().clone()
                p.copy_(target_sd[name].to(device=p.device, dtype=p.dtype))
    return prev


def chunked_lm_head_logprobs(
    lm_head: torch.nn.Module,
    h_slice: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    chunk_size: int = 512,
    use_ckpt: bool = False,
) -> torch.Tensor:
    """Compute per-token log-probabilities for h_slice (1, G, d) & target_ids (G,) in chunks.

    Using chunk_size=512 with checkpointing keeps 9B V=248k FP32 logit memory <= ~1.0 GiB
    instead of ~6.1 GiB at G=3072, while matching unchunked gradients bit-for-bit.
    """
    gen_len = int(target_ids.shape[0])
    if gen_len == 0:
        return h_slice.new_empty((0,), dtype=torch.float32)

    def _chunk_fn(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits = lm_head(h_c)[0].float()  # (C, V)
        lse = torch.logsumexp(logits, dim=-1)  # (C,)
        tgt = logits.gather(1, t_c.unsqueeze(-1)).squeeze(-1)  # (C,)
        return tgt - lse

    out_chunks: list[torch.Tensor] = []
    step = chunk_size if chunk_size > 0 else gen_len
    for s in range(0, gen_len, step):
        e = min(s + step, gen_len)
        h_c = h_slice[:, s:e, :]
        t_c = target_ids[s:e]
        if use_ckpt and h_c.requires_grad:
            lp_c = grad_ckpt(_chunk_fn, h_c, t_c, use_reentrant=False)
        else:
            lp_c = _chunk_fn(h_c, t_c)
        out_chunks.append(lp_c)
    return torch.cat(out_chunks, dim=0)


def seq_completion_logprobs(
    lm: LoopedQwen35,
    kw: dict,
    anchor: torch.Tensor,
    m0: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_len: int,
    T: int,
    *,
    ckpt: bool,
    lm_chunk: int = 512,
) -> torch.Tensor:
    """Exact per-token log-probabilities for completion tokens [prompt_len:] at depth T."""
    ms = lm.passes(kw, anchor, m0, T, ckpt=ckpt)
    normed, _ = lm.coda(kw, ms[-1], lora=True, ckpt=ckpt)
    gen_len = int(target_ids.shape[0])
    h_slice = normed[:, prompt_len - 1 : prompt_len - 1 + gen_len, :]
    return chunked_lm_head_logprobs(
        lm.backbone.lm_head, h_slice, target_ids, chunk_size=lm_chunk, use_ckpt=ckpt
    )


def compute_drgrpo_advantages(
    rewards: list[float],
    gen_lens: list[int],
    prompts_per_step: int,
    group_size: int,
    *,
    dr_grpo: bool = True,
    min_gen_len: int = 4,
) -> tuple[list[float], list[int]]:
    """Group-relative advantages (Dr.GRPO: r - mean(r); standard GRPO: (r - mean) / std)."""
    advantages: list[float] = []
    active_indices: list[int] = []
    for g_idx in range(prompts_per_step):
        sl = rewards[g_idx * group_size : (g_idx + 1) * group_size]
        mean_r = sum(sl) / len(sl)
        var_r = sum((x - mean_r) ** 2 for x in sl) / len(sl)
        std_r = var_r ** 0.5
        for j, x in enumerate(sl):
            idx = g_idx * group_size + j
            if std_r < 1e-4 or gen_lens[idx] < min_gen_len:
                advantages.append(0.0)
            else:
                adv = (x - mean_r) if dr_grpo else ((x - mean_r) / (std_r + 1e-4))
                advantages.append(adv)
                active_indices.append(idx)
    return advantages, active_indices


def _move_kw(kw: dict, device: str | torch.device) -> dict:
    out = {}
    for k, v in kw.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, tuple):
            out[k] = tuple(x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x for x in v)
        else:
            out[k] = v
    return out


def _maybe_defrag(limit_gib: float = 27.5) -> None:
    if torch.cuda.is_available() and torch.cuda.memory_reserved() > limit_gib * (1024 ** 3):
        torch.cuda.empty_cache()


@torch.no_grad()
def eval_checkpoint(
    lm: LoopedQwen35,
    tok,
    math500_items: list[dict],
    gsm8k_items: list[dict],
    *,
    step: int,
    T: int,
    halt_thr: float | None,
    omega: float,
    max_new_math: int,
    max_new_gsm: int,
    batch: int,
    device: str,
) -> dict:
    """Evaluate held-out greedy MATH-500 & GSM8K plus lora_logit_share watchdog."""
    t0 = time.time()
    lm.eval()

    rec: dict = {"step": step}

    if math500_items:
        m_stats: dict = {}
        m_out = generate(
            lm, tok, math500_items, mode="loop", T=T, thinking=True,
            max_new=max_new_math, batch=batch, temp=0.0, seed=0,
            halt_thr=halt_thr, omega=omega, stats=m_stats, device=device,
        )
        m_ok = sum(grade_math_verifiable(r["text"], it["answer"], require_think_close=True)[0] for r, it in zip(m_out, math500_items))
        m_ok_any = sum(grade_math_verifiable(r["text"], it["answer"], require_think_close=False)[0] for r, it in zip(m_out, math500_items))
        m_cl = sum("</think>" in r["text"] for r in m_out)
        m_tok = sum(r["tokens"] for r in m_out) / len(m_out)
        rec.update({
            "math_acc": round(m_ok / len(math500_items), 4),
            "math_acc_any": round(m_ok_any / len(math500_items), 4),
            "math_cnt": f"{m_ok}/{len(math500_items)}",
            "math_closed": round(m_cl / len(math500_items), 4),
            "math_tok": round(m_tok, 1),
        })
        if m_stats.get("exit"):
            rec["math_passes"] = round(sum(m_stats["exit"]) / len(m_stats["exit"]), 2)

    if gsm8k_items:
        g_stats: dict = {}
        g_out = generate(
            lm, tok, gsm8k_items, mode="loop", T=T, thinking=True,
            max_new=max_new_gsm, batch=batch, temp=0.0, seed=0,
            halt_thr=halt_thr, omega=omega, stats=g_stats, device=device,
        )
        g_ok = sum(grade_math_verifiable(r["text"], it["answer"], require_think_close=True)[0] for r, it in zip(g_out, gsm8k_items))
        g_cl = sum("</think>" in r["text"] for r in g_out)
        g_tok = sum(r["tokens"] for r in g_out) / len(g_out)
        rec.update({
            "gsm_acc": round(g_ok / len(gsm8k_items), 4),
            "gsm_cnt": f"{g_ok}/{len(gsm8k_items)}",
            "gsm_closed": round(g_cl / len(gsm8k_items), 4),
            "gsm_tok": round(g_tok, 1),
        })

    # LoRA-hijacking watchdog
    probe_item = math500_items[0] if math500_items else gsm8k_items[0]
    p_ids = _prompt_ids(tok, probe_item, thinking=True)
    ids_t = torch.tensor([p_ids], dtype=torch.long, device=device)
    kw, anc, m0 = lm.stem(ids_t)
    gt = lm.gate_telemetry(kw=kw, anchor=anc, m0=m0, T=T, include_logits=True)
    rec["lora_logit_share"] = round(float(gt.get("lora_logit_share", 0.0)), 4)
    rec["eval_s"] = round(time.time() - t0, 1)
    print(f"RLVR_EVAL step={step:3d}: {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Dr.GRPO v2 verifiable-reward RL on LoopedQwen35 adapters.")
    ap.add_argument("--model", default="/mnt/md0/models/qwen3.5-9b")
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-root", default="/mnt/md0/evals")
    ap.add_argument("--levels", default="3,4,5", help="Comma-separated hendrycks_math difficulty levels")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=2)
    ap.add_argument("--prompts-per-step", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--rollout-batch", type=int, default=8)
    ap.add_argument("--T", type=int, default=3, help="Loop depth for on-policy rollouts & GRPO backward")
    ap.add_argument("--eval-T", type=int, default=4, help="Loop depth for held-out eval")
    ap.add_argument("--eval-halt-thr", type=float, default=0.98)
    ap.add_argument("--eval-omega", type=float, default=0.15)
    ap.add_argument("--max-new", type=int, default=3072)
    ap.add_argument("--eval-max-math", type=int, default=4096)
    ap.add_argument("--eval-max-gsm", type=int, default=2048)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--n-math500", type=int, default=32)
    ap.add_argument("--n-gsm8k", type=int, default=32)
    ap.add_argument("--rollout-temp", type=float, default=0.7)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta-kl", type=float, default=0.05)
    ap.add_argument("--norm-len", type=float, default=1024.0)
    ap.add_argument("--lm-chunk", type=int, default=512)
    ap.add_argument("--max-lora-share", type=float, default=0.35, help="Warn/reject best-save if lora_logit_share exceeds this")
    ap.add_argument("--defrag-gib", type=float, default=27.5)
    ap.add_argument("--skip-step0-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    preempted = [False]

    def _on_sigterm(_sig, _frame):
        if not preempted[0]:
            preempted[0] = True
            print("[PREEMPT] SIGTERM received; will save checkpoint after current step and exit 143.", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)

    tok = AutoTokenizer.from_pretrained(a.model)
    base = load_base_model(a.model, dtype=torch.bfloat16).to(a.device).eval()
    bb = detect_backbone(base)
    cfg_path = a.init_adapter.rsplit(".", 1)[0] + ".json"
    cfg = LoopConfig.from_dict(json.load(open(cfg_path))) if os.path.exists(cfg_path) else LoopConfig.for_model(bb.n_layers, interval=bb.macro_block_size)
    lm = LoopedQwen35(base, cfg).to(a.device).eval()
    lm.load(a.init_adapter)

    # Freeze base model + HaltingHead + SkipGateHead; train ONLY recurrent adapter
    for p in lm.parameters():
        p.requires_grad_(False)
    trainable: list[torch.nn.Parameter] = []
    ref_sd: dict[str, torch.Tensor] = {}
    for name, p in lm.named_parameters():
        if name.startswith("base.") and ".lora_" not in name:
            continue
        if name.startswith("halt.") or name.startswith("skip."):
            continue
        p.requires_grad_(True)
        trainable.append(p)
        ref_sd[name] = p.detach().cpu().clone()

    n_train = sum(p.numel() for p in trainable)
    print(f"[RLVR] Trainable loop adapter params: {n_train:,} (base + HaltingHead + SkipGateHead frozen).", flush=True)

    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=1e-2)

    levels = tuple(int(x.strip()) for x in a.levels.split(",") if x.strip())
    train_pool = load_decontaminated_math_train(a.eval_root, levels=levels, seed=a.seed)
    math500_eval = load_eval_slice(a.eval_root, "math500", a.n_math500) if a.n_math500 > 0 else []
    gsm8k_eval = load_eval_slice(a.eval_root, "gsm8k", a.n_gsm8k) if a.n_gsm8k > 0 else []

    start_step = 0
    eval_history: list[dict] = []
    best_score = -1.0
    state_pt = out_dir / "rlvr_state.pt"
    if state_pt.exists():
        st = torch.load(state_pt, map_location="cpu", weights_only=False)
        lm.load(str(out_dir / "adapter-latest.safetensors"))
        opt.load_state_dict(st["opt"])
        start_step = int(st["step"])
        eval_history = list(st["eval_history"])
        best_score = float(st["best_score"])
        print(f"[RESUME] Resuming Dr.GRPO from step {start_step} (best_score={best_score:.4f}).", flush=True)
    else:
        if not a.skip_step0_eval and (math500_eval or gsm8k_eval):
            ev0 = eval_checkpoint(
                lm, tok, math500_eval, gsm8k_eval,
                step=0, T=a.eval_T, halt_thr=a.eval_halt_thr, omega=a.eval_omega,
                max_new_math=a.eval_max_math, max_new_gsm=a.eval_max_gsm,
                batch=a.eval_batch, device=a.device,
            )
            eval_history.append(ev0)
            best_score = float(ev0.get("math_acc", 0.0)) + 0.5 * float(ev0.get("gsm_acc", 0.0))
        lm.save(str(out_dir / "adapter-best.safetensors"))

    cursor = (start_step * a.prompts_per_step) % len(train_pool)
    B_roll = a.prompts_per_step * a.group_size
    last_step = start_step

    for step in range(start_step + 1, a.steps + 1):
        if preempted[0]:
            break
        st0 = time.time()
        batch_prompts = [train_pool[(cursor + i) % len(train_pool)] for i in range(a.prompts_per_step)]
        cursor = (cursor + a.prompts_per_step) % len(train_pool)

        roll_items = [p for p in batch_prompts for _ in range(a.group_size)]
        lm.eval()
        rollouts = generate(
            lm, tok, roll_items,
            mode="loop", T=a.T, thinking=True,
            max_new=a.max_new, batch=a.rollout_batch,
            temp=a.rollout_temp, top_p=0.95, top_k=20,
            seed=a.seed + step * 1009, device=a.device,
        )
        _maybe_defrag(a.defrag_gib)

        rewards: list[float] = []
        gen_lens: list[int] = []
        n_correct = 0
        n_closed = 0
        for r, it in zip(rollouts, roll_items):
            ok, _ = grade_math_verifiable(r["text"], it["answer"], require_think_close=True)
            closed = "</think>" in r["text"]
            rewards.append(1.0 if ok else 0.0)
            gen_lens.append(len(r["gen_ids"]))
            n_correct += int(ok)
            n_closed += int(closed)

        advantages, active_indices = compute_drgrpo_advantages(
            rewards, gen_lens, a.prompts_per_step, a.group_size, dr_grpo=True
        )

        mean_kl = 0.0
        mean_loss = 0.0
        grad_norm = 0.0
        if active_indices:
            opt.zero_grad(set_to_none=True)

            # Precompute frozen stems & exact ref_logprobs 1 sequence at a time; cache on CPU
            cached_cpu: list[tuple[int, int, torch.Tensor, dict, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            with torch.no_grad():
                live_sd = swap_adapter_state(lm, ref_sd)
                lm.eval()
                for idx in active_indices:
                    p_ids = _prompt_ids(tok, roll_items[idx], thinking=True)
                    g_ids = rollouts[idx]["gen_ids"]
                    full_ids = torch.tensor([p_ids + g_ids], dtype=torch.long, device=a.device)
                    g_t = torch.tensor(g_ids, dtype=torch.long, device=a.device)
                    kw, anc, m0 = lm.stem(full_ids)
                    ref_lp = seq_completion_logprobs(
                        lm, kw, anc, m0, g_t, len(p_ids), a.T, ckpt=False, lm_chunk=a.lm_chunk
                    ).detach().cpu()
                    cached_cpu.append((
                        idx,
                        len(p_ids),
                        g_t.cpu(),
                        _move_kw(kw, "cpu"),
                        anc.detach().cpu(),
                        m0.detach().cpu(),
                        ref_lp,
                    ))
                    del full_ids, g_t, kw, anc, m0
                    _maybe_defrag(a.defrag_gib)
                swap_adapter_state(lm, live_sd)
                del live_sd

            # Exact on-policy Dr.GRPO + unbiased Schulman KL gradient accumulation (1 seq on GPU at a time)
            lm.train()
            lm.base.eval()
            n_act = len(cached_cpu)
            kl_sum = 0.0
            loss_sum = 0.0
            for idx, plen, g_cpu, kw_cpu, anc_cpu, m0_cpu, ref_cpu in cached_cpu:
                adv = advantages[idx]
                g_t = g_cpu.to(a.device)
                kw = _move_kw(kw_cpu, a.device)
                anc = anc_cpu.to(a.device)
                m0 = m0_cpu.to(a.device)
                ref_lp = ref_cpu.to(a.device)

                cur_lp = seq_completion_logprobs(
                    lm, kw, anc, m0, g_t, plen, a.T, ckpt=True, lm_chunk=a.lm_chunk
                )
                log_r = (ref_lp - cur_lp).clamp(-20.0, 20.0)
                kl_tok = torch.exp(log_r) - log_r - 1.0
                pg_tok = -adv * torch.exp(cur_lp - cur_lp.detach())
                seq_loss = (pg_tok + a.beta_kl * kl_tok).sum() / (float(a.norm_len) * n_act)
                seq_loss.backward()

                kl_sum += float(kl_tok.mean().item()) / n_act
                loss_sum += float(seq_loss.item()) * n_act
                del g_t, kw, anc, m0, ref_lp, cur_lp, log_r, kl_tok, pg_tok, seq_loss
                _maybe_defrag(a.defrag_gib)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            opt.step()
            mean_kl = kl_sum
            mean_loss = loss_sum
            del cached_cpu
            torch.cuda.empty_cache()

        last_step = step
        mean_rew = sum(rewards) / len(rewards)
        mean_tok = sum(r["tokens"] for r in rollouts) / len(rollouts)
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        print(
            f"GRPO step {step:3d}/{a.steps} | rew={mean_rew:+.3f} acc={n_correct:2d}/{B_roll} "
            f"closed={n_closed:2d}/{B_roll} active={len(active_indices):2d}/{B_roll} "
            f"tok={mean_tok:6.1f} kl={mean_kl:.4f} loss={mean_loss:+.4f} gnorm={grad_norm:.2f} "
            f"vram={vram_gb:.2f}G dt={time.time()-st0:.1f}s",
            flush=True,
        )

        if step % a.save_every == 0 or preempted[0] or step == a.steps:
            lm.save(str(out_dir / "adapter-latest.safetensors"))
            torch.save(
                {"step": step, "opt": opt.state_dict(), "eval_history": eval_history, "best_score": best_score},
                state_pt,
            )

        if (step % a.eval_every == 0 or step == a.steps) and not preempted[0] and (math500_eval or gsm8k_eval):
            ev = eval_checkpoint(
                lm, tok, math500_eval, gsm8k_eval,
                step=step, T=a.eval_T, halt_thr=a.eval_halt_thr, omega=a.eval_omega,
                max_new_math=a.eval_max_math, max_new_gsm=a.eval_max_gsm,
                batch=a.eval_batch, device=a.device,
            )
            eval_history.append(ev)
            lm.save(str(out_dir / f"adapter-step{step:03d}.safetensors"))
            sc = float(ev.get("math_acc", 0.0)) + 0.5 * float(ev.get("gsm_acc", 0.0))
            if ev["lora_logit_share"] > a.max_lora_share:
                print(f"  [WATCHDOG] lora_logit_share={ev['lora_logit_share']:.4f} > {a.max_lora_share}; skipping best-save", flush=True)
            elif sc > best_score:
                best_score = sc
                lm.save(str(out_dir / "adapter-best.safetensors"))
                print(f"  [NEW BEST] step={step} score={sc:.4f} saved adapter-best.safetensors", flush=True)
            # Re-persist state with updated eval_history/best_score
            torch.save(
                {"step": step, "opt": opt.state_dict(), "eval_history": eval_history, "best_score": best_score},
                state_pt,
            )

        if preempted[0]:
            print(f"[PREEMPT] Cleanly saved step {step}; exiting 143.", flush=True)
            sys.exit(143)

    summary = {
        "init_adapter": a.init_adapter,
        "steps_completed": last_step,
        "best_score": round(best_score, 4),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
        "elapsed_s": round(time.time() - t_start, 1),
        "eval_history": eval_history,
    }
    with open(out_dir / "rlvr_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("RLVR_GRPO_DONE:", out_dir / "rlvr_summary.json", flush=True)


if __name__ == "__main__":
    main()
