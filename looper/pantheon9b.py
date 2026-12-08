"""9B Pantheon v2 (Olympus + 12-Expert Dodekatheon + Delphi) harvest, train, and eval driver.

Uses `pantheon` (`LooperBackend` with `shared_gdn=True`, adaptive per-domain harvest caps,
class-balanced learned rewind depth, Delphi convergence oracle with unclosed negatives,
and `artemis`/`hephaestus` Delphi-only 0-rewind defaults) directly on 9B `looper` adapters.

Subcommands:
  harvest  Sharded, resumable per-domain internal-state trace harvesting across all 12 domains.
  train    Train Olympus + 12 residual specialists + prompt router + Delphi + verify round-trip.
  eval     Closed-loop 9B PantheonKit benchmark evaluation (with item-level resumability).
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch

_PANTHEON_DIR = Path.home() / "src" / "pantheon"
if _PANTHEON_DIR.is_dir() and str(_PANTHEON_DIR) not in sys.path:
    sys.path.insert(0, str(_PANTHEON_DIR))

from looper.backbones import load_base_model
from looper.model import LoopConfig, LoopedQwen35


DEEP_GODS = {"apollo", "artemis", "hephaestus", "athena"}
CODE_GODS = {"artemis", "hephaestus"}


_PROSE_START_PREFIXES = (
    "Okay", "So ", "So,", "Wait", "Actually", "Let ", "Let'", "Now ", "Now,",
    "First", "Second", "Third", "Then", "Next", "Finally", "However", "But ",
    "Note ", "Note:", "Here ", "Here'", "The ", "This ", "That ", "These ",
    "If the ", "If we ", "If a ", "If it ", "If you ", "For example", "In Python",
    "We ", "I ", "Another ", "Testing", "Check ", "Checking", "Therefore", "Thus",
    "Yes", "No,", "No!", "Hmm", "Oops", "Hold ", "Maybe", "Alternatively",
)

_TOP_DECL_PREFIXES = (
    "def ", "async def ", "class ", "fn ", "pub fn ", "struct ", "impl ", "enum ",
    "function ", "async function ", "export function ", "int ", "void ", "double ",
    "float ", "bool ", "char ", "std::", "public ", "private ", "static ",
)

_CODE_OPENER_PREFIXES = _TOP_DECL_PREFIXES + (
    "import ", "from ", "for ", "while ", "if ", "elif ", "else:", "try:", "except",
    "finally:", "with ", "return", "assert ", "@", "#include", "const ", "let ", "var ",
    "SELECT ", "CREATE ",
)


class _CodeBlockTracker:
    """Line-level code-block state machine (exact parity with C++ code_block_tracker)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.in_fence: bool = False
        self.in_inline: bool = False
        self.brace_depth: int = 0
        self.cur_line: str = ""
        self.entered_code_on_piece: bool = False
        self.exited_code_on_piece: bool = False
        self.top_level_decl_on_piece: bool = False

    @property
    def in_code(self) -> bool:
        return self.in_fence or self.in_inline

    @staticmethod
    def _net_braces(s: str) -> int:
        d = 0
        in_sq = in_dq = esc = False
        for ch in s:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == "'" and not in_dq:
                in_sq = not in_sq
                continue
            if ch == '"' and not in_sq:
                in_dq = not in_dq
                continue
            if not in_sq and not in_dq:
                if ch == "{":
                    d += 1
                elif ch == "}":
                    d -= 1
        return d

    def _finish_line(self, raw: str) -> None:
        ind = 0
        for ch in raw:
            if ch == " ":
                ind += 1
            elif ch == "\t":
                ind += 4
            else:
                break
        t = raw.strip()
        if t.startswith("```"):
            if not self.in_fence:
                self.in_fence = True
                self.brace_depth = 0
                self.entered_code_on_piece = True
            else:
                self.in_fence = False
                self.in_inline = False
                self.brace_depth = 0
                self.exited_code_on_piece = True
            return
        if self.in_fence:
            if ind == 0 and self.brace_depth == 0 and t.startswith(_TOP_DECL_PREFIXES):
                self.top_level_decl_on_piece = True
            self.brace_depth = max(0, self.brace_depth + self._net_braces(t))
            return
        if not t:
            if self.in_inline and self.brace_depth == 0:
                self.in_inline = False
                self.exited_code_on_piece = True
            return
        prose = t.startswith(_PROSE_START_PREFIXES)
        decl = (not prose) and t.startswith(_TOP_DECL_PREFIXES)
        opener = (not prose) and t.startswith(_CODE_OPENER_PREFIXES)
        if self.in_inline:
            if ind == 0 and self.brace_depth == 0 and decl:
                self.top_level_decl_on_piece = True
                self.brace_depth = max(0, self.brace_depth + self._net_braces(t))
            elif (
                ind >= 2
                or opener
                or self.brace_depth > 0
                or t[0] in ("#", ")", "]", "}")
                or t.startswith("//")
            ):
                self.brace_depth = max(0, self.brace_depth + self._net_braces(t))
            else:
                self.in_inline = False
                self.brace_depth = 0
                self.exited_code_on_piece = True
        else:
            if decl or (ind >= 4 and opener):
                self.in_inline = True
                self.brace_depth = max(0, self._net_braces(t))
                self.entered_code_on_piece = True

    def feed_piece(self, piece: str) -> None:
        self.entered_code_on_piece = False
        self.exited_code_on_piece = False
        self.top_level_decl_on_piece = False
        for ch in piece:
            if ch == "\n":
                self._finish_line(self.cur_line)
                self.cur_line = ""
            else:
                self.cur_line += ch
        if not self.in_code and len(self.cur_line) >= 3:
            t = self.cur_line.strip()
            if t.startswith("```") or (not t.startswith(_PROSE_START_PREFIXES) and t.startswith(_TOP_DECL_PREFIXES)):
                self.entered_code_on_piece = True


def _load_exclude_ids(path: str | None) -> set[str]:
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        return set()
    out: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("{"):
            out.add(str(json.loads(s)["id"]))
        else:
            out.add(s)
    return out


def _harvest_traces_v2(
    backend,
    items: list[dict],
    *,
    code_struct: bool = False,
    adaptive_cap: bool = True,
    min_cap: int = 2048,
    max_cap: int = 4096,
    pilot_n: int = 8,
    cap_multiplier: float = 2.0,
    stall_ngram: int = 32,
    stall_repeats: int = 3,
    min_unit_tokens: int = 16,
    min_rewind_tokens: int = 12,
    min_tokens: int = 16,
    lead_tokens: int = 8,
    post_tokens: int = 4,
    done_window: int = 16,
    strict_pre_only_contradictions: bool = True,
    backend_kwargs: dict | None = None,
    existing_traces: list[dict] | None = None,
    save_path: Path | None = None,
    save_every: int = 8,
    preempted_flag: list[bool] | None = None,
) -> list[dict]:
    """Resumable, SIGTERM-safe trace harvester with optional Code-Aware Structural BoundaryStack v2."""
    from pantheon.boundaries import (
        BoundaryStack,
        classify_boundary,
        find_all_lexical_backtracks,
        find_all_strict_contradictions,
        infer_rewind_depth,
    )
    from pantheon.features import pack_scalars
    from pantheon.training.harvest import _char_to_tok_idx, _has_repetition_stall, compute_adaptive_cap

    dev = backend.device
    stop_id = backend.stop_token_id
    think_end_id = backend.think_end_token_id
    traces: list[dict] = list(existing_traces or [])
    done_ids = {str(t.get("id", "")) for t in traces}
    closed_lengths: list[int] = [
        int(t["think_close_idx"])
        for t in traces
        if t.get("think_close_idx") is not None and int(t["think_close_idx"]) >= 12
    ]

    newly_done = 0
    for idx, it in enumerate(items):
        if preempted_flag and preempted_flag[0]:
            if save_path is not None and newly_done > 0:
                tmp_fp = save_path.with_suffix(".pt.tmp")
                torch.save(traces, str(tmp_fp))
                os.replace(tmp_fp, save_path)
            sys.exit(143)
        it_id = str(it.get("id", f"item_{idx}"))
        if it_id in done_ids:
            continue
        assert "mbpp" not in it_id.lower() and "mbpp" not in str(it.get("source", "")).lower(), f"MBPP leaked: {it_id}"

        msgs = it.get("messages")
        if msgs is None:
            msgs = []
            if it.get("system"):
                msgs.append({"role": "system", "content": it["system"]})
            msgs.append({"role": "user", "content": it["prompt"]})
        prompt_ids = backend.encode_prompt(it.get("prompt", ""), thinking=True, messages=msgs)
        prompt_len = len(prompt_ids)

        if adaptive_cap:
            eff_cap = (
                int(max_cap)
                if len(traces) < pilot_n
                else compute_adaptive_cap(
                    closed_lengths, min_cap=min_cap, max_cap=max_cap, multiplier=cap_multiplier
                )
            )
        else:
            eff_cap = int(max_cap)

        session = backend.new_session(**(backend_kwargs or {}))
        stack = BoundaryStack(max_checkpoints=32, min_unit_tokens=min_unit_tokens)
        code_trk = _CodeBlockTracker() if code_struct else None
        unit_history: list[tuple[int, str]] = [(0, "prompt_end")]

        ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        logits, telem = backend.step(session, ids, is_prefill=True)
        prompt_anchor = telem.anchor[0].detach().to(torch.float16).cpu()

        stack.push(
            gen_idx=0,
            abs_seq_len=prompt_len,
            snapshot=backend.snapshot(session, store_device="cpu"),
            hidden_anchor=telem.hidden[0].detach().cpu(),
            boundary_reason="prompt_end",
            force=True,
        )

        gen_ids: list[int] = []
        gen_pieces: list[str] = []
        piece_char_starts: list[int] = []
        char_cursor = 0
        h_list, h0_list, st_list, sc_list = [], [], [], []
        prev_state = None
        finish = "length"
        think_close_idx: int | None = None
        sum_used_T = 0
        n_t1_skips = 0
        req_T = int((backend_kwargs or {}).get("T", 1))

        for step in range(eff_cap):
            nxt = int(logits[0].argmax(-1).item())
            piece = backend.decode_token(nxt)
            gen_ids.append(nxt)
            gen_pieces.append(piece)
            piece_char_starts.append(char_cursor)
            char_cursor += len(piece)

            if think_end_id is not None and nxt == think_end_id and think_close_idx is None:
                think_close_idx = step
            if nxt == stop_id:
                finish = "stop"
                break
            if (
                adaptive_cap
                and stall_ngram > 0
                and (step + 1) % 16 == 0
                and _has_repetition_stall(gen_ids, ngram=stall_ngram, repeats=stall_repeats)
            ):
                finish = "stall"
                break

            logits, telem = backend.step(
                session,
                torch.tensor([[nxt]], dtype=torch.long, device=dev),
                is_prefill=False,
                in_think=(think_close_idx is None),
            )
            sum_used_T += telem.used_T
            if req_T > 1 and telem.used_T == 1:
                n_t1_skips += 1

            latest_cp = stack.latest
            ref_t0 = latest_cp.snapshot if latest_cp is not None else None
            h_t0 = latest_cp.hidden_anchor if latest_cp is not None else telem.hidden[0].detach().cpu()
            toks_since = len(gen_ids) - (latest_cp.gen_idx if latest_cp is not None else 0)
            state_feat, prev_state = backend.extract_state_features(session, ref_t0, prev_state)

            h_list.append(telem.hidden[0].detach().to(torch.float16).cpu())
            h0_list.append(h_t0.to(torch.float16).cpu())
            st_list.append(state_feat.detach().to(torch.float16).cpu())
            sc_list.append(pack_scalars(telem, toks_since, device="cpu"))

            if code_trk is not None:
                was_in_code = code_trk.in_code
                code_trk.feed_piece(piece)
                pushed_reason: str | None = None
                force_push = False
                if (not was_in_code) and (code_trk.in_code or code_trk.entered_code_on_piece):
                    pushed_reason = "code_entry"
                    force_push = True
                elif code_trk.exited_code_on_piece:
                    pushed_reason = "code_exit"
                    force_push = True
                elif code_trk.top_level_decl_on_piece:
                    pushed_reason = "code_decl"
                    force_push = False
                elif not code_trk.in_code:
                    prev_text = "".join(gen_pieces[:-1])
                    b_reason = classify_boundary(prev_text, piece)
                    if b_reason is not None and stack.can_push(len(gen_ids)):
                        pushed_reason = b_reason
                if pushed_reason is not None and (force_push or stack.can_push(len(gen_ids))):
                    cp = stack.push(
                        gen_idx=len(gen_ids),
                        abs_seq_len=session.seq_len,
                        snapshot=backend.snapshot(session, store_device="cpu"),
                        hidden_anchor=telem.hidden[0].detach().cpu(),
                        boundary_reason=pushed_reason,
                        force=force_push,
                    )
                    if cp is not None:
                        unit_history.append((cp.gen_idx, pushed_reason))
            else:
                prev_text = "".join(gen_pieces[:-1])
                b_reason = classify_boundary(prev_text, piece)
                if b_reason is not None and stack.can_push(len(gen_ids)):
                    cp = stack.push(
                        gen_idx=len(gen_ids),
                        abs_seq_len=session.seq_len,
                        snapshot=backend.snapshot(session, store_device="cpu"),
                        hidden_anchor=telem.hidden[0].detach().cpu(),
                        boundary_reason=b_reason,
                    )
                    if cp is not None:
                        unit_history.append((cp.gen_idx, b_reason))

        if think_close_idx is not None and think_close_idx >= 12:
            closed_lengths.append(int(think_close_idx))

        n_steps = len(h_list)
        if n_steps < min_tokens:
            continue

        full_text = "".join(gen_pieces)
        all_matches = find_all_lexical_backtracks(full_text)
        strict_matches = (
            find_all_strict_contradictions(full_text) if strict_pre_only_contradictions else all_matches
        )

        bt_tok_indices: list[int] = []
        labels_onset = torch.zeros(n_steps, dtype=torch.float32)
        labels_lead = torch.zeros(n_steps, dtype=torch.float32)
        for m in all_matches:
            tok_idx = _char_to_tok_idx(m.char_start, piece_char_starts, n_steps)
            bt_tok_indices.append(tok_idx)
            labels_onset[max(0, tok_idx - 1) : min(n_steps, tok_idx + post_tokens + 1)] = 1.0
            labels_lead[max(0, tok_idx - lead_tokens) : min(n_steps, tok_idx + 1)] = 1.0

        strict_bt_tok_indices: list[int] = []
        labels_strict_pre = torch.zeros(n_steps, dtype=torch.float32)
        labels_depth = torch.full((n_steps,), -100, dtype=torch.long)
        depth_targets: list[tuple[int, int]] = []
        for m in strict_matches:
            tok_idx = _char_to_tok_idx(m.char_start, piece_char_starts, n_steps)
            if think_close_idx is not None and tok_idx >= think_close_idx:
                continue
            strict_bt_tok_indices.append(tok_idx)
            lo = max(0, tok_idx - lead_tokens)
            hi = max(0, min(n_steps, tok_idx))
            if hi > lo:
                labels_strict_pre[lo:hi] = 1.0
                d_tgt = infer_rewind_depth(
                    full_text,
                    m,
                    tok_idx,
                    piece_char_starts,
                    unit_history,
                    min_rewind_tokens=min_rewind_tokens,
                    max_depth=2,
                )
                labels_depth[lo:hi] = int(d_tgt)
                depth_targets.append((tok_idx, int(d_tgt)))

        labels_done = torch.zeros(n_steps, dtype=torch.float32)
        if think_close_idx is not None and think_close_idx >= 12:
            c_idx = min(think_close_idx, n_steps)
            labels_done[max(0, c_idx - done_window) : c_idx] = 1.0

        traces.append({
            "id": it_id,
            "domain": it.get("domain", "general"),
            "finish": finish,
            "used_cap": eff_cap,
            "think_closed": think_close_idx is not None,
            "think_close_idx": think_close_idx,
            "mean_T": round(sum_used_T / max(1, n_steps), 3),
            "t1_skip_rate": round(n_t1_skips / max(1, n_steps), 4),
            "min_unit_tokens": int(min_unit_tokens),
            "code_struct": bool(code_struct),
            "prompt_anchor": prompt_anchor,
            "h_t": torch.stack(h_list),
            "h_t0": torch.stack(h0_list),
            "state_feat": torch.stack(st_list),
            "scalar_feat": torch.stack(sc_list),
            "label_onset": labels_onset,
            "label_lead": labels_lead,
            "label_strict_pre": labels_strict_pre,
            "label_depth": labels_depth,
            "label_done": labels_done,
            "bt_tok_indices": bt_tok_indices,
            "strict_bt_tok_indices": strict_bt_tok_indices,
            "depth_targets": depth_targets,
        })
        done_ids.add(it_id)
        newly_done += 1
        if newly_done % save_every == 0:
            st = summarize_domain(traces)
            print(
                f"  [CKPT] {len(traces)}/{len(items)} done | closed={st['closed']} strict={st['strict_events']} "
                f"all_bt={st['all_bt_events']} cap={eff_cap}",
                flush=True,
            )
            if save_path is not None:
                tmp_fp = save_path.with_suffix(".pt.tmp")
                torch.save(traces, str(tmp_fp))
                os.replace(tmp_fp, save_path)

    return traces


def load_9b_model(model_dir: str, adapter_path: str, device: str = "cuda"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    base = load_base_model(model_dir, dtype=torch.bfloat16).to(device).eval()
    cfg_path = adapter_path.rsplit(".", 1)[0] + ".json"
    cfg = LoopConfig.from_dict(json.load(open(cfg_path)))
    lm = LoopedQwen35(base, cfg).to(device).eval()
    lm.load(adapter_path)
    return lm, tok


def load_pool_by_domain(pool_path: str | Path) -> dict[str, list[dict]]:
    by_dom: dict[str, list[dict]] = collections.defaultdict(list)
    with open(pool_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            by_dom[d["domain"]].append(d)
    return dict(by_dom)


def summarize_domain(traces: list[dict]) -> dict:
    closed_lens = sorted(
        int(t["think_close_idx"])
        for t in traces
        if t.get("think_close_idx") is not None and int(t["think_close_idx"]) >= 12
    )
    depth_counts = collections.Counter(d for t in traces for _, d in t.get("depth_targets", ()))
    stalls = sum(1 for t in traces if t.get("finish") == "stall")
    p50 = closed_lens[len(closed_lens) // 2] if closed_lens else None
    p90 = closed_lens[int(0.9 * (len(closed_lens) - 1))] if closed_lens else None
    caps = [int(t.get("used_cap", 0)) for t in traces]
    return {
        "n": len(traces),
        "closed": len(closed_lens),
        "stalls": stalls,
        "p50_think": p50,
        "p90_think": p90,
        "final_cap": caps[-1] if caps else None,
        "strict_events": sum(len(t.get("strict_bt_tok_indices", ())) for t in traces),
        "all_bt_events": sum(len(t.get("bt_tok_indices", ())) for t in traces),
        "depth_dist": {str(k): int(depth_counts.get(k, 0)) for k in (0, 1, 2)},
        "mean_T": round(sum(float(t.get("mean_T", 1.0)) for t in traces) / max(1, len(traces)), 3),
        "t1_skip_rate": round(
            sum(float(t.get("t1_skip_rate", 0.0)) for t in traces) / max(1, len(traces)), 4
        ),
    }


def balanced_shard_spec(spec: tuple[tuple[str, str, str], ...], shard_idx: int, num_shards: int):
    """Distribute deep and fast domains evenly across shards so dual-GPU harvests finish together."""
    if num_shards <= 1:
        return list(spec)
    deep = [x for x in spec if x[0] in DEEP_GODS]
    fast = [x for x in spec if x[0] not in DEEP_GODS]
    ordered = deep + fast
    return [x for i, x in enumerate(ordered) if (i % num_shards) == shard_idx]


def cmd_harvest(a: argparse.Namespace) -> None:
    from pantheon import LooperBackend
    from pantheon.domains import DODEKATHEON_SPEC

    preempted = [False]

    def _on_sigterm(_sig, _frame):
        preempted[0] = True
        print("[PREEMPT] SIGTERM received; will save checkpoint and exit cleanly.", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)

    feat_dir = Path(a.features_dir)
    feat_dir.mkdir(parents=True, exist_ok=True)
    pool = load_pool_by_domain(a.pool)
    exclude_ids = _load_exclude_ids(a.exclude_ids)
    if exclude_ids:
        print(f"[PANTHEON9B HARVEST] Loaded {len(exclude_ids)} excluded IDs from {a.exclude_ids}", flush=True)

    if a.domains:
        wanted = {x.strip() for x in a.domains.split(",") if x.strip()}
        my_spec = [x for x in DODEKATHEON_SPEC if x[0] in wanted]
    else:
        my_spec = balanced_shard_spec(DODEKATHEON_SPEC, a.shard_idx, a.num_shards)

    pending = []
    for god, dom, _ in my_spec:
        suffix = f"_s{a.item_shard_idx}" if a.item_num_shards > 1 else ""
        fp = feat_dir / f"features_{god}_{dom}{suffix}.pt"
        n_target = a.n_deep if god in DEEP_GODS else a.n_fast
        existing = []
        if fp.exists():
            if not a.append:
                continue
            existing = torch.load(str(fp), map_location="cpu", weights_only=False)
            if len(existing) >= n_target:
                print(f"[SKIP] {god} ({dom}): already has {len(existing)} >= {n_target} traces in {fp.name}", flush=True)
                continue
        pending.append((god, dom, fp, existing, n_target))

    print(
        f"[PANTHEON9B HARVEST] shard {a.shard_idx}/{a.num_shards} (item_shard {a.item_shard_idx}/{a.item_num_shards}): "
        f"{len(my_spec)} assigned, {len(pending)} pending -> {feat_dir}",
        flush=True,
    )
    if not pending:
        print("All assigned domains already harvested.", flush=True)
        return

    lm, tok = load_9b_model(a.model, a.adapter, a.device)
    skip_think = a.skip_thr_think if a.skip_thr_think <= 1.0 else None
    skip_ans = a.skip_thr if a.skip_thr <= 1.0 else None
    backend = LooperBackend(
        lm,
        tok,
        T=a.T,
        halt_thr=a.halt_thr,
        omega=a.omega,
        skip_thr=skip_think,
        skip_thr_answer=skip_ans,
        device=a.device,
    )
    bkw = {
        "T": a.T,
        "halt_thr": a.halt_thr,
        "omega": a.omega,
        "skip_thr": skip_think,
        "skip_thr_answer": skip_ans,
    }

    t0 = time.time()
    for god, dom, fp, existing, n_target in pending:
        if preempted[0]:
            sys.exit(143)
        t_dom = time.time()
        raw_items = [
            it for it in pool[dom]
            if str(it.get("id", "")) not in exclude_ids
            and "mbpp" not in str(it.get("id", "")).lower()
            and "mbpp" not in str(it.get("source", "")).lower()
        ]
        if a.sort_by_len:
            raw_items.sort(key=lambda it: int(it.get("prompt_tokens", len(it.get("prompt", "")) // 4)), reverse=True)
        selected = raw_items[a.offset : a.offset + n_target]
        if a.item_num_shards > 1:
            selected = [it for i, it in enumerate(selected) if (i % a.item_num_shards) == a.item_shard_idx]
        use_code_struct = bool(a.code_struct and god in CODE_GODS)
        print(
            f"[HARVEST START] {god} ({dom}): target={len(selected)} items (existing={len(existing)}, "
            f"code_struct={use_code_struct}, sort_by_len={a.sort_by_len}, cap=[{a.min_cap}..{a.max_cap}], pilot={a.pilot_n})",
            flush=True,
        )
        traces = _harvest_traces_v2(
            backend,
            selected,
            code_struct=use_code_struct,
            adaptive_cap=True,
            min_cap=a.min_cap,
            max_cap=a.max_cap,
            pilot_n=a.pilot_n,
            cap_multiplier=a.cap_mult,
            stall_ngram=32,
            stall_repeats=3,
            min_unit_tokens=a.min_unit_tokens,
            min_rewind_tokens=12,
            strict_pre_only_contradictions=True,
            backend_kwargs=bkw,
            existing_traces=existing,
            save_path=fp,
            save_every=8,
            preempted_flag=preempted,
        )
        tmp_fp = fp.with_suffix(".pt.tmp")
        torch.save(traces, str(tmp_fp))
        os.replace(tmp_fp, fp)
        stats = summarize_domain(traces)
        stats["elapsed_s"] = round(time.time() - t_dom, 1)
        print(f"HARVEST_DOM[{god:10s}|{dom:16s}]: {json.dumps(stats)}", flush=True)
        del traces
        gc.collect()
        if a.device == "cuda":
            torch.cuda.empty_cache()

    print(
        f"HARVEST_SHARD_DONE shard={a.shard_idx}/{a.num_shards} elapsed_s={round(time.time() - t0, 1)}",
        flush=True,
    )


def cmd_harvest_anchors(a: argparse.Namespace) -> None:
    """Fast prefill-only 12-domain prompt-anchor harvest for training a well-regularized 4096x12 router."""
    from pantheon import LooperBackend
    from pantheon.domains import DODEKATHEON_SPEC

    t0 = time.time()
    pool = load_pool_by_domain(a.pool)
    exclude_ids = _load_exclude_ids(a.exclude_ids)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lm, tok = load_9b_model(a.model, a.adapter, a.device)
    backend = LooperBackend(
        lm,
        tok,
        T=1,
        halt_thr=a.halt_thr,
        omega=a.omega,
        skip_thr=None,
        skip_thr_answer=None,
        device=a.device,
    )

    anchors_by_god: dict[str, torch.Tensor] = {}
    ids_by_god: dict[str, list[str]] = {}
    total_n = 0
    for god, dom, _ in DODEKATHEON_SPEC:
        items = [
            it for it in pool[dom]
            if str(it.get("id", "")) not in exclude_ids
            and "mbpp" not in str(it.get("id", "")).lower()
            and "mbpp" not in str(it.get("source", "")).lower()
        ][: a.n_per_domain]
        vecs = []
        used_ids = []
        with torch.no_grad():
            for it in items:
                msgs = it.get("messages")
                if msgs is None:
                    msgs = []
                    if it.get("system"):
                        msgs.append({"role": "system", "content": it["system"]})
                    msgs.append({"role": "user", "content": it["prompt"]})
                prompt_ids = backend.encode_prompt(it.get("prompt", ""), thinking=True, messages=msgs)
                if len(prompt_ids) > a.max_prompt_tokens:
                    prompt_ids = prompt_ids[: a.max_prompt_tokens]
                session = backend.new_session(T=1)
                ids = torch.tensor([prompt_ids], dtype=torch.long, device=a.device)
                _, telem = backend.step(session, ids, is_prefill=True)
                vecs.append(telem.anchor[0].detach().to(torch.float16).cpu())
                used_ids.append(str(it.get("id", "")))
        anchors_by_god[god] = torch.stack(vecs)
        ids_by_god[god] = used_ids
        total_n += len(vecs)
        print(f"  [ANCHORS] {god:12s} ({dom:16s}): {len(vecs):4d} anchors", flush=True)

    tmp_fp = out_path.with_suffix(".pt.tmp")
    torch.save({"anchors": anchors_by_god, "ids": ids_by_god}, str(tmp_fp))
    os.replace(tmp_fp, out_path)
    print(f"HARVEST_ANCHORS_DONE total={total_n} elapsed_s={round(time.time() - t0, 1)} -> {out_path}", flush=True)


def _refit_router_on_anchors(
    pan,
    names: list[str],
    anchors_by_god: dict[str, torch.Tensor],
    *,
    val_frac: float = 0.20,
    steps: int = 180,
    lr: float = 3e-3,
    weight_decay: float = 5e-2,
    device: str = "cuda",
) -> dict:
    """Train a well-regularized, class-balanced 4096x12 prompt router on thousands of prefill anchors."""
    import torch.nn.functional as F

    torch.manual_seed(0)
    tr_xs, tr_ys, va_xs, va_ys = [], [], [], []
    for i, god in enumerate(names):
        mat = anchors_by_god[god].float()
        n = mat.shape[0]
        perm = torch.randperm(n)
        n_va = max(1, int(round(n * val_frac)))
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
    torch.nn.init.ones_(pan.router_norm)
    torch.nn.init.normal_(pan.router.weight, std=0.02)
    torch.nn.init.zeros_(pan.router.bias)
    pan.router_norm.requires_grad_(True)
    for p in pan.router.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW([pan.router_norm, *pan.router.parameters()], lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    best_acc = -1.0
    best_rn = pan.router_norm.detach().cpu().clone()
    best_rw = pan.router.weight.detach().cpu().clone()
    best_rb = pan.router.bias.detach().cpu().clone()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        normed = X_tr * torch.rsqrt(X_tr.pow(2).mean(-1, keepdim=True) + 1e-5) * pan.router_norm
        loss = F.cross_entropy(pan.router(normed), y_tr, weight=cls_w, label_smoothing=0.05)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            vn = X_va * torch.rsqrt(X_va.pow(2).mean(-1, keepdim=True) + 1e-5) * pan.router_norm
            preds = pan.router(vn).argmax(-1)
            acc = float((preds == y_va).float().mean().item())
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
        per_dom = {}
        for i, god in enumerate(names):
            m = y_va == i
            per_dom[god] = round(float((preds[m] == y_va[m]).float().mean().item()), 4)
    pan.eval()
    return {
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "val_top1": round(best_acc, 4),
        "per_domain_val_recall": per_dom,
    }


def cmd_train(a: argparse.Namespace) -> None:
    from pantheon.domains import DODEKATHEON_SPEC
    from pantheon.model import PantheonMoE
    from pantheon.training import train_pantheon_bundle
    from pantheon.training.train import calibrate_pantheon, eval_pantheon, split_traces

    t0 = time.time()
    feat_dir = Path(a.features_dir)
    bundle_dir = Path(a.bundle_out)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    domain_traces: dict[str, list[dict]] = {}
    harvest_meta: dict[str, dict] = {}
    missing = []
    for god, dom, _ in DODEKATHEON_SPEC:
        fp = feat_dir / f"features_{god}_{dom}.pt"
        if not fp.exists():
            missing.append(str(fp))
            continue
        trs = torch.load(str(fp), map_location="cpu", weights_only=False)
        domain_traces[god] = trs
        harvest_meta[god] = {"domain": dom, **summarize_domain(trs)}
    if missing:
        raise SystemExit(f"Missing harvested domain files ({len(missing)}): {missing[:4]}")

    with open(bundle_dir / "harvest_summary.json", "w") as f:
        json.dump(harvest_meta, f, indent=2)

    print("=== Training 9B Native shared_gdn Pantheon v2.1 Bundle (Olympus + Dodekatheon + Delphi) ===", flush=True)
    summary = train_pantheon_bundle(
        domain_traces,
        bundle_dir,
        val_frac=a.val_frac,
        epochs_olympus=a.epochs_olympus,
        epochs_spec=a.epochs_spec,
        epochs_done=a.epochs_done,
        train_residual_scale=0.5,
        depth_loss_weight=a.depth_loss_weight,
        balance_depth_classes=True,
        include_unclosed_done=True,
        auto_calibrate=True,
        device=a.device,
    )

    if a.router_anchors:
        print(f"=== Refitting 4096x12 Prompt Router on Expanded Anchors ({a.router_anchors}) ===", flush=True)
        anc_blob = torch.load(str(a.router_anchors), map_location="cpu", weights_only=False)
        anchors_by_god = anc_blob["anchors"] if "anchors" in anc_blob else anc_blob
        names = list(domain_traces.keys())
        dom_va = {n: split_traces(domain_traces[n], val_frac=a.val_frac)[1] for n in names}
        all_va = [x for n in names for x in dom_va[n]]
        min_unit_tokens = int(summary.get("min_unit_tokens", 16))

        router_stats = None
        for target, tag in (("label_strict_pre", "strict_pre"), ("label_onset", "onset")):
            pan = PantheonMoE.load_bundle(bundle_dir / tag, device=a.device)
            r_stats = _refit_router_on_anchors(pan, names, anchors_by_god, device=a.device)
            if router_stats is None:
                router_stats = r_stats
                print(f"[ROUTER REFIT] val_top1={r_stats['val_top1']:.4f} (n_tr={r_stats['n_train']}, n_va={r_stats['n_val']})", flush=True)
                print(f"[ROUTER PER-DOMAIN] {json.dumps(r_stats['per_domain_val_recall'])}", flush=True)
            best_tk, best_sc, pan_all = calibrate_pantheon(pan, all_va, target, device=a.device)
            has_depth = bool(summary["targets"][tag].get("has_trained_depth", tag == "strict_pre"))
            pan.save_bundle(
                bundle_dir / tag,
                tag=tag,
                extra_meta={
                    "router_top1": r_stats["val_top1"],
                    "has_trained_depth": has_depth,
                    "min_unit_tokens": min_unit_tokens,
                },
            )
            pan_rt = PantheonMoE.load_bundle(bundle_dir / tag, device=a.device)
            rt_m = eval_pantheon(pan_rt, all_va, target, device=a.device)
            if pan_all["auroc"] == pan_all["auroc"]:
                assert abs(rt_m["auroc"] - pan_all["auroc"]) < 1e-4, "Post-router-refit round-trip mismatch!"
            summary["targets"][tag]["pantheon_all"] = pan_all
            summary["targets"][tag]["top_k"] = best_tk
            summary["targets"][tag]["residual_scale"] = best_sc
            summary["targets"][tag]["router_top1"] = r_stats["val_top1"]
        summary["router_refit"] = router_stats

    summary["train_elapsed_s"] = round(time.time() - t0, 1)

    with open(bundle_dir / "pantheon_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if a.export_gguf:
        try:
            from pantheon.export_gguf import export_pantheon_gguf

            gguf_path = bundle_dir / a.gguf_name
            export_pantheon_gguf(bundle_dir, gguf_path, anchor_layer=11, monitor_layer=19, base_name="Qwen3.5-9B")
            summary["gguf_path"] = str(gguf_path)
            print(f"[EXPORT_GGUF] Wrote {gguf_path} ({gguf_path.stat().st_size / 1024:.1f} KiB)", flush=True)
        except Exception as e:
            print(f"[WARN] GGUF export skipped: {e}", flush=True)

    compact = {
        "strict_pre_auroc": summary["targets"]["strict_pre"]["pantheon_all"]["auroc"],
        "strict_pre_depth_acc": summary["targets"]["strict_pre"]["pantheon_all"].get("depth_acc"),
        "strict_pre_events": summary["targets"]["strict_pre"]["pantheon_all"]["events"],
        "strict_pre_tk_sc": [
            summary["targets"]["strict_pre"]["top_k"],
            summary["targets"]["strict_pre"]["residual_scale"],
        ],
        "active_specialists": summary["targets"]["strict_pre"].get("active_specialists", []),
        "onset_auroc": summary["targets"]["onset"]["pantheon_all"]["auroc"],
        "router_top1": summary["targets"]["strict_pre"]["router_top1"],
        "delphi_auroc": summary["delphi"].get("auroc"),
        "delphi_closed_unclosed": [
            summary["delphi"].get("train_closed"),
            summary["delphi"].get("train_unclosed_neg"),
        ],
        "train_elapsed_s": summary["train_elapsed_s"],
        "bundle_out": str(bundle_dir),
    }
    print(f"PANTHEON9B_TRAIN_DONE: {json.dumps(compact)}", flush=True)


def cmd_eval(a: argparse.Namespace) -> None:
    from eval.eval9b import grade_one_task, load_benchmark
    from pantheon import LooperBackend, PantheonKit

    preempted = [False]

    def _on_sigterm(_sig, _frame):
        preempted[0] = True
        print("[PREEMPT] SIGTERM received; will finish current item and exit cleanly.", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)

    probs = load_benchmark(
        a.set,
        a.eval_root,
        gpqa_path="/mnt/md0/evals-quarantine/gpqa/gpqa_diamond.csv",
        mode=a.mode,
        mmlu_slice=a.mmlu_slice,
        lb_length=a.lb_length,
        lb_max_ctx_chars=a.lb_max_ctx_chars,
    )
    if a.limit > 0:
        probs = probs[: a.limit]

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    existing_rows: list[dict] = []
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done_ids.add(str(r["id"]))
            existing_rows.append(r)

    todo = [p for p in probs if str(p["id"]) not in done_ids]
    print(
        f"[PANTHEON9B EVAL] {a.set}/{a.mode} effort={a.effort}: "
        f"{len(todo)} to go ({len(done_ids)} already done) -> {out_path}",
        flush=True,
    )

    if todo:
        lm, tok = load_9b_model(a.model, a.adapter, a.device)
        skip_think = a.skip_thr_think if a.skip_thr_think <= 1.0 else None
        skip_ans = a.skip_thr if a.skip_thr <= 1.0 else None
        backend = LooperBackend(
            lm,
            tok,
            T=a.T,
            halt_thr=a.halt_thr,
            omega=a.omega,
            skip_thr=skip_think,
            skip_thr_answer=skip_ans,
            device=a.device,
        )
        kit = PantheonKit.load(a.bundle, device=a.device)
        if a.no_depth_head:
            kit.has_trained_depth = False
        bkw = {
            "T": a.T,
            "halt_thr": a.halt_thr,
            "omega": a.omega,
            "skip_thr": skip_think,
            "skip_thr_answer": skip_ans,
        }

        with open(out_path, "a", encoding="utf-8") as fout:
            for idx, prob in enumerate(todo):
                if preempted[0]:
                    sys.exit(143)
                t0 = time.time()
                res = kit.generate(
                    backend,
                    "",
                    effort=a.effort,
                    max_new=a.max_tokens,
                    thinking=(a.mode == "think"),
                    temp=a.temp,
                    presence_penalty=a.presence_penalty,
                    seed=a.seed + idx,
                    messages=prob["messages"],
                    backend_kwargs=bkw,
                )
                txt = res.final_text
                if "</think>" in txt:
                    reasoning, content = txt.split("</think>", 1)
                else:
                    reasoning, content = (txt, "") if a.mode == "think" else ("", txt)
                rec = {
                    "id": prob["id"],
                    "sample": 0,
                    "content": content,
                    "reasoning": reasoning,
                    "tokens": len(res.final_ids),
                    "forward_steps": res.total_forward_steps,
                    "finish": res.finish,
                    "mean_T": round(float(res.mean_T), 3),
                    "t1_skip_rate": round(float(res.t1_skip_rate), 4),
                    "rewinds": len(res.rewinds),
                    "closed_by_delphi": bool(res.closed_by_supervisor),
                    "elapsed_s": round(time.time() - t0, 2),
                }
                ok, detail = grade_one_task((a.set, rec, prob))
                rec["ok"] = bool(ok)
                rec["detail"] = detail
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                existing_rows.append(rec)
                if (idx + 1) % 4 == 0 or (idx + 1) == len(todo):
                    n_ok = sum(1 for r in existing_rows if r.get("ok"))
                    n_cut = sum(1 for r in existing_rows if r.get("finish") != "stop")
                    n_rw = sum(int(r.get("rewinds", 0)) for r in existing_rows)
                    n_dl = sum(1 for r in existing_rows if r.get("closed_by_delphi"))
                    print(
                        f"  [{a.set} {len(existing_rows)}/{len(probs)}] "
                        f"acc={n_ok}/{len(existing_rows)} ({100*n_ok/len(existing_rows):.1f}%) "
                        f"cut={n_cut} rewinds={n_rw} delphi_closed={n_dl}",
                        flush=True,
                    )

    n = max(1, len(existing_rows))
    n_ok = sum(1 for r in existing_rows if r.get("ok"))
    n_cut = sum(1 for r in existing_rows if r.get("finish") != "stop")
    n_rw = sum(int(r.get("rewinds", 0)) for r in existing_rows)
    n_dl = sum(1 for r in existing_rows if r.get("closed_by_delphi"))
    mean_tok = sum(int(r.get("tokens", 0)) for r in existing_rows) / n
    mean_T = sum(float(r.get("mean_T", 1.0)) for r in existing_rows) / n
    mean_sk = sum(float(r.get("t1_skip_rate", 0.0)) for r in existing_rows) / n
    print(
        f"PANTHEON9B_EVAL_SUMMARY[{out_path.name}]: {n_ok}/{len(existing_rows)} = {100*n_ok/n:.1f}% | "
        f"tok={mean_tok:.0f} | cut={n_cut} | passes={mean_T:.2f} (skip={100*mean_sk:.1f}%) | "
        f"rewinds={n_rw} | delphi_closed={n_dl}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("harvest")
    p_h.add_argument("--model", required=True)
    p_h.add_argument("--adapter", required=True)
    p_h.add_argument("--pool", default="/mnt/md0/bicameral-data/dodekatheon_v1/pantheon_pool.jsonl")
    p_h.add_argument("--features-dir", required=True)
    p_h.add_argument("--shard-idx", type=int, default=0)
    p_h.add_argument("--num-shards", type=int, default=1)
    p_h.add_argument("--item-shard-idx", type=int, default=0)
    p_h.add_argument("--item-num-shards", type=int, default=1)
    p_h.add_argument("--domains", default="", help="optional comma-separated god names to harvest (overrides shard)")
    p_h.add_argument("--exclude-ids", default="", help="optional path to excluded item IDs (txt or jsonl)")
    p_h.add_argument("--sort-by-len", action="store_true", help="sort pool by prompt_tokens desc to target harder problems")
    p_h.add_argument("--code-struct", action="store_true", help="use CodeBlockTracker-aware boundaries on artemis/hephaestus")
    p_h.add_argument("--append", action="store_true", help="resume/append into existing domain .pt file")
    p_h.add_argument("--offset", type=int, default=0)
    p_h.add_argument("--n-deep", type=int, default=24)
    p_h.add_argument("--n-fast", type=int, default=16)
    p_h.add_argument("--min-cap", type=int, default=1024)
    p_h.add_argument("--max-cap", type=int, default=4096)
    p_h.add_argument("--pilot-n", type=int, default=6)
    p_h.add_argument("--cap-mult", type=float, default=2.0)
    p_h.add_argument("--min-unit-tokens", type=int, default=16)
    p_h.add_argument("--T", type=int, default=4)
    p_h.add_argument("--halt-thr", type=float, default=0.98)
    p_h.add_argument("--omega", type=float, default=0.15)
    p_h.add_argument("--skip-thr", type=float, default=0.85)
    p_h.add_argument("--skip-thr-think", type=float, default=0.99)
    p_h.add_argument("--device", default="cuda")

    p_ha = sub.add_parser("harvest-anchors")
    p_ha.add_argument("--model", required=True)
    p_ha.add_argument("--adapter", required=True)
    p_ha.add_argument("--pool", default="/mnt/md0/bicameral-data/dodekatheon_v1/pantheon_pool.jsonl")
    p_ha.add_argument("--exclude-ids", default="")
    p_ha.add_argument("--n-per-domain", type=int, default=300)
    p_ha.add_argument("--max-prompt-tokens", type=int, default=1024)
    p_ha.add_argument("--halt-thr", type=float, default=0.98)
    p_ha.add_argument("--omega", type=float, default=0.15)
    p_ha.add_argument("--out", required=True)
    p_ha.add_argument("--device", default="cuda")

    p_t = sub.add_parser("train")
    p_t.add_argument("--features-dir", required=True)
    p_t.add_argument("--bundle-out", required=True)
    p_t.add_argument("--router-anchors", default="", help="optional prefill-only 12-domain anchors .pt to refit router")
    p_t.add_argument("--gguf-name", default="qwen35-9b-pantheon-v2.gguf")
    p_t.add_argument("--val-frac", type=float, default=0.25)
    p_t.add_argument("--epochs-olympus", type=int, default=18)
    p_t.add_argument("--epochs-spec", type=int, default=12)
    p_t.add_argument("--epochs-done", type=int, default=18)
    p_t.add_argument("--depth-loss-weight", type=float, default=0.25)
    p_t.add_argument("--export-gguf", action="store_true")
    p_t.add_argument("--device", default="cuda")

    p_e = sub.add_parser("eval")
    p_e.add_argument("--model", required=True)
    p_e.add_argument("--adapter", required=True)
    p_e.add_argument("--bundle", required=True)
    p_e.add_argument("--set", required=True)
    p_e.add_argument("--mode", default="think")
    p_e.add_argument("--eval-root", default="/mnt/md0/evals")
    p_e.add_argument("--mmlu-slice", type=int, default=500)
    p_e.add_argument("--lb-length", default="short")
    p_e.add_argument("--lb-max-ctx-chars", type=int, default=64000)
    p_e.add_argument("--limit", type=int, default=32)
    p_e.add_argument("--max-tokens", type=int, default=4096)
    p_e.add_argument("--effort", default="medium")
    p_e.add_argument("--temp", type=float, default=0.0)
    p_e.add_argument("--presence-penalty", type=float, default=0.0)
    p_e.add_argument("--T", type=int, default=4)
    p_e.add_argument("--halt-thr", type=float, default=0.98)
    p_e.add_argument("--omega", type=float, default=0.15)
    p_e.add_argument("--skip-thr", type=float, default=0.85)
    p_e.add_argument("--skip-thr-think", type=float, default=0.995)
    p_e.add_argument("--no-depth-head", action="store_true", help="force deterministic depth_back=0 (latest thought unit)")
    p_e.add_argument("--seed", type=int, default=0)
    p_e.add_argument("--out", required=True)
    p_e.add_argument("--device", default="cuda")

    a = ap.parse_args()
    if a.cmd == "harvest":
        cmd_harvest(a)
    elif a.cmd == "harvest-anchors":
        cmd_harvest_anchors(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "eval":
        cmd_eval(a)


if __name__ == "__main__":
    main()
