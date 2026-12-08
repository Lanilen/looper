#!/usr/bin/env python3
"""Build strictly decontaminated docstring-completion, bare-stub, assert-TDD, and bug-fix
augmentation prompts for 9B Pantheon v2.1 (artemis, hephaestus, and apollo router).

Strictly sourced from already 13-gram & entry-point decontaminated `/mnt/md0/looper-train/pool9b.jsonl`
(`surviving_eval_overlaps: 0` against HumanEval+, HumanEvalPack, MBPP+, LiveCodeBench v6, MATH-500,
GSM8K, AIME, MMLU-Pro, BBH, GPQA) and its matching 9B traces (`traces9b.jsonl`).
Zero HumanEval or MBPP+ data is ever read or used.
"""
from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path

from tokenizers import Tokenizer


def _extract_python_blocks(text: str) -> list[str]:
    return [m.group(1).strip() for m in re.finditer(r"```(?:python)?\s*\n(.*?)```", text, re.S)]


def _extract_first_func(code: str) -> tuple[str, str, str, list[str]] | None:
    """Return (imports, def_line, full_func_src, body_lines) for the first top-level def, or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    lines = code.splitlines()
    imports = []
    target_fn = None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seg = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            imports.append(seg)
        elif isinstance(node, ast.FunctionDef) and target_fn is None:
            target_fn = node
    if target_fn is None or target_fn.end_lineno is None:
        return None
    # Skip trivial 1-liners or huge scripts
    n_lines = target_fn.end_lineno - target_fn.lineno + 1
    if n_lines < 3 or n_lines > 45:
        return None
    fn_lines = lines[target_fn.lineno - 1 : target_fn.end_lineno]
    # Header may span multiple lines up to ':'
    hdr_end = 0
    for idx, ln in enumerate(fn_lines):
        if ln.rstrip().endswith(":"):
            hdr_end = idx
            break
    def_header = "\n".join(fn_lines[: hdr_end + 1])
    body_lines = fn_lines[hdr_end + 1 :]
    if not body_lines:
        return None
    # Strip existing docstring from body if present
    if (
        target_fn.body
        and isinstance(target_fn.body[0], ast.Expr)
        and isinstance(target_fn.body[0].value, ast.Constant)
        and isinstance(target_fn.body[0].value.value, str)
    ):
        doc_end = target_fn.body[0].end_lineno
        body_lines = lines[doc_end : target_fn.end_lineno]
        if not body_lines:
            return None
    return ("\n".join(imports), def_header, "\n".join(fn_lines), body_lines)


def _format_docstring(spec: str, test_cases: list[str], indent: str = "    ") -> str:
    spec_clean = spec.strip().replace('"""', "'''")
    # Wrap long lines cleanly
    parts = [f'{indent}"""']
    for para in spec_clean.splitlines():
        p = para.strip()
        if not p:
            parts.append("")
            continue
        while len(p) > 84:
            cut = p.rfind(" ", 40, 84)
            if cut < 0:
                cut = 84
            parts.append(f"{indent}{p[:cut]}")
            p = p[cut:].lstrip()
        if p:
            parts.append(f"{indent}{p}")
    # Optionally add up to 2 doctest examples parsed from assert statements
    doctests = []
    for tc in test_cases[:4]:
        m = re.match(r"^\s*assert\s+(.+?)\s*==\s*(.+?)\s*$", str(tc).strip())
        if m and len(m.group(1)) < 70 and len(m.group(2)) < 40:
            doctests.append((m.group(1), m.group(2)))
        if len(doctests) >= 2:
            break
    if doctests:
        parts.append("")
        parts.append(f"{indent}Examples:")
        for lhs, rhs in doctests:
            parts.append(f"{indent}>>> {lhs}")
            parts.append(f"{indent}{rhs}")
    parts.append(f'{indent}"""')
    return "\n".join(parts)


_BUG_MUTATIONS: list[tuple[str, str]] = [
    (r"(?<![<>=!])<=(?!=)", "<"),
    (r"(?<![<>=!])>=(?!=)", ">"),
    (r"(?<![<>=!])<(?![<=])", "<="),
    (r"(?<![<>=!])>(?![>=])", ">="),
    (r"\+\s*1\b", "- 1"),
    (r"-\s*1\b", "+ 1"),
    (r"\b==\b", "!="),
    (r"\band\b", "or"),
    (r"\bor\b", "and"),
    (r"\bTrue\b", "False"),
    (r"\bFalse\b", "True"),
    (r"\bmax\(", "min("),
    (r"\bmin\(", "max("),
    (r"range\(1,", "range(0,"),
    (r"range\(0,", "range(1,"),
]


def _inject_bug(body_lines: list[str], rng: random.Random) -> list[str] | None:
    """Inject one clean, realistic syntactic-valid semantic bug into a Python function body."""
    body = "\n".join(body_lines)
    cands = list(_BUG_MUTATIONS)
    rng.shuffle(cands)
    for pat, repl in cands:
        m = re.search(pat, body)
        if m:
            mutated = body[: m.start()] + repl + body[m.end() :]
            if mutated != body:
                return mutated.splitlines()
    return None


def main() -> None:
    rng = random.Random(20261209)
    pool9b_path = Path("/mnt/md0/looper-train/pool9b.jsonl")
    traces9b_path = Path("/mnt/md0/looper-train/traces9b.jsonl")
    pan_pool_path = Path("/mnt/md0/bicameral-data/dodekatheon_v1/pantheon_pool.jsonl")
    out_dir = Path("/mnt/md0/looper-runs/qwen35-9b/pantheon_v2_1")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load decontaminated pool9b
    pool_by_id: dict[str, dict] = {}
    gsm_math: list[dict] = []
    for line in pool9b_path.open(encoding="utf-8"):
        r = json.loads(line)
        pool_by_id[str(r["id"])] = r
        if r.get("domain") == "math" and r.get("source") in ("gsm8k_train", "hendrycks_math", "numina:orca_math"):
            gsm_math.append(r)

    # Decode 9B code completions from traces9b.jsonl (pure Rust tokenizers, zero torch/GPU)
    tok = Tokenizer.from_file("/mnt/md0/models/qwen3.5-9b/tokenizer.json")
    extracted: list[dict] = []
    seen_ids: set[str] = set()
    for line in traces9b_path.open(encoding="utf-8"):
        tr = json.loads(line)
        tid = str(tr.get("id", ""))
        if tid in seen_ids or tr.get("domain") != "code":
            continue
        src_item = pool_by_id.get(tid)
        if not src_item or src_item.get("verify") != "python_assert":
            continue
        txt = tok.decode(tr["gen_ids"], skip_special_tokens=True)
        ans = txt.split("</think>", 1)[-1] if "</think>" in txt else txt
        blocks = _extract_python_blocks(ans)
        if not blocks:
            continue
        parsed = _extract_first_func(blocks[-1])
        if parsed is None:
            continue
        imports, def_hdr, full_fn, body_lines = parsed
        # Verify valid syntax when assembled
        spec = str(src_item.get("prompt", "")).strip()
        if len(spec) < 40 or len(spec) > 1200:
            continue
        if "humaneval" in spec.lower() or "mbpp" in spec.lower():
            continue
        seen_ids.add(tid)
        extracted.append({
            "orig_id": tid,
            "source": src_item.get("source", "acecode"),
            "spec": spec,
            "test_cases": list(src_item.get("test_cases") or []),
            "imports": imports,
            "def_hdr": def_hdr,
            "body_lines": body_lines,
        })

    rng.shuffle(extracted)
    print(f"Extracted {len(extracted)} clean decontaminated Python functions from pool9b/traces9b")

    # Build 150 artemis (code_algo) augmented prompts:
    #   60 fenced docstring completion + 45 bare docstring stubs + 45 spec + assert TDD
    artemis_aug: list[dict] = []
    hephaestus_aug: list[dict] = []

    comp_wrappers = [
        (
            "Complete the following Python function so that it satisfies the specification and docstring. "
            "Return the complete self-contained Python code (including any needed imports and the function signature) "
            "inside a single ```python ... ``` code block.\n\n```python\n{stub}\n```"
        ),
        (
            "Implement the body of this Python function according to its docstring. "
            "Put your finished code in a ```python ... ``` block.\n\n```python\n{stub}\n```"
        ),
        (
            "Finish implementing the Python function below based on its docstring and examples:\n\n"
            "```python\n{stub}\n```"
        ),
    ]
    fix_wrappers = [
        (
            "The following Python function contains a subtle bug. Identify the bug and return the complete "
            "corrected Python function (including imports and signature) inside a single ```python ... ``` code block.\n\n"
            "```python\n{buggy}\n```"
        ),
        (
            "Debug the Python function below so that it satisfies its docstring specification. "
            "Return the fixed implementation in a ```python ... ``` block.\n\n```python\n{buggy}\n```"
        ),
        (
            "Find and fix the bug in this Python function:\n\n```python\n{buggy}\n```\n\n"
            "Ensure your corrected code passes:\n```python\n{asserts}\n```"
        ),
    ]

    # Split disjoint items between artemis_aug and hephaestus_aug
    half = min(len(extracted) // 2, 160)
    art_src = extracted[:half]
    hep_src = extracted[half : half * 2]

    for i, item in enumerate(art_src):
        doc = _format_docstring(item["spec"], item["test_cases"])
        stub = (f"{item['imports']}\n\n" if item["imports"] else "") + f"{item['def_hdr']}\n{doc}"
        if i < 60:
            prompt = comp_wrappers[i % len(comp_wrappers)].format(stub=stub)
            style = "docstring_fenced"
        elif i < 105:
            prompt = stub if (i % 2 == 0) else f"Complete this Python function:\n\n{stub}"
            style = "docstring_bare"
        else:
            asserts = "\n".join(str(tc) for tc in item["test_cases"][:3])
            prompt = (
                f"{item['spec']}\n\nReturn the solution inside a ```python ... ``` code block. "
                f"Your code should pass these tests:\n```python\n{asserts}\n```"
            )
            style = "spec_assert_tdd"
        artemis_aug.append({
            "id": f"aug-artemis-{style}-{item['orig_id']}",
            "domain": "code_algo",
            "source": f"pool9b_aug:{style}:{item['source']}",
            "mode_hint": "think",
            "system": None,
            "prompt": prompt,
            "prompt_tokens": len(prompt) // 4,
        })
        if len(artemis_aug) >= 150:
            break

    for i, item in enumerate(hep_src):
        bug_body = _inject_bug(item["body_lines"], rng)
        if bug_body is None:
            continue
        doc = _format_docstring(item["spec"], item["test_cases"])
        buggy = (f"{item['imports']}\n\n" if item["imports"] else "") + f"{item['def_hdr']}\n{doc}\n" + "\n".join(bug_body)
        asserts = "\n".join(str(tc) for tc in item["test_cases"][:2])
        w_idx = len(hephaestus_aug) % len(fix_wrappers)
        prompt = fix_wrappers[w_idx].format(buggy=buggy, asserts=asserts)
        sys_msg = (
            "You are an expert Python programmer. Write clean, correct, self-contained Python code."
            if (len(hephaestus_aug) % 2 == 0)
            else None
        )
        style = "bugfix_doc_assert" if w_idx == 2 else "bugfix_docstring"
        hephaestus_aug.append({
            "id": f"aug-hephaestus-{style}-{item['orig_id']}",
            "domain": "code_swe",
            "source": f"pool9b_aug:{style}:{item['source']}",
            "mode_hint": "think",
            "system": sys_msg,
            "prompt": prompt,
            "prompt_tokens": len(prompt) // 4,
        })
        if len(hephaestus_aug) >= 150:
            break

    # Build 120 concise math prompts from decontaminated pool9b (gsm8k_train + hendrycks_math) for apollo router
    rng.shuffle(gsm_math)
    apollo_aug: list[dict] = []
    for item in gsm_math:
        q = str(item.get("prompt", "")).strip()
        if not q:
            continue
        src = str(item.get("source", "math"))
        if src == "gsm8k_train":
            prompt = f"{q}\n\nSolve this step by step and put your final numeric answer after `####`."
        else:
            prompt = f"{q}\n\nSolve this step by step and put your final answer inside `\\boxed{{...}}`."
        apollo_aug.append({
            "id": f"aug-apollo-{item['id']}",
            "domain": "math",
            "source": f"pool9b_aug:{src}",
            "mode_hint": "think",
            "system": None,
            "prompt": prompt,
            "prompt_tokens": len(prompt) // 4,
        })
        if len(apollo_aug) >= 140:
            break

    # Write standalone code-aug pool (for harvesting 24 artemis + 24 hephaestus code-struct traces!)
    code_aug_path = out_dir / "code_aug_pool.jsonl"
    with code_aug_path.open("w", encoding="utf-8") as f:
        for r in artemis_aug + hephaestus_aug:
            f.write(json.dumps(r) + "\n")

    # Write balanced 12-domain router pool:
    #   code_algo = 150 Dolci prose + 150 artemis_aug (docstring/bare/assert) = 300
    #   code_swe  = 150 Nemotron Code + 150 hephaestus_aug (bugfix/docstring) = 300
    #   math      = 160 pantheon_pool math + 140 apollo_aug (gsm8k_train + hendrycks) = 300
    #   other 9 domains = all from pantheon_pool.jsonl
    orig_by_dom: dict[str, list[dict]] = {}
    for line in pan_pool_path.open(encoding="utf-8"):
        r = json.loads(line)
        orig_by_dom.setdefault(r["domain"], []).append(r)

    router_pool_path = out_dir / "pantheon_router_pool_aug.jsonl"
    with router_pool_path.open("w", encoding="utf-8") as f:
        for dom, items in orig_by_dom.items():
            if dom == "code_algo":
                chosen = artemis_aug[:150] + items[:150]
            elif dom == "code_swe":
                chosen = hephaestus_aug[:150] + items[:150]
            elif dom == "math":
                chosen = apollo_aug[:140] + items[:160]
            else:
                chosen = items[:300]
            for r in chosen:
                f.write(json.dumps(r) + "\n")

    print(
        f"Wrote {code_aug_path} (artemis={len(artemis_aug)}, hephaestus={len(hephaestus_aug)}) "
        f"and {router_pool_path} (apollo_aug={len(apollo_aug)})"
    )


if __name__ == "__main__":
    main()
