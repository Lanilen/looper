"""Build a strictly benchmark-disjoint, machine-verifiable prompt pool for Qwen3.5-9B self-distillation.

Loads ALL 10 evaluation benchmarks (+ BBH) into an in-memory exact + 13-word shingle deduplication index,
including the quarantined GPQA Diamond file (hashed in memory ONLY — never printed, logged, or serialized).

Outputs:
  - <out>              JSONL of ~6,000 deduped, verifiable prompts (math + code + science MCQ)
  - <out>.audit.json   Contamination & composition audit report (counts & hashes only, zero GPQA text)

Usage:
  python -m looper.prep9b --out /mnt/md0/looper-train/pool9b.jsonl [--seed 42]
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict

import pyarrow.parquet as pq


WORD_RE = re.compile(r"[a-z0-9]+")
SHINGLE_K = 13


def norm_words(text: str) -> list[str]:
    if not text:
        return []
    return WORD_RE.findall(text.lower())


def exact_hash(words: list[str]) -> str:
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


def shingle_hashes(words: list[str], k: int = SHINGLE_K) -> list[bytes]:
    if len(words) < k:
        return []
    out = []
    for i in range(len(words) - k + 1):
        s = " ".join(words[i:i + k]).encode("utf-8")
        out.append(hashlib.blake2b(s, digest_size=8).digest())
    return out


class DedupIndex:
    """In-memory exact + 13-word shingle index for benchmark decontamination.
    Stores ONLY cryptographic hashes and benchmark names (never raw text)."""

    def __init__(self, k: int = SHINGLE_K):
        self.k = k
        self.exact: dict[str, str] = {}
        self.shingles: dict[bytes, str] = {}
        self.eval_counts: Counter = Counter()
        self.entry_points: dict[str, str] = {}

    def add_text(self, bench: str, text: str) -> None:
        w = norm_words(text)
        if len(w) >= 5:
            h = exact_hash(w)
            self.exact.setdefault(h, bench)
        for sh in shingle_hashes(w, self.k):
            self.shingles.setdefault(sh, bench)

    def add_entry_point(self, bench: str, ep: str) -> None:
        ep = (ep or "").strip().lower()
        # Only track distinctive function names to avoid false positives on generic names
        if len(ep) >= 8 and ep not in {"solution", "calculate", "compute", "evaluate", "process_data"}:
            self.entry_points.setdefault(ep, bench)

    def match(self, text: str, check_entry_point: bool = False) -> tuple[str | None, str | None]:
        """Returns (reason, matched_bench) or (None, None) if clean."""
        w = norm_words(text)
        if len(w) >= 5:
            h = exact_hash(w)
            if h in self.exact:
                return "exact", self.exact[h]
        for sh in shingle_hashes(w, self.k):
            if sh in self.shingles:
                return f"shingle{self.k}", self.shingles[sh]
        if check_entry_point and self.entry_points:
            for m in re.finditer(r"(?:def\s+|`)([a-zA-Z_][a-zA-Z0-9_]{7,})\b", text):
                ep = m.group(1).lower()
                if ep in self.entry_points:
                    return "entry_point", self.entry_points[ep]
        return None, None


def build_eval_index(eval_root: str, gpqa_path: str | None) -> DedupIndex:
    idx = DedupIndex()

    def reg(bench: str, texts: list[str]):
        idx.eval_counts[bench] += 1
        for t in texts:
            if t:
                idx.add_text(bench, str(t))

    # 1. AIME 2024
    for p in sorted(glob.glob(f"{eval_root}/aime_2024/data/*.parquet")):
        for r in pq.read_table(p).to_pylist():
            reg("aime_2024", [r.get("problem")])

    # 2. AIME 2025
    for p in sorted(glob.glob(f"{eval_root}/aime_2025/data/*.parquet")):
        for r in pq.read_table(p).to_pylist():
            reg("aime_2025", [r.get("problem")])

    # 3. MATH-500
    m500 = f"{eval_root}/math500/test.jsonl"
    if os.path.exists(m500):
        with open(m500) as f:
            for line in f:
                r = json.loads(line)
                reg("math500", [r.get("problem")])

    # 4. GSM8K test
    for p in sorted(glob.glob(f"{eval_root}/gsm8k/main/test-*.parquet")):
        for r in pq.read_table(p).to_pylist():
            reg("gsm8k_test", [r.get("question")])

    # 5. LiveCodeBench v6
    lcb = f"{eval_root}/lcb/test6.jsonl"
    if os.path.exists(lcb):
        with open(lcb) as f:
            for line in f:
                r = json.loads(line)
                reg("lcb_v6", [r.get("question_content"), r.get("question_title")])

    # 6. HumanEval+
    for p in sorted(glob.glob(f"{eval_root}/humanevalplus/data/*.parquet")):
        for r in pq.read_table(p).to_pylist():
            reg("humanevalplus", [r.get("prompt")])
            idx.add_entry_point("humanevalplus", r.get("entry_point", ""))

    # 7. MBPP+
    for p in sorted(glob.glob(f"{eval_root}/mbppplus/data/*.parquet")):
        for r in pq.read_table(p).to_pylist():
            reg("mbppplus", [r.get("prompt"), r.get("code")])
            m = re.search(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", r.get("code") or "")
            if m:
                idx.add_entry_point("mbppplus", m.group(1))

    # 8. HumanEvalPack (HumanEvalFix Python)
    for p in sorted(glob.glob(f"{eval_root}/humanevalpack/python/*.parquet")):
        for r in pq.read_table(p).to_pylist():
            reg("humanevalpack", [r.get("prompt"), r.get("docstring"), r.get("instruction")])
            idx.add_entry_point("humanevalpack", r.get("entry_point", ""))

    # 9. MMLU-Pro (both test and validation)
    for p in sorted(glob.glob(f"{eval_root}/mmlu_pro/data/*.parquet")):
        for r in pq.read_table(p).to_pylist():
            reg("mmlu_pro", [r.get("question")])

    # 10. BBH
    for p in sorted(glob.glob(f"{eval_root}/bbh/*/*.parquet")):
        for r in pq.read_table(p).to_pylist():
            reg("bbh", [r.get("input")])

    # 11. Quarantined GPQA Diamond (in-memory hash ONLY — NEVER print/log/serialize text!)
    if gpqa_path and os.path.exists(gpqa_path):
        with open(gpqa_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                reg("gpqa_diamond", [r.get("Question"), r.get("Pre-Revision Question")])

    return idx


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
                return text[j + 1:k].strip()
        k += 1
    return None


def is_mostly_english(text: str) -> bool:
    if not text:
        return False
    # Reject CJK-heavy problems (NuminaMath has Chinese contest items)
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return cjk <= 3


def stratified_sample(by_group: dict[str, list[dict]], target: int, rng: random.Random,
                      weights: dict[str, float] | None = None) -> list[dict]:
    groups = [g for g, items in by_group.items() if items]
    if not groups:
        return []
    for g in groups:
        rng.shuffle(by_group[g])
    if weights is None:
        weights = {g: 1.0 for g in groups}
    wsum = sum(weights.get(g, 1.0) for g in groups)
    picked = []
    rem_pools = {}
    for g in groups:
        want = min(len(by_group[g]), round(target * weights.get(g, 1.0) / wsum))
        picked.extend(by_group[g][:want])
        rem_pools[g] = by_group[g][want:]
    # Top up or trim to exact target
    if len(picked) < target:
        leftover = []
        for g in groups:
            leftover.extend(rem_pools[g])
        rng.shuffle(leftover)
        picked.extend(leftover[:target - len(picked)])
    elif len(picked) > target:
        rng.shuffle(picked)
        picked = picked[:target]
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default="/mnt/md0/evals")
    ap.add_argument("--gpqa", default="/mnt/md0/evals-quarantine/gpqa/gpqa_diamond.csv")
    ap.add_argument("--train-root", default="/mnt/md0/looper-train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-hendrycks", type=int, default=1500)
    ap.add_argument("--n-numina", type=int, default=1000)
    ap.add_argument("--n-gsm8k", type=int, default=500)
    ap.add_argument("--n-acecode", type=int, default=1200)
    ap.add_argument("--n-taco", type=int, default=1200)
    ap.add_argument("--n-arc", type=int, default=600)
    a = ap.parse_args()

    t0 = time.time()
    rng = random.Random(a.seed)

    print("Indexing all evaluation benchmarks (GPQA hashed in-memory only)...", flush=True)
    eval_idx = build_eval_index(a.eval_root, a.gpqa)
    print(f"Indexed evals in {time.time() - t0:.1f}s: {dict(eval_idx.eval_counts)}", flush=True)
    print(f"  exact_hashes={len(eval_idx.exact)}, shingle{SHINGLE_K}={len(eval_idx.shingles)}, "
          f"entry_points={len(eval_idx.entry_points)}", flush=True)

    # Track internal dedup across selected training items
    seen_exact: set[str] = set()
    seen_shingles: set[bytes] = set()
    drops = defaultdict(Counter)
    kept_counts = Counter()

    def try_accept(source_name: str, text: str, check_ep: bool = False) -> bool:
        reason, bench = eval_idx.match(text, check_entry_point=check_ep)
        if reason is not None:
            drops[source_name][f"eval:{bench}:{reason}"] += 1
            return False
        w = norm_words(text)
        if len(w) < 6:
            drops[source_name]["too_short"] += 1
            return False
        eh = exact_hash(w)
        if eh in seen_exact:
            drops[source_name]["internal:exact"] += 1
            return False
        shs = shingle_hashes(w)
        for sh in shs:
            if sh in seen_shingles:
                drops[source_name][f"internal:shingle{SHINGLE_K}"] += 1
                return False
        seen_exact.add(eh)
        for sh in shs:
            seen_shingles.add(sh)
        return True

    pool: list[dict] = []

    # --- 1. hendrycks_math train ---
    print("Loading hendrycks_math train...", flush=True)
    hm_by_key = defaultdict(list)
    for p in sorted(glob.glob(f"{a.eval_root}/hendrycks_math/*/train-*.parquet")):
        subj = os.path.basename(os.path.dirname(p))
        for i, r in enumerate(pq.read_table(p).to_pylist()):
            lvl = r.get("level", "")
            if lvl == "Level 1":
                continue
            ans = extract_boxed(r.get("solution", ""))
            prob = (r.get("problem") or "").strip()
            if not ans or not prob or len(ans) > 80:
                continue
            hm_by_key[f"{subj}:{lvl}"].append({
                "id": f"hmath-{subj}-{i}",
                "domain": "math",
                "source": "hendrycks_math",
                "subtype": subj,
                "difficulty": lvl,
                "prompt": prob,
                "answer": ans,
                "verify": "math_boxed",
            })
    # Weight L3-5 higher than L2
    hm_w = {k: (0.45 if k.endswith("Level 2") else 1.0) for k in hm_by_key}
    hm_cands = stratified_sample(hm_by_key, int(a.n_hendrycks * 1.25), rng, hm_w)
    hm_kept = []
    for c in hm_cands:
        if len(hm_kept) >= a.n_hendrycks:
            break
        if try_accept("hendrycks_math", c["prompt"]):
            hm_kept.append(c)
    pool.extend(hm_kept)
    kept_counts["hendrycks_math"] = len(hm_kept)
    print(f"  hendrycks_math kept {len(hm_kept)} (drops={dict(drops['hendrycks_math'])})", flush=True)

    # --- 2. NuminaMath-1.5 (strictly excluding amc_aime, metamath, synthetic_math, cn_k12, proofs) ---
    print("Loading NuminaMath-1.5...", flush=True)
    allowed_numina = {"olympiads", "cn_contest", "aops_forum", "number_theory", "inequalities", "orca_math"}
    numina_w = {
        "olympiads": 1.4, "aops_forum": 1.2, "cn_contest": 1.0,
        "number_theory": 1.0, "inequalities": 0.8, "orca_math": 0.6,
    }
    num_by_src = defaultdict(list)
    # Reservoir-cap each source so we stay fast and memory-light
    cap_per_src = 4000
    seen_per_src = Counter()
    for p in sorted(glob.glob(f"{a.train_root}/numina_math_15/data/*.parquet")):
        tb = pq.read_table(p, columns=["problem", "answer", "source", "question_type", "problem_is_valid"])
        for i in range(tb.num_rows):
            src = tb["source"][i].as_py()
            if src not in allowed_numina:
                continue
            if tb["problem_is_valid"][i].as_py() != "Yes":
                continue
            if tb["question_type"][i].as_py() != "math-word-problem":
                continue
            ans = (tb["answer"][i].as_py() or "").strip()
            prob = (tb["problem"][i].as_py() or "").strip()
            if not ans or not prob or len(ans) > 64 or len(prob) < 30 or len(prob) > 2500:
                continue
            al = ans.lower()
            if al in {"proof", "notfound", "none", "n/a", "nan"} or "proof" in al:
                continue
            if not is_mostly_english(prob) or not is_mostly_english(ans):
                continue
            seen_per_src[src] += 1
            item = {
                "id": f"numina-{src}-{seen_per_src[src]}",
                "domain": "math",
                "source": f"numina:{src}",
                "subtype": src,
                "difficulty": "contest",
                "prompt": prob,
                "answer": ans,
                "verify": "math_boxed",
            }
            buf = num_by_src[src]
            if len(buf) < cap_per_src:
                buf.append(item)
            else:
                j = rng.randrange(seen_per_src[src])
                if j < cap_per_src:
                    buf[j] = item
    num_cands = stratified_sample(num_by_src, int(a.n_numina * 1.4), rng, numina_w)
    num_kept = []
    for c in num_cands:
        if len(num_kept) >= a.n_numina:
            break
        if try_accept("numina_math_15", c["prompt"]):
            num_kept.append(c)
    pool.extend(num_kept)
    kept_counts["numina_math_15"] = len(num_kept)
    print(f"  numina_math_15 kept {len(num_kept)} (drops={dict(drops['numina_math_15'])})", flush=True)

    # --- 3. GSM8K train ---
    print("Loading GSM8K train...", flush=True)
    gsm_cands = []
    for p in sorted(glob.glob(f"{a.eval_root}/gsm8k/main/train-*.parquet")):
        for i, r in enumerate(pq.read_table(p).to_pylist()):
            q = (r.get("question") or "").strip()
            ans_raw = r.get("answer") or ""
            m = re.search(r"####\s*(.+)$", ans_raw.strip())
            if not q or not m:
                continue
            ans = m.group(1).strip().replace(",", "")
            gsm_cands.append({
                "id": f"gsm8k-tr-{i}",
                "domain": "math",
                "source": "gsm8k_train",
                "subtype": "word_problem",
                "difficulty": "easy",
                "prompt": q,
                "answer": ans,
                "verify": "math_boxed",
            })
    rng.shuffle(gsm_cands)
    gsm_kept = []
    for c in gsm_cands:
        if len(gsm_kept) >= a.n_gsm8k:
            break
        if try_accept("gsm8k_train", c["prompt"]):
            gsm_kept.append(c)
    pool.extend(gsm_kept)
    kept_counts["gsm8k_train"] = len(gsm_kept)
    print(f"  gsm8k_train kept {len(gsm_kept)} (drops={dict(drops['gsm8k_train'])})", flush=True)

    # --- 4. AceCode-87K ---
    print("Loading AceCode-87K...", flush=True)
    ace_by_src = defaultdict(list)
    ace_seen = Counter()
    for p in sorted(glob.glob(f"{a.train_root}/acecode_87k/data/*.parquet")):
        tb = pq.read_table(p, columns=["id", "source", "question", "test_cases"])
        for i in range(tb.num_rows):
            q = (tb["question"][i].as_py() or "").strip()
            tcs = tb["test_cases"][i].as_py() or []
            src = tb["source"][i].as_py() or "unknown"
            rid = tb["id"][i].as_py() or f"{src}_{i}"
            if len(tcs) < 4 or len(q) < 60 or len(q) > 3000 or not is_mostly_english(q):
                continue
            # Keep up to 16 assert tests; skip anything referencing external files or network
            clean_tcs = [t.strip() for t in tcs if isinstance(t, str) and t.strip().startswith("assert ")]
            if len(clean_tcs) < 4:
                continue
            if any(bad in "\n".join(clean_tcs) for bad in ("open(", "http://", "https://", "os.system", "subprocess")):
                continue
            ace_seen[src] += 1
            item = {
                "id": f"ace-{rid}",
                "domain": "code",
                "source": f"acecode:{src}",
                "subtype": src,
                "difficulty": "medium",
                "prompt": q,
                "test_cases": clean_tcs[:16],
                "verify": "python_assert",
            }
            buf = ace_by_src[src]
            if len(buf) < 4000:
                buf.append(item)
            else:
                j = rng.randrange(ace_seen[src])
                if j < 4000:
                    buf[j] = item
    ace_cands = stratified_sample(ace_by_src, int(a.n_acecode * 1.6), rng)
    ace_kept = []
    for c in ace_cands:
        if len(ace_kept) >= a.n_acecode:
            break
        if try_accept("acecode_87k", c["prompt"], check_ep=True):
            ace_kept.append(c)
    pool.extend(ace_kept)
    kept_counts["acecode_87k"] = len(ace_kept)
    print(f"  acecode_87k kept {len(ace_kept)} (drops={dict(drops['acecode_87k'])})", flush=True)

    # --- 5. TACO-verified (strictly pre-2024, zero images, valid unit tests) ---
    print("Loading TACO-verified...", flush=True)
    with open(f"{a.train_root}/taco_verified/taco_verified.json") as f:
        taco_rows = json.load(f)
    taco_by_diff = defaultdict(list)
    for r in taco_rows:
        dt = str(r.get("date") or "").strip()
        if dt and dt >= "2024-01-01":
            drops["taco_verified"]["date>=2024"] += 1
            continue
        pic = r.get("picture_num")
        if pic and str(pic) not in ("0", "None", ""):
            drops["taco_verified"]["has_picture"] += 1
            continue
        q = (r.get("question") or "").strip()
        if len(q) < 80 or len(q) > 5000 or not is_mostly_english(q):
            continue
        io_raw = r.get("input_output")
        try:
            io = json.loads(io_raw) if isinstance(io_raw, str) else io_raw
        except Exception:
            continue
        if not isinstance(io, dict):
            continue
        ins, outs = io.get("inputs") or [], io.get("outputs") or []
        if len(ins) < 3 or len(ins) != len(outs):
            continue
        fn_name = io.get("fn_name") or None
        # Cap to 16 tests & keep payload size bounded (<= 100 KB total per item)
        tests = []
        tot_bytes = 0
        for ti, to in zip(ins[:16], outs[:16]):
            si = ti if isinstance(ti, str) else json.dumps(ti)
            so = to if isinstance(to, str) else json.dumps(to)
            if len(si) + len(so) > 20000:
                continue
            tot_bytes += len(si) + len(so)
            if tot_bytes > 100000:
                break
            tests.append({"input": ti, "output": to})
        if len(tests) < 3:
            continue
        diff = r.get("difficulty") or "UNKNOWN_DIFFICULTY"
        taco_by_diff[diff].append({
            "id": f"taco-{r.get('id')}",
            "domain": "code",
            "source": f"taco:{r.get('source') or 'unknown'}",
            "subtype": "functional" if fn_name else "stdin",
            "difficulty": diff,
            "date": dt or None,
            "prompt": q,
            "starter_code": (r.get("starter_code") or "").strip(),
            "fn_name": fn_name,
            "tests": tests,
            "verify": "taco_io",
        })
    taco_w = {
        "EASY": 1.0, "MEDIUM": 1.2, "MEDIUM_HARD": 1.2,
        "HARD": 0.9, "VERY_HARD": 0.4, "UNKNOWN_DIFFICULTY": 0.5,
    }
    taco_cands = stratified_sample(taco_by_diff, int(a.n_taco * 1.4), rng, taco_w)
    taco_kept = []
    for c in taco_cands:
        if len(taco_kept) >= a.n_taco:
            break
        if try_accept("taco_verified", c["prompt"], check_ep=True):
            taco_kept.append(c)
    pool.extend(taco_kept)
    kept_counts["taco_verified"] = len(taco_kept)
    print(f"  taco_verified kept {len(taco_kept)} (drops={dict(drops['taco_verified'])})", flush=True)

    # --- 6. AI2-ARC train ---
    print("Loading AI2-ARC train...", flush=True)
    arc_by_split = defaultdict(list)
    for split_name in ("ARC-Challenge", "ARC-Easy"):
        for p in sorted(glob.glob(f"{a.train_root}/ai2_arc/{split_name}/train-*.parquet")):
            for r in pq.read_table(p).to_pylist():
                q = (r.get("question") or "").strip()
                ch = r.get("choices") or {}
                labels = ch.get("label") or []
                texts = ch.get("text") or []
                ak = (r.get("answerKey") or "").strip()
                if not q or not labels or len(labels) != len(texts) or ak not in labels:
                    continue
                # Normalize numeric labels (1,2,3,4) to letters (A,B,C,D)
                norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
                labels_n = [norm_map.get(str(l), str(l)) for l in labels]
                ak_n = norm_map.get(str(ak), str(ak))
                arc_by_split[split_name].append({
                    "id": f"arc-{split_name.lower()}-{r.get('id')}",
                    "domain": "science_mcq",
                    "source": f"ai2_arc:{split_name}",
                    "subtype": split_name,
                    "difficulty": "challenge" if split_name == "ARC-Challenge" else "easy",
                    "prompt": q,
                    "choices": [{"label": l, "text": t} for l, t in zip(labels_n, texts)],
                    "answer": ak_n,
                    "verify": "mcq_letter",
                })
    arc_w = {"ARC-Challenge": 5.0, "ARC-Easy": 1.0}
    arc_cands = stratified_sample(arc_by_split, int(a.n_arc * 1.4), rng, arc_w)
    arc_kept = []
    for c in arc_cands:
        if len(arc_kept) >= a.n_arc:
            break
        if try_accept("ai2_arc", c["prompt"]):
            arc_kept.append(c)
    pool.extend(arc_kept)
    kept_counts["ai2_arc"] = len(arc_kept)
    print(f"  ai2_arc kept {len(arc_kept)} (drops={dict(drops['ai2_arc'])})", flush=True)

    # Final post-check audit: verify ZERO surviving overlaps against eval_idx!
    surviving_overlaps = 0
    for item in pool:
        r, b = eval_idx.match(item["prompt"], check_entry_point=(item["domain"] == "code"))
        if r is not None:
            surviving_overlaps += 1
    assert surviving_overlaps == 0, f"FATAL: {surviving_overlaps} surviving eval overlaps!"

    rng.shuffle(pool)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for item in pool:
            f.write(json.dumps(item) + "\n")

    domain_counts = Counter(x["domain"] for x in pool)
    source_counts = Counter(x["source"] for x in pool)
    audit = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": a.seed,
        "shingle_k": SHINGLE_K,
        "total_prompts": len(pool),
        "surviving_eval_overlaps": surviving_overlaps,
        "eval_benchmarks_indexed": dict(eval_idx.eval_counts),
        "gpqa_quarantine_indexed": "gpqa_diamond" in eval_idx.eval_counts,
        "domains": dict(domain_counts),
        "kept_by_corpus": dict(kept_counts),
        "kept_by_source": dict(source_counts),
        "dropped_by_corpus": {k: dict(v) for k, v in drops.items()},
        "elapsed_s": round(time.time() - t0, 1),
    }
    audit_path = a.out + ".audit.json"
    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=2)

    print("\n=== POOL9B AUDIT SUMMARY ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)
    print(f"Wrote {len(pool)} prompts to {a.out} and audit to {audit_path}", flush=True)


if __name__ == "__main__":
    main()
