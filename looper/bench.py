"""Trusted benchmarks for the loop tests (12-02, after our own puzzles turned out to have shortcuts).

Sources (data in /mnt/md0/evals, see jobs/p_dl_bench.sh):
  gsm8k:train / gsm8k:test        GSM8K (thinking mode; the answer after ####)
  math:train                      MATH train, levels 1-3 (traces; MATH-500 is drawn from MATH test, no overlap)
  math500                         MATH-500, levels 1-3 by default (--levels)
  bbh_track                       BIG-Bench Hard tracking_shuffled_objects, 3 / 5 / 7 objects (multiple choice)
  rg:train / rg:test              Reasoning Gym, direct answers: chain_sum, string_manipulation, family_relationships
Each item: {"source", "task", "prompt", "answer", "level"}; check(item, text) says if a generated answer is right.
"""
import json, re
from fractions import Fraction

E = "/mnt/md0/evals"
BOXED = " Please reason step by step, and put your final answer within \\boxed{}."
MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus"]

# Reasoning Gym tasks for the direct-answer test, with a difficulty knob each, and the shortcut floors measured 12-02
# (500 test items): chain_sum's commonest answer 2%; string_manipulation "the input unchanged" 29%; family_relationships
# "the commonest answer for the name asked about" (its gender) 29%.
RG = {
    "chain_sum": (dict(min_terms=4, max_terms=10, min_digits=1, max_digits=2), "terms"),
    "string_manipulation": (dict(min_num_rules=3, max_num_rules=8, min_string_length=5, max_string_length=14), "rules"),
    "family_relationships": (dict(min_family_size=6, max_family_size=10), "family"),
}
# Reasoning Gym seeds item k from seed + k, so nearby seeds overlap (12-02: test 101/202/303 were all inside train):
# the splits and tasks sit 10M apart.
RG_SEED = {"train": 10_000_000, "val": 50_000_000, "test": 90_000_000}


def _parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def _rg_level(task, q):
    if task == "chain_sum":
        return len(re.findall(r"\d+", q.split(":")[-1]))
    if task == "string_manipulation":
        return len(re.findall(r"^\d+\. ", q, re.M))
    return q.count("married to")


def load(source, n=0, levels=(1, 2, 3)):
    items = []
    if source.startswith("gsm8k:"):
        for r in _parquet(f"{E}/gsm8k/main/{source.split(':')[1]}-00000-of-00001.parquet"):
            items.append({"source": "gsm8k", "task": "gsm8k", "prompt": r["question"] + BOXED,
                          "answer": r["answer"].split("####")[-1].strip().replace(",", ""), "level": 0})
    elif source == "math:train":
        for s in MATH_SUBJECTS:
            for r in _parquet(f"{E}/hendrycks_math/{s}/train-00000-of-00001.parquet"):
                lv = int(r["level"].split()[-1]) if r["level"].split()[-1].isdigit() else 9
                a = last_boxed(r["solution"])
                if lv in levels and a:
                    items.append({"source": "math", "task": s, "prompt": r["problem"] + BOXED, "answer": a, "level": lv})
    elif source == "math500":
        for l in open(f"{E}/math500/test.jsonl"):
            r = json.loads(l)
            if int(r["level"]) in levels:
                items.append({"source": "math", "task": r["subject"], "prompt": r["problem"] + BOXED,
                              "answer": r["answer"], "level": int(r["level"])})
    elif source == "bbh_track":
        for k, name in ((3, "three"), (5, "five"), (7, "seven")):
            for r in _parquet(f"{E}/bbh/tracking_shuffled_objects_{name}_objects/test-00000-of-00001.parquet"):
                items.append({"source": "bbh", "task": f"track{k}", "level": k, "answer": r["target"],
                              "prompt": r["input"] + "\nAnswer with the option's letter in parentheses, e.g. (A)."})
    elif source.startswith("rg_chain:"):
        import reasoning_gym as rg
        split = source.split(":")[1]
        per = n or 1000
        cfg, _ = RG["chain_sum"]
        for e in rg.create_dataset("chain_sum", size=per, seed=RG_SEED[split], **cfg):
            expr = e["question"].split(":", 1)[-1].strip()
            prompt = f"Compute this arithmetic expression. Answer with the number only.\n\n{expr}"
            items.append({"source": "rg", "task": "chain_sum", "prompt": prompt, "answer": str(e["answer"]),
                          "level": _rg_level("chain_sum", e["question"])})
        return items
    elif source.startswith("v2:"):
        from looper import tasks as T_
        split = source.split(":")[1]
        per = n or 1000
        return [{**it, "source": "rg"} for it in T_.build_v2(per, T_.SPLITS[split], steps=(3, 8))]
    elif source.startswith("v3:"):
        from looper import tasks as T_
        split = source.split(":")[1]
        per = n or 1000
        return [{**it, "source": "rg"} for it in T_.build_v3(per, T_.SPLITS[split], steps=(4, 9))]
    elif source.startswith("rg:"):
        import reasoning_gym as rg
        split = source.split(":")[1]
        per = n or 1000
        for i, (task, (cfg, _)) in enumerate(RG.items()):
            for e in rg.create_dataset(task, size=per, seed=RG_SEED[split] + 10_000_000 * i // 3, **cfg):
                items.append({"source": "rg", "task": task, "prompt": e["question"], "answer": str(e["answer"]),
                              "level": _rg_level(task, e["question"])})
        return items
    else:
        raise ValueError(source)
    if n:
        import random
        random.Random(0).shuffle(items)
        items = items[:n]
    return items


def _num(s):
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def answer_text(text):
    """What follows the thinking (the whole text if the thinking never closed), without the end token."""
    return text.split("</think>")[-1].replace("<|im_end|>", "").strip()


def check(item, text):
    a = answer_text(text)
    src = item["source"]
    if src == "gsm8k":
        got = last_boxed(a)
        if got is None:
            nums = re.findall(r"-?[\d,]*\.?\d+", a)
            got = nums[-1] if nums else None
        return got is not None and _num(got) is not None and _num(got) == _num(item["answer"])
    if src == "math":
        from math_verify import parse, verify
        got = last_boxed(a)
        if got is None:
            return False
        try:
            return bool(verify(parse("$" + item["answer"] + "$"), parse("$" + got + "$")))
        except Exception:
            return got.strip() == item["answer"].strip()
    if src == "bbh":
        m = re.findall(r"\(([A-G])\)", a)
        return bool(m) and f"({m[-1]})" == item["answer"]
    if src == "rg":
        return a.strip().lower().rstrip(".") == item["answer"].strip().lower()
    raise ValueError(src)
