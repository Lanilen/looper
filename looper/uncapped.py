"""Accuracy on the items no run cut at the cap, from evalgen tables (per-item rows, looper 64e121c+).

  python -m looper.uncapped TABLE.json [TABLE2.json ...]

Rows of every variant in the given tables are aligned by position (same items, same order). An item counts only if
every variant finished it (stop); each variant's accuracy on that common subset is printed, by task, next to its
accuracy on all items and on its own uncapped items.
"""
import json, sys


def main():
    runs = {}
    for fn in sys.argv[1:]:
        for name, r in json.load(open(fn)).items():
            if isinstance(r, dict) and "rows" in r:
                runs[f"{name}" if len(sys.argv) == 2 else f"{fn.rsplit('/', 1)[-1]}:{name}"] = r["rows"]
    n = min(len(v) for v in runs.values())
    common = [i for i in range(n) if all(rows[i]["finish"] == "stop" for rows in runs.values())]
    print(f"{n} items, {len(common)} finished in every one of {len(runs)} runs")
    tasks = sorted({runs[next(iter(runs))][i]["task"] for i in common})
    print(f"  {'run':14s} {'common':>8s} {'all':>7s} {'own':>13s}  " + " ".join(f"{t:>8s}" for t in tasks))
    for name, rows in runs.items():
        right = lambda i: rows[i]["ok"] if "ok" in rows[i] else (rows[i]["finish"] == "stop" and rows[i]["got"] == rows[i]["answer"])
        c = sum(right(i) for i in common)
        own = [i for i in range(n) if rows[i]["finish"] == "stop"]
        per = []
        for t in tasks:
            idx = [i for i in common if rows[i]["task"] == t]
            per.append(f"{100 * sum(right(i) for i in idx) / max(1, len(idx)):5.1f}/{len(idx)}")
        print(f"  {name:14s} {100 * c / max(1, len(common)):7.1f}% {100 * sum(right(i) for i in range(n)) / n:6.1f}% "
              f"{100 * sum(right(i) for i in own) / max(1, len(own)):6.1f}% of {len(own):3d}  " + " ".join(f"{p:>8s}" for p in per))


if __name__ == "__main__":
    main()
