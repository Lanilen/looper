"""Synthetic multi-step tasks answered directly (no thinking): where extra latent depth should show first.

In the spirit of loopedqwen's data/latent_tasks.py (written fresh here): trace a short Python program, the length of a
shortest path in a small directed graph, a register machine's final value. `steps` sets the difficulty. Each item is
{"task", "prompt", "answer", "steps"}; seeds keep train / val / test apart.
"""
import random
from collections import deque

VARS = "abcdefgh"


def trace(rng, steps):
    vs = rng.sample(VARS, 3)
    env = {v: rng.randint(0, 9) for v in vs}
    lines = [f"{v} = {env[v]}" for v in vs]
    for _ in range(steps):
        x, y = rng.sample(vs, 2)
        op = rng.choice(["+=", "-=", "*=", "swap", "mod"])
        if op == "swap":
            lines.append(f"{x}, {y} = {y}, {x}")
            env[x], env[y] = env[y], env[x]
        elif op == "mod":
            k = rng.randint(2, 9)
            lines.append(f"{x} = {x} % {k}")
            env[x] %= k
        else:
            lines.append(f"{x} {op} {y}")
            env[x] = {"+=": env[x] + env[y], "-=": env[x] - env[y], "*=": env[x] * env[y]}[op]
            env[x] = max(-999, min(999, env[x]))
            lines[-1] = f"{x} = max(-999, min(999, {x} {op[0]} {y}))"
    q = rng.choice(vs)
    prog = "\n".join(lines)
    return f"What does this Python program print? Answer with the number only.\n\n{prog}\nprint({q})", str(env[q])


def path(rng, steps):
    n = steps + 4
    names = rng.sample([chr(ord("A") + i) for i in range(26)], n)
    edges = set()
    for _ in range(n * 2):
        a, b = rng.sample(names, 2)
        edges.add((a, b))
    s, t = rng.sample(names, 2)
    adj = {v: [] for v in names}
    for a, b in edges:
        adj[a].append(b)
    dist = {s: 0}
    q = deque([s])
    while q:
        v = q.popleft()
        for w in adj[v]:
            if w not in dist:
                dist[w] = dist[v] + 1
                q.append(w)
    el = ", ".join(f"{a}->{b}" for a, b in sorted(edges, key=lambda e: rng.random()))
    return (f"A directed graph has the edges {el}. How many edges are on the shortest path from {s} to {t}? "
            f"Answer -1 if there is none. Answer with the number only."), str(dist.get(t, -1))


def machine(rng, steps):
    m = rng.choice([7, 11, 13])
    regs = {r: rng.randint(0, m - 1) for r in ("r0", "r1", "r2")}
    lines = [f"{r} = {v}" for r, v in regs.items()]
    for _ in range(steps):
        x, y = rng.sample(list(regs), 2)
        op = rng.choice(["add", "mul", "sub", "inc"])
        if op == "inc":
            lines.append(f"inc {x}")
            regs[x] = (regs[x] + 1) % m
        else:
            lines.append(f"{op} {x}, {y}")
            regs[x] = {"add": regs[x] + regs[y], "mul": regs[x] * regs[y], "sub": regs[x] - regs[y]}[op] % m
    return (f"A machine works modulo {m}. Run the program and give the final value of r0. Answer with the number "
            f"only.\n\n" + "\n".join(lines)), str(regs["r0"])


def pointer(rng, steps):
    """Multi-hop permutation pointer chasing (no 0-hop or 1-hop shortcuts; chance floor = 1/n)."""
    n = max(12, steps + 8)
    perm = list(range(n))
    rng.shuffle(perm)
    nxt = {perm[i]: perm[(i + 1) % n] for i in range(n)}
    start = perm[0]
    cur = start
    for _ in range(steps):
        cur = nxt[cur]
    items = list(nxt.items())
    rng.shuffle(items)
    chain = ", ".join(f"{k}->{v}" for k, v in items)
    return (f"Follow the pointer map: {chain}.\n"
            f"Start at node {start} and follow next {steps} times. Which node do you end on? "
            f"Answer with the number only."), str(cur)


def machine_v2(rng, steps):
    """Modular register machine guaranteed to modify r0 at least twice (no untouched-register shortcut)."""
    m = rng.choice([7, 11, 13])
    regs = {r: rng.randint(0, m - 1) for r in ("r0", "r1", "r2")}
    lines = [f"{r} = {v}" for r, v in regs.items()]
    r0_hits = 0
    for s in range(steps):
        if steps - s <= 2 - r0_hits:
            x = "r0"
            y = rng.choice(["r1", "r2"])
        else:
            x, y = rng.sample(list(regs), 2)
        if x == "r0":
            r0_hits += 1
        op = rng.choice(["add", "mul", "sub", "inc"])
        if op == "inc":
            lines.append(f"inc {x}")
            regs[x] = (regs[x] + 1) % m
        else:
            lines.append(f"{op} {x}, {y}")
            regs[x] = {"add": regs[x] + regs[y], "mul": regs[x] * regs[y], "sub": regs[x] - regs[y]}[op] % m
    return (f"A machine works modulo {m}. Run the program and give the final value of r0. Answer with the number "
            f"only.\n\n" + "\n".join(lines)), str(regs["r0"])


def py_trace(rng, steps):
    """Multi-step Python state tracing (loops, conditionals, list aliasing, dicts, modulo; MIT latent_tasks style)."""
    import io
    a = rng.randint(1, 9)
    b = [rng.randint(0, 5) for _ in range(3)]
    d = {rng.choice("xyz"): rng.randint(0, 5) for _ in range(2)}
    lines = [f"a = {a}", f"b = {b}", f"d = {d}"]
    kinds = ["for", "if", "append", "dict", "alias", "while", "mod"]
    for _ in range(max(2, steps)):
        kind = rng.choice(kinds)
        if kind == "for":
            k = rng.randint(2, 4)
            step = rng.randint(1, 3)
            body = rng.choice(["a = a + i", f"a = a + i * {step}", "b.append(a + i)", "a = a - i"])
            lines.append(f"for i in range({k}):")
            lines.append(f"    {body}")
        elif kind == "if":
            c = rng.randint(1, 5)
            lines.append(f"if a % {c} == 0:")
            lines.append(f"    a = a + {rng.randint(1, 4)}")
            lines.append("else:")
            lines.append(f"    a = a - {rng.randint(1, 3)}")
        elif kind == "append":
            lines.append(f"b.append(a + {rng.randint(0, 4)})")
        elif kind == "dict":
            key = rng.choice("xyz")
            lines.append(f"d['{key}'] = d.get('{key}', 0) + a")
        elif kind == "alias":
            lines.append("c = b")
            lines.append(f"c.append({rng.randint(0, 9)})")
            lines.append(f"b[0] = b[0] + {rng.randint(1, 3)}")
        elif kind == "while":
            lines.append("j = 0")
            lines.append("while j < 3:")
            lines.append("    a = a + j")
            lines.append("    j = j + 1")
        else:
            m = rng.choice([5, 7, 9, 11])
            lines.append(f"a = (a * {rng.randint(2, 4)} + {rng.randint(1, 5)}) % {m}")
    expr = rng.choice([
        "a + len(b)",
        "a + sum(b)",
        "a + d.get('x', 0) + d.get('y', 0) + d.get('z', 0)",
        "sum(b) + len(d)",
        "a + b[0] + b[-1]",
    ])
    lines.append(f"print({expr})")
    code = "\n".join(lines)
    buf = io.StringIO()
    exec(code, {"__builtins__": {"range": range, "len": len, "sum": sum},
                "print": lambda *x: buf.write(" ".join(map(str, x)))})
    ans = buf.getvalue().strip()
    prompt = (
        "Trace the Python code exactly and give the printed output.\n"
        "```python\n" + code + "\n```\n"
        "Answer with the number only."
    )
    return prompt, ans


GENS = {"trace": trace, "path": path, "machine": machine}
GENS_V2 = {"pointer": pointer, "machine_v2": machine_v2}
GENS_V3 = {"pointer": pointer, "machine_v2": machine_v2, "py_trace": py_trace}

# Upstream jasontitus/loopedqwen general retention prompts (for KL-only retention batches)
RETENTION_PROMPTS = [
    'Reply with a JSON object only: set the tool "search" query to "mlx quantized matmul" and limit to 5.',
    'Call the weather tool for Paris in Celsius. Output only the JSON tool call.',
    'Emit a JSON object with keys "name" and "args" for a tool named "read_file" reading /etc/hosts.',
    'Return a JSON array of three tool-call objects that: list the cwd, then read README.md, then run pytest.',
    'Write a Python one-liner that reverses a list named xs in place.',
    'Write a Python function `clamp(x, lo, hi)` with no imports.',
    'Fix this Python line: `if x = 3:`',
    'What does `len({"a": 1, "b": 2})` evaluate to?',
    'Explain in one sentence why `a = b` does not copy a list in Python.',
    'Write a regex that matches a lowercase hex color like #a1b2c3.',
    'Write a SQL query selecting the 10 newest rows from a table `events` ordered by `ts`.',
    'Give the git command to stage all modified tracked files.',
    'Give the shell command to count lines in every .py file under src/.',
    'What HTTP status code means "created"?',
    'Write a JSON schema requiring an integer field "count" with minimum 0.',
    'Output only the JSON: {"ok": true, "items": []}',
    'Write a Python snippet that reads a JSON file path from argv[1] and prints the "id" field.',
    'Name the Python exception raised by int("x").',
    'Write a one-line Python expression that flattens [[1,2],[3]] one level.',
    'Write a TypeScript type for an object with a string `id` and optional number `score`.',
    'Give the curl command to POST {"a":1} as JSON to http://localhost:8000/x.',
    'What is the time complexity of binary search on a sorted array of n items?',
    'Write a Python context manager skeleton using contextlib.contextmanager.',
    'Convert 0b101101 to decimal.',
    'Write a bash test that succeeds only if file out.txt exists and is non-empty.',
    'Give the Docker command to run image app:latest interactively with a shell.',
    'Write a Python dataclass with fields name: str and count: int = 0.',
    'Write a JSON object describing a function schema named "add" with two integer args a and b.',
    'Output only the JSON tool call to delete key "tmp" from bucket "b1".',
    'Write a Python list comprehension selecting even numbers from range(20).',
    'What does `dict.get("k", 0)` return when "k" is absent?',
    'Write the pytest assertion that checks two lists are equal.',
    'Give the command to create a new git branch named feat/x and switch to it.',
    'Write a Python snippet to atomically write text to a file via a temp file and os.replace.',
    'Return only JSON: {"tool": "http_get", "args": {"url": "https://example.com"}}',
    'Write a Python generator yielding the Fibonacci numbers indefinitely.',
    'Explain the difference between `is` and `==` in one sentence.',
    'Write a minimal FastAPI route returning {"ok": true} at GET /health.',
    'Write a shell pipeline that prints the 5 largest files in the current directory.',
    'Output only JSON: {"error": "not_found", "code": 404}',
]


def build(n_per_task, seed, steps=(3, 10), gens=None):
    rng = random.Random(seed)
    out = []
    for name, gen in (gens or GENS).items():
        for _ in range(n_per_task):
            k = rng.randint(*steps)
            p, a = gen(rng, k)
            out.append({"task": name, "prompt": p, "answer": a, "steps": k, "level": k})
    rng.shuffle(out)
    return out


def build_v2(n_per_task, seed, steps=(3, 8)):
    return build(n_per_task, seed, steps=steps, gens=GENS_V2)


def build_v3(n_per_task, seed, steps=(4, 9)):
    return build(n_per_task, seed, steps=steps, gens=GENS_V3)


SPLITS = {"train": 0, "val": 1_000_000, "test": 2_000_000}
