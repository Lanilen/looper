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


GENS = {"trace": trace, "path": path, "machine": machine}


def build(n_per_task, seed, steps=(3, 10)):
    rng = random.Random(seed)
    out = []
    for name, gen in GENS.items():
        for _ in range(n_per_task):
            k = rng.randint(*steps)
            p, a = gen(rng, k)
            out.append({"task": name, "prompt": p, "answer": a, "steps": k})
    rng.shuffle(out)
    return out


SPLITS = {"train": 0, "val": 1_000_000, "test": 2_000_000}
