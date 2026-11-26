"""Self-test of the FRSD-HSC solver (all configurations) against CaDiCaL.

Run:  .venv/bin/python experiments/e00c_selftest_solver.py
"""
import os
import random
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.core import cdcl, chain_formula, php, random_ksat, tseitin_random_cubic, xor_clauses
from frsd.families import graph_php, one_in_three_mixed
from frsd.solver import FRSD

CONFIGS = [
    dict(probe="none"), dict(probe="root"), dict(probe="all"),
    dict(probe="root", iso=True), dict(probe="all", bases=False), dict(probe="none", components=False, cache=False),
    dict(probe="root", static_order_width=0),
]


def instances():
    rng = random.Random(17)
    out = []
    for t in range(2500):
        n = rng.randint(3, 16)
        k = rng.choice((3, 3, 3, 2, 4))
        _, cls = random_ksat(n, rng.randint(n, 6 * n), min(k, n), seed=rng.randrange(10**9))
        mode = rng.random()
        if mode < 0.25:  # sprinkle binary clauses
            cls = cls + [tuple(rng.choice((v, -v)) for v in rng.sample(range(1, n + 1), 2)) for _ in range(rng.randint(1, n))]
        elif mode < 0.4:  # sprinkle XOR constraints
            for _ in range(rng.randint(1, 3)):
                cls = cls + xor_clauses(sorted(rng.sample(range(1, n + 1), 3)), rng.randint(0, 1))
        elif mode < 0.5:  # make it Horn-ish
            cls = [tuple(sorted(c, key=lambda l: -l)[:1]) + tuple(-abs(l) for l in sorted(c, key=lambda l: -l)[1:]) for c in cls]
        out.append((n, cls))
    for m in (2, 3, 4, 5):
        out.append(php(m + 1, m))
        out.append(php(m, m))
    for nv in (4, 6, 8, 10, 12):
        for odd in (True, False):
            n, cls, _ = tseitin_random_cubic(nv, seed=nv, odd=odd)
            out.append((n, cls))
    for m in (4, 6, 8):
        out.append(graph_php(m, 3, seed=m))
    for t in range(80):
        out.append(one_in_three_mixed(rng.randint(4, 12), rng.randint(2, 9), seed=t))
    for t in range(40):
        out.append(chain_formula(rng.randint(8, 30), seed=t, density=rng.choice((2.0, 3.0, 4.0))))
    return out


def check(args):
    n, cls = args
    truth = cdcl(cls)[0]
    bad = []
    for i, cfg in enumerate(CONFIGS):
        s = FRSD(**cfg)
        if s.solve(n, cls) != truth:
            bad.append(i)
    return bad


if __name__ == "__main__":
    inst = instances()
    with Pool(12) as pool:
        res = pool.map(check, inst, chunksize=25)
    per = [sum(1 for r in res if i in r) for i in range(len(CONFIGS))]
    print(f"{len(inst)} instances x {len(CONFIGS)} solver configurations; disagreements with CaDiCaL per configuration: {per}")
    print("ALL OK" if not any(per) else "FAILURES PRESENT")
