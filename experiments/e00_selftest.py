"""Self-test of the core library against brute force / CaDiCaL.

Run:  .venv/bin/python experiments/e00_selftest.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import networkx as nx

from frsd.core import (UP, brute_sat, cdcl, evaluate, extract_xors, gauss_gf2,
                       is_horn, ordering_principle, php, random_ksat,
                       renamable_horn, solve_2sat, to_3cnf, tseitin,
                       tseitin_random_cubic, xor_clauses)

rng = random.Random(1)
fails = 0

# 2-SAT vs brute force
for t in range(3000):
    n = rng.randint(1, 8)
    m = rng.randint(0, 3 * n)
    cls = []
    for _ in range(m):
        k = rng.choice((1, 2, 2, 2))
        vs = rng.sample(range(1, n + 1), min(k, n))
        cls.append(tuple(v if rng.random() < 0.5 else -v for v in vs))
    sol = solve_2sat(n, cls)
    bs = brute_sat(n, cls)
    if (sol is not None) != bs or (sol is not None and not evaluate(cls, sol)):
        fails += 1
print("2-SAT (SCC) vs brute force on 3000 random instances: mismatches =", fails)

# Horn via UP
hf = 0
for t in range(2000):
    n = rng.randint(1, 8)
    cls = []
    for _ in range(rng.randint(0, 4 * n)):
        k = rng.randint(1, min(3, n))
        vs = rng.sample(range(1, n + 1), k)
        pos = rng.randrange(-1, k)  # index of the single positive literal, -1 for none
        cls.append(tuple(v if i == pos else -v for i, v in enumerate(vs)))
    assert is_horn(cls)
    u = UP(n, cls)
    if u.ok != brute_sat(n, cls):
        hf += 1
print("Horn-SAT (unit propagation) vs brute force on 2000 instances: mismatches =", hf)

# UP engine: propagation result must agree with a naive fixpoint
def naive_up(n, cls, assumptions):
    val = {}
    for a in assumptions:
        if val.get(abs(a), a > 0) != (a > 0):
            return None
        val[abs(a)] = a > 0
    changed = True
    while changed:
        changed = False
        for c in cls:
            if any(val.get(abs(l)) == (l > 0) for l in c):
                continue
            un = [l for l in c if abs(l) not in val]
            if not un:
                return None
            if len(un) == 1:
                val[abs(un[0])] = un[0] > 0
                changed = True
    return val

uf = 0
for t in range(3000):
    n = rng.randint(3, 9)
    _, cls = random_ksat(n, rng.randint(1, 5 * n), 3, seed=rng.randrange(10**9))
    extra = [tuple(rng.choice((v, -v)) for v in rng.sample(range(1, n + 1), 2)) for _ in range(rng.randint(0, n))]
    cls = cls + extra
    u = UP(n, cls)
    for _ in range(4):
        ass = [rng.choice((v, -v)) for v in rng.sample(range(1, n + 1), rng.randint(0, 3))]
        base = naive_up(n, cls, [])
        if base is None:
            if u.ok:
                uf += 1
            break
        mk = u.mark()
        ok = u.assume(ass)
        ref = naive_up(n, cls, ass)
        if ok != (ref is not None):
            uf += 1
        elif ok:
            got = {abs(l): l > 0 for l in u.trail}
            if got != ref:
                uf += 1
        u.backtrack(mk)
print("UP engine vs naive propagation on 3000 formulas x 4 assumption sets: mismatches =", uf)

# XOR extraction + Gauss on Tseitin
tf = 0
for t in range(200):
    nv = rng.choice((4, 6, 8, 10))
    n, cls, G = tseitin_random_cubic(nv, seed=t, odd=(t % 2 == 0))
    xors, rest = extract_xors(cls)
    ok, _ = gauss_gf2(xors)
    truth = cdcl(cls)[0]
    if rest or ok != truth or truth != (t % 2 == 1):
        tf += 1
print("Tseitin: XOR recovery + Gaussian elimination vs CaDiCaL on 200 instances: mismatches =", tf)

# generators sanity
for (p, h) in [(2, 1), (3, 2), (4, 3), (5, 4), (3, 3), (4, 4)]:
    n, cls = php(p, h)
    n3, c3 = to_3cnf(n, cls)
    r1, r2 = cdcl(cls)[0], cdcl(c3)[0]
    assert r1 == r2 == (p <= h), (p, h, r1, r2)
print("PHP generator + 3-CNF splitting: satisfiable iff pigeons <= holes  OK")
for n in (3, 4, 5, 6):
    nv, cls = ordering_principle(n)
    assert cdcl(cls)[0] is False
print("Ordering principle OP_n (n=3..6) unsatisfiable  OK")

# renamable Horn: flipping must give a Horn formula
rf = 0
cnt = 0
for t in range(2000):
    n = rng.randint(3, 7)
    _, cls = random_ksat(n, rng.randint(1, 2 * n), 3, seed=rng.randrange(10**9))
    flip = renamable_horn(n, cls)
    if flip is not None:
        cnt += 1
        ren = [tuple(-l if abs(l) in flip else l for l in c) for c in cls]
        if not is_horn(ren):
            rf += 1
        if not brute_sat(n, cls):  # 2-shadow satisfiable => F satisfiable
            rf += 1
print(f"Renamable-Horn test (Lewis): {cnt} renamable of 2000, invalid renamings/unsat = {rf}")
print("ALL OK" if fails + hf + uf + tf + rf == 0 else "FAILURES PRESENT")
