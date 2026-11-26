"""Self-test: every exact architecture must agree with CaDiCaL on SAT/UNSAT.

Run:  .venv/bin/python experiments/e00b_selftest_states.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.bdd import bdd_bucket_elimination, bdd_incremental
from frsd.core import cdcl, elimination_order, php, random_ksat, tseitin_random_cubic
from frsd.families import graph_php, one_in_three_mixed
from frsd.states import davis_putnam, memo_dpll

rng = random.Random(3)
bad = {"dp": 0, "tree": 0, "syn": 0, "syn_mf": 0, "iso": 0, "bdd_inc": 0, "bdd_be": 0}
total = 0


def check(n, cls):
    global total
    total += 1
    truth = cdcl(cls)[0]
    order, _ = elimination_order(cls)
    bad["dp"] += (davis_putnam(n, cls)["status"] == "SAT") != truth
    bad["tree"] += memo_dpll(n, cls, components=False, cache=False)["result"] != truth
    bad["syn"] += memo_dpll(n, cls)["result"] != truth
    bad["syn_mf"] += memo_dpll(n, cls, order=list(reversed(order)))["result"] != truth
    bad["iso"] += memo_dpll(n, cls, iso=True)["result"] != truth
    vs = sorted({abs(l) for c in cls for l in c})
    bad["bdd_inc"] += (bdd_incremental(cls, vs)["status"] == "SAT") != truth
    bad["bdd_be"] += (bdd_bucket_elimination(cls, order)["status"] == "SAT") != truth


for t in range(1500):
    n = rng.randint(3, 14)
    _, cls = random_ksat(n, rng.randint(n, 6 * n), 3, seed=rng.randrange(10**9))
    if rng.random() < 0.3:
        cls = cls + [tuple(rng.choice((v, -v)) for v in rng.sample(range(1, n + 1), 2)) for _ in range(rng.randint(1, n))]
    check(n, cls)
for m in (2, 3, 4, 5):
    check(*php(m + 1, m))
    check(*php(m, m))
for nv in (4, 6, 8, 10):
    for odd in (True, False):
        n, cls, _ = tseitin_random_cubic(nv, seed=nv, odd=odd)
        check(n, cls)
for m in (4, 6, 8):
    check(*graph_php(m, 3, seed=m))
for t in range(60):
    check(*one_in_three_mixed(rng.randint(4, 10), rng.randint(2, 8), seed=t))
print(f"{total} instances; disagreements with CaDiCaL per architecture: {bad}")
print("ALL OK" if not any(bad.values()) else "FAILURES PRESENT")
