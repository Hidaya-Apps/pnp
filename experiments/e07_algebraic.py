"""E7 -- recursive algebraic representation (Direction 6): the degree needed by
linearised polynomial reasoning (Nullstellensatz certificates).

The point of the experiment: the SAME formula family can need constant degree
over one field and growing degree over another, and some families need
growing degree over every field we try.

Run:  .venv/bin/python experiments/e07_algebraic.py
"""
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.algebra import ns_degree, ns_refutable_gf2
from frsd.core import brute_sat, php, random_ksat, tseitin_random_cubic
from frsd.families import random_unsat


def job(args):
    name, n, cls, p, dmax = args
    t0 = time.time()
    d = ns_degree(n, cls, p=p, dmax=dmax)
    return name, n, len(cls), p, d, dmax, time.time() - t0


if __name__ == "__main__":
    # sanity: a satisfiable formula never has a certificate; small unsat formulas always do at d = n
    import random

    rng = random.Random(5)
    bad = 0
    for t in range(300):
        n = rng.randint(3, 6)
        _, cls = random_ksat(n, rng.randint(n, 6 * n), 3, seed=rng.randrange(10**9))
        sat = brute_sat(n, cls)
        cert = ns_refutable_gf2(n, cls, n)
        bad += (cert == sat)
    print(f"sanity (300 random formulas, n<=6): [certificate at degree n exists] == [unsatisfiable] violated {bad} times\n")

    jobs = []
    for nv in (4, 6, 8, 10, 12):
        n, cls, _ = tseitin_random_cubic(nv, seed=nv)
        jobs.append((f"Tseitin cubic |V|={nv}", n, cls, 2, 6))
        if nv <= 8:
            jobs.append((f"Tseitin cubic |V|={nv}", n, cls, 3, 8 if nv <= 6 else 7))
    for m in (2, 3, 4):
        n, cls = php(m + 1, m)
        jobs.append((f"PHP {m+1}->{m}", n, cls, 2, 6 if m <= 3 else 5))
        if m <= 3:
            jobs.append((f"PHP {m+1}->{m}", n, cls, 3, 6))
    for n in (8, 10, 12, 14):
        for i in range(3):
            _, cls = random_unsat(n, i)
            jobs.append((f"random 3-CNF unsat n={n} #{i}", n, cls, 2, 7 if n <= 12 else 6))
    with Pool(12) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print(f"{'family':32s} {'vars':>4s} {'clauses':>7s} {'field':>6s} {'least Nullstellensatz degree':>29s} {'sec':>7s}")
    for name, n, m, p, d, dmax, sec in res:
        print(f"{name:32s} {n:4d} {m:7d} {'GF(%d)' % p:>6s} {(str(d) if d <= dmax else '> %d' % dmax):>29s} {sec:7.1f}")
