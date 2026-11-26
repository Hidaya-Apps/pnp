"""E9 -- witness states and a potential function (Direction 8).

State = ONE assignment (so D = 1 and M = n).  Update = pick a violated clause
and flip one of its variables at random.  Potential = Hamming distance to a
fixed reference solution.

* 2-SAT (Papadimitriou 1991): each step decreases the potential with
  probability >= 1/2  ->  unbiased walk  ->  O(n^2) expected steps.
* 3-SAT (Schoening 1999): only >= 1/3 is guaranteed  ->  the walk can drift
  AWAY from the solution; with restarts the worst-case cost is (4/3)^n.

We measure (i) the empirical probability that a step decreases the distance to
the reference solution and (ii) the number of flips until some solution is found.

Run:  .venv/bin/python experiments/e09_witness_walk.py
"""
import math
import os
import random
import statistics
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.core import cdcl, random_ksat


def planted_2sat(n, m, seed):
    """Every clause has exactly one literal true under the hidden assignment
    (the tight case of Papadimitriou's analysis)."""
    rng = random.Random(seed)
    hidden = [None] + [rng.random() < 0.5 for _ in range(n)]
    cls = []
    for _ in range(m):
        a, b = rng.sample(range(1, n + 1), 2)
        cls.append(((a if hidden[a] else -a), (-b if hidden[b] else b)))
    return hidden, cls


def threshold_3sat(n, idx, ratio=4.2):
    seed, got = 0, -1
    while True:
        seed += 1
        _, cls = random_ksat(n, int(round(ratio * n)), 3, seed=31337 * n + seed)
        res, model, _ = cdcl(cls)
        if res:
            got += 1
            if got == idx:
                hidden = [None] + [model[v - 1] > 0 for v in range(1, n + 1)]
                return hidden, cls


def walk(args):
    kind, n, idx, max_flips = args
    if kind == 2:
        hidden, cls = planted_2sat(n, 3 * n, 1000 * n + idx)
    else:
        hidden, cls = threshold_3sat(n, idx)
    rng = random.Random(99991 * n + idx)
    occ = [[] for _ in range(n + 1)]
    for ci, c in enumerate(cls):
        for l in c:
            occ[abs(l)].append(ci)
    flips = closer = 0
    while flips < max_flips:
        a = [None] + [rng.random() < 0.5 for _ in range(n)]
        unsat = [ci for ci, c in enumerate(cls) if not any(a[abs(l)] == (l > 0) for l in c)]
        where = {ci: i for i, ci in enumerate(unsat)}
        for _ in range(2 * n * n if kind == 2 else 3 * n):
            if not unsat:
                return kind, n, flips, closer, True
            ci = unsat[rng.randrange(len(unsat))]
            v = abs(rng.choice(cls[ci]))
            closer += a[v] != hidden[v]
            a[v] = not a[v]
            flips += 1
            for cj in occ[v]:
                sat = any(a[abs(l2)] == (l2 > 0) for l2 in cls[cj])
                if sat and cj in where:
                    i = where.pop(cj)
                    last = unsat.pop()
                    if last != cj:
                        unsat[i] = last
                        where[last] = i
                elif not sat and cj not in where:
                    where[cj] = len(unsat)
                    unsat.append(cj)
    return kind, n, flips, closer, False


if __name__ == "__main__":
    jobs = [(2, n, t, 20_000_000) for n in (25, 50, 100, 200, 400) for t in range(12)]
    jobs += [(3, n, t, 40_000_000) for n in (20, 30, 40, 50, 60, 70, 80) for t in range(12)]
    with Pool(12) as pool:
        res = pool.map(walk, jobs, chunksize=1)
    for kind, title in ((2, "planted 2-SAT, 3n clauses, exactly one true literal per clause"),
                        (3, "random satisfiable 3-SAT at density 4.2 (restart every 3n flips)")):
        print(title)
        print(f"  {'n':>4s} {'median flips to a solution':>27s} {'flips / n^2':>12s} {'log2(flips)/n':>14s} "
              f"{'P[flip moves toward the reference solution]':>44s} {'solved':>7s}")
        for n in sorted({r[1] for r in res if r[0] == kind}):
            rs = [r for r in res if r[0] == kind and r[1] == n]
            med = statistics.median(r[2] for r in rs)
            pc = sum(r[3] for r in rs) / max(1, sum(r[2] for r in rs))
            print(f"  {n:4d} {med:27.0f} {med / (n * n):12.3f} {math.log2(max(med, 1)) / n:14.3f} {pc:44.3f} "
                  f"{sum(r[4] for r in rs):>4d}/{len(rs)}")
