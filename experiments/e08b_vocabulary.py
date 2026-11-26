"""E8b -- the Vocabulary Lemma in action.

Pair states (PP_2) and triple states (PP_3) are stuck on PHP^{n+1}_n once n is
moderately large (E3: PHP 6->5 needs PP_4, PHP 7->6 needs PP_5, ...).  Here the
SAME polynomial-time closures are run on  F + Delta  where Delta only contains
*definitions of new names* (so F + Delta is satisfiable iff F is):

  cook   : Q <-> P | (A & B)                      (Cook's reduction variables)
  chain  : E <-> X | Y                            (names for tails of wide derived clauses)
  pairs  : M <-> X & Y                            (composite nodes for pairs of literals --
                                                   exactly the 'm = ~a & ~b' objects of the hypothesis)

Run:  .venv/bin/python experiments/e08b_vocabulary.py [max_n]
"""
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.core import cdcl
from frsd.probing import probe_closure

MAX_N = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def build(n, cook=True, chain=True, pairs=True):
    """PHP^{n+1}_n plus the requested layers of definitions."""
    var = {}

    def V(*key):
        if key not in var:
            var[key] = len(var) + 1
        return var[key]

    P = lambda k, i, j: V("P", k, i, j)
    cls = [tuple(P(n, i, j) for j in range(n)) for i in range(n + 1)]
    for j in range(n):
        for i in range(n + 1):
            for i2 in range(i + 1, n + 1):
                cls.append((-P(n, i, j), -P(n, i2, j)))
    nbase = len(var)
    if cook:
        for k in range(n, 1, -1):
            for i in range(k):
                for j in range(k - 1):
                    q, p, a, b = P(k - 1, i, j), P(k, i, j), P(k, i, k - 1), P(k, k, j)
                    cls += [(q, -p), (q, -a, -b), (-q, p, a), (-q, p, b)]
            if pairs:
                # composite node  M <-> Q[i,j] & Q[i2,j]
                for j in range(k - 1):
                    for i in range(k):
                        for i2 in range(i + 1, k):
                            m, x, y = V("M", k - 1, i, i2, j), P(k - 1, i, j), P(k - 1, i2, j)
                            cls += [(-m, x), (-m, y), (m, -x, -y)]
            # names for the pigeon clauses of level k-1 (width k-1)
            w = k - 1
            for i in range(k):
                lits = [P(k - 1, i, j) for j in range(w)]
                if chain and w >= 4:
                    # E_t <-> lits[t] | E_{t+1},  E_{w-2} <-> lits[w-2] | lits[w-1]
                    tail = None
                    for t in range(w - 2, 1, -1):
                        e = V("E", k - 1, i, t)
                        y = lits[w - 1] if t == w - 2 else tail
                        cls += [(-e, lits[t], y), (e, -lits[t]), (e, -y)]
                        tail = e
                if pairs and w >= 3:
                    # composite node  N <-> ~lits[0] & ~lits[1]
                    m = V("N", k - 1, i)
                    cls += [(-m, -lits[0]), (-m, -lits[1]), (m, lits[0], lits[1])]
    return len(var), cls, nbase


def job(args):
    n, label, s, kw = args
    N, cls, nbase = build(n, **kw)
    t0 = time.time()
    ref, st = probe_closure(N, cls, s)
    return n, label, s, N - nbase, ref, st["rounds"], st["probes"], st["learned"], time.time() - t0


if __name__ == "__main__":
    for n in (3, 4):
        N, cls, _ = build(n)
        assert cdcl(cls)[0] is False
    jobs = []
    for n in range(4, MAX_N + 1):
        jobs.append((n, "F alone", 2, dict(cook=False, chain=False, pairs=False)))
        jobs.append((n, "F + cook", 2, dict(cook=True, chain=False, pairs=False)))
        jobs.append((n, "F + cook + chain + pairs", 2, dict(cook=True, chain=True, pairs=True)))
        if n <= 6:
            jobs.append((n, "F alone", 3, dict(cook=False, chain=False, pairs=False)))
            jobs.append((n, "F + cook", 3, dict(cook=True, chain=False, pairs=False)))
            jobs.append((n, "F + cook + chain", 3, dict(cook=True, chain=True, pairs=False)))
    with Pool(12) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print(f"{'PHP':>8s} {'closure':>8s} {'formula given to the closure':30s} {'new names':>9s} {'refuted':>8s} "
          f"{'rounds':>6s} {'probes':>10s} {'states learned':>14s} {'sec':>8s}")
    for n, label, s, new, ref, rounds, probes, learned, sec in res:
        print(f"{f'{n+1}->{n}':>8s} {f'PP_{s}':>8s} {label:30s} {new:9d} {('YES' if ref else 'stuck'):>8s} "
              f"{rounds:6d} {probes:10d} {learned:14d} {sec:8.1f}")
