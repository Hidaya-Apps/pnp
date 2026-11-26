"""E4 -- Davis-Putnam variable elimination (Obstacle C): how large do the
intermediate clause sets become when every eliminated constraint is kept as
explicit clauses?

Run:  .venv/bin/python experiments/e04_elimination.py
"""
import os
import statistics
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.core import cdcl
from frsd.families import (chain_formula, graph_php, independent_triples, php,
                           random_ksat, random_unsat, to_3cnf,
                           tseitin_random_cubic)
from frsd.states import davis_putnam

LIMIT = 100_000


def job(args):
    name, n, cls = args
    t0 = time.time()
    st = davis_putnam(n, cls, clause_limit=LIMIT)
    st["name"] = name
    st["n"] = n
    st["m"] = len(cls)
    st["sec"] = time.time() - t0
    return st


if __name__ == "__main__":
    jobs = []
    for r in (10, 100, 1000):
        n, cls = independent_triples(r)
        jobs.append((f"independent triples r={r}", n, cls))
    for n in (100, 400):
        _, cls = chain_formula(n, seed=1)
        jobs.append((f"chain (window 3) n={n}", n, cls))
    for m in (3, 4, 5, 6):
        n, cls = php(m + 1, m)
        jobs.append((f"PHP {m+1}->{m}", n, cls))
    for nv in (8, 12, 16, 20, 24, 28):
        n, cls, _ = tseitin_random_cubic(nv, seed=nv)
        jobs.append((f"Tseitin cubic |V|={nv}", n, cls))
    for n in (10, 15, 20, 25, 30, 35):
        for i in range(5):
            _, cls = random_unsat(n, i)
            jobs.append((f"random 3-CNF unsat n={n}", n, cls))
    with Pool(12) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print(f"{'family':30s} {'vars':>5s} {'clauses':>7s} {'status':>7s} {'peak #clauses':>14s} {'peak width':>10s} {'sec':>7s}")
    groups = {}
    for r in res:
        groups.setdefault(r["name"], []).append(r)
    for name, rs in groups.items():
        if len(rs) == 1:
            r = rs[0]
            print(f"{name:30s} {r['n']:5d} {r['m']:7d} {r['status']:>7s} {r['peak_clauses']:14d} {r['peak_width']:10d} {r['sec']:7.1f}")
        else:
            lim = sum(1 for r in rs if r["status"] == "LIMIT")
            med = statistics.median(r["peak_clauses"] for r in rs)
            print(f"{name:30s} {rs[0]['n']:5d} {rs[0]['m']:7d} {'5 runs':>7s} "
                  f"{('median %d' % med):>14s} {max(r['peak_width'] for r in rs):10d} {max(r['sec'] for r in rs):7.1f}"
                  + (f"   ({lim}/5 exceeded the {LIMIT}-clause limit)" if lim else ""))
