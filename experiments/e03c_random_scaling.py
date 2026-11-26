"""E3c -- how far do pair states (PP_2) and triple states (PP_3) reach on random
unsatisfiable 3-CNF at the satisfiability threshold?  (extended sizes)

Run:  .venv/bin/python experiments/e03c_random_scaling.py
"""
import os
import statistics
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.core import cdcl
from frsd.families import random_unsat
from frsd.probing import hardness, probe_closure

SIZES = (20, 40, 60, 80, 100, 120, 140, 160)
PER = 8


def job(args):
    n, i = args
    t0 = time.time()
    _, cls = random_unsat(n, i)
    out = {"n": n, "conflicts": cdcl(cls)[2].get("conflicts", 0)}
    r2, st2 = probe_closure(n, cls, 2)
    out["pp2"] = int(r2)
    out["pp2_learned"] = st2["learned"]
    out["pp2_probes"] = st2["probes"]
    if r2:
        out["pp3"] = 1
        out["pp3_probes"] = st2["probes"]
    else:
        r3, st3 = probe_closure(n, cls, 3)
        out["pp3"] = int(r3)
        out["pp3_probes"] = st3["probes"]
    out["hd4"] = int(hardness(n, cls, 4) <= 4) if n <= 80 else None
    out["sec"] = time.time() - t0
    return out


if __name__ == "__main__":
    jobs = [(n, i) for n in SIZES for i in range(PER)]
    with Pool(13) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print(f"random unsatisfiable 3-CNF, density 4.26, {PER} instances per size")
    print(f"{'n':>4s} {'pairs PP_2':>11s} {'triples PP_3':>13s} {'nested depth<=4':>16s} {'median PP_3 probes':>19s} "
          f"{'median CaDiCaL conflicts':>25s} {'max sec':>8s}")
    for n in SIZES:
        rs = [r for r in res if r["n"] == n]
        hd = [r["hd4"] for r in rs if r["hd4"] is not None]
        print(f"{n:4d} {sum(r['pp2'] for r in rs):>8d}/{PER} {sum(r['pp3'] for r in rs):>10d}/{PER} "
              f"{(str(sum(hd)) + '/' + str(len(hd))) if hd else 'not run':>16s} "
              f"{statistics.median(r['pp3_probes'] for r in rs):19.0f} "
              f"{statistics.median(r['conflicts'] for r in rs):25.0f} {max(r['sec'] for r in rs):8.1f}")
