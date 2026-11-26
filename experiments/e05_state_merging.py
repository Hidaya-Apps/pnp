"""E5 -- recursive state merging (Direction 5): how many DISTINCT recursive
states D(F) does a Shannon recursion need once equal residual problems are
shared?

Variants
  tree : plain DPLL recursion tree (no sharing)
  syn  : residual formulas merged when syntactically identical (+ components)
  iso  : residual formulas merged when identical up to renaming of literals
         (canonical form via nauty) -- "symmetric state merging"

Run:  .venv/bin/python experiments/e05_state_merging.py
"""
import math
import os
import statistics
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.core import cdcl, elimination_order
from frsd.families import (chain_formula, graph_php, independent_triples, php,
                           random_unsat, tseitin_random_cubic)
from frsd.states import memo_dpll

LIMIT = 400_000


def job(args):
    name, n, cls, variants, order = args
    out = {"name": name, "n": n, "m": len(cls)}
    for v in variants:
        t0 = time.time()
        if v == "tree":
            st = memo_dpll(n, cls, order=order, components=False, cache=False, state_limit=LIMIT)
        elif v == "syn":
            st = memo_dpll(n, cls, order=order, components=True, state_limit=LIMIT)
        elif v == "syn_mf":
            mf = list(reversed(elimination_order(cls)[0]))
            st = memo_dpll(n, cls, order=mf, components=True, state_limit=LIMIT)
        elif v == "iso":
            st = memo_dpll(n, cls, order=order, components=True, iso=True, state_limit=LIMIT)
        out[v] = st["states"] if st["result"] is not None else None
        out[v + "_M"] = st["max_state_lits"]
        out[v + "_sec"] = time.time() - t0
        out["result"] = st["result"]
    return out


def fmt(x):
    return f">{LIMIT}" if x is None else str(x)


if __name__ == "__main__":
    jobs = []
    for r in (10, 20, 40, 80, 160):
        n, cls = independent_triples(r)
        jobs.append((f"independent triples r={r}", n, cls, ("tree", "syn"), None))
    for n in (50, 100, 200, 400):
        _, cls = chain_formula(n, seed=1)
        jobs.append((f"chain (window 3) n={n}", n, cls, ("syn", "syn_mf"), None))
    for m in (3, 4, 5, 6, 7, 8, 9, 10, 11):
        n, cls = php(m + 1, m)
        vs = ("tree", "syn", "iso") if m <= 8 else (("syn", "iso") if m <= 9 else ("iso",))
        jobs.append((f"PHP {m+1}->{m}", n, cls, vs, list(range(1, n + 1))))
    for m in (8, 12, 16, 20, 24):
        n, cls = graph_php(m, 3, seed=m)
        assert cdcl(cls)[0] is False
        jobs.append((f"graph-PHP m={m} (3 holes/pigeon)", n, cls, ("syn", "iso"), None))
    for nv in (8, 12, 16, 20, 24, 28):
        n, cls, _ = tseitin_random_cubic(nv, seed=nv)
        jobs.append((f"Tseitin cubic |V|={nv}", n, cls, ("syn", "iso"), None))
    for n in (20, 30, 40, 50, 60, 70):
        for i in range(5):
            _, cls = random_unsat(n, i)
            jobs.append((f"random 3-CNF unsat n={n}", n, cls, ("tree", "syn", "syn_mf"), None))
    with Pool(12) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print(f"{'family':34s} {'vars':>5s} {'tree':>9s} {'syn':>9s} {'syn(minfill)':>12s} {'iso':>9s} {'max state size M':>17s} {'sec':>7s}")
    groups = {}
    for r in res:
        groups.setdefault(r["name"], []).append(r)
    summary = {}
    for name, rs in groups.items():
        def med(key):
            vals = [r.get(key, "-") for r in rs]
            if all(v == "-" for v in vals):
                return "-"
            if any(v is None for v in vals):
                return f">{LIMIT}"
            return str(int(statistics.median(vals)))

        M = max(max(r.get(k + "_M", 0) for k in ("tree", "syn", "syn_mf", "iso")) for r in rs)
        sec = max(sum(r.get(k + "_sec", 0) for k in ("tree", "syn", "syn_mf", "iso")) for r in rs)
        print(f"{name:34s} {rs[0]['n']:5d} {med('tree'):>9s} {med('syn'):>9s} {med('syn_mf'):>12s} {med('iso'):>9s} {M:17d} {sec:7.1f}")
        summary[name] = rs

    # growth-rate fit for random 3-CNF: log2(D) ~ a + b n
    xs, ys = [], []
    for name, rs in summary.items():
        if name.startswith("random"):
            for r in rs:
                best = min(v for v in (r.get("syn"), r.get("syn_mf")) if v)
                xs.append(r["n"])
                ys.append(math.log2(best))
    if xs:
        mx, my = statistics.mean(xs), statistics.mean(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        print(f"\nleast-squares fit on random unsat 3-CNF (best of the two orders):  D(n) ~ 2^({b:.3f} n + {my - b*mx:.2f})"
              f"   i.e. D multiplies by {2**(10*b):.1f} for every 10 extra variables")
