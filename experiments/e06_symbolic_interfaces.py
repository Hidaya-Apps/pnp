"""E6 -- recursive interface decomposition with SYMBOLIC interfaces (Direction 4).

Bucket elimination passes, from block to block, the existential projection of
everything already processed onto the shared variables.  An explicit table for
an interface of w variables has 2^w rows; here the interface is kept as an OBDD
and we measure how many nodes it really needs.

Also measured: the pure incremental architecture R_i = R_{i-1} AND C_i.

Run:  .venv/bin/python experiments/e06_symbolic_interfaces.py
"""
import os
import statistics
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.bdd import bdd_bucket_elimination, bdd_incremental
from frsd.core import cdcl, elimination_order
from frsd.families import (chain_formula, graph_php, independent_triples,
                           one_in_three_mixed, php, php_orders, random_unsat,
                           tseitin_random_cubic)

LIMIT = 1_500_000


def job(args):
    name, n, cls, mode = args
    t0 = time.time()
    out = {"name": name, "n": n, "m": len(cls), "mode": mode}
    order, width = elimination_order(cls)
    out["tw"] = width
    if mode == "be":
        st = bdd_bucket_elimination(cls, order, node_limit=LIMIT)
    elif mode == "be_php":
        m = int(name.split("->")[1].split()[0])
        pigeon_major, hole_major = php_orders(m)
        st = bdd_bucket_elimination(cls, hole_major, var_order=pigeon_major, node_limit=LIMIT)
    elif mode == "inc":
        st = bdd_incremental(cls, list(reversed(order)), node_limit=LIMIT)
    elif mode == "inc_php":
        m = int(name.split("->")[1].split()[0])
        pigeon_major, _ = php_orders(m)
        st = bdd_incremental(cls, pigeon_major, node_limit=LIMIT)
    out.update(st)
    out["sec"] = time.time() - t0
    return out


if __name__ == "__main__":
    jobs = []
    for r in (10, 40, 160):
        n, cls = independent_triples(r)
        jobs += [(f"independent triples r={r}", n, cls, "be"), (f"independent triples r={r}", n, cls, "inc")]
    for n in (100, 400):
        _, cls = chain_formula(n, seed=1)
        jobs += [(f"chain (window 3) n={n}", n, cls, "be"), (f"chain (window 3) n={n}", n, cls, "inc")]
    for nv in (8, 16, 32, 64, 128):
        n, cls, _ = tseitin_random_cubic(nv, seed=nv)
        jobs.append((f"Tseitin cubic |V|={nv}", n, cls, "be"))
        if nv <= 32:
            jobs.append((f"Tseitin cubic |V|={nv}", n, cls, "inc"))
    for m in (3, 4, 5, 6, 7, 8, 10, 12, 14):
        n, cls = php(m + 1, m)
        jobs.append((f"PHP {m+1}->{m} (hole-major elimination)", n, cls, "be_php"))
        if m <= 8:
            jobs.append((f"PHP {m+1}->{m} (min-fill elimination)", n, cls, "be"))
            jobs.append((f"PHP {m+1}->{m} (no projection)", n, cls, "inc_php"))
    for m in (8, 12, 16, 20):
        n, cls = graph_php(m, 3, seed=m)
        jobs.append((f"graph-PHP m={m}", n, cls, "be"))
    for n in (30, 60, 90):
        _, cls = one_in_three_mixed(n, int(0.63 * n), seed=n)
        jobs.append((f"1-in-3 (XOR & 2-CNF) n={n} sat={cdcl(cls)[0]}", n, cls, "be"))
    for n in (20, 30, 40, 50, 60):
        for i in range(5):
            _, cls = random_unsat(n, i)
            jobs.append((f"random 3-CNF unsat n={n}", n, cls, "be"))
            jobs.append((f"random 3-CNF unsat n={n}", n, cls, "inc"))
    with Pool(12) as pool:
        res = pool.map(job, jobs, chunksize=1)
    print(f"{'family':42s} {'mode':>8s} {'vars':>5s} {'tw<=':>5s} {'status':>7s} {'peak nodes':>11s} "
          f"{'widest iface (vars: nodes)':>27s} {'nodes created':>14s} {'sec':>7s}")
    groups = {}
    for r in res:
        groups.setdefault((r["name"], r["mode"]), []).append(r)
    for (name, mode), rs in groups.items():
        lim = sum(1 for r in rs if r["status"] == "LIMIT")
        peak = int(statistics.median(r["peak"] for r in rs))
        tot = int(statistics.median(r["total"] for r in rs))
        tw = max(r["tw"] for r in rs)
        worst = max((r.get("worst", (0, 0)) for r in rs), key=lambda t: t[0])
        iface = f"{worst[0]}: {worst[1]}" if mode.startswith("be") else "-"
        status = rs[0]["status"] if len(rs) == 1 else (f"{lim}/5 LIM" if lim else rs[0]["status"])
        print(f"{name:42s} {mode:>8s} {rs[0]['n']:5d} {tw:5d} {status:>7s} {peak:11d} {iface:>27s} {tot:14d} "
              f"{max(r['sec'] for r in rs):7.1f}")
