"""E10 -- the complete candidate algorithm FRSD-HSC on the twelve mandatory
instance classes, with its three framework quantities

    D = distinct recursive states processed
    M = largest state (literal occurrences)
    U = largest work on a single state (elementary steps)

compared with CaDiCaL 1.9.5 (conflicts) and Kissat 4.0.4 (wall time).

Run:  .venv/bin/python experiments/e10_frsd_solver.py
"""
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import networkx as nx

from frsd.core import cdcl, ordering_principle, random_ksat, tseitin, xor_clauses
from frsd.families import (chain_formula, graph_php, independent_triples,
                           one_in_three_mixed, php, random_sat, random_unsat,
                           to_3cnf, tseitin_random_cubic)
from frsd.solver import FRSD

LIMIT = 150_000


def deceptive_planted(n, seed):
    """Hidden solution = all true, but most occurrences are negative, so local
    polarity statistics point away from it."""
    rng = random.Random(seed)
    cls = []
    for _ in range(int(3.6 * n)):
        a, b, c = rng.sample(range(1, n + 1), 3)
        cls.append((a, -b, -c))
    for _ in range(int(0.5 * n)):
        cls.append(tuple(sorted(rng.sample(range(1, n + 1), 3))))
    return n, cls


def tseitin_gates(nv, seed):
    """Tseitin on a random cubic graph with every parity constraint written through
    AND/OR gates (t = a&b, u = a|b, d = u&~t = a xor b), so that no clause pattern
    reveals the XORs."""
    G = nx.random_regular_graph(3, nv, seed=seed)
    while not nx.is_connected(G):
        seed += 1000003
        G = nx.random_regular_graph(3, nv, seed=seed)
    edges = list(G.edges())
    idx = {frozenset(e): i + 1 for i, e in enumerate(edges)}
    nvars = len(edges)
    cls = []
    for v in G.nodes():
        a, b, c = sorted(idx[frozenset((v, u))] for u in G.neighbors(v))
        t, u, d = nvars + 1, nvars + 2, nvars + 3
        nvars += 3
        cls += [(-t, a), (-t, b), (t, -a, -b), (u, -a), (u, -b), (-u, a, b), (-d, u), (-d, -t), (d, -u, t)]
        if v == 0:  # odd charge: (a xor b) xor c = 1, i.e. d != c
            cls += [(d, c), (-d, -c)]
        else:  # even charge: d == c
            cls += [(-d, c), (d, -c)]
    return nvars, cls


def torus_tseitin(k):
    G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(k, k, periodic=True))
    charge = {v: 0 for v in G.nodes()}
    charge[0] = 1
    n, cls, _ = tseitin(G, charge)
    return n, cls


def build():
    J = []

    def add(klass, name, inst, iso=False):
        n, cls = inst[0], inst[1]
        J.append((klass, name, n, cls, iso))

    add("1 single clause", "(a|b|c)", (3, [(1, 2, 3)]))
    add("2 two linked clauses", "(x|a|b)(~x|a|b)", (3, [(1, 2, 3), (-1, 2, 3)]))
    add("3 shared +/- variables", "4-clause example of the brief", (5, [(1, 2, 3), (-1, 2, 3), (4, -3, 5), (-4, -3, 5)]))
    add("3 shared +/- variables", "the same + (~a)(~c)  [unsat]", (5, [(1, 2, 3), (-1, 2, 3), (4, -3, 5), (-4, -3, 5), (-2,), (-5,)]))
    for r in (100, 1000):
        add("4 independent components", f"{r} disjoint 3-clauses", independent_triples(r))
    rng = random.Random(1)
    blocks, off = [], 0
    for b in range(150):
        _, cls = random_ksat(12, 50, 3, seed=b)
        blocks += [tuple((abs(l) + off) * (1 if l > 0 else -1) for l in c) for c in cls]
        off += 12
    add("4 independent components", "150 disjoint random blocks (12 vars each)", (off, blocks))
    for n in (60, 120, 240):
        add("5 misleading local structure", f"deceptive planted n={n}", deceptive_planted(n, n))
    for n in (200, 800):
        add("5 misleading local structure", f"chain (window 3) n={n}", chain_formula(n, seed=2, density=3.0))
    for nv in (20, 60, 200):
        add("6/9 Tseitin (no local contradiction)", f"cubic expander |V|={nv}", tseitin_random_cubic(nv, seed=nv)[:2])
    add("6/9 Tseitin (no local contradiction)", "5x5 torus (degree 4)", torus_tseitin(5))
    for n in (40, 60, 80, 100):
        add("7 random 3-SAT at threshold", f"unsat n={n}", random_unsat(n, 0))
        add("7 random 3-SAT at threshold", f"sat   n={n}", random_sat(n, 0))
    for m in (5, 7, 9):
        add("8 pigeonhole", f"PHP {m+1}->{m}", php(m + 1, m))
        add("8 pigeonhole", f"PHP {m+1}->{m} (iso states)", php(m + 1, m), iso=True)
    add("8 pigeonhole", "PHP 8->7 as 3-CNF", to_3cnf(*php(8, 7)))
    for n in (100, 200):
        _, cls = random_ksat(n, int(3.0 * n), 3, seed=n)
        add("10 high treewidth", f"random 3-SAT density 3.0 n={n}", (n, cls))
    for k in (6, 8, 10):
        add("11 short proofs, large width", f"ordering principle OP_{k}", ordering_principle(k))
        add("11 short proofs, large width", f"ordering principle OP_{k} as 3-CNF", to_3cnf(*ordering_principle(k)))
    for m in (10, 14, 18):
        add("12 adversarial", f"graph-PHP m={m} (random, 3 holes/pigeon)", graph_php(m, 3, seed=m))
        add("12 adversarial", f"graph-PHP m={m} (iso states)", graph_php(m, 3, seed=m), iso=True)
    for n in (40, 60, 80):
        add("12 adversarial", f"1-in-3 = XOR & 2-CNF, n={n}", one_in_three_mixed(n, int(0.63 * n), seed=n))
    for nv in (10, 16, 22):
        add("12 adversarial", f"Tseitin via AND/OR gates |V|={nv}", tseitin_gates(nv, nv))
    return J


def job(args):
    klass, name, n, cls, iso = args
    t0 = time.time()
    s = FRSD(probe="root", iso=iso, state_limit=LIMIT)
    res = s.solve(n, cls)
    t_frsd = time.time() - t0
    st = s.stats()
    truth, _, cst = cdcl(cls, conf_budget=5_000_000)
    t1 = time.time()
    kres = cdcl(cls, name="kissat404", conf_budget=5_000_000)[0]
    t_kis = time.time() - t1
    ok = (res is None) or (truth is None) or (res == truth)
    return dict(klass=klass, name=name, n=n, m=len(cls), res=res, D=st["D"], M=st["M"], U=st["U"],
                bases=st["bases"], tw=st["tw_bound"], sec=t_frsd, conflicts=cst.get("conflicts"),
                truth=truth, kissat=t_kis, ok=ok)


if __name__ == "__main__":
    J = build()
    with Pool(12) as pool:
        R = pool.map(job, J, chunksize=1)
    print(f"{'instance':46s} {'vars':>5s} {'answer':>7s} {'D':>8s} {'M':>6s} {'U':>8s} {'tw<=':>5s} {'sec':>6s} "
          f"{'CaDiCaL confl.':>14s} {'Kissat s':>8s}  base cases used")
    last = None
    for r in R:
        if r["klass"] != last:
            print(f"--- class {r['klass']}")
            last = r["klass"]
        ans = {True: "SAT", False: "UNSAT", None: "limit"}[r["res"]]
        d = str(r["D"]) if r["res"] is not None else f">{LIMIT}"
        bases = ", ".join(f"{k}:{v}" for k, v in sorted(r["bases"].items())) or "-"
        print(f"{r['name']:46s} {r['n']:5d} {ans:>7s} {d:>8s} {r['M']:6d} {r['U']:8d} {str(r['tw']) if r['tw'] is not None else '-':>5s} "
              f"{r['sec']:6.1f} {str(r['conflicts']):>14s} {r['kissat']:8.2f}  {bases}")
    bad = [r["name"] for r in R if not r["ok"]]
    print("\nanswers agree with CaDiCaL on every instance that finished:", not bad, bad)
