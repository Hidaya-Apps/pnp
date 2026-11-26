"""Benchmark families used by the experiments (the 12 mandatory test classes)."""
from __future__ import annotations

import random

from .core import (cdcl, chain_formula, independent_triples, ordering_principle,
                   php, random_ksat, to_3cnf, tseitin_random_cubic, xor_clauses)

THRESHOLD = 4.26  # empirical satisfiability threshold of random 3-SAT


def random_unsat(n, idx, ratio=THRESHOLD):
    """idx-th unsatisfiable random 3-CNF with n variables at the given density."""
    seed = 0
    got = -1
    while True:
        seed += 1
        _, cls = random_ksat(n, int(round(ratio * n)), 3, seed=7919 * n + seed)
        if cdcl(cls)[0] is False:
            got += 1
            if got == idx:
                return n, cls


def random_sat(n, idx, ratio=THRESHOLD):
    seed = 0
    got = -1
    while True:
        seed += 1
        _, cls = random_ksat(n, int(round(ratio * n)), 3, seed=104729 * n + seed)
        if cdcl(cls)[0] is True:
            got += 1
            if got == idx:
                return n, cls


def graph_php(m, degree=3, seed=0):
    """Pigeonhole on a random bipartite graph: m+1 pigeons, m holes, every pigeon
    may only use `degree` random holes.  A genuine 3-CNF when degree = 3, has no
    symmetry, and stays resolution-hard when the graph expands."""
    rng = random.Random(seed)
    var = {}
    clauses = []
    holes_of = []
    for i in range(m + 1):
        hs = rng.sample(range(m), min(degree, m))
        holes_of.append(hs)
        for j in hs:
            var[(i, j)] = len(var) + 1
        clauses.append(tuple(var[(i, j)] for j in hs))
    for j in range(m):
        ps = [i for i in range(m + 1) if j in holes_of[i]]
        for a in range(len(ps)):
            for b in range(a + 1, len(ps)):
                clauses.append((-var[(ps[a], j)], -var[(ps[b], j)]))
    return len(var), clauses


def php_orders(m):
    """(variable order pigeon-major, elimination order hole-major) for PHP^{m+1}_m."""
    pigeons, holes = m + 1, m
    var = lambda i, j: i * holes + j + 1
    pigeon_major = [var(i, j) for i in range(pigeons) for j in range(holes)]
    hole_major = [var(i, j) for j in range(holes) for i in range(pigeons)]
    return pigeon_major, hole_major


def one_in_three_mixed(n, m, seed=0):
    """Random positive 1-in-3 SAT written as (affine block) AND (2-CNF block)."""
    rng = random.Random(seed)
    cls = []
    for _ in range(m):
        a, b, c = rng.sample(range(1, n + 1), 3)
        cls.extend(xor_clauses(sorted((a, b, c)), 1))
        cls.extend([(-a, -b), (-a, -c), (-b, -c)])
    return n, cls


__all__ = [
    "THRESHOLD", "random_unsat", "random_sat", "graph_php", "php_orders", "one_in_three_mixed",
    "php", "to_3cnf", "tseitin_random_cubic", "independent_triples", "chain_formula", "ordering_principle",
]
