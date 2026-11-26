"""E2 -- exact size of the smallest FLAT disjunction of 2-CNFs equivalent to
r variable-disjoint 3-clauses  F_r = AND_i (a_i | b_i | c_i).

Theory (see report, Lemma D1):  the minimum number t(r) of 2-CNF pieces equals
kappa(r) = the minimum number of 'boxes' A_1 x ... x A_r (|A_i| = 2) covering
[3]^r, equivalently the minimum |M|, M subset of [3]^r, such that every point
p has some m in M that differs from p in EVERY coordinate.

This script
  * computes kappa(r) exactly for small r with a SAT solver (and certifies the
    lower bound by an UNSAT answer for kappa(r)-1 pieces),
  * turns each optimal M into explicit 2-CNFs and verifies on the full truth
    table that their union is exactly the solution set of F_r,
  * for r = 1 verifies by brute force over ALL relations that no single
    bijunctive relation works.

Run:  .venv/bin/python experiments/e02_flat_cover.py [max_r_exact]
"""
import itertools
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from pysat.card import CardEnc, EncType
from pysat.solvers import Solver

from frsd.core import truth_table

MAX_R = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def points(r):
    return list(itertools.product(range(3), repeat=r))


def cover_exists(r, k, budget=None):
    """Is there M of size <= k (containing 0^r, w.l.o.g. by symmetry) such that
    every p has an m in M with m_i != p_i for all i?  Returns M or None (or 'unknown')."""
    pts = points(r)
    var = {m: i + 1 for i, m in enumerate(pts)}
    clauses = [[var[pts[0]]]]  # symmetry: the group acts transitively on points
    for p in pts:
        clauses.append([var[m] for m in pts if all(a != b for a, b in zip(m, p))])
    card = CardEnc.atmost(lits=list(var.values()), bound=k, top_id=len(pts), encoding=EncType.seqcounter)
    clauses.extend(card.clauses)
    with Solver(name="cadical195", bootstrap_with=clauses) as s:
        if budget:
            s.conf_budget(budget)
            res = s.solve_limited(expect_interrupt=False)
        else:
            res = s.solve()
        if res is None:
            return "unknown"
        if not res:
            return None
        model = set(l for l in s.get_model() if l > 0)
        return [m for m in pts if var[m] in model]


def greedy_cover(r):
    pts = points(r)
    uncovered = set(pts)
    M = []
    while uncovered:
        best = max(pts, key=lambda m: sum(1 for p in uncovered if all(a != b for a, b in zip(m, p))))
        M.append(best)
        uncovered -= {p for p in uncovered if all(a != b for a, b in zip(best, p))}
    return M


def verify_cover_as_2cnfs(r, M):
    """Each m in M gives the 2-CNF  G_m = AND_i (two literals of block i other than m_i).
    Check: union of sol(G_m) == sol(F_r) on the full truth table (3r variables)."""
    n = 3 * r
    F = truth_table(n, [(3 * i + 1, 3 * i + 2, 3 * i + 3) for i in range(r)])
    union = np.zeros(1 << n, dtype=bool)
    for m in M:
        G = [tuple(3 * i + 1 + j for j in range(3) if j != m[i]) for i in range(r)]
        union |= truth_table(n, G)
    return bool(np.array_equal(union, F))


print("r | 3^r | (3/2)^r | recursive LB ceil(3k/2) | exact kappa(r) | greedy UB | (3/2)^r(1+r ln2) | union==F_r verified")
rec_lb = 2
exact_prev = None
for r in range(1, 9):
    t0 = time.time()
    frac = 1.5 ** r
    if r > 1:
        rec_lb = math.ceil(1.5 * (exact_prev if exact_prev else rec_lb))
    g = greedy_cover(r) if r <= 7 else None
    exact = None
    M = None
    status = ""
    if r <= MAX_R:
        k = rec_lb
        while True:
            res = cover_exists(r, k, budget=4_000_000)
            if res == "unknown":
                status = f"(search for k={k} hit the conflict budget; exact value not certified)"
                break
            if res is not None:
                exact, M = k, res
                break
            k += 1
        # the loop started at a proven lower bound and every smaller k returned UNSAT,
        # so `exact` is certified optimal when found.
    ver = ""
    if M is not None and 3 * r <= 21:
        ver = "yes" if verify_cover_as_2cnfs(r, M) else "NO!"
    elif g is not None and 3 * r <= 21:
        ver = "greedy cover: " + ("yes" if verify_cover_as_2cnfs(r, g) else "NO!")
    exact_prev = exact
    ub = frac * (1 + r * math.log(2))
    print(f"{r} | {3**r:5d} | {frac:8.2f} | {rec_lb:5d} | {str(exact) if exact else '?':>5s} | "
          f"{len(g) if g else '?':>4} | {ub:8.1f} | {ver} {status} [{time.time()-t0:.1f}s]")
    if M is not None and r <= 3:
        print("    optimal M (the letter excluded in each block, 0=a,1=b,2=c):", M)

# ---------------------------------------------------------------------------
# Independent brute-force certification that does NOT use the box argument:
# search for a cover of sol(F_r) by k arbitrary majority-closed subsets.
# (majority-closed subsets of {0,1}^n are exactly the 2-CNF-definable relations.)
# ---------------------------------------------------------------------------


def maj(p, q, r_):
    return (p & q) | (p & r_) | (q & r_)


def close_add(A, x, S):
    """Majority-closure of A + {x}; returns the new closed set or None if it leaves S."""
    A = set(A)
    work = [x]
    while work:
        w = work.pop()
        if w in A:
            continue
        if w not in S:
            return None
        cur = list(A)
        A.add(w)
        for i, y in enumerate(cur):
            for z in cur[i:]:
                mm = maj(w, y, z)
                if mm not in A:
                    if mm not in S:
                        return None
                    work.append(mm)
    return A


def cover_by_closed_sets(S, k, deadline):
    S = set(S)
    order = sorted(S)
    nodes = 0

    def rec(pieces):
        nonlocal nodes
        nodes += 1
        if time.time() > deadline:
            raise TimeoutError
        covered = set().union(*pieces) if pieces else set()
        nxt = next((p for p in order if p not in covered), None)
        if nxt is None:
            return True
        tried_empty = False
        for i in range(len(pieces)):
            if not pieces[i]:
                if tried_empty:
                    continue  # empty pieces are interchangeable
                tried_empty = True
            newp = close_add(pieces[i], nxt, S)
            if newp is not None:
                if rec(pieces[:i] + [newp] + pieces[i + 1:]):
                    return True
        return False

    return rec([set() for _ in range(k)]), nodes


print("\nIndependent brute force over arbitrary majority-closed (= 2-CNF) pieces:")
for r, ks in ((1, (1, 2)), (2, (2, 3)), (3, (4, 5))):
    n = 3 * r
    S = [int(i) for i in np.nonzero(truth_table(n, [(3 * i + 1, 3 * i + 2, 3 * i + 3) for i in range(r)]))[0]]
    for k in ks:
        t0 = time.time()
        try:
            ans, nodes = cover_by_closed_sets(S, k, time.time() + 600)
            print(f"  r={r}: cover of the {len(S)} solutions by {k} 2-CNF relation(s) exists? {ans}   "
                  f"[{nodes} search nodes, {time.time()-t0:.1f}s]")
        except TimeoutError:
            print(f"  r={r}, k={k}: search timed out (not certified by brute force)")
