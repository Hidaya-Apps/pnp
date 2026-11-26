"""Algebraic refutations by linearisation (Direction 6).

A clause C is the polynomial equation  f_C = PROD_{l in C} (1 - l) = 0  where a
positive literal x contributes the factor (1 - x) and a negative literal the
factor x.  Working modulo x^2 = x (multilinear polynomials) over GF(p), a
degree-d Nullstellensatz certificate of unsatisfiability is an identity

        1  =  SUM_C  g_C * f_C ,        deg(g_C) + |C| <= d .

Treating every multilinear monomial of degree <= d as a fresh unknown makes
this a linear system: polynomial time for fixed d, n^{O(d)} in general.
``ns_degree`` returns the least d for which a certificate exists.
"""
from __future__ import annotations

import itertools

import numpy as np


def clause_poly(c, p):
    poly = {0: 1}
    for l in c:
        bit = 1 << (abs(l) - 1)
        new = {}
        if l > 0:  # factor (1 - x)
            for m, a in poly.items():
                new[m] = (new.get(m, 0) + a) % p
                new[m | bit] = (new.get(m | bit, 0) - a) % p
        else:  # factor x
            for m, a in poly.items():
                new[m | bit] = (new.get(m | bit, 0) + a) % p
        poly = {m: a for m, a in new.items() if a}
    return poly


def _rows(n, clauses, d, p):
    """Yield the polynomials m * f_C (as dict mask -> coeff) of degree <= d."""
    allv = list(range(n))
    for c in clauses:
        if len(c) > d:
            continue
        f = clause_poly(c, p)
        inside = {abs(l) - 1 for l in c}
        outside = [v for v in allv if v not in inside]
        for k in range(0, d - len(c) + 1):
            for vs in itertools.combinations(outside, k):
                mm = 0
                for v in vs:
                    mm |= 1 << v
                yield {m | mm: a for m, a in f.items()}


def _monomial_index(n, d):
    idx = {0: 0}
    for k in range(1, d + 1):
        for vs in itertools.combinations(range(n), k):
            mm = 0
            for v in vs:
                mm |= 1 << v
            idx[mm] = len(idx)
    return idx


def ns_refutable_gf2(n, clauses, d):
    idx = _monomial_index(n, d)
    basis = {}
    for poly in _rows(n, clauses, d, 2):
        r = 0
        for m in poly:
            r ^= 1 << idx[m]
        while r:
            hb = r.bit_length() - 1
            b = basis.get(hb)
            if b is None:
                basis[hb] = r
                if hb == 0:
                    return True  # the constant polynomial 1 is in the span
                break
            r ^= b
    return False


def ns_refutable_gfp(n, clauses, d, p):
    idx = _monomial_index(n, d)
    ncol = len(idx)
    rows = list(_rows(n, clauses, d, p))
    A = np.zeros((len(rows), ncol), dtype=np.int16)
    for i, poly in enumerate(rows):
        for m, a in poly.items():
            A[i, ncol - 1 - idx[m]] = a  # constant monomial goes to the LAST column
    inv = {a: pow(a, -1, p) for a in range(1, p)}
    r = 0
    nrows = A.shape[0]
    for col in range(ncol - 1):
        if r >= nrows:
            break
        nz = np.nonzero(A[r:, col])[0]
        if len(nz) == 0:
            continue
        piv = r + int(nz[0])
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        A[r] = (A[r] * inv[int(A[r, col])]) % p
        below = A[r + 1:, col].copy()
        sel = np.nonzero(below)[0]
        if len(sel):
            A[r + 1 + sel] = (A[r + 1 + sel] - np.outer(below[sel], A[r])) % p
        r += 1
    # rows from r on are zero on every non-constant monomial
    return bool(np.any(A[r:, ncol - 1] != 0))


def ns_degree(n, clauses, p=2, dmax=8):
    """Least d <= dmax admitting a degree-d multilinear Nullstellensatz refutation
    over GF(p); returns dmax+1 if there is none up to dmax."""
    for d in range(1, dmax + 1):
        ok = ns_refutable_gf2(n, clauses, d) if p == 2 else ns_refutable_gfp(n, clauses, d, p)
        if ok:
            return d
    return dmax + 1
