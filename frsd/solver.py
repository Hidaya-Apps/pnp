"""FRSD-HSC: the complete candidate algorithm of the investigation (Part F).

An exact, always-terminating decision procedure assembled from the mechanisms
that survived the attack rounds:

    state        = a residual clause set, closed under unit propagation
    Update       = unit propagation + (optional) failed-literal probing
    base cases   = 2-CNF (SCC), Horn / dual-Horn / renamable Horn, affine (Gauss)
    structure    = variable-disjoint components are solved independently;
                   branching follows a separator (elimination) order so that
                   components appear early  (= recursive interface decomposition)
    compression  = states are shared when equal (optionally: equal up to
                   renaming of literals, via a canonical form)

It records exactly the three quantities of the FRSD-HSC framework:
    D = number of distinct states that had to be processed
    M = size of the largest state (literal occurrences)
    U = largest amount of work spent on one state (elementary steps)

Correctness does not depend on any unproved assumption.  Polynomial running
time is NOT claimed: D is exponential on the adversarial families of E10.
"""
from __future__ import annotations

import itertools
from collections import defaultdict

from .core import UP, elimination_order, extract_xors, gauss_gf2, norm_cnf, solve_2sat
from .states import _components, _simplify, canonical_key


class StateLimit(Exception):
    pass


def _compress(F):
    """Rename variables of F to 1..k.  Returns (k, clauses)."""
    ren = {}
    out = []
    for c in F:
        d = []
        for l in c:
            v = abs(l)
            if v not in ren:
                ren[v] = len(ren) + 1
            d.append(ren[v] if l > 0 else -ren[v])
        out.append(tuple(d))
    return len(ren), out


def base_case(F):
    """If F (unit-free, non-empty) lies in a tractable class return (class, satisfiable)."""
    width = 0
    horn = dual = True
    for c in F:
        if len(c) > width:
            width = len(c)
        pos = sum(1 for l in c if l > 0)
        if pos > 1:
            horn = False
        if len(c) - pos > 1:
            dual = False
    if width <= 2:
        k, cls = _compress(F)
        return "2-SAT", solve_2sat(k, cls) is not None
    if horn:
        return "Horn", True  # no unit clauses: the all-false assignment satisfies F
    if dual:
        return "dual-Horn", True
    xors, rest = extract_xors(F)
    if xors:
        consistent = gauss_gf2(xors)[0]
        if not rest:
            return "affine", consistent
        if not consistent:
            return "affine core", False  # a tractable sub-formula is already contradictory
    two = [c for c in F if len(c) <= 2]
    if two:
        k2, cls2 = _compress(two)
        if solve_2sat(k2, cls2) is None:
            return "2-SAT core", False
    # renamable Horn (Lewis): 2-SAT on all 2-subclauses
    k, cls = _compress(F)
    two = set()
    for c in cls:
        for a, b in itertools.combinations(c, 2):
            two.add((a, b))
    if solve_2sat(k, list(two)) is not None:
        return "renamable-Horn", True
    return None


def failed_literals(F):
    """One polynomial inference pass (PP_1): returns simplified F, or None if refuted."""
    F_list = list(F)
    k, cls = _compress(F_list)
    up = UP(k, cls)
    if not up.ok:
        return None, 0
    work = 0
    changed = True
    while changed:
        changed = False
        for v in range(1, k + 1):
            for lit in (v, -v):
                if up.val[v] != 0:
                    break
                mk = up.mark()
                ok = up.assume((lit,))
                work += len(up.trail) - mk
                up.backtrack(mk)
                if not ok:
                    if not up.add_clause((-lit,)):
                        return None, work
                    changed = True
    if not up.trail:
        return F, work
    # rebuild the simplified residual, keeping the ORIGINAL variable names
    # (_compress numbers variables in order of first occurrence, so the two
    #  clause lists are aligned position by position)
    out = []
    for c_orig, c in zip(F_list, cls):
        if any(up.value(l) == 1 for l in c):
            continue
        out.append(tuple(lo for lo, l in zip(c_orig, c) if up.value(l) == 0))
    return _simplify(out), work


class FRSD:
    def __init__(self, probe="root", iso=False, components=True, bases=True, cache=True,
                 static_order_width=25, state_limit=300_000):
        self.probe = probe  # "none" | "root" | "all"
        self.iso = iso
        self.components = components
        self.bases = bases
        self.cache = cache
        self.static_order_width = static_order_width
        self.state_limit = state_limit

    def solve(self, n, clauses):
        self.memo = {}
        self.D = 0
        self.M = 0
        self.U = 0
        self.hits = 0
        self.base_hits = defaultdict(int)
        self.branches = 0
        self.rank = None
        self.width = None
        F0 = _simplify(norm_cnf(clauses))
        if F0 is None:
            return False
        if self.probe in ("root", "all") and F0:
            F0, work = failed_literals(F0)
            self.U = max(self.U, work)
            if F0 is None:
                return False
        if F0:
            order, width = elimination_order(list(F0))
            self.width = width
            if width <= self.static_order_width:
                self.rank = {v: i for i, v in enumerate(reversed(order))}
        try:
            return self._solve(F0, True)
        except StateLimit:
            return None

    def _solve(self, F, at_root=False):
        if not F:
            return True
        key = None
        if self.cache:
            key = canonical_key(F) if self.iso else F
            r = self.memo.get(key)
            if r is not None:
                self.hits += 1
                return r
        self.D += 1
        if self.D > self.state_limit:
            raise StateLimit()
        size = sum(len(c) for c in F)
        work = size
        if size > self.M:
            self.M = size
        res = None
        if self.bases:
            bc = base_case(F)
            work += size
            if bc is not None:
                self.base_hits[bc[0]] += 1
                res = bc[1]
        if res is None and self.components:
            comps = _components(F)
            if len(comps) > 1:
                res = True
                for comp in sorted(comps, key=len):
                    if not self._solve(comp):
                        res = False
                        break
        if res is None and self.probe == "all" and not at_root:
            G, w = failed_literals(F)
            work += w
            if G is None:
                res = False
            elif G != F and len({abs(l) for c in G for l in c}) < len({abs(l) for c in F for l in c}):
                res = self._solve(G)
        if res is None:
            if self.rank is not None:
                v = min((abs(l) for c in F for l in c), key=self.rank.__getitem__)
            else:
                cnt = defaultdict(int)
                for c in F:
                    w = 4 if len(c) == 2 else 1
                    for l in c:
                        cnt[abs(l)] += w
                v = max(cnt, key=lambda x: (cnt[x], -x))
            self.branches += 1
            res = False
            for lit in (v, -v):
                G = _simplify([tuple(l for l in c if l != -lit) for c in F if lit not in c])
                work += size
                if G is None:
                    continue
                if self._solve(G):
                    res = True
                    break
        if work > self.U:
            self.U = work
        if self.cache:
            self.memo[key] = res
        return res

    def stats(self):
        return {"D": self.D, "M": self.M, "U": self.U, "hits": self.hits, "branches": self.branches,
                "bases": dict(self.base_hits), "tw_bound": self.width}
