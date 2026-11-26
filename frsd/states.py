"""Recursive-state architectures whose state counts we measure (Directions 1, 5).

* ``davis_putnam``     -- variable elimination by resolution (Obstacle C).
* ``memo_dpll``        -- Shannon recursion turned into a DAG by memoising
                          residual formulas (syntactic keys, optional
                          component splitting, optional isomorphism quotient).
"""
from __future__ import annotations

from collections import defaultdict

from .core import norm_cnf


# --------------------------------------------------------------------------
# Davis-Putnam elimination
# --------------------------------------------------------------------------


def davis_putnam(n, clauses, clause_limit=400_000, subsume=True):
    """Eliminate variables one by one by resolution (greedy min-growth order).
    Returns dict(status, peak_clauses, peak_width, eliminated)."""
    F = set()
    for c in clauses:
        s = frozenset(c)
        if not any(-l in s for l in s):
            F.add(s)
    occ = defaultdict(set)
    for c in F:
        for l in c:
            occ[l].add(c)
    remaining = {abs(l) for c in F for l in c}
    stats = {"status": None, "peak_clauses": len(F), "peak_width": max((len(c) for c in F), default=0),
             "eliminated": 0, "initial": len(F)}

    def remove(c):
        F.discard(c)
        for l in c:
            occ[l].discard(c)

    def add(c):
        if c in F:
            return
        if subsume:
            for l in c:
                for d in occ[l]:
                    if len(d) < len(c) and d <= c:
                        return
            victims = None
            # backward subsumption: any clause containing all of c
            l0 = min(c, key=lambda l: len(occ[l])) if c else None
            if l0 is not None:
                victims = [d for d in occ[l0] if len(d) > len(c) and c <= d]
                for d in victims:
                    remove(d)
        F.add(c)
        for l in c:
            occ[l].add(c)

    while remaining:
        if frozenset() in F:
            stats["status"] = "UNSAT"
            return stats
        v = min(remaining, key=lambda x: (len(occ[x]) * len(occ[-x]) - len(occ[x]) - len(occ[-x]), x))
        P, N = list(occ[v]), list(occ[-v])
        if len(P) * len(N) > 4 * clause_limit:
            stats["status"] = "LIMIT"
            stats["peak_clauses"] = max(stats["peak_clauses"], len(F) - len(P) - len(N) + len(P) * len(N))
            return stats
        new = []
        for p in P:
            pr = p - {v}
            for q in N:
                r = pr | (q - {-v})
                if any(-l in r for l in r):
                    continue
                new.append(r)
        for c in P + N:
            remove(c)
        for r in sorted(set(new), key=len):
            add(r)
        remaining.discard(v)
        stats["eliminated"] += 1
        stats["peak_clauses"] = max(stats["peak_clauses"], len(F))
        if F:
            stats["peak_width"] = max(stats["peak_width"], max(len(c) for c in F))
        if len(F) > clause_limit:
            stats["status"] = "LIMIT"
            return stats
    stats["status"] = "UNSAT" if frozenset() in F else "SAT"
    return stats


# --------------------------------------------------------------------------
# memoised DPLL
# --------------------------------------------------------------------------


def _simplify(clauses):
    """Unit propagation to fixpoint on a list of tuples.  Returns frozenset or None."""
    cls = list(clauses)
    while True:
        unit = None
        for c in cls:
            if len(c) == 0:
                return None
            if len(c) == 1:
                unit = c[0]
                break
        if unit is None:
            return frozenset(cls)
        nxt = []
        for c in cls:
            if unit in c:
                continue
            if -unit in c:
                c = tuple(l for l in c if l != -unit)
                if not c:
                    return None
            nxt.append(c)
        cls = nxt


def _components(F):
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for c in F:
        vs = [abs(l) for l in c]
        for v in vs:
            parent.setdefault(v, v)
        r = find(vs[0])
        for v in vs[1:]:
            parent[find(v)] = r
    groups = defaultdict(list)
    for c in F:
        groups[find(abs(c[0]))].append(c)
    return [frozenset(g) for g in groups.values()]


def canonical_key(F):
    """Canonical form of a clause set up to renaming of literals (variable
    permutations and polarity flips), via nauty."""
    import pynauty

    lits = sorted({l for c in F for l in c} | {-l for c in F for l in c})
    idx = {l: i for i, l in enumerate(lits)}
    nl = len(lits)
    cl = list(F)
    adj = defaultdict(list)
    for l in lits:
        if l > 0:
            adj[idx[l]].append(idx[-l])
    for j, c in enumerate(cl):
        for l in c:
            adj[nl + j].append(idx[l])
    g = pynauty.Graph(nl + len(cl), adjacency_dict=adj, vertex_coloring=[set(range(nl)), set(range(nl, nl + len(cl)))])
    return (nl, len(cl), pynauty.certificate(g))


def memo_dpll(n, clauses, order=None, components=True, iso=False, cache=True, state_limit=2_000_000):
    """Exact SAT decision by Shannon recursion with state merging.

    A *state* is a residual formula (after unit propagation).  Two branches
    that reach the same residual formula share one state.  With iso=True two
    residual formulas that differ only by renaming literals also share a state.

    Returns dict(result, states, max_state_lits, hits)."""
    rank = None
    if order is not None:
        rank = {v: i for i, v in enumerate(order)}
    memo = {}
    stats = {"result": None, "states": 0, "max_state_lits": 0, "hits": 0}

    class Limit(Exception):
        pass

    def solve(F):
        if not F:
            return True
        key = None
        if cache:
            key = canonical_key(F) if iso else F
            r = memo.get(key)
            if r is not None:
                stats["hits"] += 1
                return r
        stats["states"] += 1
        if stats["states"] > state_limit:
            raise Limit()
        size = sum(len(c) for c in F)
        if size > stats["max_state_lits"]:
            stats["max_state_lits"] = size
        res = None
        if components:
            comps = _components(F)
            if len(comps) > 1:
                res = True
                for comp in sorted(comps, key=len):
                    if not solve(comp):
                        res = False
                        break
        if res is None:
            if rank is not None:
                v = min((abs(l) for c in F for l in c), key=rank.__getitem__)
            else:
                cnt = defaultdict(int)
                for c in F:
                    w = 4 if len(c) == 2 else 1
                    for l in c:
                        cnt[abs(l)] += w
                v = max(cnt, key=lambda x: (cnt[x], -x))
            res = False
            for lit in (v, -v):
                G = _simplify([tuple(l for l in c if l != -lit) for c in F if lit not in c])
                if G is None:
                    continue
                if solve(G):
                    res = True
                    break
        if cache:
            memo[key] = res
        return res

    F0 = _simplify(norm_cnf(clauses))
    try:
        stats["result"] = False if F0 is None else solve(F0)
    except Limit:
        stats["result"] = None
    return stats
