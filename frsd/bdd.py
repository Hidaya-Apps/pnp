"""A minimal reduced ordered BDD package and BDD-based symbolic elimination.

Used for Direction 4/5: *symbolic* interfaces and canonical merged states.
An OBDD node is one equivalence class of residual sub-problems (all partial
assignments of the earlier variables that leave the same residual function),
so the node count is precisely "number of distinct recursive states under
perfect semantic merging" for the chosen variable order.
"""
from __future__ import annotations

import sys
from collections import defaultdict

sys.setrecursionlimit(1_000_000)


class NodeLimit(Exception):
    pass


class BDD:
    def __init__(self, order, node_limit=3_000_000):
        self.order = list(order)
        self.level = {v: i for i, v in enumerate(self.order)}
        inf = len(self.order)
        self.lvl = [inf, inf]  # node 0 = False, node 1 = True
        self.lo = [0, 1]
        self.hi = [0, 1]
        self.unique = {}
        self._and = {}
        self._or = {}
        self._ex = {}
        self.node_limit = node_limit

    # ------------------------------------------------------------ nodes
    def mk(self, lvl, lo, hi):
        if lo == hi:
            return lo
        key = (lvl, lo, hi)
        u = self.unique.get(key)
        if u is None:
            u = len(self.lvl)
            if u > self.node_limit:
                raise NodeLimit()
            self.lvl.append(lvl)
            self.lo.append(lo)
            self.hi.append(hi)
            self.unique[key] = u
        return u

    def clause(self, c):
        node = 0
        for l in sorted(c, key=lambda l: -self.level[abs(l)]):
            lv = self.level[abs(l)]
            node = self.mk(lv, node, 1) if l > 0 else self.mk(lv, 1, node)
        return node

    # ------------------------------------------------------------ apply
    def AND(self, f, g):
        if f == g:
            return f
        if f == 0 or g == 0:
            return 0
        if f == 1:
            return g
        if g == 1:
            return f
        if f > g:
            f, g = g, f
        key = (f, g)
        r = self._and.get(key)
        if r is not None:
            return r
        lf, lg = self.lvl[f], self.lvl[g]
        if lf == lg:
            r = self.mk(lf, self.AND(self.lo[f], self.lo[g]), self.AND(self.hi[f], self.hi[g]))
        elif lf < lg:
            r = self.mk(lf, self.AND(self.lo[f], g), self.AND(self.hi[f], g))
        else:
            r = self.mk(lg, self.AND(f, self.lo[g]), self.AND(f, self.hi[g]))
        self._and[key] = r
        return r

    def OR(self, f, g):
        if f == g:
            return f
        if f == 1 or g == 1:
            return 1
        if f == 0:
            return g
        if g == 0:
            return f
        if f > g:
            f, g = g, f
        key = (f, g)
        r = self._or.get(key)
        if r is not None:
            return r
        lf, lg = self.lvl[f], self.lvl[g]
        if lf == lg:
            r = self.mk(lf, self.OR(self.lo[f], self.lo[g]), self.OR(self.hi[f], self.hi[g]))
        elif lf < lg:
            r = self.mk(lf, self.OR(self.lo[f], g), self.OR(self.hi[f], g))
        else:
            r = self.mk(lg, self.OR(f, self.lo[g]), self.OR(f, self.hi[g]))
        self._or[key] = r
        return r

    def exists(self, f, lv):
        """Existentially quantify the variable sitting at level lv."""
        if f < 2 or self.lvl[f] > lv:
            return f
        key = (f, lv)
        r = self._ex.get(key)
        if r is not None:
            return r
        if self.lvl[f] == lv:
            r = self.OR(self.lo[f], self.hi[f])
        else:
            r = self.mk(self.lvl[f], self.exists(self.lo[f], lv), self.exists(self.hi[f], lv))
        self._ex[key] = r
        return r

    # ------------------------------------------------------------ queries
    def size(self, f):
        seen = set()
        stack = [f]
        while stack:
            u = stack.pop()
            if u < 2 or u in seen:
                continue
            seen.add(u)
            stack.append(self.lo[u])
            stack.append(self.hi[u])
        return len(seen)

    def support(self, f):
        seen = set()
        lv = set()
        stack = [f]
        while stack:
            u = stack.pop()
            if u < 2 or u in seen:
                continue
            seen.add(u)
            lv.add(self.lvl[u])
            stack.append(self.lo[u])
            stack.append(self.hi[u])
        return {self.order[i] for i in lv}

    def total_nodes(self):
        return len(self.lvl) - 2


def bdd_incremental(clauses, var_order, clause_order=None, node_limit=3_000_000):
    """R_0 = True, R_i = R_{i-1} AND C_i  (pure 'Update' architecture, no projection).
    Returns dict(status, peak, total)."""
    bdd = BDD(var_order, node_limit)
    lvl = bdd.level
    if clause_order is None:
        clause_order = sorted(clauses, key=lambda c: (max(lvl[abs(l)] for l in c), min(lvl[abs(l)] for l in c)))
    f = 1
    peak = 0
    try:
        for c in clause_order:
            f = bdd.AND(f, bdd.clause(c))
            peak = max(peak, bdd.size(f))
            if f == 0:
                return {"status": "UNSAT", "peak": peak, "total": bdd.total_nodes()}
    except NodeLimit:
        return {"status": "LIMIT", "peak": peak, "total": bdd.total_nodes()}
    return {"status": "SAT", "peak": peak, "total": bdd.total_nodes()}


def bdd_bucket_elimination(clauses, elim_order, var_order=None, node_limit=3_000_000):
    """Symbolic interface dynamic programming (bucket elimination with OBDDs).

    Every clause sits in the bucket of its first-eliminated variable.  When a
    variable is eliminated, the bucket is conjoined and the variable is
    projected away; the result is the *symbolic interface relation* that is
    passed on to a later bucket.

    Returns dict(status, peak, total, max_iface_vars, max_iface_nodes)."""
    if var_order is None:
        var_order = list(reversed(elim_order))
    bdd = BDD(var_order, node_limit)
    pos = {v: i for i, v in enumerate(elim_order)}
    buckets = defaultdict(list)
    for c in clauses:
        buckets[min((abs(l) for l in c), key=pos.__getitem__)].append(bdd.clause(c))
    peak = 0
    max_iface_vars = 0
    max_iface_nodes = 0
    worst = (0, 0)  # (interface variables, nodes) at the widest interface
    try:
        for v in elim_order:
            fs = buckets.pop(v, None)
            if not fs:
                continue
            fs.sort(key=bdd.size)
            f = 1
            for g in fs:
                f = bdd.AND(f, g)
                peak = max(peak, bdd.size(f))
                if f == 0:
                    break
            if f == 0:
                return {"status": "UNSAT", "peak": peak, "total": bdd.total_nodes(),
                        "max_iface_vars": max_iface_vars, "max_iface_nodes": max_iface_nodes, "worst": worst}
            r = bdd.exists(f, bdd.level[v])
            sz = bdd.size(r)
            peak = max(peak, sz)
            if r == 0:
                return {"status": "UNSAT", "peak": peak, "total": bdd.total_nodes(),
                        "max_iface_vars": max_iface_vars, "max_iface_nodes": max_iface_nodes, "worst": worst}
            if r == 1:
                continue
            sup = bdd.support(r)
            if len(sup) > max_iface_vars:
                max_iface_vars = len(sup)
                worst = (len(sup), sz)
            max_iface_nodes = max(max_iface_nodes, sz)
            buckets[min(sup, key=pos.__getitem__)].append(r)
    except NodeLimit:
        return {"status": "LIMIT", "peak": peak, "total": bdd.total_nodes(),
                "max_iface_vars": max_iface_vars, "max_iface_nodes": max_iface_nodes, "worst": worst}
    return {"status": "SAT", "peak": peak, "total": bdd.total_nodes(),
            "max_iface_vars": max_iface_vars, "max_iface_nodes": max_iface_nodes, "worst": worst}
