"""Core CNF utilities for the FRSD-HSC investigation.

Conventions
-----------
* A literal is a non-zero int (DIMACS style): +v is variable v, -v its negation.
* A clause is a tuple of literals without duplicates/tautologies.
* A CNF is (nvars, list_of_clauses).

Everything here is deliberately simple and self-contained so that each
experiment can be audited by reading one short file.
"""
from __future__ import annotations

import itertools
import random
from collections import defaultdict

import numpy as np

# --------------------------------------------------------------------------
# clause utilities
# --------------------------------------------------------------------------


def norm_clause(lits):
    """Sorted duplicate-free clause, or None if tautological."""
    s = set(lits)
    for l in s:
        if -l in s:
            return None
    return tuple(sorted(s, key=lambda l: (abs(l), l)))


def norm_cnf(clauses):
    out = set()
    for c in clauses:
        nc = norm_clause(c)
        if nc is not None:
            out.add(nc)
    return sorted(out, key=lambda c: (len(c), tuple(abs(l) for l in c), c))


def variables(clauses):
    return sorted({abs(l) for c in clauses for l in c})


def num_lits(clauses):
    return sum(len(c) for c in clauses)


def condition(clauses, lit):
    """F|lit : drop satisfied clauses, remove falsified literal."""
    out = []
    for c in clauses:
        if lit in c:
            continue
        if -lit in c:
            out.append(tuple(l for l in c if l != -lit))
        else:
            out.append(c)
    return out


def evaluate(clauses, assign):
    """assign: dict var -> bool (total on the variables of the clauses)."""
    return all(any(assign[abs(l)] == (l > 0) for l in c) for c in clauses)


# --------------------------------------------------------------------------
# brute force (truth tables)
# --------------------------------------------------------------------------


def truth_table(n, clauses):
    """bool array of length 2^n; bit (v-1) of the index is the value of var v."""
    N = 1 << n
    idx = np.arange(N, dtype=np.uint32)
    tt = np.ones(N, dtype=bool)
    cols = {}

    def col(v):
        if v not in cols:
            cols[v] = ((idx >> np.uint32(v - 1)) & np.uint32(1)).astype(bool)
        return cols[v]

    for c in clauses:
        acc = np.zeros(N, dtype=bool)
        for l in c:
            acc |= col(abs(l)) if l > 0 else ~col(abs(l))
        tt &= acc
    return tt


def brute_sat(n, clauses):
    return bool(truth_table(n, clauses).any())


def count_models(n, clauses):
    return int(truth_table(n, clauses).sum())


# --------------------------------------------------------------------------
# generators
# --------------------------------------------------------------------------


def random_ksat(n, m, k=3, seed=0):
    rng = random.Random(seed)
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(1, n + 1), k)
        clauses.append(norm_clause(v if rng.random() < 0.5 else -v for v in vs))
    return n, clauses


def php(pigeons, holes):
    """Pigeonhole principle PHP^pigeons_holes. var(i,j): pigeon i sits in hole j."""

    def var(i, j):
        return i * holes + j + 1

    clauses = [tuple(var(i, j) for j in range(holes)) for i in range(pigeons)]
    for j in range(holes):
        for i in range(pigeons):
            for k in range(i + 1, pigeons):
                clauses.append((-var(i, j), -var(k, j)))
    return pigeons * holes, clauses


def to_3cnf(n, clauses):
    """Standard satisfiability-preserving splitting of wide clauses (k-SAT -> 3-SAT)."""
    out = []
    nv = n
    for c in clauses:
        c = list(c)
        while len(c) > 3:
            nv += 1
            out.append((c[0], c[1], nv))
            c = [-nv] + c[2:]
        out.append(tuple(c))
    return nv, out


def xor_clauses(vs, rhs):
    """CNF of  XOR(vs) = rhs  (2^(k-1) clauses of width k)."""
    out = []
    for signs in itertools.product((0, 1), repeat=len(vs)):
        if sum(signs) % 2 != rhs:  # this assignment violates the parity -> forbid it
            out.append(tuple(-v if s else v for v, s in zip(vs, signs)))
    return out


def tseitin(G, charge):
    """Tseitin formula of graph G (networkx) with vertex charges {v: 0/1}.

    One variable per edge; vertex v demands XOR(incident edges) = charge[v].
    Unsatisfiable iff some connected component has odd total charge.
    Returns (nvars, clauses, edge_index).
    """
    edges = list(G.edges())
    idx = {frozenset(e): i + 1 for i, e in enumerate(edges)}
    clauses = []
    for v in G.nodes():
        ev = sorted(idx[frozenset((v, u))] for u in G.neighbors(v))
        clauses.extend(xor_clauses(ev, charge[v]))
    return len(edges), clauses, idx


def tseitin_random_cubic(nv, seed=0, odd=True):
    import networkx as nx

    s = seed
    while True:
        G = nx.random_regular_graph(3, nv, seed=s)
        if nx.is_connected(G):
            break
        s += 1000003
    charge = {v: 0 for v in G.nodes()}
    if odd:
        charge[0] = 1
    n, clauses, _ = tseitin(G, charge)
    return n, clauses, G


def independent_triples(r):
    """r variable-disjoint positive 3-clauses."""
    return 3 * r, [(3 * i + 1, 3 * i + 2, 3 * i + 3) for i in range(r)]


def chain_formula(n, seed=0, window=3, density=2.0):
    """Random 3-CNF whose clauses only touch variables within a sliding window
    (bounded pathwidth ~ window).  Used as a 'small interface' family."""
    rng = random.Random(seed)
    clauses = []
    m = int(density * n)
    for _ in range(m):
        start = rng.randrange(1, n - window + 1)
        vs = rng.sample(range(start, start + window + 1), 3)
        clauses.append(norm_clause(v if rng.random() < 0.5 else -v for v in vs))
    return n, clauses


def ordering_principle(n):
    """GT_n / ordering principle: a total order on n elements without a minimum.
    Polynomial-size resolution refutations exist but they need large width."""

    index = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                index[(i, j)] = len(index) + 1

    def x(i, j):  # x(i,j) true means "i precedes j"
        return index[(i, j)]

    clauses = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if i < j:
                clauses.append((x(i, j), x(j, i)))  # totality
                clauses.append((-x(i, j), -x(j, i)))  # antisymmetry
            for k in range(n):
                if k == i or k == j:
                    continue
                clauses.append((-x(i, j), -x(j, k), x(i, k)))  # transitivity
    for j in range(n):
        clauses.append(tuple(x(i, j) for i in range(n) if i != j))  # j is not minimal
    return len(index), clauses


# --------------------------------------------------------------------------
# tractable base cases
# --------------------------------------------------------------------------


def solve_2sat(n, clauses):
    """Aspvall-Plass-Tarjan: clauses of width <= 2.  Returns dict var->bool or None."""

    def node(l):
        return 2 * (abs(l) - 1) + (1 if l < 0 else 0)

    N = 2 * n
    adj = [[] for _ in range(N)]
    for c in clauses:
        if len(c) == 0:
            return None
        if len(c) == 1:
            a = b = c[0]
        elif len(c) == 2:
            a, b = c
        else:
            raise ValueError("solve_2sat: clause wider than 2")
        adj[node(-a)].append(node(b))
        adj[node(-b)].append(node(a))
    index = [-1] * N
    low = [0] * N
    comp = [-1] * N
    onstack = [False] * N
    stack = []
    counter = 0
    ncomp = 0
    for s in range(N):
        if index[s] != -1:
            continue
        index[s] = low[s] = counter
        counter += 1
        stack.append(s)
        onstack[s] = True
        work = [(s, 0)]
        while work:
            v, i = work[-1]
            if i < len(adj[v]):
                work[-1] = (v, i + 1)
                w = adj[v][i]
                if index[w] == -1:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    onstack[w] = True
                    work.append((w, 0))
                elif onstack[w]:
                    if index[w] < low[v]:
                        low[v] = index[w]
            else:
                work.pop()
                if work:
                    u = work[-1][0]
                    if low[v] < low[u]:
                        low[u] = low[v]
                if low[v] == index[v]:
                    while True:
                        w = stack.pop()
                        onstack[w] = False
                        comp[w] = ncomp
                        if w == v:
                            break
                    ncomp += 1
    assign = {}
    for v in range(1, n + 1):
        a, b = comp[2 * (v - 1)], comp[2 * (v - 1) + 1]
        if a == b:
            return None
        assign[v] = a < b  # Tarjan emits SCCs in reverse topological order
    return assign


def is_2cnf(clauses):
    return all(len(c) <= 2 for c in clauses)


def is_horn(clauses):
    return all(sum(1 for l in c if l > 0) <= 1 for c in clauses)


def is_dual_horn(clauses):
    return all(sum(1 for l in c if l < 0) <= 1 for c in clauses)


def renamable_horn(n, clauses):
    """Lewis 1978: F is renamable Horn iff the 2-CNF of all 2-subclauses is satisfiable.
    Returns the set of variables to flip, or None."""
    two = set()
    for c in clauses:
        for a, b in itertools.combinations(c, 2):
            two.add((a, b))
    sol = solve_2sat(n, list(two))
    if sol is None:
        return None
    return {v for v, val in sol.items() if val}


def extract_xors(clauses, max_arity=8):
    """Recognise XOR constraints hidden in CNF.  Returns (xors, rest) where
    xors is a list of (tuple_of_vars, rhs)."""
    groups = defaultdict(set)
    for c in clauses:
        nc = norm_clause(c)
        if nc is not None:
            groups[tuple(abs(l) for l in nc)].add(nc)
    xors, rest = [], []
    for vs, cs in groups.items():
        k = len(vs)
        by_par = {0: [], 1: []}
        for c in cs:
            by_par[sum(1 for l in c if l < 0) % 2].append(c)
        for par in (0, 1):
            if 1 <= k <= max_arity and len(by_par[par]) == 2 ** (k - 1):
                # all assignments of parity `par` are forbidden  ->  XOR = 1 - par
                xors.append((vs, 1 - par))
            else:
                rest.extend(by_par[par])
    return xors, rest


def gauss_gf2(xors):
    """Gaussian elimination over GF(2).  xors: list of (vars, rhs).
    Returns (consistent, pivots) where pivots maps pivot var -> (mask, rhs)."""
    pivots = {}
    for vs, rhs in xors:
        mask = 0
        for v in vs:
            mask ^= 1 << v
        while mask:
            p = mask.bit_length() - 1
            if p in pivots:
                pm, pr = pivots[p]
                mask ^= pm
                rhs ^= pr
            else:
                pivots[p] = (mask, rhs)
                break
        else:
            if rhs:
                return False, pivots
    return True, pivots


# --------------------------------------------------------------------------
# unit propagation engine (two watched literals) with assumptions/backtracking
# --------------------------------------------------------------------------


class UP:
    """Incremental unit propagation.  `ok` is False once the formula is refuted
    at the top level by propagation alone."""

    def __init__(self, n, clauses=()):
        self.n = n
        self.val = [0] * (n + 1)  # 0 unassigned, +1 true, -1 false
        self.trail = []
        self.watches = [[] for _ in range(2 * n + 2)]
        self.clauses = []
        self.ok = True
        self.props = 0
        for c in clauses:
            self.add_clause(c)

    # literal -> watch index
    def _w(self, lit):
        return 2 * abs(lit) + (1 if lit < 0 else 0)

    def value(self, lit):
        v = self.val[abs(lit)]
        return v if lit > 0 else -v

    def add_clause(self, c):
        """Add a clause at decision level 0 (trail must be the level-0 trail)."""
        if not self.ok:
            return False
        c = [l for l in c if self.value(l) != -1]
        if any(self.value(l) == 1 for l in c):
            return True
        if len(c) == 0:
            self.ok = False
            return False
        if len(c) == 1:
            mark = len(self.trail)
            if not self._enqueue(c[0]) or not self._propagate(mark):
                self.ok = False
                return False
            return True
        idx = len(self.clauses)
        self.clauses.append(list(c))
        self.watches[self._w(c[0])].append(idx)
        self.watches[self._w(c[1])].append(idx)
        return True

    def _enqueue(self, lit):
        v = self.value(lit)
        if v == 1:
            return True
        if v == -1:
            return False
        self.val[abs(lit)] = 1 if lit > 0 else -1
        self.trail.append(lit)
        return True

    def _propagate(self, qhead):
        val = self.val
        clauses = self.clauses
        watches = self.watches
        trail = self.trail
        while qhead < len(trail):
            lit = trail[qhead]
            qhead += 1
            self.props += 1
            fl = -lit
            ws = watches[2 * abs(fl) + (1 if fl < 0 else 0)]
            i = j = 0
            nws = len(ws)
            while i < nws:
                ci = ws[i]
                c = clauses[ci]
                if c[0] == fl:
                    c[0], c[1] = c[1], c[0]
                first = c[0]
                fv = val[abs(first)]
                if (fv if first > 0 else -fv) == 1:
                    ws[j] = ci
                    j += 1
                    i += 1
                    continue
                found = False
                for k in range(2, len(c)):
                    lk = c[k]
                    vk = val[abs(lk)]
                    if (vk if lk > 0 else -vk) != -1:
                        c[1], c[k] = lk, c[1]
                        watches[2 * abs(lk) + (1 if lk < 0 else 0)].append(ci)
                        found = True
                        break
                if found:
                    i += 1
                    continue
                ws[j] = ci
                j += 1
                i += 1
                if fv == 0:
                    val[abs(first)] = 1 if first > 0 else -1
                    trail.append(first)
                else:  # first is false -> conflict
                    while i < nws:
                        ws[j] = ws[i]
                        j += 1
                        i += 1
                    del ws[j:]
                    return False
            del ws[j:]
        return True

    def assume(self, lits):
        """Assert literals and propagate.  Returns False on conflict.
        Caller is responsible for backtracking to a saved mark."""
        mark = len(self.trail)
        for l in lits:
            if not self._enqueue(l):
                return False
        return self._propagate(mark)

    def mark(self):
        return len(self.trail)

    def backtrack(self, mark):
        trail = self.trail
        val = self.val
        while len(trail) > mark:
            val[abs(trail.pop())] = 0


def up_refutes(n, clauses):
    u = UP(n, clauses)
    return not u.ok


# --------------------------------------------------------------------------
# reference solvers (PySAT)
# --------------------------------------------------------------------------


def cdcl(clauses, name="cadical195", conf_budget=None):
    """Returns (result, model, stats).  result is True/False/None (budget hit)."""
    from pysat.solvers import Solver

    with Solver(name=name, bootstrap_with=[list(c) for c in clauses]) as s:
        if conf_budget is not None:
            s.conf_budget(conf_budget)
            res = s.solve_limited(expect_interrupt=False)
        else:
            res = s.solve()
        try:
            stats = s.accum_stats()
        except NotImplementedError:
            stats = {}
        model = s.get_model() if res else None
    return res, model, stats


def is_sat(clauses):
    return cdcl(clauses)[0]


# --------------------------------------------------------------------------
# primal graph / elimination orders
# --------------------------------------------------------------------------


def primal_adjacency(clauses):
    adj = defaultdict(set)
    for c in clauses:
        vs = [abs(l) for l in c]
        for a in vs:
            adj[a].update(vs)
    for a in adj:
        adj[a].discard(a)
    return adj


def elimination_order(clauses, heuristic="minfill"):
    """Greedy elimination order on the primal graph.
    Returns (order, width) where width = max |neighbourhood at elimination| (an
    upper bound on treewidth)."""
    adj = {v: set(ns) for v, ns in primal_adjacency(clauses).items()}
    order = []
    width = 0
    while adj:
        best, best_key = None, None
        for v, ns in adj.items():
            if heuristic == "mindeg":
                key = (len(ns), v)
            else:
                nl = list(ns)
                fill = 0
                for i in range(len(nl)):
                    ai = adj[nl[i]]
                    for j in range(i + 1, len(nl)):
                        if nl[j] not in ai:
                            fill += 1
                key = (fill, len(ns), v)
            if best_key is None or key < best_key:
                best, best_key = v, key
        ns = adj.pop(best)
        width = max(width, len(ns))
        for a in ns:
            adj[a].discard(best)
            adj[a].update(ns - {a})
        order.append(best)
    return order, width
