"""Composite-node / pair-state inference mechanisms (Direction 3).

Three polynomial-time (for fixed parameter) sound refutation procedures:

* ``probe_closure(F, s)``  -- "PP_s": nodes are sets K of at most s literals
  (the composite nodes  m = l1 & l2 & ...).  Whenever unit propagation from K
  hits a conflict, the clause NOT K (width <= s) is stored as a reusable state.
  For s = 2 these are exactly the O(n^2) pair states of the hypothesis.
* ``hardness(F, kmax)``    -- Kullmann's nested hierarchy r_k: "if a probe
  contains another hard problem, recursively probe inside it" to depth k.
* ``width_refutable(F, w)``-- classical bounded-width resolution closure.

plus a SAT encoding that searches for the smallest unsatisfiable formula that
PP_s fails to refute (``smallest_counterexample``).
"""
from __future__ import annotations

import itertools
from collections import defaultdict, deque

from .core import UP


# --------------------------------------------------------------------------
# PP_s : s-probing closure with learned clauses of width <= s
# --------------------------------------------------------------------------


def probe_closure(n, clauses, s=2):
    """Returns (refuted, stats).  Sound; polynomial for fixed s:
    at most O((2n)^s) clauses can ever be learned, each round costs
    O((2n)^s) unit propagations."""
    up = UP(n, clauses)
    stats = {"rounds": 0, "probes": 0, "learned": 0}
    if not up.ok:
        return True, stats
    lits = [l for v in range(1, n + 1) for l in (v, -v)]
    learned = set()
    changed = True
    while changed:
        changed = False
        stats["rounds"] += 1
        for size in range(1, s + 1):
            for K in itertools.combinations(lits, size):
                if size > 1 and len({abs(l) for l in K}) < size:
                    continue
                if any(up.val[abs(l)] != 0 for l in K):
                    continue  # decided at top level: covered by a smaller K or already satisfied
                cl = frozenset(-l for l in K)
                if cl in learned:
                    continue
                if size > 1 and any(frozenset(sub) in learned for r in range(1, size)
                                    for sub in itertools.combinations(cl, r)):
                    continue  # subsumed by an earlier state
                mk = up.mark()
                ok = up.assume(K)
                up.backtrack(mk)
                stats["probes"] += 1
                if not ok:
                    # minimise the failed probe: drop literals while it still fails
                    K = list(K)
                    i = 0
                    while len(K) > 1 and i < len(K):
                        sub = K[:i] + K[i + 1:]
                        mk = up.mark()
                        ok_sub = up.assume(sub)
                        up.backtrack(mk)
                        stats["probes"] += 1
                        if not ok_sub:
                            K = sub
                        else:
                            i += 1
                    cl = frozenset(-l for l in K)
                    learned.add(cl)
                    stats["learned"] += 1
                    changed = True
                    up.add_clause(tuple(cl))
                    if not up.ok:
                        return True, stats
    return False, stats


# --------------------------------------------------------------------------
# r_k : nested probing (Kullmann's hardness hierarchy)
# --------------------------------------------------------------------------


def _rk(up, k):
    """Apply r_k in place to the current (UP-closed, consistent) state.
    Returns False iff a contradiction is derived."""
    if k <= 1:
        return True
    n = up.n
    changed = True
    while changed:
        changed = False
        for v in range(1, n + 1):
            for lit in (v, -v):
                if up.val[v] != 0:
                    break
                mk = up.mark()
                ok = up.assume((lit,)) and _rk(up, k - 1)
                up.backtrack(mk)
                if not ok:
                    if not up.assume((-lit,)):
                        return False
                    changed = True
    return True


def hardness(n, clauses, kmax=4):
    """Smallest k <= kmax such that r_k refutes F (k = 1 is plain unit
    propagation); returns kmax+1 if none does (so hardness > kmax)."""
    if any(len(c) == 0 for c in clauses):
        return 0
    for k in range(1, kmax + 1):
        up = UP(n, clauses)
        if not up.ok:
            return 1  # refuted by unit propagation alone
        if not _rk(up, k):
            return k
    return kmax + 1


# --------------------------------------------------------------------------
# bounded-width resolution closure
# --------------------------------------------------------------------------


def width_refutable(n, clauses, w, limit=3_000_000):
    """True iff the empty clause is derivable by resolution where every derived
    clause has at most w literals (axioms of any width may be used).
    Returns None if more than `limit` clauses are generated."""

    def enc(c):
        pos = neg = 0
        for l in c:
            if l > 0:
                pos |= 1 << l
            else:
                neg |= 1 << -l
        return pos, neg

    known = set()
    by_pos = defaultdict(list)
    by_neg = defaultdict(list)
    queue = deque()
    for c in clauses:
        e = enc(c)
        if e[0] & e[1]:
            continue
        if e not in known:
            known.add(e)
            queue.append(e)
    if (0, 0) in known:
        return True
    while queue:
        pos, neg = c = queue.popleft()
        new = []
        m = pos
        while m:
            b = m & -m
            m ^= b
            v = b.bit_length() - 1
            for dpos, dneg in by_neg[v]:
                rp, rn = (pos | dpos) & ~b, (neg | dneg) & ~b
                if rp & rn:
                    continue
                if (rp | rn).bit_count() <= w:
                    new.append((rp, rn))
            by_pos[v].append(c)
        m = neg
        while m:
            b = m & -m
            m ^= b
            v = b.bit_length() - 1
            for dpos, dneg in by_pos[v]:
                rp, rn = (pos | dpos) & ~b, (neg | dneg) & ~b
                if rp & rn:
                    continue
                if (rp | rn).bit_count() <= w:
                    new.append((rp, rn))
            by_neg[v].append(c)
        for r in new:
            if r not in known:
                if r == (0, 0):
                    return True
                known.add(r)
                queue.append(r)
                if len(known) > limit:
                    return None
    return False


def resolution_width(n, clauses, wmax=8):
    for w in range(max(len(c) for c in clauses) if clauses else 0, wmax + 1):
        r = width_refutable(n, clauses, w)
        if r:
            return w
        if r is None:
            return None
    return wmax + 1


# --------------------------------------------------------------------------
# SAT encoding: smallest unsatisfiable formula on which PP_s is stuck
# --------------------------------------------------------------------------


def smallest_counterexample(n, s, widths=(2, 3), max_clauses=None, conf_budget=None):
    """Search for an unsatisfiable CNF over n variables (clause widths in
    `widths`) that PP_s does NOT refute.

    PP_s is stuck on F  iff  there is a set S of clauses of width <= s
    (a closed consistent set of states) with  EMPTY not in S  such that for
    every probe K (|K| <= s) whose clause NOT-K is not in S there is a
    consistent, unit-propagation-closed set of literals T_K containing K.
    (The least such closed set is exactly the UP closure, so this is an exact
    characterisation, not a relaxation.)

    Returns (status, formula) with status in {'found', 'none', 'unknown'}.
    """
    from pysat.card import CardEnc, EncType
    from pysat.solvers import Solver

    lits = [l for v in range(1, n + 1) for l in (v, -v)]
    top = 0

    def new():
        nonlocal top
        top += 1
        return top

    def all_clauses(width):
        out = []
        for vs in itertools.combinations(range(1, n + 1), width):
            for signs in itertools.product((1, -1), repeat=width):
                out.append(frozenset(v * sg for v, sg in zip(vs, signs)))
        return out

    f = {c: new() for wdt in widths for c in all_clauses(wdt)}  # clause c is in F
    sv = {c: new() for wdt in range(1, s + 1) for c in all_clauses(wdt)}  # clause c is in S
    present = [(c, x) for c, x in f.items()] + [(c, x) for c, x in sv.items()]
    cnf = []
    # F is unsatisfiable: every total assignment falsifies a chosen clause
    for bits in itertools.product((False, True), repeat=n):
        falsified = [x for c, x in f.items() if all(bits[abs(l) - 1] != (l > 0) for l in c)]
        cnf.append(falsified)
    # probes
    probes = [frozenset()]
    for size in range(1, s + 1):
        probes += [frozenset(-l for l in c) for c in all_clauses(size)]
    for K in probes:
        blocked = sv[frozenset(-l for l in K)] if K else None  # clause NOT-K in S
        guard = [blocked] if blocked else []
        t = {l: new() for l in lits}
        for k in K:
            cnf.append(guard + [t[k]])
        for v in range(1, n + 1):
            cnf.append(guard + [-t[v], -t[-v]])
        for c, x in present:
            c = list(c)
            for l in c:
                cnf.append(guard + [-x] + [-t[-o] for o in c if o != l] + [t[l]])
    if max_clauses is not None:
        card = CardEnc.atmost(lits=list(f.values()), bound=max_clauses, top_id=top, encoding=EncType.seqcounter)
        cnf.extend(card.clauses)
    with Solver(name="cadical195", bootstrap_with=cnf) as solver:
        if conf_budget:
            solver.conf_budget(conf_budget)
            res = solver.solve_limited(expect_interrupt=False)
        else:
            res = solver.solve()
        if res is None:
            return "unknown", None
        if not res:
            return "none", None
        model = set(l for l in solver.get_model() if l > 0)
        formula = sorted((tuple(sorted(c, key=abs)) for c, x in f.items() if x in model),
                         key=lambda c: (len(c), [abs(l) for l in c], c))
        return "found", formula
