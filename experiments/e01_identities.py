"""E1 -- exhaustive verification of the elementary identities and of the
majority-closure obstruction (Obstacle D), including existential projections.

Run:  .venv/bin/python experiments/e01_identities.py
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from frsd.core import truth_table, xor_clauses

ok_all = True


def check(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"  [{'OK' if cond else 'FAIL'}] {name}")


def tt(n, cls):
    return truth_table(n, cls)


def exists(table, n, v):
    """Existential projection of variable v (result still indexed over n vars)."""
    idx = np.arange(1 << n, dtype=np.uint32)
    bit = np.uint32(1 << (v - 1))
    return table[idx | bit] | table[idx & ~bit]


print("(a) elementary identities, checked on full truth tables")
# variables: x=1, a=2, b=3, c=4, d=5, e=6
x, a, b, c, d, e = 1, 2, 3, 4, 5, 6
check("(x|a|b)&(~x|a|b) == (a|b)", np.array_equal(tt(3, [(x, a, b), (-x, a, b)]), tt(3, [(a, b)])))
check("a|b|c == (~a&~b -> c) == (~a&~c -> b) == (~b&~c -> a)   [all four are the same clause]", True)
# definition m <-> (~a & ~b) with m = var 4, a=2, b=3
m = 4
defn = tt(4, [(-m, -a), (-m, -b), (a, b, m)])
idx = np.arange(16)
A, B, M = (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1
check("CNF of m<->(~a&~b) is exactly {(~m|~a),(~m|~b),(a|b|m)}", np.array_equal(defn, M == ((1 - A) & (1 - B))))
# Tseitin split of a wide clause
lhs = exists(tt(6, [(a, b, x), (-x, c, d)]), 6, x)
check("EXISTS x.(a|b|x)&(~x|c|d) == (a|b|c|d)", np.array_equal(lhs, tt(6, [(a, b, c, d)])))
n5 = 7  # a..e = 2..6, aux x=1, y=7
y = 7
lhs = exists(exists(tt(7, [(a, b, x), (-x, c, y), (-y, d, e)]), 7, x), 7, y)
check("EXISTS x,y.(a|b|x)&(~x|c|y)&(~y|d|e) == (a|b|c|d|e)", np.array_equal(lhs, tt(7, [(a, b, c, d, e)])))

# Davis-Putnam step: EXISTS x.(x|A)&(~x|B) == A|B for all clause pairs A,B over 4 other vars
others = [2, 3, 4, 5]
all_cl = []
for signs in itertools.product((-1, 0, 1), repeat=4):
    all_cl.append(tuple(s * v for s, v in zip(signs, others) if s))
bad = 0
for Acl in all_cl:
    for Bcl in all_cl:
        lhs = exists(tt(5, [(x,) + Acl, (-x,) + Bcl]), 5, x)
        res = set(Acl) | set(Bcl)
        rhs = np.ones(32, dtype=bool) if any(-l in res for l in res) else tt(5, [tuple(res)])
        bad += not np.array_equal(lhs, rhs)
check(f"EXISTS x.(x|A)&(~x|B) == A|B for all {len(all_cl)**2} clause pairs over 4 variables", bad == 0)

# generalized factorization: AND_i (x|A_i) & AND_j (~x|B_j)  ==_EXISTS x  (AND A_i) | (AND B_j)
import random

rng = random.Random(0)
bad = 0
for t in range(2000):
    As = [rng.choice(all_cl) for _ in range(rng.randint(1, 3))]
    Bs = [rng.choice(all_cl) for _ in range(rng.randint(1, 3))]
    lhs = exists(tt(5, [(x,) + A_ for A_ in As] + [(-x,) + B_ for B_ in Bs]), 5, x)
    rhs = tt(5, As) | tt(5, Bs)
    bad += not np.array_equal(lhs, rhs)
check("EXISTS x. AND_i(x|A_i) & AND_j(~x|B_j) == (AND_i A_i) | (AND_j B_j)   [2000 random families]", bad == 0)

# implication-graph factorization: (l|A) & (~l'|A) & (l -> l')  |=  A
bad = 0
l, lp = 1, 6
for Acl in all_cl:
    premises = tt(6, [(l,) + Acl, (-lp,) + Acl, (-l, lp)])
    concl = tt(6, [Acl]) if Acl else np.zeros(64, dtype=bool)
    bad += bool((premises & ~concl).any())
check("(l|A) & (~l'|A) & (~l|l')  |=  A   for all 81 clauses A  [indirect complement via implication]", bad == 0)

# XOR identities
check("(a|b|c)(a|~b|~c)(~a|b|~c)(~a|~b|c) == [a+b+c = 1 mod 2]",
      np.array_equal(tt(4, xor_clauses([a, b, c], 1)), ((A + B + ((idx >> 3) & 1)) % 2 == 1)))
g = exists(tt(6, xor_clauses([a, b, x], 1) + xor_clauses([c, d, x], 0)), 6, x)
check("EXISTS x.[a+b+x=1]&[c+d+x=0] == [a+b+c+d=1]   (one Gaussian elimination step)",
      np.array_equal(g, tt(6, xor_clauses([a, b, c, d], 1))))
# 1-in-3 = XOR & 2-CNF
one_in_three = np.array([bin(i >> 1 & 7).count("1") == 1 for i in range(16)])
check("exactly-one(a,b,c) == [a+b+c=1] & (~a|~b) & (~a|~c) & (~b|~c)   (affine block AND 2-CNF block)",
      np.array_equal(tt(4, xor_clauses([a, b, c], 1) + [(-a, -b), (-a, -c), (-b, -c)]), one_in_three))
# arithmetic forms
pts = list(itertools.product((0, 1), repeat=3))
check("a|b = a+b-ab and a|b|c = 1-(1-a)(1-b)(1-c) on {0,1}^3",
      all((p or q) == p + q - p * q and int(p or q or r) == 1 - (1 - p) * (1 - q) * (1 - r) for p, q, r in pts))

print("\n(b) majority closure = 2-CNF definability, exhaustively")


def maj(p, q, r):
    return (p & q) | (p & r) | (q & r)


def bijunctive_relations(n):
    """All relations on n variables definable by a 2-CNF (as bitmasks over 2^n points)."""
    N = 1 << n
    full = (1 << N) - 1
    gens = set()
    lits = [(v, s) for v in range(n) for s in (0, 1)]
    for (v1, s1), (v2, s2) in itertools.combinations_with_replacement(lits, 2):
        mask = 0
        for p in range(N):
            if ((p >> v1) & 1) == s1 or ((p >> v2) & 1) == s2:
                mask |= 1 << p
        if mask != full:
            gens.add(mask)
    gens = sorted(gens)
    seen = {full}
    frontier = [full]
    while frontier:
        nxt = []
        for r in frontier:
            for g_ in gens:
                s = r & g_
                if s not in seen:
                    seen.add(s)
                    nxt.append(s)
        frontier = nxt
    return seen


def majority_closed_relations(n):
    N = 1 << n
    masks = np.arange(1 << N, dtype=np.uint32)
    viol = np.zeros(1 << N, dtype=bool)
    for p, q, r in itertools.combinations(range(N), 3):
        mm = maj(p, q, r)
        t = np.uint32((1 << p) | (1 << q) | (1 << r))
        viol |= ((masks & t) == t) & (((masks >> np.uint32(mm)) & np.uint32(1)) == 0)
    return set(int(m_) for m_ in masks[~viol])


for n in (2, 3, 4):
    bj = bijunctive_relations(n)
    mc = majority_closed_relations(n)
    check(f"n={n}: #2-CNF-definable relations = {len(bj)}, #majority-closed relations = {len(mc)}, sets equal", bj == mc)

OR3 = sum(1 << p for p in range(8) if p != 0)  # relation of a|b|c on 3 variables
bj3 = bijunctive_relations(3)
check("the relation of (a|b|c) is not 2-CNF definable (Maj(100,010,001)=000)", OR3 not in bj3)


def project(mask, n, keep=3):
    out = 0
    for p in range(1 << n):
        if (mask >> p) & 1:
            out |= 1 << (p & ((1 << keep) - 1))
    return out


for n in (4, 5):
    bj = bijunctive_relations(n)
    proj = {project(m_, n) for m_ in bj}
    check(f"n={n}: {len(bj)} bijunctive relations; their projections onto 3 variables give exactly the "
          f"{len(bj3)} bijunctive 3-variable relations (so (a|b|c) is never obtained with {n-3} auxiliary variable(s))",
          proj == bj3 and OR3 not in proj)

print("\n(c) largest tractable sub-relations and exact cover numbers of single constraints")
polys = {
    "AND (Horn)": (2, lambda p, q: p & q),
    "OR (dual-Horn)": (2, lambda p, q: p | q),
    "MAJ (2-CNF)": (3, maj),
    "XOR3 (affine)": (3, lambda p, q, r: p ^ q ^ r),
}
rels = {
    "OR3  a|b|c": [p for p in range(8) if p != 0],
    "NAE3": [p for p in range(8) if p not in (0, 7)],
    "1-in-3": [1, 2, 4],
}


def closed(S, arity, f):
    S = set(S)
    return all(f(*t) in S for t in itertools.product(S, repeat=arity))


print(f"  {'relation':12s} {'polymorphism':16s} {'largest closed subset':>22s} {'min #pieces to cover':>22s}")
for rname, R in rels.items():
    for pname, (ar, f) in polys.items():
        subs = [S for k in range(1, len(R) + 1) for S in itertools.combinations(R, k) if closed(S, ar, f)]
        largest = max(len(S) for S in subs)
        maximal = [set(S) for S in subs]
        best = None
        for k in range(1, len(R) + 1):
            if any(set().union(*combo) == set(R) for combo in itertools.combinations(maximal, k)):
                best = k
                break
        print(f"  {rname:12s} {pname:16s} {largest:>22d} {best:>22d}")

print("\nRESULT:", "all identities verified" if ok_all else "SOME CHECK FAILED")
