"""E11 -- independent small-scale checks of the algebraic building blocks used
by the October 2026 claimed refutation of the Exponential Time Hypothesis
(OpenAI / Anthropic; here following R. O'Donnell's exposition of 30 Oct 2026
and M. Sellke's slides).

This does NOT verify the 2^{o(n)} running-time claim (that is an asymptotic
statement backed by the authors' Lean proofs, which were not rebuilt here).
It checks, with exact rational arithmetic on small random instances, that the
identities the algorithm is assembled from are true:

  (i)    permanent addition formula          per(B+C) = sum per(B[S^c,T^c]) per(C[S,T])
  (ii)   low-rank permanent by counting colours instead of subsets
  (iii)  blocks + low rank: per(B + U V^T) from per-block colour tables
  (iv)   derivatives of P(t) = per(A(t)) from submatrix permanents; Hermite
         interpolation recovers P(0) from few points with derivatives
  (v)    A = L J R'  and  L I R' is block-diagonal (one colour per row/column)
  (vi)   low-degree deformation of X^{tensor l}: J(0) = X^{tensor l}, J(i) = (i-nice) + E,
         rank(E) = number of points where a low-degree polynomial misses parity
  (vii)  SWAP = I - 2 * (projector on the singlet)
  (viii) toy "deformation to independence": a counting polynomial H(T) with
         H(0) = #F whose value at T = 1 factorises over two blocks

Run:  .venv/bin/python experiments/e11_eth_identities.py
"""
import itertools
import math
import os
import random
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.core import count_models

rng = random.Random(2026)
ok_all = True


def check(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"  [{'OK' if cond else 'FAIL'}] {name}")


def per(M):
    """Ryser's formula (exact)."""
    n = len(M)
    if n == 0:
        return 1
    total = 0
    for S in range(1, 1 << n):
        prod = 1
        for i in range(n):
            s = 0
            row = M[i]
            for j in range(n):
                if S >> j & 1:
                    s += row[j]
            prod *= s
            if prod == 0:
                break
        total += (-1) ** (n - bin(S).count("1")) * prod
    return total


def sub(M, rows, cols):
    return [[M[i][j] for j in cols] for i in rows]


def randmat(n, lo=-3, hi=3):
    return [[rng.randint(lo, hi) for _ in range(n)] for _ in range(n)]


# ---------------------------------------------------------------- (i)
bad = 0
for _ in range(40):
    n = rng.randint(2, 5)
    B, C = randmat(n), randmat(n)
    lhs = per([[B[i][j] + C[i][j] for j in range(n)] for i in range(n)])
    rhs = 0
    idx = list(range(n))
    for a in range(n + 1):
        for S in itertools.combinations(idx, a):
            Sc = [i for i in idx if i not in S]
            for T in itertools.combinations(idx, a):
                Tc = [j for j in idx if j not in T]
                rhs += per(sub(B, Sc, Tc)) * per(sub(C, S, T))
    bad += lhs != rhs
check("(i) permanent addition formula on 40 random integer matrices (n <= 5)", bad == 0)


# ---------------------------------------------------------------- (ii)
def colour_table(W):
    """W: list of weight vectors (one per vertex, r colours).  Returns {count vector: weight}."""
    r = len(W[0]) if W else 0
    table = {(0,) * r: 1}
    for w in W:
        new = {}
        for nu, val in table.items():
            for a in range(r):
                if w[a] == 0:
                    continue
                mu = nu[:a] + (nu[a] + 1,) + nu[a + 1:]
                new[mu] = new.get(mu, 0) + val * w[a]
        table = new
    return table


def per_low_rank(U, V):
    DL, DR = colour_table(U), colour_table(V)
    return sum(math.prod(math.factorial(c) for c in nu) * val * DR.get(nu, 0) for nu, val in DL.items())


bad = 0
states = []
for _ in range(40):
    n, r = rng.randint(2, 7), rng.randint(1, 3)
    U = [[rng.randint(-2, 2) for _ in range(r)] for _ in range(n)]
    V = [[rng.randint(-2, 2) for _ in range(r)] for _ in range(n)]
    E = [[sum(U[i][a] * V[j][a] for a in range(r)) for j in range(n)] for i in range(n)]
    bad += per(E) != per_low_rank(U, V)
    states.append((n, r, len(colour_table(U)), math.comb(n + r - 1, r - 1)))
check("(ii) rank-r permanent from colour counts == Ryser on 40 random instances (n <= 7, r <= 3)", bad == 0)
n_, r_, got, bound = max(states)
print(f"       e.g. n={n_}, r={r_}: {got} colour-count states (bound C(n+r-1,r-1) = {bound}) instead of 2^{n_} = {2**n_} subsets")


# ---------------------------------------------------------------- (iii)
def per_blocks_plus_low_rank(B, U, V, blocks):
    """blocks: list of (row indices, column indices).  Lemma 2.1 of the exposition."""
    r = len(U[0])
    zero = (0,) * r
    W = {(zero, zero): 1}
    for I, Jc in blocks:
        Wa = {}
        for a in range(min(len(I), len(Jc)) + 1):
            for S in itertools.combinations(I, a):
                restI = [i for i in I if i not in S]
                tl = colour_table([U[i] for i in restI]) if restI else {zero: 1}
                for T in itertools.combinations(Jc, a):
                    pb = per(sub(B, S, T))
                    if pb == 0:
                        continue
                    restJ = [j for j in Jc if j not in T]
                    tr = colour_table([V[j] for j in restJ]) if restJ else {zero: 1}
                    for nu, x in tl.items():
                        for xi, y in tr.items():
                            Wa[(nu, xi)] = Wa.get((nu, xi), 0) + pb * x * y
        new = {}
        for (nu, xi), x in W.items():
            for (nu2, xi2), y in Wa.items():
                key = (tuple(p + q for p, q in zip(nu, nu2)), tuple(p + q for p, q in zip(xi, xi2)))
                new[key] = new.get(key, 0) + x * y
        W = new
    return sum(math.prod(math.factorial(c) for c in nu) * val for (nu, xi), val in W.items() if nu == xi)


bad = 0
for _ in range(25):
    sizes = [rng.randint(1, 3) for _ in range(rng.randint(2, 3))]
    n = sum(sizes)
    r = rng.randint(1, 2)
    B = [[0] * n for _ in range(n)]
    blocks, off = [], 0
    for s in sizes:
        I = list(range(off, off + s))
        for i in I:
            for j in I:
                B[i][j] = rng.randint(-2, 2)
        blocks.append((I, I))
        off += s
    U = [[rng.randint(-2, 2) for _ in range(r)] for _ in range(n)]
    V = [[rng.randint(-2, 2) for _ in range(r)] for _ in range(n)]
    A = [[B[i][j] + sum(U[i][a] * V[j][a] for a in range(r)) for j in range(n)] for i in range(n)]
    bad += per(A) != per_blocks_plus_low_rank(B, U, V, blocks)
check("(iii) per(block-diagonal + rank r) from per-block colour tables == Ryser on 25 instances", bad == 0)


# ---------------------------------------------------------------- (iv)
def padd(p, q):
    out = [0] * max(len(p), len(q))
    for i, c in enumerate(p):
        out[i] += c
    for i, c in enumerate(q):
        out[i] += c
    return out


def pmul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                out[i + j] += a * b
    return out


def per_poly(M):
    """Permanent of a matrix of polynomials (coefficient lists) by Laplace expansion."""
    n = len(M)
    if n == 0:
        return [1]
    total = [0]
    for j in range(n):
        if any(M[0][j]):
            minor = [row[:j] + row[j + 1:] for row in M[1:]]
            total = padd(total, pmul(M[0][j], per_poly(minor)))
    return total


def peval(p, t):
    return sum(c * t ** i for i, c in enumerate(p))


def pderiv(p, k=1):
    for _ in range(k):
        p = [i * c for i, c in enumerate(p)][1:] or [0]
    return p


bad1 = bad2 = bad3 = 0
for _ in range(12):
    n, d = 4, 2
    A = [[[rng.randint(-2, 2) for _ in range(d + 1)] for _ in range(n)] for _ in range(n)]
    P = per_poly(A)
    t0 = rng.randint(1, 3)
    A0 = [[peval(A[i][j], t0) for j in range(n)] for i in range(n)]
    A1 = [[peval(pderiv(A[i][j]), t0) for j in range(n)] for i in range(n)]
    idx = list(range(n))
    d1 = sum(A1[u][v] * per(sub(A0, [i for i in idx if i != u], [j for j in idx if j != v])) for u in idx for v in idx)
    bad1 += d1 != peval(pderiv(P), t0)
    # second derivative through formula (3.1): Delta(z) = A(t0 + z) - A0
    Delta = [[None] * n for _ in range(n)]
    for i in idx:
        for j in idx:
            shifted = [0]
            for k, c in enumerate(A[i][j]):
                term = [c]
                for _ in range(k):
                    term = pmul(term, [t0, 1])
                shifted = padd(shifted, term)
            shifted[0] -= A0[i][j]
            Delta[i][j] = shifted
    d2 = 0
    for a in range(0, 3):
        for S in itertools.combinations(idx, a):
            for T in itertools.combinations(idx, a):
                big = per(sub(A0, [i for i in idx if i not in S], [j for j in idx if j not in T]))
                small = per_poly(sub(Delta, S, T))
                d2 += big * (small[2] if len(small) > 2 else 0)
    bad2 += 2 * d2 != peval(pderiv(P, 2), t0)
    # Hermite interpolation: deg P <= n d = 8; use l = 3 points with h = 3 derivative orders (9 conditions)
    pts, h = [1, 2, 3], 3
    deg = n * d
    rows, rhs = [], []
    for t in pts:
        for k in range(h):
            rows.append([Fraction(math.perm(m, k) * t ** (m - k)) if m >= k else Fraction(0) for m in range(deg + 1)])
            rhs.append(Fraction(peval(pderiv(P, k), t)))
    # solve the 9x9 system exactly
    M = [r_ + [b] for r_, b in zip(rows, rhs)]
    N = len(M)
    for c in range(N):
        p_ = next(i for i in range(c, N) if M[i][c] != 0)
        M[c], M[p_] = M[p_], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for i in range(N):
            if i != c and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[c])]
    bad3 += M[0][N] != P[0]
check("(iv) P'(t0) from single-row/column-deleted permanents (12 random 4x4 polynomial matrices)", bad1 == 0)
check("(iv) P''(t0) from formula (3.1): only |S|=|T|<=2 submatrix permanents needed", bad2 == 0)
check("(iv) Hermite interpolation: 3 points x 3 derivative orders recover P(0) = per(A(0)) (deg P = 8)", bad3 == 0)

# ---------------------------------------------------------------- (v)
bad = 0
for trial in range(20):
    n, q = 8, 7
    # sparse matrix: two nonzeros per row and column (two random permutations)
    A = [[0] * n for _ in range(n)]
    for _ in range(2):
        pi = list(range(n))
        rng.shuffle(pi)
        for i in range(n):
            A[i][pi[i]] = rng.randint(1, 5)
    nz = [(u, v) for u in range(n) for v in range(n) if A[u][v]]
    # search for a colouring: nonzeros join different colours and use distinct ordered colour pairs
    while True:
        alpha = [rng.randrange(q) for _ in range(n)]
        beta = [rng.randrange(q) for _ in range(n)]
        pairs = [(alpha[u], beta[v]) for u, v in nz]
        if all(a != b for a, b in pairs) and len(set(pairs)) == len(pairs):
            break
    coords = [(a, b) for a in range(q) for b in range(q) if a != b]
    cid = {c: i for i, c in enumerate(coords)}
    Mdim = len(coords)
    L = [[0] * Mdim for _ in range(n)]
    R = [[0] * n for _ in range(Mdim)]
    for u, v in nz:
        L[u][cid[(alpha[u], beta[v])]] = A[u][v]
        R[cid[(alpha[u], beta[v])]][v] = 1
    Rp = [R[cid[(b, a)]] for (a, b) in coords]  # R' = J R, J swaps (a,b) <-> (b,a)
    LR = [[sum(L[u][c] * R[c][v] for c in range(Mdim)) for v in range(n)] for u in range(n)]
    LJRp = [[sum(L[u][c] * Rp[cid[(coords[c][1], coords[c][0])]][v] for c in range(Mdim)) for v in range(n)] for u in range(n)]
    Bm = [[sum(L[u][c] * Rp[c][v] for c in range(Mdim)) for v in range(n)] for u in range(n)]
    block = all(Bm[u][v] == 0 or alpha[u] == beta[v] for u in range(n) for v in range(n))
    bad += not (LR == A and LJRp == A and block)
check("(v) A = L R = L J R' and B = L I R' is block-diagonal by colour (20 random sparse 8x8 matrices)", bad == 0)


# ---------------------------------------------------------------- (vi)
def matmul(A, B):
    n = len(A)
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(row, col) if a and b) for col in Bt] for row in A]


def rank(M):
    M = [list(r_) for r_ in M]
    rk = 0
    rows, cols = len(M), len(M[0])
    for c in range(cols):
        p_ = next((i for i in range(rk, rows) if M[i][c] != 0), None)
        if p_ is None:
            continue
        M[rk], M[p_] = M[p_], M[rk]
        inv = 1 / M[rk][c]
        M[rk] = [x * inv for x in M[rk]]
        for i in range(rows):
            if i != rk and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[rk])]
        rk += 1
    return rk


for ell, d in ((4, 2), (6, 2), (6, 4)):
    N = 1 << ell
    # p(ell - 2k) = (-1)^k for d+1 consecutive k centred at ell/2  (Lagrange interpolation in z = ell - 2k)
    ks = list(range(ell // 2 - d // 2, ell // 2 - d // 2 + d + 1))
    zs = [Fraction(ell - 2 * k) for k in ks]
    vals = [Fraction((-1) ** k) for k in ks]
    coeffs = [Fraction(0)] * (d + 1)
    for i, (zi, vi) in enumerate(zip(zs, vals)):
        basis = [Fraction(1)]
        denom = Fraction(1)
        for j, zj in enumerate(zs):
            if j != i:
                basis = pmul(basis, [-zj, Fraction(1)])
                denom *= zi - zj
        for m, c in enumerate(basis):
            coeffs[m] += vi * c / denom

    def S_of(t):
        """sum_j (1 - t/j) X_j  as an explicit 2^l x 2^l matrix (X_j flips bit j)."""
        M = [[Fraction(0)] * N for _ in range(N)]
        for j in range(1, ell + 1):
            c = 1 - Fraction(t, j)
            for x in range(N):
                M[x][x ^ (1 << (j - 1))] += c
        return M

    def p_of(M):
        out = [[coeffs[d] if i == j else Fraction(0) for j in range(N)] for i in range(N)]
        for m in range(d - 1, -1, -1):
            out = matmul(out, M)
            for i in range(N):
                out[i][i] += coeffs[m]
        return out

    Xall = [[Fraction(1) if x ^ y == N - 1 else Fraction(0) for y in range(N)] for x in range(N)]
    J0 = p_of(S_of(0))
    E = [[Xall[x][y] - J0[x][y] for y in range(N)] for x in range(N)]
    miss = sum(1 for x in itertools.product((1, -1), repeat=ell)
               if peval(coeffs, sum(x)) != math.prod(x))
    nice = True
    for i in range(1, ell + 1):
        K = p_of(S_of(i))
        bit = 1 << (i - 1)
        for x in range(N):
            for y in range(N):
                if ((x ^ y) & bit and K[x][y] != 0) or K[x][y] != K[x ^ bit][y ^ bit]:
                    nice = False
    rk = rank(E)
    check(f"(vi) l={ell}, degree d={d}: J(0)=X^(tensor l) by construction; J(i)-E is i-nice for every i: {nice}; "
          f"rank(E) = {rk} = #points where p misses parity = {miss} (out of 2^l = {N})", nice and rk == miss)

# ---------------------------------------------------------------- (vii)
SWAP = [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
s = [0, 1, -1, 0]  # un-normalised singlet |01> - |10>
Ps = [[Fraction(s[i] * s[j], 2) for j in range(4)] for i in range(4)]
check("(vii) SWAP = I - 2 * singlet projector (exchange of two bits is a rank-one perturbation of the identity)",
      all(SWAP[i][j] == (1 if i == j else 0) - 2 * Ps[i][j] for i in range(4) for j in range(4)))


# ---------------------------------------------------------------- (viii)
def clause_poly_T(clause, inputs):
    """Phi_e = 1 - prod_{l in e} (1 - l) with every input a polynomial in T."""
    prod = [1]
    for l in clause:
        val = inputs[abs(l)]
        lit = val if l > 0 else padd([1], [-c for c in val])
        prod = pmul(prod, padd([1], [-c for c in lit]))
    return padd([1], [-c for c in prod])


bad = 0
example = None
for trial in range(30):
    nx = ny = 4
    X = list(range(1, nx + 1))
    Y = list(range(nx + 1, nx + ny + 1))

    def rc(vs):
        return tuple(rng.choice((v, -v)) for v in rng.sample(vs, 3))

    cx = [rc(X) for _ in range(5)]
    cy = [rc(Y) for _ in range(5)]
    cross = []
    for _ in range(3):  # clause owned by block X with one foreign variable from Y
        a, b = rng.sample(X, 2)
        y = rng.choice(Y)
        cross.append((rng.choice((a, -a)), rng.choice((b, -b)), rng.choice((y, -y))))
    n = nx + ny
    true_count = count_models(n, cx + cy + cross)
    H = [0]
    Hx = [0] * 2  # value of the X-block sum at T = 1 (as a number), computed below
    partner = {}
    for e in cross:
        yv = abs(e[2])
        partner[e] = next(v for v in X if v not in (abs(e[0]), abs(e[1])))  # a third X variable
    for bits in itertools.product((0, 1), repeat=n):
        val = {v: [bits[v - 1]] for v in range(1, n + 1)}
        term = [1]
        for e in cx + cy:
            term = pmul(term, clause_poly_T(e, val))
        for e in cross:
            yv = abs(e[2])
            deformed = dict(val)
            # input of the foreign variable:  (1 - T) * y + T * x_partner
            deformed[yv] = [bits[yv - 1], bits[partner[e] - 1] - bits[yv - 1]]
            term = pmul(term, clause_poly_T(e, deformed))
        H = padd(H, term)
    # at T = 1 every clause only reads variables of its own block: H(1) = (sum over x)(sum over y)
    sx = 0
    for bx in itertools.product((0, 1), repeat=nx):
        val = {v: [bx[v - 1]] for v in X}
        t = 1
        for e in cx:
            t *= peval(clause_poly_T(e, val), 0)
        for e in cross:
            v2 = dict(val)
            v2[abs(e[2])] = [bx[partner[e] - 1]]
            t *= peval(clause_poly_T(e, v2), 0)
        sx += t
    sy = count_models(ny, [tuple((abs(l) - nx) * (1 if l > 0 else -1) for l in c) for c in cy])
    taylor = sum(Fraction((-1) ** j * peval(pderiv(H, j), 1), math.factorial(j)) for j in range(len(H)))
    good = peval(H, 0) == true_count and peval(H, 1) == sx * sy and taylor == true_count and len(H) - 1 <= len(cross)
    bad += not good
    if example is None:
        example = (true_count, H, sx, sy)
check("(viii) toy deformation: H(0) = #F, deg H <= #cross clauses, H(1) = (block-X sum) * (block-Y sum), "
      "and #F = sum_j (-1)^j H^(j)(1)/j!   [30 random 8-variable formulas]", bad == 0)
tc, H, sx, sy = example
print(f"       example: #F = {tc};  H(T) = {' + '.join(f'{c}T^{i}' for i, c in enumerate(H))};  H(1) = {sx} * {sy} = {sx*sy}")

print("\nRESULT:", "all building-block identities verified" if ok_all else "SOME CHECK FAILED")
