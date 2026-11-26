"""E8 -- a factorial-style recursion that provably works on a resolution-hard
family: Cook's (1976) Extended Resolution refutation of the pigeonhole
principle, generated and machine-checked.

    PHP_n  --(definitions, poly(n) checked lemmas)-->  PHP_{n-1}  --> ... --> PHP_1 --> contradiction

Level k has pigeons 0..k and holes 0..k-1.  The reduction k -> k-1 introduces

    Q[i,j]  <->  P[i,j]  OR  ( P[i,k-1] AND P[k,j] )          (i < k, j < k-1)

("pigeon i sits in hole j, or it sat in the last hole and the last pigeon sat in j").
Every clause of PHP_{k-1} over the new variables then follows by unit
propagation (RUP) from PHP_k plus the definitions.

The proof is checked twice:
  1. by a 30-line checker in this file (fresh-variable extension rule + RUP);
  2. by the external tool drat-trim, if tools/drat-trim exists.

Run:  .venv/bin/python experiments/e08_er_php.py [max_n]
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.core import UP, cdcl

ROOT = os.path.join(os.path.dirname(__file__), "..")
MAX_N = int(sys.argv[1]) if len(sys.argv) > 1 else 24


def cook_proof(n):
    """ER refutation of PHP^{n+1}_n.  Returns (nvars, base, steps, var) where steps are
    ('def', q, p, a, b)  meaning  q <-> p | (a & b)   and   ('rup', clause)."""
    var = {}

    def V(k, i, j):
        key = (k, i, j)
        if key not in var:
            var[key] = len(var) + 1
        return var[key]

    base = [tuple(V(n, i, j) for j in range(n)) for i in range(n + 1)]
    for j in range(n):
        for i in range(n + 1):
            for i2 in range(i + 1, n + 1):
                base.append((-V(n, i, j), -V(n, i2, j)))
    steps = []
    for k in range(n, 1, -1):
        for i in range(k):
            for j in range(k - 1):
                steps.append(("def", V(k - 1, i, j), V(k, i, j), V(k, i, k - 1), V(k, k, j)))
        for j in range(k - 1):
            for i in range(k):
                for i2 in range(i + 1, k):
                    q1, q2, p1 = V(k - 1, i, j), V(k - 1, i2, j), V(k, i, j)
                    steps.append(("rup", (-q1, -q2, -p1)))
                    steps.append(("rup", (-q1, -q2)))
        for i in range(k):
            steps.append(("rup", tuple(V(k - 1, i, j) for j in range(k - 1))))
    steps.append(("rup", ()))
    return len(var), base, steps, var


def check(nvars, base, steps):
    """Independent checker: extension rule with a fresh variable, then RUP lemmas."""
    up = UP(nvars, base)
    known = {abs(l) for c in base for l in c}
    for st in steps:
        if st[0] == "def":
            _, q, p, a, b = st
            if q in known or not {p, a, b} <= known:
                return False, "extension variable is not fresh / body undefined"
            known.add(q)
            for c in ((q, -p), (q, -a, -b), (-q, p, a), (-q, p, b)):
                up.add_clause(c)
        else:
            c = st[1]
            if up.ok:
                mk = up.mark()
                consistent = up.assume([-l for l in c])
                up.backtrack(mk)
                if consistent:
                    return False, f"lemma {c} is not RUP"
                up.add_clause(c)
    return (not up.ok), "refuted" if not up.ok else "no contradiction reached"


def write_drat(n, nvars, base, steps, d):
    cnf = os.path.join(d, f"php{n}.cnf")
    prf = os.path.join(d, f"php{n}.drat")
    with open(cnf, "w") as f:
        f.write(f"p cnf {nvars} {len(base)}\n")
        for c in base:
            f.write(" ".join(map(str, c)) + " 0\n")
    with open(prf, "w") as f:
        for st in steps:
            if st[0] == "def":
                _, q, p, a, b = st
                for c in ((q, -p), (q, -a, -b), (-q, p, a), (-q, p, b)):  # pivot literal first (RAT)
                    f.write(" ".join(map(str, c)) + " 0\n")
            else:
                f.write(" ".join(map(str, st[1])) + (" 0\n" if st[1] else "0\n"))
    return cnf, prf


if __name__ == "__main__":
    tmp = os.path.join(ROOT, "results", "drat")
    os.makedirs(tmp, exist_ok=True)
    drat_trim = os.path.join(ROOT, "tools", "drat-trim")
    have_dt = os.path.exists(drat_trim)
    print("Cook's extended-resolution refutation of PHP^{n+1}_n as a factorial recursion")
    print(f"{'n':>3s} {'orig vars':>9s} {'new vars':>9s} {'defs':>7s} {'RUP lemmas':>11s} {'lemmas/n^4':>10s} "
          f"{'own checker':>12s} {'drat-trim':>12s} {'CaDiCaL conflicts (plain PHP)':>30s} {'CaDiCaL (PHP + defs)':>21s}")
    for n in list(range(2, 13)) + [14, 16, 20, 24, 28, 32]:
        if n > MAX_N:
            break
        nvars, base, steps, var = cook_proof(n)
        ndef = sum(1 for s in steps if s[0] == "def")
        nrup = sum(1 for s in steps if s[0] == "rup")
        t0 = time.time()
        ok, msg = check(nvars, base, steps)
        t_own = time.time() - t0
        dt = "-"
        if have_dt and n <= 20:
            cnf, prf = write_drat(n, nvars, base, steps, tmp)
            out = subprocess.run([drat_trim, cnf, prf], capture_output=True, text=True, timeout=3600).stdout
            dt = "VERIFIED" if "s VERIFIED" in out else "FAILED"
        conf = conf_defs = "-"
        if n <= 11:
            res, _, stats = cdcl(base, conf_budget=20_000_000)
            conf = str(stats["conflicts"]) if res is False else f">{stats['conflicts']}"
            ext = list(base)
            for st in steps:
                if st[0] == "def":
                    _, q, p, a, b = st
                    ext += [(q, -p), (q, -a, -b), (-q, p, a), (-q, p, b)]
            res, _, stats = cdcl(ext, conf_budget=20_000_000)
            conf_defs = str(stats["conflicts"]) if res is False else f">{stats['conflicts']}"
        print(f"{n:3d} {n*(n+1):9d} {ndef:9d} {4*ndef:7d} {nrup:11d} {nrup/n**4:10.3f} "
              f"{('OK' if ok else 'FAIL: ' + msg) + f' {t_own:.1f}s':>12s} {dt:>12s} {conf:>30s} {conf_defs:>21s}", flush=True)
