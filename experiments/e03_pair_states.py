"""E3 -- pair states / composite implication nodes (Direction 3).

(B) validates the three inference procedures against each other and against
    brute force;
(C) finds, with a SAT solver, the SMALLEST unsatisfiable formulas on which the
    s-probing closure PP_s is stuck (s = 1, 2, 3);
(D) measures how the required probing order grows on PHP, Tseitin and random
    3-CNF.

Run:  .venv/bin/python experiments/e03_pair_states.py [B] [C] [D]
"""
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frsd.core import (brute_sat, cdcl, extract_xors, php, random_ksat,
                       solve_2sat, tseitin_random_cubic)
from frsd.probing import (hardness, probe_closure, resolution_width,
                          smallest_counterexample, width_refutable)

parts = set(sys.argv[1:]) or {"B", "C", "D"}


def nvars(clauses):
    return max((abs(l) for c in clauses for l in c), default=0)


def validate_one(args):
    """Returns (unsound, is_unsat, stuck2, stuck3, inclusion_violation, hardness_violation)."""
    n, m, seed = args
    _, cls = random_ksat(n, m, 3, seed=seed)
    sat = brute_sat(n, cls)
    r2, _ = probe_closure(n, cls, 2)
    r3, _ = probe_closure(n, cls, 3)
    if sat:
        return (int(r2 or r3), 0, 0, 0, 0, 0)
    w3 = width_refutable(n, cls, 3)
    w4 = width_refutable(n, cls, 4)
    w5 = width_refutable(n, cls, 5)
    # width-s  =>  PP_s  =>  width-(s + max(s,3) - 1)
    incl = int((w3 and not r3) or (r2 and not w4) or (r3 and not w5) or (r2 and not r3))
    h = hardness(n, cls, 4)
    hdv = int((h <= 3 and not r2) or (h <= 4 and not r3))
    return (0, 1, int(not r2), int(not r3), incl, hdv)


# ---------------------------------------------------------------- (B) ------
if __name__ == "__main__" and "B" in parts:
    print("(B) cross-validation")
    rng = random.Random(7)
    bad = 0
    for t in range(3000):
        n = rng.randint(2, 8)
        cls = [tuple(rng.choice((v, -v)) for v in rng.sample(range(1, n + 1), 2)) for _ in range(rng.randint(1, 4 * n))]
        ref, _ = probe_closure(n, cls, 2)
        bad += ref != (solve_2sat(n, cls) is None)
    print(f"  PP_2 is complete on 2-CNF: 3000 random 2-CNFs, disagreements with SCC = {bad}")

    jobsB = []
    for t in range(2400):
        n = rng.randint(4, 8)
        jobsB.append((n, rng.randint(3 * n, 7 * n), rng.randrange(10**9)))
    with Pool(12) as pool:
        resB = pool.map(validate_one, jobsB, chunksize=20)
    sound_bad = sum(r[0] for r in resB)
    n_unsat = sum(r[1] for r in resB)
    stuck2 = sum(r[2] for r in resB)
    stuck3 = sum(r[3] for r in resB)
    incl_bad = sum(r[4] for r in resB)
    hd_bad = sum(r[5] for r in resB)
    print(f"  soundness: PP_2/PP_3 refuted a satisfiable formula in {sound_bad} cases")
    print(f"  on {n_unsat} random unsatisfiable 3-CNFs (n<=8): violations of "
          f"[width-3 => PP_3], [PP_2 => width-4], [PP_3 => width-5], [PP_2 => PP_3]: {incl_bad}")
    print(f"  violations of [hardness<=s+1 => PP_s refutes]: {hd_bad}")
    print(f"  PP_2 stuck on {stuck2}, PP_3 stuck on {stuck3} of these small random instances")

# ---------------------------------------------------------------- (C) ------
if __name__ == "__main__" and "C" in parts:
    print("\n(C) smallest unsatisfiable formulas on which the s-probing closure is stuck")
    for s, nmax in ((1, 4), (2, 7), (3, 9)):
        found = None
        for n in range(2, nmax + 1):
            t0 = time.time()
            status, F = smallest_counterexample(n, s, widths=(2, 3), conf_budget=3_000_000)
            print(f"  s={s}, n={n}: {status}  [{time.time()-t0:.1f}s]", flush=True)
            if status == "found":
                found = (n, F)
                break
            if status == "unknown":
                break
        if not found:
            continue
        n, F = found
        # minimise the number of clauses
        best = F
        k = len(F) - 1
        while k >= 1:
            status, G = smallest_counterexample(n, s, widths=(2, 3), max_clauses=k, conf_budget=3_000_000)
            if status != "found":
                print(f"    with at most {k} clauses: {status}")
                break
            best = G
            k = len(G) - 1
        F = best
        unsat = not brute_sat(n, F)
        ref, st = probe_closure(n, F, s)
        xors, rest = extract_xors(F)
        print(f"  => s={s}: smallest stuck formula has n={n} variables, {len(F)} clauses "
              f"(widths {sorted(set(len(c) for c in F))})")
        print(f"     independent check: unsatisfiable={unsat}, PP_{s} refutes={ref} (probes={st['probes']}, learned={st['learned']})")
        print(f"     hardness (nested probing depth) = {hardness(n, F, 5)}, resolution width = {resolution_width(n, F, 7)}")
        print(f"     XOR structure: {len(xors)} parity constraints {xors}, other clauses: {len(rest)}")
        print(f"     formula: {F}")

# ---------------------------------------------------------------- (D) ------


def analyse(args):
    name, n, cls, smax, kmax = args
    t0 = time.time()
    out = {"name": name, "n": n, "m": len(cls)}
    s_needed = None
    for s in range(1, smax + 1):
        ref, st = probe_closure(n, cls, s)
        if ref:
            s_needed = s
            out["probes"] = st["probes"]
            out["learned"] = st["learned"]
            break
    out["s"] = s_needed
    out["hd"] = hardness(n, cls, kmax)
    out["time"] = time.time() - t0
    return out


def random_job(args):
    from frsd.families import random_unsat

    n, i = args
    t0 = time.time()
    _, cls = random_unsat(n, i)
    out = {"n": n, "pp2": None, "pp3": None, "hd3": None, "hd4": None}
    out["conflicts"] = cdcl(cls)[2].get("conflicts", 0)
    out["pp2"] = int(probe_closure(n, cls, 2)[0])
    if n <= 80:
        out["pp3"] = 1 if out["pp2"] else int(probe_closure(n, cls, 3)[0])
    if n <= 100:
        h = hardness(n, cls, 3)
        out["hd3"] = int(h <= 3)
        if n <= 60:
            out["hd4"] = 1 if h <= 3 else int(hardness(n, cls, 4) <= 4)
    out["sec"] = time.time() - t0
    return out


if __name__ == "__main__" and "D" in parts:
    print("\n(D) required probing order on structured and random families")
    jobs = []
    for m in (2, 3, 4, 5):
        n, cls = php(m + 1, m)
        jobs.append((f"PHP {m+1}->{m}", n, cls, 4, 5))
    for nv in (4, 6, 8, 10, 12, 14):
        n, cls, _ = tseitin_random_cubic(nv, seed=nv)
        jobs.append((f"Tseitin cubic |V|={nv}", n, cls, 4, 5))
    with Pool(12) as pool:
        res = pool.map(analyse, jobs, chunksize=1)
    print(f"  {'instance':34s} {'vars':>4s} {'cls':>4s} {'min s (PP_s)':>12s} {'hardness':>9s} {'probes':>9s} {'learned':>8s} {'sec':>7s}")
    for r in res:
        s_txt = str(r["s"]) if r["s"] else ">max"
        hd = r["hd"]
        print(f"  {r['name']:34s} {r['n']:4d} {r['m']:4d} {s_txt:>12s} {hd if hd <= 5 else '>5':>9} "
              f"{r.get('probes', '-'):>9} {r.get('learned', '-'):>8} {r['time']:7.1f}")

    # random 3-CNF at the threshold: how far do pair / triple states reach?
    from frsd.families import random_unsat

    jobs = []
    for n in (20, 40, 60, 80, 100, 130, 160, 200):
        for i in range(8):
            jobs.append((n, i))
    with Pool(12) as pool:
        res = pool.map(random_job, jobs, chunksize=1)
    print("\n  random unsatisfiable 3-CNF, density 4.26, 8 instances per size")
    print(f"  {'n':>4s} {'refuted by PP_2':>16s} {'refuted by PP_3':>16s} {'hardness<=3':>12s} {'hardness<=4':>12s} "
          f"{'median CaDiCaL conflicts':>25s} {'max sec':>8s}")
    import statistics

    for n in (20, 40, 60, 80, 100, 130, 160, 200):
        rs = [r for r in res if r["n"] == n]

        def frac(key):
            vals = [r[key] for r in rs if r[key] is not None]
            return f"{sum(vals)}/{len(vals)}" if vals else "not run"

        print(f"  {n:4d} {frac('pp2'):>16s} {frac('pp3'):>16s} {frac('hd3'):>12s} {frac('hd4'):>12s} "
              f"{statistics.median(r['conflicts'] for r in rs):25.0f} {max(r['sec'] for r in rs):8.1f}")
