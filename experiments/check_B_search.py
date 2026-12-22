"""Local search.  Larger p-groups, where the cocycles cannot be enumerated.  Orthogonal cocycles are found by a local
search (gray_lib.search_orthogonal: f = f0 + delta(phi), f0 a uniformly random cocycle, phi changed one value at a
time while the imbalance does not grow).  The codes found are not a uniform sample.  For each code: additive or not,
|R|, and whether Phi(C) has an L-normal information set (normal candidates tried in random order; we also estimate
the proportion of L-normal candidates that are information sets on a random sample of 2000).
The article uses the row k = 5, n = 25, G = Z5^2, in Section 3.3, after Theorem 3.8 (see check_B_z5_codes.py for the
check of its 29 codes).  The searches stop after a fixed time, so a rerun on another machine may find other numbers
of codes; check_B_replay.py repeats this one.

Usage:  python experiments/check_B_search.py > results/check_B_search_output.txt
"""
import itertools
import json
import time
from collections import Counter

import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import (GROUPS, L_coords, central_product, cyclic, dicyclic, dihedral, direct, gray_words,
                           groups_of_order_16, heisenberg, kernel_subgroup, pauli, search_orthogonal, semidirect_cyclic,
                           systematic_mask)

rng = np.random.default_rng(20261125)
Z2, Z4 = cyclic(2), cyclic(4)
D8, Q8 = GROUPS["D8"], GROUPS["Q8"]
G16 = groups_of_order_16()
G32 = {"Z2^5": direct(Z2, G16["Z2^4"]), "Z4xZ2^3": direct(Z4, direct(Z2, direct(Z2, Z2))),
       "Z4xZ4xZ2": direct(G16["Z4xZ4"], Z2), "Z8xZ4": direct(cyclic(8), Z4), "Z2^2xD8": direct(direct(Z2, Z2), D8),
       "Z2^2xQ8": direct(direct(Z2, Z2), Q8), "Z4xD8": direct(Z4, D8), "Z4xQ8": direct(Z4, Q8),
       "Z2xD16": direct(Z2, dihedral(8)), "Z2xQ16": direct(Z2, dicyclic(4)), "Z2xSD16": direct(Z2, G16["SD16"]),
       "D32": dihedral(16), "Q32": dicyclic(8), "SD32": semidirect_cyclic(16, 2, 7),
       "Z8:Z4": semidirect_cyclic(8, 4, 3), "D8oD8": central_product(D8, D8, 4, 4),
       "D8oQ8": central_product(D8, Q8, 4, 4), "Z2xZ4oD8": direct(Z2, pauli())}
G27 = {"Z27": cyclic(27), "Z9xZ3": direct(cyclic(9), cyclic(3)), "Z3^3": direct(cyclic(3), direct(cyclic(3), cyclic(3))),
       "3^(1+2)+": heisenberg(3), "3^(1+2)-": semidirect_cyclic(9, 3, 4)}
G25 = {"Z25": cyclic(25), "Z5^2": direct(cyclic(5), cyclic(5))}
G9 = {"Z9": cyclic(9), "Z3^2": direct(cyclic(3), cyclic(3))}

CASES = [(2, 2, 1, G32), (3, 3, 1, G27), (5, 5, 1, G25), (4, 2, 2, G16), (9, 3, 2, G9), (8, 2, 3, G16)]
BUDGET = {2: 90, 3: 120, 5: 120, 4: 90, 9: 150, 8: 90}       # seconds of search per group
TARGET = 100                                                     # distinct cocycles wanted per group


def central_check():
    # D8 has its central involution r^2 at index 4 (dihedral(4): element (2, 0) has index 2*2 + 0 = 4)
    T = GROUPS["D8"]
    assert all(T[4][g] == T[g][4] for g in range(8)) and T[4][4] == 0


def normal_search(B, n, p, s, rng, tries=2000):
    N = B.shape[1]
    m = round(np.log(n) / np.log(p))
    base = L_coords(p, s)
    rest = np.array([c for c in range(N) if c not in base])
    cands = np.array([np.concatenate([base, rng.choice(rest, m, replace=False)]) for _ in range(tries)])
    ok = systematic_mask(B, p, cands)
    return bool(ok.any()), float(ok.mean())


central_check()
summary = []
tot = Counter()
for k, p, s, groups in CASES:
    for name, T in groups.items():
        n = len(T)
        t0 = time.time()
        found = {}
        rounds = 0
        while time.time() - t0 < BUDGET[k] and len(found) < TARGET:
            F = search_orthogonal(T, p, s, chains=300 if n <= 16 else 200, steps=60 * n, rng=rng)
            rounds += 1
            for f in F:
                found[f.tobytes()] = f
        F = list(found.values())[:TARGET]
        stats = []
        for f in F:
            W = np.array([(lam + f[g]) % k for lam in range(k) for g in range(n)])
            R = kernel_subgroup(f, k)
            B = gray_words(W, p, s)
            ok, frac = normal_search(B, n, p, s, rng)
            if not ok:                                  # try every normal candidate before giving up
                base = L_coords(p, s)
                rest = [c for c in range(B.shape[1]) if c not in base]
                m = round(np.log(n) / np.log(p))
                for chunk in itertools.islice(itertools.combinations(rest, m), 0, None):
                    if systematic_mask(B, p, np.array([base + list(chunk)])).any():
                        ok = True
                        break
            stats.append({"R": len(R), "add": len(R) == n, "ok": ok, "frac": frac, "odd": bool((f % p).any())})
        nadd = [x for x in stats if not x["add"]]
        row = {"k": k, "n": n, "G": name, "found": len(F), "additive": len(F) - len(nadd), "nonadditive": len(nadd),
               "normal_ok": sum(x["ok"] for x in stats), "R_nonadditive": dict(sorted(Counter(x["R"] for x in nadd).items())),
               "min_frac": min((x["frac"] for x in stats), default=None),
               "odd": sum(x["odd"] for x in stats) if s >= 2 else None, "seconds": round(time.time() - t0)}
        summary.append(row)
        tot["found"] += len(F)
        tot["nonadditive"] += len(nadd)
        tot["ok"] += row["normal_ok"]
        print(f"k={k:2d} n={n:2d} {name:10s} found {len(F):4d} orthogonal cocycles ({rounds} rounds):"
              f" additive {row['additive']:4d}, non-additive {len(nadd):4d} | with an L-normal information set"
              f" {row['normal_ok']:4d} | smallest estimated proportion of L-normal candidates that are information"
              f" sets {row['min_frac']} | |R| of the non-additive {row['R_nonadditive']}"
              + (f" | with a value outside {p}Z_k: {row['odd']}" if s >= 2 else "") + f" ({row['seconds']} s)",
              flush=True)
print(f"TOTAL: {tot['found']} codes, {tot['nonadditive']} non-additive; {tot['ok']} with an L-normal information set")
with open(RESULTS / "check_B_search.json", "w") as fh:
    json.dump(summary, fh, indent=1)
