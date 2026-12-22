"""Exhaustive enumeration.  Every orthogonal normalized cocycle G x G -> Z_k, k = p^s, of the small p-groups G below
(n = |G| = p^m).  For each BHFP code C = {f_g + lam 1} and its Gray image Phi(C) over Z_p:
  - the subgroup R = {g : f_g + C = C}; C is additive iff R = G (Lemma 3.1); R is a subgroup (Corollary 5.2(a));
  - Proposition 5.1: pi_g in PAut(C) iff g in R, checked for every g;
  - normal systematic sets: K = m + s coordinates of Phi(C) containing (1, y) for y in L = {0, e_0, ..., e_{s-2}}
    and bijective onto Z_p^K; we count them among all C(N - s, m) normal candidates;
  - for k = 4 and n = 8, also every systematic 5-set (normal or not).
The full cocycle identity (all the triples) is checked for every orthogonal cocycle.
The article uses the row k = 3, n = 9, Z9, in Section 3.3, after Theorem 3.8: the 18 orthogonal cocycles give
non-additive codes with |R| = 3, and all of them have a normal information set, which for s = 1 is L-normal.

Usage:  python experiments/check_A_exhaustive.py > results/check_A_exhaustive_output.txt
"""
import json
import time
from collections import Counter

import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import (GROUPS, all_combos, check_cocycles, cyclic, gray_words, groups_of_order_16, normal_combos,
                           orthogonal_cocycles_mod, systematic_mask)

CASES = [  # (k, p, s, groups)
    (2, 2, 1, ["Z4", "Z2^2"]),
    (2, 2, 1, ["Z8", "Z4xZ2", "Z2^3", "D8", "Q8"]),
    (2, 2, 1, "order16"),
    (3, 3, 1, ["Z3"]),
    (3, 3, 1, ["Z9", "Z3^2"]),
    (5, 5, 1, ["Z5"]),
    (4, 2, 2, ["Z4", "Z2^2"]),
    (4, 2, 2, ["Z8", "Z4xZ2", "Z2^3", "D8", "Q8"]),
    (8, 2, 3, ["Z4", "Z2^2"]),
    (8, 2, 3, ["Z8", "Z4xZ2", "Z2^3", "D8", "Q8"]),
    (9, 3, 2, ["Z3"]),
    (16, 2, 4, ["Z4", "Z2^2"]),
    (27, 3, 3, ["Z3"]),
]
G16 = groups_of_order_16()
EXTRA = {"Z5": cyclic(5)}


def table(name):
    if name in G16:
        return G16[name]
    if name in EXTRA:
        return EXTRA[name]
    return GROUPS[name]


def analyse(f, T, k, p, s, combos_normal, combos_all=None):
    n = len(f)
    W = np.array([(lam + f[g]) % k for lam in range(k) for g in range(n)])
    rows = {f[g].tobytes(): g for g in range(n)}
    R = [g for g in range(n) if all(((f[g] + f[h]) % k).tobytes() in rows for h in range(n))]
    Rset = set(R)
    closed = all(int(T[a][b]) in Rset for a in R for b in R)
    words = {w.tobytes() for w in W}
    # pi_g(v)(z) = v(gz): the permuted word is v[T[g]]
    paut = [g for g in range(n) if all(np.ascontiguousarray(w[T[g]]).tobytes() in words for w in W)]
    B = gray_words(W, p, s)
    nm = int(systematic_mask(B, p, combos_normal).sum())
    na = int(systematic_mask(B, p, combos_all).sum()) if combos_all is not None else None
    odd = bool((f % p).any())          # takes a value outside p Z_k (only meaningful for s >= 2)
    return {"R": len(R), "closed": closed, "paut_eq_R": paut == R, "normal": nm, "all": na, "odd": odd}


summary = []
grand = Counter()
for k, p, s, names in CASES:
    if names == "order16":
        names = list(G16)
    for name in names:
        T = table(name)
        n = len(T)
        m = round(np.log(n) / np.log(p))
        t0 = time.time()
        total, F = orthogonal_cocycles_mod(T, p, s)
        assert all(check_cocycles(F[i:i + 2000], T, k).all() for i in range(0, len(F), 2000))
        cn = normal_combos(n, p, s)
        ca = all_combos(n * p ** (s - 1), m + s) if (k == 4 and n == 8) else None
        st = [analyse(f, T, k, p, s, cn, ca) for f in F]
        add = [x for x in st if x["R"] == n]
        nadd = [x for x in st if x["R"] < n]
        row = {"k": k, "n": n, "G": name, "cocycles": total, "orthogonal": len(F), "additive": len(add),
               "nonadditive": len(nadd), "normal_systematic": sum(x["normal"] > 0 for x in st),
               "R_subgroup": all(x["closed"] for x in st), "paut_eq_R": all(x["paut_eq_R"] for x in st),
               "normal_candidates": len(cn),
               "min_normal": min((x["normal"] for x in st), default=None),
               "min_normal_nonadditive": min((x["normal"] for x in nadd), default=None),
               "R_nonadditive": dict(sorted(Counter(x["R"] for x in nadd).items())),
               "odd_values": sum(x["odd"] for x in st) if s >= 2 else None,
               "all_systematic_min": min((x["all"] for x in st), default=None) if ca is not None else None,
               "all_candidates": len(ca) if ca is not None else None,
               "seconds": round(time.time() - t0, 1)}
        summary.append(row)
        grand["orthogonal"] += len(F)
        grand["nonadditive"] += len(nadd)
        grand["normal_systematic"] += row["normal_systematic"]
        print(f"k={k:2d} n={n:2d} {name:11s} cocycles {total:9d} | orthogonal {len(F):6d}: additive {len(add):6d},"
              f" non-additive {len(nadd):5d} | with a normal systematic set {row['normal_systematic']:6d}"
              f" | fewest normal systematic sets {row['min_normal']} (non-additive {row['min_normal_nonadditive']})"
              f" of {len(cn)} | |R| of the non-additive {row['R_nonadditive']} | R subgroup {row['R_subgroup']},"
              f" PAut test {row['paut_eq_R']}"
              + (f" | with a value outside {p}Z_k: {row['odd_values']}" if s >= 2 else "")
              + (f" | systematic 5-sets: fewest {row['all_systematic_min']} of {len(ca)}" if ca is not None else "")
              + f" ({row['seconds']} s)", flush=True)
print(f"TOTAL: {grand['orthogonal']} orthogonal cocycles, {grand['nonadditive']} non-additive codes;"
      f" {grand['normal_systematic']} have a normal systematic set")
with open(RESULTS / "check_A_exhaustive.json", "w") as fh:
    json.dump(summary, fh, indent=1)
