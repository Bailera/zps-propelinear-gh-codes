"""Local search for orthogonal cocycles with values in Z_4 of the groups of order 32 below (150 s per group, at most
40 codes per group).  Every code found is saved in results/check_B3_k4_n32.npz (one array per group).  For each code
the backtracking search of gray_lib decides whether the Gray image has an L-normal information set.  When it has
none, an exhaustive search for an information set containing the coordinate (1,0) decides whether it is systematic:
by Theorem 5.5, Corollary 5.6(d) and Lemma 3.4(a) of the article this suffices, because the permutations P_x act
transitively on the 64 coordinates and map information sets to information sets.  The first code over Z4 x Z4 x Z2
has no information set: it is the cocycle of Example 5.11 (see check_H_nonsystematic_k4.py).

Usage:  python experiments/check_B3_k4_n32.py > results/check_B3_k4_n32_output.txt
"""
import time
from collections import Counter

import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import (GROUPS, L_coords, central_product, cyclic, dicyclic, dihedral, direct, find_information_set,
                           gray_words, groups_of_order_16, kernel_subgroup, search_orthogonal, systematic_mask)

rng = np.random.default_rng(20261125 + 32)
Z2, Z4 = cyclic(2), cyclic(4)
D8, Q8 = GROUPS["D8"], GROUPS["Q8"]
G16 = groups_of_order_16()
G32 = {"Z2^5": direct(Z2, G16["Z2^4"]), "Z4xZ4xZ2": direct(G16["Z4xZ4"], Z2), "Z2^2xD8": direct(direct(Z2, Z2), D8),
       "Z4xQ8": direct(Z4, Q8), "D32": dihedral(16), "Q32": dicyclic(8), "D8oQ8": central_product(D8, Q8, 4, 4)}
BUDGET, TARGET = 150, 40

saved = {}
grand = Counter()
for name, T in G32.items():
    n = len(T)
    t0 = time.time()
    found = {}
    rounds = 0
    while time.time() - t0 < BUDGET and len(found) < TARGET:
        F = search_orthogonal(T, 2, 2, chains=100, steps=40 * n, rng=rng)
        rounds += 1
        for f in F:
            found[f.tobytes()] = f
    tsearch = time.time() - t0
    F = list(found.values())[:TARGET]
    saved[name] = np.array(F) if F else np.zeros((0, n, n), dtype=np.int64)
    np.savez(RESULTS / "check_B3_k4_n32.npz", **saved)
    res = []
    for i, f in enumerate(F):
        W = np.array([(lam + f[g]) % 4 for lam in range(4) for g in range(n)])
        B = gray_words(W, 2, 2)
        J, nodes, exhausted = find_information_set(B, 2, L_coords(2, 2), max_nodes=10 ** 8)
        assert exhausted
        normal = J is not None and bool(systematic_mask(B, 2, np.array([J]))[0])
        systematic = normal
        if not normal:
            J2, nodes2, exhausted2 = find_information_set(B, 2, [0], max_nodes=10 ** 8)
            assert exhausted2
            systematic = J2 is not None and bool(systematic_mask(B, 2, np.array([J2]))[0])
            print(f"   {name}, code {i}: no L-normal information set; information set containing (1,0):"
                  f" {J2 if systematic else 'none, so not systematic'}", flush=True)
        res.append({"R": len(kernel_subgroup(f, 4)), "normal": normal, "systematic": systematic})
    nadd = [x for x in res if x["R"] < n]
    grand["codes"] += len(res)
    grand["nonadditive"] += len(nadd)
    grand["normal"] += sum(x["normal"] for x in res)
    grand["systematic"] += sum(x["systematic"] for x in res)
    print(f"k=4 n=32 {name:11s} found {len(F):3d} orthogonal cocycles ({rounds} rounds, {tsearch:.0f} s):"
          f" non-additive {len(nadd):3d} | with an L-normal information set {sum(x['normal'] for x in res):3d}"
          f" | systematic {sum(x['systematic'] for x in res):3d}"
          f" | |R| of the non-additive {dict(sorted(Counter(x['R'] for x in nadd).items()))}"
          f" ({time.time() - t0:.0f} s)", flush=True)
print(f"TOTAL: {grand['codes']} codes, {grand['nonadditive']} non-additive, {grand['normal']} with an L-normal"
      f" information set, {grand['systematic']} systematic")
