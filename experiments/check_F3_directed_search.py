"""Local search for orthogonal cocycles of G = Z4 x Z4 x Z2 with values in Z_4 (n = 32), with the seed and the time
limit in seconds given on the command line; for the article, seed 777 and 2400 s.  The codes whose Gray image has no
L-normal information set are saved in results/nonnormal_k4_Z4Z4Z2_<seed>.npy.  For them, an exhaustive search for an
information set containing the coordinate (1,0) decides whether Phi(C) is systematic (by Theorem 5.5, Corollary 5.6(c)
and Lemma 3.4(a) of the article).  The search found the two codes of Example 3.10 of the article, whose Gray images are
systematic but have no L-normal information set (see check_F4_verification.py).

Usage:  python experiments/check_F3_directed_search.py 777 2400 > results/check_F3_directed_search_output.txt
"""
import sys
import time

import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import (L_coords, cyclic, direct, find_information_set, gray_words, groups_of_order_16,
                           kernel_subgroup, search_orthogonal, systematic_mask)

SEED, SECONDS = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(SEED)
T = direct(groups_of_order_16()["Z4xZ4"], cyclic(2))
t0 = time.time()
found = {}
bad = []
stats = {"codes": 0, "normal": 0, "no_normal_but_systematic": 0, "not_systematic": 0}
while time.time() - t0 < SECONDS:
    for f in search_orthogonal(T, 2, 2, 100, 1280, rng):
        key = f.tobytes()
        if key in found:
            continue
        found[key] = f
        stats["codes"] += 1
        W = np.array([(lam + f[g]) % 4 for lam in range(4) for g in range(32)])
        B = gray_words(W, 2, 2)
        J, nodes, ex = find_information_set(B, 2, L_coords(2, 2), max_nodes=10 ** 8)
        assert ex
        if J is not None:
            stats["normal"] += 1
            continue
        J2, nodes2, ex2 = find_information_set(B, 2, [0], max_nodes=10 ** 8)
        assert ex2
        if J2 is not None:
            assert systematic_mask(B, 2, np.array([J2]))[0]
            stats["no_normal_but_systematic"] += 1
            kind = f"systematic, e.g. J = {J2}"
        else:
            stats["not_systematic"] += 1
            kind = "NOT systematic"
        bad.append(f)
        np.save(RESULTS / f"nonnormal_k4_Z4Z4Z2_{SEED}.npy", np.array(bad))
        print(f"   code {stats['codes']}: no L-normal information set ({nodes} nodes), |R| = {len(kernel_subgroup(f, 4))};"
              f" search from (1,0): {nodes2} nodes -> {kind} ({time.time() - t0:.0f} s)", flush=True)
print(f"k=4 n=32 Z4xZ4xZ2: {stats} ({time.time() - t0:.0f} s)")
