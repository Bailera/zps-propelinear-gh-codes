"""Section 3.4 of the article.  Independent check of the two codes found by check_F3_directed_search.py (k = 4,
n = 32, G = Z4 x Z4 x Z2) whose Gray images have no L-normal information set: cocycle and orthogonality with the
repository's functions, all C(62,5) L-normal candidates tested directly (not by backtracking), and the information
sets found by check_F3_directed_search.py.

Usage:  python experiments/check_F4_verification.py > results/check_F4_verification_output.txt
"""

import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import (cyclic, direct, gray_words, groups_of_order_16, kernel_subgroup, normal_combos,
                           systematic_mask)

from bhfp.groups import is_butson_log, is_cocycle

T = direct(groups_of_order_16()["Z4xZ4"], cyclic(2))
F = np.load(RESULTS / "nonnormal_k4_Z4Z4Z2_777.npy")
found_J = [[0, 2, 5, 7, 41, 43, 44], [0, 3, 4, 6, 33, 34, 37]]
cn = normal_combos(32, 2, 2)
for i, f in enumerate(F):
    W = np.array([(lam + f[g]) % 4 for lam in range(4) for g in range(32)])
    B = gray_words(W, 2, 2)
    nnorm = int(systematic_mask(B, 2, cn, chunk=50000).sum())
    ok_J = bool(systematic_mask(B, 2, np.array([found_J[i]]))[0])
    print(f"code {i}: cocycle {is_cocycle(f, T, 4)}, BH(32,4) {is_butson_log(f, 4)}, |R| = {len(kernel_subgroup(f, 4))}"
          f" | L-normal information sets among the {len(cn)} candidates: {nnorm}"
          f" | J = {found_J[i]} is an information set: {ok_J}", flush=True)
