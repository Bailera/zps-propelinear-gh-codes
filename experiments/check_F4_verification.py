"""Example 3.10 of the article: the two codes over G = Z4 x Z4 x Z2 with k = 4 (n = 32) whose Gray images are
systematic but have no L-normal information set.  check_F3_directed_search.py found them.  This is an independent check.

  1. The formula of the article, f(g,h) = 2 g1 h2 + phi(g) + phi(h) - phi(gh) in Z_4 with the table of phi below,
     gives the first code of results/nonnormal_k4_Z4Z4Z2_777.npy; and the file .txt has the same two codes as the .npy.
  2. For each code: f is a normalized cocycle (all the triples), it is orthogonal (Lemma 2.9), R is trivial, the set J
     found by the search is an information set, and none of the C(62,5) = 6,471,002 sets of 7 positions that contain
     the block of the identity, that is, the positions 1 and 2, is an information set (every set is tested).

The element g = (g1, g2, g3) has index 8 g1 + 2 g2 + g3, and the coordinate (z, y) of Phi(C) has position 2i + y + 1,
where i is the index of z.

Usage:  python experiments/check_F4_verification.py > results/check_F4_verification_output.txt
"""
import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import (cyclic, direct, gray_words, groups_of_order_16, kernel_subgroup, normal_combos,
                           orthogonal_mask, systematic_mask, words)

from bhfp.groups import is_butson_log, is_cocycle

# phi(g1, g2, g3): rows g1 = 0..3, columns (g2, g3) in lexicographic order, as in Example 3.10
PHI = np.array([[0, 0, 0, 0, 1, 3, 1, 3],
                [0, 0, 1, 2, 1, 1, 3, 0],
                [1, 3, 1, 1, 3, 3, 3, 1],
                [0, 2, 0, 3, 0, 2, 3, 0]]).ravel()
FOUND_J = [[1, 3, 6, 8, 42, 44, 45], [1, 4, 5, 7, 34, 35, 38]]      # positions, found by check_F3_directed_search.py

T = np.array(direct(groups_of_order_16()["Z4xZ4"], cyclic(2)))
F = np.load(RESULTS / "nonnormal_k4_Z4Z4Z2_777.npy") % 4
g1, g2 = np.arange(32) // 8, np.arange(32) // 2 % 4
formula = (2 * np.outer(g1, g2) + PHI[:, None] + PHI[None, :] - PHI[T]) % 4
lines = (RESULTS / "nonnormal_k4_Z4Z4Z2_777.txt").read_text().splitlines()
tables = [i for i, line in enumerate(lines) if line.startswith("[")]
rows = [[line.split() for line in lines[i + 1:i + 33]] for i in tables]
T_txt = np.array(rows[0], dtype=int)
F_txt = [np.array([[int(c) for c in "".join(row)] for row in table]) for table in rows[1:]]
same = (formula == F[0]).all() and (T_txt == T).all() and len(F) == len(F_txt) == 2 and all(
    (a == b).all() for a, b in zip(F, F_txt))
print(f"1. the formula of the article gives code 0, and the files .npy and .txt have the same codes: {bool(same)}")
assert same

cn = normal_combos(32, 2, 2)
for i, f in enumerate(F):
    B = gray_words(words(f, 4), 2, 2)
    ok_coc = is_cocycle(f, T, 4)
    ok_orth = bool(orthogonal_mask(f[None], 4, 2)[0]) and is_butson_log(f, 4)
    R = kernel_subgroup(f, 4)
    ok_J = bool(systematic_mask(B, 2, np.array([FOUND_J[i]]) - 1)[0])
    nnorm = int(systematic_mask(B, 2, cn, chunk=50000).sum())
    print(f"2. code {i}: normalized cocycle {ok_coc}, orthogonal {ok_orth}, |R| = {len(R)} | the positions {FOUND_J[i]}"
          f" form an information set: {ok_J} | information sets among the {len(cn)} sets of 7 positions that contain"
          f" 1 and 2: {nnorm}", flush=True)
    assert ok_coc and ok_orth and len(R) == 1 and ok_J and nnorm == 0 and len(cn) == 6471002
print("all checks passed")
