"""Example 5.7 of the article: the code over G = Z4 x Z4 x Z2 with k = 4 (n = 32) whose Gray image is not systematic.
Its cocycle f is the first code over Z4 x Z4 x Z2 found by check_B3_k4_n32.py (results/check_B3_k4_n32.npz).

  1. f is a normalized cocycle (all the triples), it is orthogonal (Lemma 2.9), and R is trivial.
  2. Phi(C) is a binary Hadamard code: 128 words of length 64, distances 32 and 64.
  3. The permutations P_x, x in C (Theorem 5.5 with E = Z_4), fix Phi(C) through psi_x and act transitively on the
     64 coordinates (Corollary 5.6(c)).  So Phi(C) is systematic iff it has an information set containing (1,0)
     (Lemma 3.4(a)).
  4. Brute force over all C(63,6) = 67,945,521 sets of 7 coordinates that contain (1,0): none is an information set.

Usage:  python experiments/check_H_nonsystematic_k4.py > results/check_H_nonsystematic_k4_output.txt
"""
import itertools
import time

import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import cyclic, direct, gray_table, groups_of_order_16, kernel_subgroup, orthogonal_mask

from bhfp.groups import is_butson_log, is_cocycle

T = direct(groups_of_order_16()["Z4xZ4"], cyclic(2))
f = np.load(RESULTS / "check_B3_k4_n32.npz")["Z4xZ4xZ2"][0] % 4
n = 32
ok_coc, R = is_cocycle(f, T, 4), kernel_subgroup(f, 4)
ok_orth = bool(orthogonal_mask(f[None], 4, 2)[0]) and is_butson_log(f, 4)
print(f"1. normalized cocycle: {ok_coc} | orthogonal: {ok_orth} | |R| = {len(R)}")
assert ok_coc and ok_orth and len(R) == 1
GT = gray_table(2, 2)
lab = [(lam, g) for lam in range(4) for g in range(n)]
W = np.array([(lam + f[g]) % 4 for lam, g in lab])
B = GT[W].reshape(len(W), -1).astype(np.int64)                  # coordinate (z, y) has index 2z + y
D = {int(((B[i] != B[j]).sum())) for i, j in itertools.combinations(range(len(B)), 2)}
print("2. Gray image:", len({b.tobytes() for b in B}), "distinct words of length", B.shape[1], "| distances", sorted(D))
assert D == {32, 64} and len({b.tobytes() for b in B}) == 128

# 3. trials: P_x(z, y) = (g z, y + x(z) mod 2), psi_x(w) = Phi(x) + w o P_x
words = {b.tobytes() for b in B}
P = []
for i, (lam, g) in enumerate(lab):
    x = W[i]
    Px = np.array([2 * T[g][z] + (y ^ (int(x[z]) & 1)) for z in range(n) for y in range(2)])
    assert all((((B[i] + b[Px]) % 2).tobytes() in words) for b in B)
    P.append(Px)
orbit = {int(Px[0]) for Px in P}                                   # images of the coordinate (1,0) = index 0
print("3. every psi_x fixes Phi(C); the P_x map (1,0) to", len(orbit), "of the 64 coordinates")
assert len(orbit) == 64

# 4. brute force over the 7-sets containing coordinate 0
t0 = time.time()
others = np.arange(1, 64)
count = 0
total = 0
B8 = B.astype(np.int64)
combos_iter = itertools.combinations(others.tolist(), 6)
chunk = 50000
while True:
    block = list(itertools.islice(combos_iter, chunk))
    if not block:
        break
    cand = np.array(block, dtype=np.int64)
    keys = np.repeat(B8[:, :1], len(block), axis=1)                 # coordinate 0, bit 0
    for j in range(6):
        keys = keys + (B8[:, cand[:, j]] << (j + 1))
    S = np.sort(keys, axis=0)
    count += int((S[1:] != S[:-1]).all(axis=0).sum())
    total += len(block)
print(f"4. information sets among the {total} sets of 7 coordinates containing (1,0): {count}"
      f" ({time.time() - t0:.0f} s)")
assert (total, count) == (67945521, 0)
print("all checks passed")
