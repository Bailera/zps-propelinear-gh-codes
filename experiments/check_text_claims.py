"""Two statements in the text of the article, outside its numbered examples.

  1. Section 3.1, after Proposition 3.2.  For G = Z_4, k = 2 and f(g,h) = phi(g) + phi(h) - phi(g+h) with
     (phi(0), ..., phi(3)) = (0, 0, 0, 1): f is a normalized cocycle, its rows are 0000, 0011, 0101 and 0110, M_f is a
     Hadamard matrix, the rows form a subgroup isomorphic to Z_2^2, and C is additive.  But f is not bilinear.
  2. Section 3.3, after Theorem 3.8.  The 18 orthogonal cocycles of G = Z_9 with values in Z_3 (all of them, by
     enumeration) give non-additive codes with |R| = 3 and with an L-normal information set.  One of them is delta(phi)
     with phi(3i + j) = ij for i, j in {0, 1, 2}.

Usage:  python experiments/check_text_claims.py > results/check_text_claims_output.txt
"""
import numpy as np

import _setup  # noqa: F401
from bhfp.gray_lib import (check_cocycles, cyclic, kernel_subgroup, normal_combos, orthogonal_cocycles_mod,
                           orthogonal_mask, systematic_mask, words)

from bhfp.groups import is_cocycle


def coboundary(phi, T, k):
    phi = np.asarray(phi)
    return (phi[:, None] + phi[None, :] - phi[T]) % k


# ---- 1. G = Z_4, k = 2
T = cyclic(4)
f = coboundary([0, 0, 0, 1], T, 2)
rows = ["".join(map(str, row)) for row in f]
H = (-1) ** f
code = {tuple(w) for w in words(f, 2)}
ok = {"normalized cocycle": is_cocycle(f, T, 2),
      "Hadamard matrix": bool((H @ H.T == 4 * np.eye(4, dtype=int)).all()),
      "rows closed under addition, of exponent 2": all("".join(map(str, (a + b) % 2)) in rows for a in f for b in f),
      "C additive": all(tuple((np.array(a) + b) % 2) in code for a in code for b in code)}
print(f"1. G = Z4, k = 2: rows {rows}; {ok}; f(1,2) = {f[1, 2]}, f(1,1) + f(1,1) = {2 * f[1, 1] % 2}")
assert rows == ["0000", "0011", "0101", "0110"] and all(ok.values()) and f[1, 2] == 1 and f[1, 1] == 0

# ---- 2. G = Z_9, k = 3
T = cyclic(9)
total, F = orthogonal_cocycles_mod(T, 3, 1)
assert check_cocycles(F, T, 3).all() and orthogonal_mask(F, 3, 3).all()
sizes = [len(kernel_subgroup(g, 3)) for g in F]
candidates = normal_combos(9, 3, 1)
normal = [int(systematic_mask(words(g, 3), 3, candidates).sum()) for g in F]
f = coboundary([(x // 3) * (x % 3) for x in range(9)], T, 3)
found = any((g == f).all() for g in F)
print(f"2. G = Z9, k = 3: {len(F)} of the {total} normalized cocycles are orthogonal; |R| = {sorted(set(sizes))};"
      f" L-normal information sets among the {len(candidates)} candidates: at least {min(normal)};"
      f" delta(phi) with phi(3i + j) = ij is one of them: {found}")
assert len(F) == 18 and set(sizes) == {3} and min(normal) > 0 and found
print("all checks passed")
