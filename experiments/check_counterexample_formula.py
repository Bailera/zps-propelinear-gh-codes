"""Example 5.11 of the article: the formula for the cocycle f over G = Z4 x Z4 x Z2 (k = 4, n = 32).

Write g = (g1, g2, g3) with 0 <= g1, g2 <= 3 and 0 <= g3 <= 1, with index 8 g1 + 2 g2 + g3.  The article gives
  f(g,h) = -[g2+h2 >= 4] - g3 h3 - g1 h2 + 2 g1 h3 + 2 g2 h3 + phi(g) + phi(h) - phi(gh)   in Z_4,
with the table of phi below.  We check:
  1. the first five terms form a normalized cocycle;
  2. the formula gives the cocycle of results/check_B3_k4_n32.npz (first code over Z4 x Z4 x Z2), which is also the
     cocycle of results/counterexample_k4_n32.txt, with the same group table;
  3. f is a normalized cocycle, M_f is a BH(32,4) matrix, and R is trivial.

Usage:  python experiments/check_counterexample_formula.py > results/check_counterexample_formula_output.txt
"""
import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import cyclic, direct, groups_of_order_16, kernel_subgroup, orthogonal_mask

from bhfp.groups import is_butson_log, is_cocycle

# phi(g1, g2, g3): rows g1 = 0..3, columns (g2, g3) in lexicographic order, as in Example 5.11
PHI = [[0, 0, 0, 1, 3, 1, 3, 1],
       [0, 0, 0, 3, 1, 0, 1, 1],
       [1, 2, 2, 3, 1, 0, 1, 3],
       [3, 0, 0, 3, 1, 3, 1, 1]]
elems = [(a, b, c) for a in range(4) for b in range(4) for c in range(2)]
idx = lambda g: 8 * g[0] + 2 * g[1] + g[2]
mul = lambda g, h: ((g[0] + h[0]) % 4, (g[1] + h[1]) % 4, (g[2] + h[2]) % 2)
phi = {g: PHI[g[0]][2 * g[1] + g[2]] for g in elems}
assert phi[(0, 0, 0)] == 0


def f0(g, h):
    return (-(1 if g[1] + h[1] >= 4 else 0) - g[2] * h[2] - g[0] * h[1] + 2 * g[0] * h[2] + 2 * g[1] * h[2]) % 4


T = np.array([[idx(mul(g, h)) for h in elems] for g in elems])
F0 = np.array([[f0(g, h) for h in elems] for g in elems])
F = np.array([[(f0(g, h) + phi[g] + phi[h] - phi[mul(g, h)]) % 4 for h in elems] for g in elems])
ok0 = is_cocycle(F0, T, 4)
print(f"1. the first five terms form a normalized cocycle: {ok0}")
assert ok0

f_npz = np.load(RESULTS / "check_B3_k4_n32.npz")["Z4xZ4xZ2"][0] % 4
lines = (RESULTS / "counterexample_k4_n32.txt").read_text().splitlines()
i = lines.index("[G table T, 32 rows]")
T_txt = np.array([[int(v) for v in lines[i + 1 + r].split()] for r in range(32)])
i = lines.index("[cocycle f, 32 rows, values in Z4]")
f_txt = np.array([[int(c) for c in lines[i + 1 + r].strip()] for r in range(32)])
T_lib = np.array(direct(groups_of_order_16()["Z4xZ4"], cyclic(2)))
same = bool((F == f_npz).all() and (F == f_txt).all() and (T == T_txt).all() and (T == T_lib).all())
print(f"2. the formula gives the cocycle of check_B3_k4_n32.npz and of counterexample_k4_n32.txt: {same}")
assert same

ok_coc = is_cocycle(F, T, 4) and (F[0] == 0).all() and (F[:, 0] == 0).all()
ok_bh = is_butson_log(F, 4) and bool(orthogonal_mask(F[None], 4, 2)[0])
R = kernel_subgroup(F, 4)
print(f"3. f is a normalized cocycle: {ok_coc}; M_f is a BH(32,4) matrix: {ok_bh}; |R| = {len(R)}")
assert ok_coc and ok_bh and len(R) == 1
print("phi, rows g1 = 0..3, columns (g2,g3) = (0,0),(0,1),(1,0),...,(3,1):")
for r in PHI:
    print("  ", " ".join(map(str, r)))
