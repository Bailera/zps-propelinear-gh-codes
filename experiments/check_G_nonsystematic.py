"""Example 3.9 of the article.  For an odd prime p let phi(x, y) = x^(p-1) + x y^(p-2) on F_p^2 and
f = delta(phi), f(g, h) = phi(g) + phi(h) - phi(g + h), a normalized cocycle of G = Z_p^2 with values in Z_p.
  1. phi is bent: every derivative D_u phi(X) = phi(X + u) - phi(X), u != 0, is balanced.  So f is orthogonal.
     The article uses this for p = 5 and p = 7, by a theorem of Kantor; here it is checked for the odd p <= 31.
  2. For p = 5 and p = 7, on the code C_f = Phi(C_f) (s = 1): f is a normalized cocycle, M_f is a BH(p^2, p) matrix,
     and none of the C(p^2 - 1, 2) sets of 3 coordinates that contain (0, 0), 276 and 1128, is an information set.
     The other sets of 3 coordinates are not information sets either (all C(25,3) and C(49,3) sets), and the subgroup
     R is trivial.
  3. For p = 3, f is bilinear and the code is additive (after Example 3.9).

Usage:  python experiments/check_G_nonsystematic.py > results/check_G_nonsystematic_output.txt
"""
import time

import numpy as np

import _setup  # noqa: F401
from bhfp.gray_lib import all_combos, cyclic, direct, kernel_subgroup, orthogonal_mask, systematic_mask

from bhfp.groups import is_butson_log, is_cocycle


def phi_table(p):
    return np.array([[(pow(x, p - 1, p) + x * pow(y, p - 2, p)) % p for y in range(p)] for x in range(p)])


def bent(p):
    """Every derivative of phi in a direction u != 0 is balanced on the p^2 points (x, y)."""
    t0 = time.time()
    phi = phi_table(p)
    X = np.array([(x, y) for x in range(p) for y in range(p)])
    vals = phi[X[:, 0], X[:, 1]]
    ok = all((np.bincount((phi[(X[:, 0] + a) % p, (X[:, 1] + b) % p] - vals) % p, minlength=p) == p).all()
             for a in range(p) for b in range(p) if (a, b) != (0, 0))
    print(f"p = {p}: phi bent: {ok} ({time.time() - t0:.1f} s)", flush=True)
    return ok


def code_check(p):
    phi = phi_table(p)
    els = [(x, y) for x in range(p) for y in range(p)]         # index x*p + y, as in direct(cyclic(p), cyclic(p))
    f = np.array([[(phi[g] + phi[h] - phi[((g[0] + h[0]) % p, (g[1] + h[1]) % p)]) % p for h in els] for g in els])
    T = direct(cyclic(p), cyclic(p))
    n = p * p
    W = np.array([(lam + f[g]) % p for lam in range(p) for g in range(n)])
    ok_coc = is_cocycle(f, T, p)
    ok_bh = is_butson_log(f, p) and bool(orthogonal_mask(f[None], p, p)[0])
    sets = all_combos(n, 3)
    with0 = sets[sets[:, 0] == 0]                                # the sets that contain the coordinate (0, 0)
    info, info0 = int(systematic_mask(W, p, sets).sum()), int(systematic_mask(W, p, with0).sum())
    R = kernel_subgroup(f, p)
    print(f"f = delta(phi), p = {p}: cocycle {ok_coc}, BH({n},{p}) {ok_bh} | information sets among the {len(with0)}"
          f" sets of 3 coordinates that contain (0,0): {info0}, among all the {len(sets)} sets of 3 coordinates: {info}"
          f" | |R| = {len(R)}", flush=True)
    assert ok_coc and ok_bh and info0 == info == 0 and len(R) == 1 and len(with0) == (n - 1) * (n - 2) // 2


def additive_case():
    p, n = 3, 9
    phi = phi_table(p)
    els = [(x, y) for x in range(p) for y in range(p)]
    T = direct(cyclic(p), cyclic(p))
    f = np.array([[(phi[g] + phi[h] - phi[((g[0] + h[0]) % p, (g[1] + h[1]) % p)]) % p for h in els] for g in els])
    bilinear = all(((f[g] + f[h] - f[T[g][h]]) % p == 0).all() and ((f[:, g] + f[:, h] - f[:, T[g][h]]) % p == 0).all()
                   for g in range(n) for h in range(n))
    print(f"f = delta(phi), p = 3: f bilinear {bilinear}, |R| = {len(kernel_subgroup(f, p))} = n, so C is additive")
    assert bilinear and is_cocycle(f, T, p) and len(kernel_subgroup(f, p)) == n


if __name__ == "__main__":
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
        assert bent(p)
    for p in (5, 7):
        code_check(p)
    additive_case()
    print("all checks passed")
