"""Finite groups as multiplication tables, and tests for 2-cocycles and Butson Hadamard matrices.

A group of order n is an n x n array T with T[g][h] = gh and the identity at index 0.  A normalized 2-cocycle is an
n x n array f over Z_k with f(1,g) = f(g,1) = 0 and f(g,h) + f(gh,l) = f(h,l) + f(g,hl).
"""
import numpy as np


# --------------------------------------------------------------------------------------------- groups ----

def cyclic(n):
    return np.array([[(i + j) % n for j in range(n)] for i in range(n)])


def direct(A, B):
    """Direct product A x B; the element (i, j) has index i * |B| + j."""
    a, b = len(A), len(B)
    T = np.zeros((a * b, a * b), dtype=int)
    for i in range(a):
        for j in range(b):
            for k in range(a):
                for l in range(b):
                    T[i * b + j][k * b + l] = A[i][k] * b + B[j][l]
    return T


def dihedral(m):
    """Dihedral group of order 2m: <r, s | r^m = s^2 = 1, s r s = r^-1>."""
    els = [(i, j) for i in range(m) for j in range(2)]
    idx = {e: t for t, e in enumerate(els)}

    def mul(a, b):
        i, j = a
        k, l = b
        return ((i + k) % m, (j + l) % 2) if j == 0 else ((i - k) % m, (j + l) % 2)
    return np.array([[idx[mul(a, b)] for b in els] for a in els])


def dicyclic(m):
    """Dicyclic group of order 4m: <a, b | a^2m = 1, b^2 = a^m, b a b^-1 = a^-1>."""
    els = [(i, j) for i in range(2 * m) for j in range(2)]
    idx = {e: t for t, e in enumerate(els)}

    def mul(x, y):
        i, j = x
        k, l = y
        if j == 0:
            return ((i + k) % (2 * m), l)
        if l == 0:
            return ((i - k) % (2 * m), 1)
        return ((i - k + m) % (2 * m), 0)
    return np.array([[idx[mul(x, y)] for y in els] for x in els])


Z2, Z3, Z4 = cyclic(2), cyclic(3), cyclic(4)
GROUPS = {
    "Z3": cyclic(3), "Z4": Z4, "Z2^2": direct(Z2, Z2),
    "Z8": cyclic(8), "Z4xZ2": direct(Z4, Z2), "Z2^3": direct(direct(Z2, Z2), Z2),
    "D8": dihedral(4), "Q8": dicyclic(2),
    "Z9": cyclic(9), "Z3^2": direct(Z3, Z3),
}


# ------------------------------------------------------------------------------- linear algebra, tests ----

def rref_mod(M, p):
    """Reduced row echelon form modulo a prime p; returns (nonzero rows, pivot columns)."""
    M = M.copy() % p
    rows, cols = M.shape
    r, piv = 0, []
    for c in range(cols):
        nz = np.nonzero(M[r:, c])[0]
        if nz.size == 0:
            continue
        pr = r + int(nz[0])
        if pr != r:
            M[[r, pr]] = M[[pr, r]]
        M[r] = (M[r] * pow(int(M[r, c]), -1, p)) % p
        col = M[:, c].copy()
        col[r] = 0
        idx = np.nonzero(col)[0]
        if idx.size:
            M[idx] = (M[idx] - np.outer(col[idx], M[r])) % p
        piv.append(c)
        r += 1
        if r == rows:
            break
    return M[:r], piv


def is_cocycle(f, T, k):
    n = len(T)
    ar = np.arange(n)
    lhs = f[:, :, None] + f[T[:, :, None], ar[None, None, :]]
    rhs = f[ar[:, None, None], T[None, :, :]] + f[None, :, :]
    return (not ((lhs - rhs) % k).any()) and (not (f[0] % k).any()) and (not (f[:, 0] % k).any())


def is_butson_log(L, k):
    """H H* = n I for H = zeta_k^L (checked in complex arithmetic)."""
    H = np.exp(2j * np.pi * (np.asarray(L) % k) / k)
    n = len(L)
    return np.allclose(H @ H.conj().T, n * np.eye(n), atol=1e-8)
