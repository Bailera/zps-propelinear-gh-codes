"""Finite groups as multiplication tables, 2-cocycles with values in Z_k, and extension groups.

A group of order n is an n x n array T with T[g][h] = gh and the identity at index 0.  A normalized 2-cocycle is an
n x n array f over Z_k with f(1,g) = f(g,1) = 0 and f(g,h) + f(gh,l) = f(h,l) + f(g,hl).
"""
import itertools
from collections import Counter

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


def alt4():
    perms = [q for q in itertools.permutations(range(4))
             if sum(1 for i in range(4) for j in range(i + 1, 4) if q[i] > q[j]) % 2 == 0]
    perms.sort(key=lambda q: (q != (0, 1, 2, 3), q))
    idx = {q: t for t, q in enumerate(perms)}
    return np.array([[idx[tuple(a[b[x]] for x in range(4))] for b in perms] for a in perms])


def is_group(T):
    n = len(T)
    ar = np.arange(n)
    if not (np.array_equal(T[0], ar) and np.array_equal(T[:, 0], ar)):
        return False
    return np.array_equal(T[T[:, :, None], ar[None, None, :]], T[ar[:, None, None], T[None, :, :]])


def inverses(T):
    n = len(T)
    return np.array([int(np.nonzero(T[x] == 0)[0][0]) for x in range(n)])


def element_orders(T):
    out = []
    for x in range(len(T)):
        y, o = x, 1
        while y != 0:
            y = T[y][x]
            o += 1
        out.append(o)
    return out


Z2, Z3, Z4 = cyclic(2), cyclic(3), cyclic(4)
GROUPS = {
    "Z3": cyclic(3), "Z4": Z4, "Z2^2": direct(Z2, Z2),
    "Z6": cyclic(6), "S3": dihedral(3),
    "Z8": cyclic(8), "Z4xZ2": direct(Z4, Z2), "Z2^3": direct(direct(Z2, Z2), Z2),
    "D8": dihedral(4), "Q8": dicyclic(2),
    "Z9": cyclic(9), "Z3^2": direct(Z3, Z3),
    "Z12": cyclic(12), "Z6xZ2": direct(cyclic(6), Z2), "D12": dihedral(6),
    "Dic3": dicyclic(3), "A4": alt4(),
}
# the groups of order 4, 8, 12 (k = 2) and 3, 6, 9, 12 (k = 3)
SURVEY = {2: ["Z4", "Z2^2", "Z8", "Z4xZ2", "Z2^3", "D8", "Q8", "Z12", "Z6xZ2", "D12", "Dic3", "A4"],
          3: ["Z3", "Z6", "S3", "Z9", "Z3^2", "Z12", "Z6xZ2", "D12", "Dic3", "A4"]}


# ------------------------------------------------------------------------ cocycles with values in Z_p ----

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


def coboundary_matrix(T):
    """Integer matrix of the linear conditions on f (as a vector of length n^2): the cocycle identity for every
    triple (g, h, l) and the normalization f(1, x) = f(x, 1) = 0."""
    n = len(T)
    g, h, k = [a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")]
    m = n ** 3
    A = np.zeros((m + 2 * n, n * n), dtype=np.int64)
    r = np.arange(m)
    np.add.at(A, (r, g * n + h), 1)
    np.add.at(A, (r, T[g, h] * n + k), 1)
    np.add.at(A, (r, g * n + T[h, k]), -1)
    np.add.at(A, (r, h * n + k), -1)
    for x in range(n):
        A[m + x, x] = 1            # f(1, x) = 0
        A[m + n + x, x * n] = 1    # f(x, 1) = 0
    return A


def cocycle_basis(T, p):
    """Basis of the Z_p-space of normalized 2-cocycles G x G -> Z_p (p prime)."""
    n = len(T)
    R, piv = rref_mod(coboundary_matrix(T), p)
    pivset = set(piv)
    basis = []
    for f in range(n * n):
        if f in pivset:
            continue
        v = np.zeros(n * n, dtype=np.int64)
        v[f] = 1
        for i, c in enumerate(piv):
            v[c] = (-R[i, f]) % p
        basis.append(v)
    return np.array(basis, dtype=np.int64).reshape(len(basis), n * n)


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


def orthogonal_cocycles(T, p, chunk=30000):
    """All orthogonal cocycles of G with values in Z_p (p prime), by enumeration of the cocycle space.
    Returns (dimension of the space, array of the orthogonal cocycles)."""
    n = len(T)
    B = cocycle_basis(T, p)
    d = len(B)
    if n % p:
        return d, np.zeros((0, n, n), dtype=np.int64)
    pw = p ** np.arange(d, dtype=np.int64)
    out = []
    for start in range(0, p ** d, chunk):
        idx = np.arange(start, min(p ** d, start + chunk), dtype=np.int64)
        co = (idx[:, None] // pw[None, :]) % p
        P = ((co @ B) % p).reshape(-1, n, n)
        ok = np.ones(len(P), dtype=bool)
        for v in range(p):                      # k prime: every row other than the first is balanced
            ok &= ((P[:, 1:, :] == v).sum(axis=2) == n // p).all(axis=1)
        if ok.any():
            out.append(P[ok])
    res = np.concatenate(out) if out else np.zeros((0, n, n), dtype=np.int64)
    return d, res


def all_Z4_cocycles(T):
    """All normalized 2-cocycles G x G -> Z_4, obtained by lifting the cocycles modulo 2."""
    n = len(T)
    A = coboundary_matrix(T)
    B2 = cocycle_basis(T, 2)
    d2 = len(B2)
    idx = np.arange(2 ** d2, dtype=np.int64)
    Z2c = (((idx[:, None] >> np.arange(d2)[None, :]) & 1) @ B2) % 2
    Aa = A @ Z2c.T
    assert not (Aa % 2).any()
    M = np.concatenate([A % 2, (Aa // 2) % 2], axis=1) % 2
    nv = n * n
    r, piv = 0, []
    for c in range(nv):
        nz = np.nonzero(M[r:, c])[0]
        if nz.size == 0:
            continue
        pr = r + int(nz[0])
        if pr != r:
            M[[r, pr]] = M[[pr, r]]
        col = M[:, c].copy()
        col[r] = 0
        idr = np.nonzero(col)[0]
        if idr.size:
            M[idr] = (M[idr] + M[r][None, :]) % 2
        piv.append(c)
        r += 1
        if r == len(M):
            break
    consistent = ~(M[r:, nv:].any(axis=0))
    sols = np.zeros((2 ** d2, nv), dtype=np.int64)
    for i, c in enumerate(piv):
        sols[:, c] = M[i, nv:]
    out = [((Z2c[j] + 2 * sols[j])[None, :] + 2 * Z2c) % 4 for j in np.nonzero(consistent)[0]]
    return np.concatenate(out).reshape(-1, n, n)


def is_orth(C, k):
    """For an array of cocycles C (logarithmic form), whether every row other than the first sums to zero."""
    z = np.exp(2j * np.pi * np.arange(k) / k)
    return (np.abs(z[C[:, 1:, :] % k].sum(axis=2)) < 1e-9).all(axis=1)


# ------------------------------------------------------------------------------------ extension groups ----

def extension(T, psi, k):
    """E_psi = Z_k x G with (u, g)(w, h) = (u + w + psi(g, h), gh); the element (u, g) has index u * n + g."""
    n = len(T)
    E = np.zeros((k * n, k * n), dtype=int)
    u = np.arange(k)
    for a in range(k):
        for g in range(n):
            E[a * n + g] = (((a + u[:, None] + psi[g][None, :]) % k) * n + T[g][None, :]).reshape(-1)
    return E


def closure(E, gens):
    S = {0}
    frontier = set(gens) | {0}
    while frontier:
        S |= frontier
        new = set()
        for a in frontier:
            for b in S:
                new.add(int(E[a][b]))
                new.add(int(E[b][a]))
        frontier = new - S
    return S


def fingerprint(E):
    """(order, element orders with multiplicities, |centre|, |derived subgroup|, conjugacy class sizes)."""
    N = len(E)
    inv = inverses(E)
    ar = np.arange(N)
    orders = tuple(sorted(Counter(element_orders(E)).items()))
    center = int(sum(1 for a in range(N) if np.array_equal(E[a], E[:, a])))
    seen, sizes = set(), []
    for a in range(N):
        if a in seen:
            continue
        cl = set(E[E[ar, a], inv].tolist())
        seen |= cl
        sizes.append(len(cl))
    comm = set(E[E[inv[:, None], inv[None, :]], E].ravel().tolist())     # x^-1 y^-1 x y
    derived = len(closure(E, comm))
    return (N, orders, center, derived, tuple(sorted(sizes)))


def is_prime(m):
    return m > 1 and all(m % d for d in range(2, int(m ** 0.5) + 1))


def is_supersolvable(E):
    """A finite group is supersolvable if and only if it has a normal subgroup N of prime order with G/N
    supersolvable; any such N can be used, since quotients of supersolvable groups are supersolvable."""
    N = len(E)
    if N == 1:
        return True
    inv = inverses(E)
    orders = element_orders(E)
    for x in range(1, N):
        if not is_prime(orders[x]):
            continue
        H, y = [0], x
        while y != 0:
            H.append(y)
            y = int(E[y][x])
        Hs = set(H)
        if all(int(E[E[g][x]][inv[g]]) in Hs for g in range(N)):
            rep = [min(int(E[e][h]) for h in H) for e in range(N)]
            reps = sorted(set(rep))
            pos = {r: i for i, r in enumerate(reps)}
            Q = np.array([[pos[rep[int(E[a][b])]] for b in reps] for a in reps])
            return is_supersolvable(Q)
    return False


def name_order24(fp):
    """The groups of order 24 with a unique involution are determined by their element orders."""
    prof = dict(fp[1])
    if prof.get(2, 0) != 1:
        return None
    if prof.get(24):
        return "Z24"
    if prof.get(8):
        return "Z3 : Z8"
    if prof.get(12, 0) == 12:
        return "Q8 x Z3"
    if prof.get(12, 0) == 4:
        return "Dic6 (dicyclic of order 24)"
    if prof.get(12, 0) == 0:
        return "SL(2,3)"
    return None
