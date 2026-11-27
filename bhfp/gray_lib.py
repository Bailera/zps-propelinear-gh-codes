"""Helpers for the article on systematic encoding and permutation decoding of BHFP codes (Armario, Bailera).

Conventions, as in groups.py: a group of order n is its multiplication
table T (T[g][h] = gh, identity at index 0); a normalized cocycle f is an n x n integer array over Z_k; the codeword
f_g + lam*1 has label (lam, g) and index lam*n + g.  For k = p^s the Gray map is Carlet's map in the form of
Torres-Martin and Villanueva: phi(b)_y = b_{s-1} + sum_{i<s-1} b_i y_i, where b = sum b_i p^i and the coordinate y in
Z_p^{s-1} has index r = sum y_i p^i.  Coordinate (z, r) of the Gray image has index z * p^(s-1) + r.
"""
import itertools

import numpy as np

from bhfp.groups import GROUPS, cyclic, dicyclic, dihedral, direct, rref_mod  # noqa: F401


# ----------------------------------------------------------------------------------------------- groups ----

def from_mul(elements, mul, identity):
    els = [identity] + [e for e in elements if e != identity]
    idx = {e: i for i, e in enumerate(els)}
    return np.array([[idx[mul(a, b)] for b in els] for a in els])


def semidirect_cyclic(a, b, r):
    """Z_a x| Z_b, the generator of Z_b acting on Z_a by x -> r x (r^b = 1 mod a)."""
    assert pow(r, b, a) == 1 % a
    els = [(x, y) for x in range(a) for y in range(b)]
    return from_mul(els, lambda u, v: ((u[0] + pow(r, u[1], a) * v[0]) % a, (u[1] + v[1]) % b), (0, 0))


def heisenberg(p):
    """Upper unitriangular 3x3 matrices over Z_p (extraspecial of exponent p for p odd, D8 for p = 2)."""
    els = list(itertools.product(range(p), repeat=3))
    return from_mul(els, lambda u, v: ((u[0] + v[0]) % p, (u[1] + v[1]) % p, (u[2] + v[2] + u[0] * v[1]) % p),
                    (0, 0, 0))


def pauli():
    """<X, Z, iI>: elements i^a X^b Z^c; Z X = -X Z."""
    els = list(itertools.product(range(4), range(2), range(2)))
    return from_mul(els, lambda u, v: ((u[0] + v[0] + 2 * u[2] * v[1]) % 4, (u[1] + v[1]) % 2, (u[2] + v[2]) % 2),
                    (0, 0, 0))


def g16_3():
    """(Z4 x Z2) x| Z2 with c a c = a b, c b c = b (SmallGroup(16,3))."""
    els = list(itertools.product(range(4), range(2), range(2)))

    def mul(u, v):
        x2, y2 = v[0], (v[1] + u[2] * v[0]) % 2
        return ((u[0] + x2) % 4, (u[1] + y2) % 2, (u[2] + v[2]) % 2)
    return from_mul(els, mul, (0, 0, 0))


def closure(T, gens):
    H = {0}
    frontier = [0]
    while frontier:
        new = []
        for h in frontier:
            for g in gens:
                x = int(T[h][g])
                if x not in H:
                    H.add(x)
                    new.append(x)
        frontier = new
    return H


def quotient(T, Z):
    """G / Z for a central subgroup Z (list of indices containing 0)."""
    n = len(T)
    coset = {}
    reps = []
    for g in range(n):
        if g in coset:
            continue
        c = len(reps)
        reps.append(g)
        for z in Z:
            coset[int(T[g][z])] = c
    return np.array([[coset[int(T[a][b])] for b in reps] for a in reps])


def central_product(A, B, za, zb):
    """A o B: (A x B) / <(za, zb)> for central involutions za of A and zb of B."""
    P = direct(A, B)
    nb = len(B)
    z = za * nb + zb
    return quotient(P, [0, z])


def generators(T):
    """A generating set, chosen greedily."""
    S, H = [], {0}
    for g in range(len(T)):
        if g not in H:
            S.append(g)
            H = closure(T, S)
    return S


def is_group(T):
    n = len(T)
    if sorted(T[0]) != list(range(n)) or any(sorted(r) != list(range(n)) for r in T):
        return False
    return all(T[T[a][b]][c] == T[a][T[b][c]] for a in range(n) for b in range(n) for c in range(n))


# --------------------------------------------------------------------------------------------- cocycles ----

_CACHE = {}


def cocycle_equations(T):
    """Cached for the last group only: for |G| = 64 the matrix takes up to 0.8 GB."""
    key = ("eq", np.asarray(T).tobytes())
    if key not in _CACHE:
        for old in [c for c in _CACHE if c[0] == "eq"]:
            del _CACHE[old]
        _CACHE[key] = _cocycle_equations(T)
    return _CACHE[key]


def _cocycle_equations(T):
    """Integer matrix of the conditions on f (a vector of length n^2): the cocycle identity
    f(g,h) + f(gh,l) - f(h,l) - f(g,hl) = 0 for every g, h and every l in a generating set S, and the
    normalization.  For normalized f this is equivalent to the identity for every l.  Indeed, let
    D(g,h,l) = f(g,h) + f(gh,l) - f(h,l) - f(g,hl).  For every f, D(g,h,ld) = D(g,h,l) + D(h,l,d) - D(gh,l,d)
    + D(g,hl,d).  So D(g,h,ld) = D(g,h,l) when D vanishes for d in S, and D(g,h,1) = 0 for normalized f; induction
    on the length of l as a word in S gives D = 0."""
    n = len(T)
    S = generators(T)
    rows = []
    for l in S:
        for g in range(n):
            for h in range(n):
                r = np.zeros(n * n, dtype=np.int64)
                r[g * n + h] += 1
                r[T[g][h] * n + l] += 1
                r[h * n + l] -= 1
                r[g * n + T[h][l]] -= 1
                rows.append(r)
    for x in range(n):
        r = np.zeros(n * n, dtype=np.int64)
        r[x] = 1
        rows.append(r)
        r = np.zeros(n * n, dtype=np.int64)
        r[x * n] = 1
        rows.append(r)
    return np.array(rows)


def _rref_gf2(A):
    """RREF over GF(2) with rows as Python ints; returns (rows, pivots) with bit c = column c."""
    ncol = A.shape[1]
    rows = [int("".join(map(str, r[::-1] % 2)), 2) if r.any() else 0 for r in A]
    rows = [r for r in rows if r]
    piv, R = [], []
    for c in range(ncol):
        bit = 1 << c
        k = next((i for i, r in enumerate(rows) if r & bit), None)
        if k is None:
            continue
        pr = rows.pop(k)
        rows = [r ^ pr if r & bit else r for r in rows]
        R = [r ^ pr if r & bit else r for r in R]
        R.append(pr)
        piv.append(c)
    return R, piv


def cocycle_basis(T, p):
    """Basis (d x n^2) of the Z_p-space of normalized cocycles G x G -> Z_p (cached)."""
    key = ("basis", np.asarray(T).tobytes(), p)
    if key not in _CACHE:
        _CACHE[key] = _cocycle_basis(T, p)
    return _CACHE[key]


def _cocycle_basis(T, p):
    n = len(T)
    A = cocycle_equations(T)
    nv = n * n
    if p == 2:
        R, piv = _rref_gf2(A)
        pivset = set(piv)
        basis = []
        for free in range(nv):
            if free in pivset:
                continue
            v = np.zeros(nv, dtype=np.int64)
            v[free] = 1
            for r, c in zip(R, piv):
                if (r >> free) & 1:
                    v[c] = 1
            basis.append(v)
        return np.array(basis)
    R, piv = rref_mod(A % p, p)
    pivset = set(piv)
    basis = []
    for free in range(nv):
        if free in pivset:
            continue
        v = np.zeros(nv, dtype=np.int64)
        v[free] = 1
        for i, c in enumerate(piv):
            v[c] = (-R[i, free]) % p
        basis.append(v)
    return np.array(basis)


def check_cocycles(F, T, k):
    """Boolean array: which rows of F (m x n^2) are normalized cocycles mod k (full identity, every triple)."""
    n = len(T)
    F = F.reshape(-1, n, n) % k
    ar = np.arange(n)
    ok = ~(F[:, 0, :].any(axis=1)) & ~(F[:, :, 0].any(axis=1))
    for l in range(n):
        lhs = F + F[:, T, l]                          # f(g,h) + f(gh,l)
        rhs = F[:, :, l][:, None, :] + F[:, ar[:, None], T[:, l][None, :]]   # f(h,l) + f(g,hl)
        ok &= ~(((lhs - rhs) % k).reshape(len(F), -1).any(axis=1))
    return ok


def rref_partial(M, p, ncols):
    """Row reduction modulo p pivoting only in the first ncols columns; the row operations are applied to all
    columns.  Returns (reduced matrix, rank, pivot columns)."""
    M = M.copy() % p
    rows = M.shape[0]
    r, piv = 0, []
    for c in range(ncols):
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
    return M, r, piv


def lift_batch(T, A, F, p, level, basis_p, rng):
    """F: integer array (m x n^2) of cocycles mod p^level.  Returns the liftable ones, each lifted to a uniformly
    random cocycle mod p^(level+1): f + p^level (u0 + random element of the Z_p cocycle space), where u0 is a
    particular solution of A u = -(A f)/p^level (mod p)."""
    q = p ** level
    AF = A @ F.T                                    # rows x m, all divisible by q
    assert not (AF % q).any()
    Bm = (-(AF // q)) % p
    nv = A.shape[1]
    M, r, piv = rref_partial(np.concatenate([A % p, Bm], axis=1), p, nv)
    consistent = ~(M[r:, nv:].any(axis=0))
    U = np.zeros((len(F), nv), dtype=np.int64)
    for i, c in enumerate(piv):
        U[:, c] = M[i, nv:]
    m = int(consistent.sum())
    F2 = F[consistent] + q * ((U[consistent] + rng.integers(0, p, (m, len(basis_p))) @ basis_p) % p)
    return F2 % (q * p), consistent


def random_cocycles(T, p, s, count, rng, batch=4000):
    """About `count` uniformly random normalized cocycles G x G -> Z_{p^s} (fewer if many are not liftable)."""
    n = len(T)
    Bp = cocycle_basis(T, p)
    A = cocycle_equations(T)
    out = []
    got = 0
    while got < count:
        m = min(batch, count - got)
        F = (rng.integers(0, p, (m, len(Bp))) @ Bp) % p
        for level in range(1, s):
            F, _ = lift_batch(T, A, F, p, level, Bp, rng)
            if len(F) == 0:
                break
        out.append(F)
        got += m
    F = np.concatenate(out) if out else np.zeros((0, n * n), dtype=np.int64)
    return F.reshape(-1, n, n), Bp


def orthogonal_mask(F, k, p):
    """F: m x n x n over Z_k, k = p^s.  Row g != 1 satisfies sum_z zeta^{f(g,z)} = 0 iff its value counts N_c
    satisfy N_c = N_{c + k/p} (Lemma 2.8 of the article)."""
    m, n, _ = F.shape
    ok = np.ones(m, dtype=bool)
    h = k // p
    counts = np.stack([(F[:, 1:, :] == c).sum(axis=2) for c in range(k)], axis=2)   # m x (n-1) x k
    for c in range(k - h):
        ok &= (counts[:, :, c] == counts[:, :, c + h]).all(axis=1)
    return ok


# --------------------------------------------------------------------------------------------- the code ----

def words(f, k):
    """kn x n array; row lam*n + g is f_g + lam*1."""
    n = len(f)
    return np.array([(lam + f[g]) % k for lam in range(k) for g in range(n)])


def gray_table(p, s):
    """phi_s(b), b in Z_{p^s}, as a p^s x p^(s-1) array."""
    q = p ** s
    Y = np.array([[(r // p ** i) % p for i in range(s - 1)] for r in range(p ** (s - 1))], dtype=np.int64)
    D = np.array([[(b // p ** i) % p for i in range(s)] for b in range(q)], dtype=np.int64)
    if s == 1:
        return D[:, :1] % p
    return (D[:, s - 1:s] + D[:, :s - 1] @ Y.T) % p


def gray_words(W, p, s):
    return gray_table(p, s)[W].reshape(len(W), -1)


def L_coords(p, s):
    """Indices r of y = 0, e_0, ..., e_{s-2}: an information set of phi_s(Z_{p^s})."""
    return [0] + [p ** i for i in range(s - 1)]


def kernel_subgroup(f, k, T=None):
    """R = {g : f_g + f_h is a row for every h}; then ker(C) = {f_g + lam 1 : g in R}."""
    n = len(f)
    rows = {tuple(f[g] % k): g for g in range(n)}
    R = [g for g in range(n) if all(tuple((f[g] + f[h]) % k) in rows for h in range(n))]
    return R


def kernel_size(W, k):
    S = {tuple(w) for w in W}
    return sum(all(tuple((w + c) % k) in S for c in W) for w in W)


def systematic_mask(B, q, combos, chunk=20000):
    """For each K-subset in combos (c x K), whether B restricted to it is injective (|B| = q^K rows)."""
    K = combos.shape[1]
    wts = q ** np.arange(K, dtype=np.int64)
    out = np.zeros(len(combos), dtype=bool)
    for a in range(0, len(combos), chunk):
        c = combos[a:a + chunk]
        keys = (B[:, c] * wts).sum(axis=2)
        S = np.sort(keys, axis=0)
        out[a:a + chunk] = (S[1:] != S[:-1]).all(axis=0)
    return out


def normal_combos(n, p, s):
    """All normal K-subsets: the s coordinates (1, y), y in L, plus m = log_p n further coordinates."""
    N = n * p ** (s - 1)
    m = round(np.log(n) / np.log(p))
    base = L_coords(p, s)
    rest = [c for c in range(N) if c not in base]
    combos = np.array([base + list(c) for c in itertools.combinations(rest, m)], dtype=np.int64)
    return combos


def all_combos(N, K):
    return np.array(list(itertools.combinations(range(N), K)), dtype=np.int64)


# ------------------------------------------------------------------------- local search for orthogonal ----

def imbalance(F, k, p):
    """Sum over rows g != 1 of sum_c (N_c - N_{c+k/p})^2; zero exactly for orthogonal cocycles."""
    m, n, _ = F.shape
    h = k // p
    counts = np.stack([(F[:, 1:, :] == c).sum(axis=2) for c in range(k)], axis=2)
    d = counts - np.roll(counts, -h, axis=2)
    return (d * d).sum(axis=(1, 2))


def search_orthogonal(T, p, s, chains, steps, rng, restarts=1):
    """Local search for orthogonal cocycles mod k = p^s: f = f0 + delta(phi), with f0 a random cocycle and phi a
    normalized map G -> Z_k changed one value at a time; a move is kept if the imbalance does not grow.
    Returns the distinct orthogonal cocycles found (array m x n x n)."""
    n = len(T)
    k = p ** s
    found = {}
    Tn = np.asarray(T)
    for _ in range(restarts):
        F0, _ = random_cocycles(T, p, s, chains, rng)
        C = len(F0)
        phi = np.zeros((C, n), dtype=np.int64)
        F = F0 % k
        score = imbalance(F, k, p)
        ar = np.arange(n)
        for _ in range(steps):
            x = rng.integers(1, n, C)
            dl = rng.integers(1, k, C)
            D = (np.equal.outer(x, ar)[:, :, None].astype(np.int64) + np.equal.outer(x, ar)[:, None, :]
                 - (Tn[None, :, :] == x[:, None, None])) * dl[:, None, None]
            F2 = (F + D) % k
            s2 = imbalance(F2, k, p)
            acc = s2 <= score
            F[acc] = F2[acc]
            score[acc] = s2[acc]
            for i in np.nonzero(score == 0)[0]:
                found[F[i].tobytes()] = F[i].copy()
            if (score == 0).all():
                break
    if not found:
        return np.zeros((0, n, n), dtype=np.int64)
    return np.array(list(found.values()))


# ------------------------------------------------------------------- exhaustive enumeration mod p^s ----

def orthogonal_cocycles_mod(T, p, s, chunk=400):
    """All orthogonal normalized cocycles G x G -> Z_{p^s}, by lifting all cocycles mod p level by level
    (each cocycle mod p^l lifts to exactly p^d cocycles mod p^(l+1), or to none).  Returns (number of cocycles
    mod p^s, array of the orthogonal ones)."""
    n = len(T)
    k = p ** s
    Bp = cocycle_basis(T, p)
    d = len(Bp)
    pw = p ** np.arange(d, dtype=np.int64)
    nv = n * n
    if s == 1:                                       # enumerate the Z_p-space in chunks
        out = []
        for a in range(0, p ** d, 50000):
            idx = np.arange(a, min(p ** d, a + 50000), dtype=np.int64)
            G = (((idx[:, None] // pw[None, :]) % p) @ Bp % p).reshape(-1, n, n)
            msk = orthogonal_mask(G, k, p)
            if msk.any():
                out.append(G[msk])
        return p ** d, (np.concatenate(out) if out else np.zeros((0, n, n), dtype=np.int64))
    A = cocycle_equations(T)
    idx = np.arange(p ** d, dtype=np.int64)
    allp = (((idx[:, None] // pw[None, :]) % p) @ Bp) % p
    F = allp
    for level in range(1, s):
        q = p ** level
        AF = A @ F.T
        assert not (AF % q).any()
        M, r, piv = rref_partial(np.concatenate([A % p, (-(AF // q)) % p], axis=1), p, nv)
        consistent = ~(M[r:, nv:].any(axis=0))
        U = np.zeros((len(F), nv), dtype=np.int64)
        for i, c in enumerate(piv):
            U[:, c] = M[i, nv:]
        Fp = (F[consistent] + q * U[consistent]) % (q * p)
        if level < s - 1:
            F = ((Fp[:, None, :] + q * allp[None, :, :]) % (q * p)).reshape(-1, nv)
            continue
        total = len(Fp) * len(allp)
        out = []
        for a in range(0, len(Fp), chunk):
            G = ((Fp[a:a + chunk, None, :] + q * allp[None, :, :]) % k).reshape(-1, n, n)
            m = orthogonal_mask(G, k, p)
            if m.any():
                out.append(G[m])
        res = np.concatenate(out) if out else np.zeros((0, n, n), dtype=np.int64)
        return total, res


def groups_of_order_16():
    Z2, Z4 = cyclic(2), cyclic(4)
    return {"Z16": cyclic(16), "Z4xZ4": direct(Z4, Z4), "(Z4xZ2):Z2": g16_3(), "Z4:Z4": semidirect_cyclic(4, 4, 3),
            "Z8xZ2": direct(cyclic(8), Z2), "M16": semidirect_cyclic(8, 2, 5), "D16": dihedral(8),
            "SD16": semidirect_cyclic(8, 2, 3), "Q16": dicyclic(4), "Z4xZ2^2": direct(Z4, direct(Z2, Z2)),
            "Z2xD8": direct(Z2, GROUPS["D8"]), "Z2xQ8": direct(Z2, GROUPS["Q8"]), "Z4oD8": pauli(),
            "Z2^4": direct(Z2, GROUPS["Z2^3"])}


# ------------------------------------------------------------------- information sets by backtracking ----

def find_information_set(B, p, base, max_nodes=10 ** 7):
    """Depth-first search for an information set of the code B (M x N over Z_p, M = p^K) containing `base`.
    A set J is an information set iff, adding its coordinates in any order, every step splits every class of
    codewords (equal on the coordinates already chosen) into p classes of equal size.  So the search adds
    coordinates in increasing order and keeps only those that split evenly; it is exhaustive.
    Returns (J or None, number of nodes visited, exhausted?)."""
    M, N = B.shape
    K = round(np.log(M) / np.log(p))
    label = np.zeros(M, dtype=np.int64)
    for i, c in enumerate(base):
        label = label * p + B[:, c]
        if np.bincount(label, minlength=p ** (i + 1)).min() != M // p ** (i + 1):
            return None, 0, True
    nodes = 0
    stack = [(list(base), label, (max(base) if base else -1))]
    others = [c for c in range(N) if c not in base]
    while stack:
        J, lab, last = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            return None, nodes, False
        depth = len(J)
        if depth == K:
            return J, nodes, True
        cand = np.array([c for c in others if c > last and c not in J], dtype=np.int64)
        if len(cand) < K - depth:
            continue
        new = lab[:, None] * p + B[:, cand]                  # M x |cand|
        size = M // p ** (depth + 1)
        cnt = np.zeros((len(cand), p ** (depth + 1)), dtype=np.int64)
        np.add.at(cnt, (np.repeat(np.arange(len(cand))[None, :], M, axis=0).ravel(), new.ravel()), 1)
        good = np.nonzero((cnt == size).all(axis=1))[0]
        for gi in good[::-1]:
            stack.append((J + [int(cand[gi])], new[:, gi], int(cand[gi])))
    return None, nodes, True
