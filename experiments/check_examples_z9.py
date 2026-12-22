"""The code over Z_9 of Examples 2.10, 3.11, 4.2 and 5.11 of the article.

p = 3, s = 2, k = 9, G = <w> of order 3 (w^i <-> i), f(w^i, w^j) = 3ij in Z_9.  Gray map phi(b)_y = b_1 + b_0 y,
y in Y = Z_3.  The coordinate (w^i, y) of Phi(C) has position 3i + y + 1.

  - Example 2.10: f is a normalized orthogonal cocycle, C is additive, Phi(C) has 27 words and minimum distance 6.
  - Example 3.11: the six sets ({1} x L) u {(z, y)}, z != 1, are information sets; J = {1, 2, 6}.
  - Example 4.2: the steps of Algorithm 4.1 for J, on every message, and the message (2, 0, 0).
  - Example 5.11: the trials psi_x, x in C_E, their permutations, tau = 3 for J and 2 for J' = {1, 2, 4}, every error
    of weight at most 2 is corrected, and the word r of the text.

Usage:  python experiments/check_examples_z9.py > results/check_examples_z9_output.txt
"""
import itertools

p, s, k, n = 3, 2, 9, 3
f = lambda i, j: (3 * i * j) % k                      # i, j in Z_3, exponents of w


def word(g, lam):
    return tuple((f(g, z) + lam) % k for z in range(n))


def gray(b):
    b0, b1 = b % 3, b // 3
    return tuple((b1 + b0 * y) % 3 for y in range(3))


def Phi(v):
    return tuple(t for b in v for t in gray(b))


def dist(u, v):
    return sum(a != b for a, b in zip(u, v))


def proj(w, J):
    return tuple(w[q - 1] for q in J)


def balanced(row):
    """Lemma 2.9: the powers of zeta_k with the exponents of the row sum to zero iff N_c = N_(c + k/p) for every c,
    where N_c is the number of entries equal to c."""
    return all(row.count(c) == row.count((c + k // p) % k) for c in range(k))


# ---- Example 2.10
assert all((f(a, b) + f((a + b) % 3, c) - f(b, c) - f(a, (b + c) % 3)) % k == 0
           for a in range(3) for b in range(3) for c in range(3))
assert all(f(0, j) == f(j, 0) == 0 for j in range(3))
assert all(balanced(word(g, 0)) for g in range(1, 3))                                    # orthogonal
rows = [word(g, 0) for g in range(3)]
assert rows == [(0, 0, 0), (0, 3, 6), (0, 6, 3)]
C = {word(g, lam): (g, lam) for g in range(3) for lam in range(k)}
assert len(C) == 27
assert all(tuple((x + y) % k for x, y in zip(u, v)) in C for u in C for v in C)          # additive
assert all(gray(b0 + 3 * b1) == (b1, (b1 + b0) % 3, (b1 + 2 * b0) % 3) for b0 in range(3) for b1 in range(3))
img = {Phi(w): w for w in C}
d = min(dist(u, v) for u, v in itertools.combinations(img, 2))
t = (d - 1) // 2
print(f"Example 2.10: f is a normalized cocycle and M_f is in BH(3,9); rows {rows}; C is additive;"
      f" Phi(C) has length 9, {len(img)} words, minimum distance {d}, t = {t}")
assert (len(img), d, t) == (27, 6, 2)

# ---- Example 3.11
info = []
for z in (1, 2):
    for y in range(3):
        J = [1, 2, 3 * z + y + 1]                    # (1,0), (1,1) and (z, y)
        assert len({proj(w, J) for w in img}) == 27
        info.append(J)
print(f"Example 3.11: the sets ({{1}} x L) u {{(z,y)}}, z != 1, are information sets: {info}")
J = [1, 2, 6]

# ---- Example 4.2: Algorithm 4.1 for J
def encode(m):
    m1, m2, m3 = m
    lam1, lam0 = m1, (m2 - m1) % 3
    lam = lam0 + 3 * lam1
    i = (m3 - lam1 - 2 * lam0) % 3                   # m3 - phi(lam)_2
    return Phi(word(i, lam)), lam, i


for m in itertools.product(range(3), repeat=3):
    x, _, _ = encode(m)
    assert x in img and proj(x, J) == m
x42, lam, i = encode((2, 0, 0))
print(f"Example 4.2: Algorithm 4.1 returns, for every message m, the codeword with x|_J = m;"
      f" for m = (2,0,0): lambda = {lam}, i = {i}, x = Phi{word(i, lam)} = {x42}")
assert (lam, i, word(i, lam), x42) == (7, 2, (7, 4, 1), (2, 0, 1, 1, 2, 0, 0, 1, 2))

# ---- Example 5.11
E = {0, 3, 6}
CE = [w for w in C if all(v in E for v in w)]
assert len(CE) == 9


def P_of(x):                                          # P_x(z, y) = (g z, y), Q_a = id for odd p; on positions
    g = C[x][0]
    return lambda q: 3 * (((q - 1) // 3 + g) % 3) + (q - 1) % 3 + 1


def psi(x, w):                                        # psi_x(w) = Phi(x) + w o P_x
    Fx, P = Phi(x), P_of(x)
    return tuple((Fx[q - 1] + w[P(q) - 1]) % 3 for q in range(1, 10))


def psi_inv(x, w):                                    # (w - Phi(x)) o P_x^{-1}
    Fx, P = Phi(x), P_of(x)
    out = [0] * 9
    for q in range(1, 10):
        out[P(q) - 1] = (w[q - 1] - Fx[q - 1]) % 3
    return tuple(out)


for x in CE:                                          # Theorem 5.5: psi_x(Phi(v)) = Phi(x * v), and psi_x fixes Phi(C)
    g = C[x][0]
    for v in C:
        xv = tuple((x[z] + v[(g + z) % 3]) % k for z in range(n))
        assert psi(x, Phi(v)) == Phi(xv)
    assert {psi(x, w) for w in img} == set(img)
Pw = P_of(word(1, 0))
print("Example 5.11: every psi_x, x in C_E (9 words), fixes Phi(C); P_x only depends on g;",
      "P_{f_w} =", "".join(f"({q},{Pw(q)},{Pw(Pw(q))})" for q in (1, 2, 3)))
assert [Pw(q) for q in range(1, 10)] == [4, 5, 6, 7, 8, 9, 1, 2, 3]


def tau(sets, N):
    for size in range(1, N + 1):
        if any(all(set(U) & S for S in sets) for U in itertools.combinations(range(1, N + 1), size)):
            return size


trials = [word(g, 0) for g in range(3)]
sets = [{P_of(x)(q) for q in J} for x in trials]
sets2 = [{P_of(x)(q) for q in (1, 2, 4)} for x in trials]
print(f"   P(J) for the three trials: {[sorted(S) for S in sets]}, tau = {tau(sets, 9)};"
      f" for J' = {{1,2,4}}: {[sorted(S) for S in sets2]}, tau = {tau(sets2, 9)}")
assert sorted(map(sorted, sets)) == [[1, 2, 6], [3, 7, 8], [4, 5, 9]] and tau(sets, 9) == 3 and tau(sets2, 9) == 2


def enc_J(m):
    return next(w for w in img if proj(w, J) == m)


def decode(r):
    for x in trials:
        r2 = psi(x, r)
        c2 = enc_J(proj(r2, J))
        if dist(r2, c2) <= t:
            return psi_inv(x, c2)


count = 0
for w in img:                                         # every error of weight at most t = 2
    for size in (0, 1, 2):
        for pos in itertools.combinations(range(9), size):
            for vals in itertools.product((1, 2), repeat=size):
                r = list(w)
                for q, v in zip(pos, vals):
                    r[q] = (r[q] + v) % 3
                assert decode(tuple(r)) == w
                count += 1
print(f"   the three trials psi_(f_g) correct every error of weight at most 2: {count} received words checked")

r = (0, 0, 1, 1, 2, 2, 0, 1, 2)
assert [q + 1 for q in range(9) if r[q] != x42[q]] == [1, 6]
c1 = enc_J(proj(r, J))
xw = word(1, 0)
rP = tuple(r[Pw(q) - 1] for q in range(1, 10))
r2 = psi(xw, r)
c2 = enc_J(proj(r2, J))
print(f"   r = {r}: the identity trial encodes r|_J = {proj(r, J)} as Phi(f_(w^2)) = {c1}, at distance {dist(r, c1)}")
print(f"   the trial f_w: Phi(f_w) = {Phi(xw)}, r o P = {rP}, r' = {r2}, r'|_J = {proj(r2, J)},"
      f" encoded as Phi(4*1) = {c2}, at distance {dist(r2, c2)}; it returns {psi_inv(xw, c2)} = x")
assert c1 == Phi(word(2, 0)) == (0, 0, 0, 2, 2, 2, 1, 1, 1) and dist(r, c1) == 4
assert Phi(xw) == (0, 0, 0, 1, 1, 1, 2, 2, 2) and rP == (1, 2, 2, 0, 1, 2, 0, 0, 1)
assert r2 == (1, 2, 2, 1, 2, 0, 2, 2, 0) and proj(r2, J) == (1, 2, 0)
assert c2 == Phi(word(0, 4)) == (1, 2, 0, 1, 2, 0, 1, 2, 0) and dist(r2, c2) == 2 and psi_inv(xw, c2) == x42
print("all checks passed")
