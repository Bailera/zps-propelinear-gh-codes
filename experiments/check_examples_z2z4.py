"""The code over Z_4 of Examples 2.10, 3.12 and 4.3 of the article.

p = 2, s = 2, k = 4, G = Z_2 x Z_4, ordered (0,0), (0,1), (0,2), (0,3), (1,0), ..., (1,3), and
f((g1,g2),(h1,h2)) = 2 g1 h1 + g2 h2 in Z_4.  Gray map 0 -> 00, 1 -> 01, 2 -> 11, 3 -> 10.  The coordinate (z, y) of
Phi(C) has position 2i + y + 1, where i is the position of z in the order of G, counting from 0.

  - Example 2.10: f is a normalized orthogonal cocycle, the rows are g1 a1 + g2 a2, C is additive, and Phi(C) has
    32 words and minimum distance 8.
  - Example 3.12: z1 = (1,0) and z2 = (0,1) satisfy Theorem 3.7, and J = {1, 2, 3, 4, 9} is an information set.
  - Example 4.3: the steps of Algorithm 4.1 for J, on every message, and the message (1, 0, 1, 1, 0).

Usage:  python experiments/check_examples_z2z4.py > results/check_examples_z2z4_output.txt
"""
import cmath
import itertools

k = 4
G = [(a, b) for a in range(2) for b in range(4)]
add = lambda g, h: ((g[0] + h[0]) % 2, (g[1] + h[1]) % 4)
f = lambda g, h: (2 * g[0] * h[0] + g[1] * h[1]) % k
GRAY = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}
GRAY_INV = {v: b for b, v in GRAY.items()}


def word(g, lam):
    return tuple((f(g, z) + lam) % k for z in G)


def Phi(v):
    return tuple(t for b in v for t in GRAY[b])


def dist(u, v):
    return sum(a != b for a, b in zip(u, v))


def proj(w, J):
    return tuple(w[q - 1] for q in J)


# ---- Example 2.10
assert all((f(g, h) + f(add(g, h), l) - f(h, l) - f(g, add(h, l))) % k == 0 for g in G for h in G for l in G)
assert all(f((0, 0), g) == f(g, (0, 0)) == 0 for g in G)
assert all(abs(sum(cmath.exp(2j * cmath.pi * (f(g, z) - f(h, z)) / k) for z in G)) < 1e-9
           for g in G for h in G if g != h)
a1, a2 = word((1, 0), 0), word((0, 1), 0)
assert all(word(g, 0) == tuple((g[0] * x + g[1] * y) % k for x, y in zip(a1, a2)) for g in G)
assert len({word(g, 0) for g in G}) == 8
C = {word(g, lam): (g, lam) for g in G for lam in range(k)}
assert len(C) == 32 and all(tuple((x + y) % k for x, y in zip(u, v)) in C for u in C for v in C)
img = {Phi(w): w for w in C}
d = min(dist(u, v) for u, v in itertools.combinations(img, 2))
print(f"Example 2.10: f is a normalized cocycle and M_f is in BH(8,4); a1 = {a1}, a2 = {a2}, f_g = g1 a1 + g2 a2;"
      f" C is additive; Phi(C) has length 16, {len(img)} words, minimum distance {d}, t = {(d - 1) // 2}")
assert (len(img), d) == (32, 8)

# ---- Example 3.12
assert all(f(g, (1, 0)) == 2 * g[0] and f(g, (0, 1)) == g[1] for g in G)
J = [1, 2, 3, 4, 9]
assert len({proj(w, J) for w in img}) == 32
print(f"Example 3.12: f(g,(1,0)) = 2 g1 and f(g,(0,1)) = g2; J = {J} is an information set of Phi(C)")


# ---- Example 4.3: Algorithm 4.1 for J
def encode(m):
    m1, m2, m3, m4, m5 = m
    lam = GRAY_INV[(m1, m2)]
    u2 = GRAY_INV[(m3, m4)]
    c2 = (u2 - lam) % 4
    c1 = (m5 - m1) % 2
    c = tuple((2 * c1 * h[0] + c2 * h[1] + lam) % 4 for h in G)
    return c, lam, u2, c1, c2


for m in itertools.product(range(2), repeat=5):
    c, *_ = encode(m)
    assert c in C and proj(Phi(c), J) == m
c, lam, u2, c1, c2 = encode((1, 0, 1, 1, 0))
print(f"Example 4.3: Algorithm 4.1 returns, for every message m, the codeword with x|_J = m;"
      f" for m = (1,0,1,1,0): lambda = {lam}, u2 = {u2}, c2 = {c2}, c1 = {c1}, c = {c}, Phi(c) = {Phi(c)}")
assert (lam, u2, c2, c1) == (3, 2, 3, 1) and c == (3, 2, 1, 0, 1, 0, 3, 2)
assert Phi(c) == (1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1)
print("all checks passed")
