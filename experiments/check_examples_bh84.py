"""The BH(8,4) code of Examples 2.11, 4.4 and 5.13, Table 1, Section 3.1 and Proposition 3.13 of the article.

p = 2, s = 2, k = 4, G = <xi> cyclic of order 8 (xi^i <-> i), and f(xi^i, xi^j) = M[i][j], the matrix of
Example 2.11.  pi_x(v)(z) = v(gz) and x * v = x + pi_x(v) for x = f_g + lam 1.  Gray map 0 -> 00, 1 -> 01, 2 -> 11,
3 -> 10.  The coordinate (xi^i, y) of Phi(C) has position 2i + y + 1.

  - Example 2.11: f is a normalized orthogonal cocycle, C has 32 words and is not additive, Phi(C) has minimum
    distance 8, a = f_xi has order 8, a^(*u) = f_(xi^u) + delta_u 1, and (C, *) is Z_8 x Z_4 with generators a and 1.
  - Table 1.
  - Section 3.1: R = {1, xi^2, xi^4, xi^6} and |ker(C)| = 16.
  - Proposition 3.13: J = {1, 2, 3, 4, 9} is an information set, and the fact on Table 1 used in its proof; 136 of
    the 364 L-normal candidates, and 1536 of the 4368 sets of 5 coordinates, are information sets.
  - Example 4.4: the steps of Algorithm 4.1 for J, on every message, and the message (1, 0, 1, 1, 0).
  - Example 5.13: the trials psi_x of Theorem 5.5 and their permutations P_x, the group Pi_E and its generators, the
    kernel lifts, the decoding of the word r of the text, the number tau = 4, and the correction of every error of
    weight at most t = 3 by the 16 trials of Proposition 5.9.

Usage:  python experiments/check_examples_bh84.py > results/check_examples_bh84_output.txt
"""
import cmath
import itertools

M = [[0, 0, 0, 0, 0, 0, 0, 0],
     [0, 1, 3, 0, 2, 3, 1, 2],
     [0, 3, 2, 1, 0, 3, 2, 1],
     [0, 0, 1, 1, 2, 2, 3, 3],
     [0, 2, 0, 2, 0, 2, 0, 2],
     [0, 3, 3, 2, 2, 1, 1, 0],
     [0, 1, 2, 3, 0, 1, 2, 3],
     [0, 2, 1, 3, 2, 0, 3, 1]]
n, k, N = 8, 4, 16
f = lambda g, h: M[g % 8][h % 8]
GRAY = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}
GRAY_INV = {v: b for b, v in GRAY.items()}
POS = range(1, N + 1)


def word(g, lam):
    return tuple((f(g, z) + lam) % k for z in range(n))


def plus(u, v):
    return tuple((a + b) % k for a, b in zip(u, v))


def Phi(v):
    return tuple(t for b in v for t in GRAY[b])


def dist(u, v):
    return sum(a != b for a, b in zip(u, v))


def proj(w, J):
    return tuple(w[q - 1] for q in J)


def cycles(perm):
    seen, out = set(), []
    for a in POS:
        if a in seen or perm[a] == a:
            continue
        c, b = [a], perm[a]
        seen.add(a)
        while b != a:
            c.append(b)
            seen.add(b)
            b = perm[b]
        out.append("(" + ",".join(map(str, c)) + ")")
    return "".join(out)


# ---- Example 2.11
assert all((f(g, h) + f(g + h, l) - f(h, l) - f(g, h + l)) % k == 0 for g in range(n) for h in range(n) for l in range(n))
assert all(f(0, g) == f(g, 0) == 0 for g in range(n))
assert all(abs(sum(cmath.exp(2j * cmath.pi * (f(g, z) - f(h, z)) / k) for z in range(n))) < 1e-9
           for g in range(n) for h in range(n) if g != h)
C = {word(g, lam): (g, lam) for g in range(n) for lam in range(k)}
assert len(C) == 32
two_a = tuple(2 * b % k for b in word(1, 0))
assert two_a == (0, 2, 2, 0, 0, 2, 2, 0) and two_a not in C
img = {Phi(w): w for w in C}
d = min(dist(u, v) for u, v in itertools.combinations(img, 2))
t = (d - 1) // 2
assert (d, t) == (8, 3)


def star(x, v):                                       # x * v = x + pi_x(v), pi_x(v)(xi^i) = v(xi^(g+i))
    g = C[x][0]
    return tuple((x[z] + v[(g + z) % n]) % k for z in range(n))


a = word(1, 0)
assert a == (0, 1, 3, 0, 2, 3, 1, 2)
delta = [0]
for u in range(8):
    delta.append((delta[-1] + f(1, u)) % k)
pw = [(0,) * n]
for u in range(8):
    pw.append(star(pw[-1], a))
assert all(pw[u] == word(u, delta[u]) for u in range(9)) and pw[8] == (0,) * n and delta[8] == 0
one = (1,) * n
assert all(star(x, plus(one, (0,) * n)) == plus(x, one) == star(one, x) for x in C)      # 1 is central
label = {plus(pw[u], tuple([mu] * n)): (u, mu) for u in range(8) for mu in range(4)}
assert set(label) == set(C)                                                               # a bijection Z_8 x Z_4 -> C
assert all(label[star(x, y)] == ((label[x][0] + label[y][0]) % 8, (label[x][1] + label[y][1]) % 4)
           for x in C for y in C)                                                          # and an isomorphism
print(f"Example 2.11: f is a normalized cocycle and M_f is in BH(8,4); C has {len(C)} words; 2 f_xi = {two_a} is not"
      f" a codeword; Phi(C) has length 16, minimum distance {d}, t = {t}; a = f_xi = {a} has order 8,"
      f" a^(*u) = f_(xi^u) + delta_u 1, and (u, mu) -> a^(*u) + mu 1 is an isomorphism Z_8 x Z_4 -> (C, *)")

# ---- Table 1
TABLE1 = [(0, (0, 0, 0, 0, 0, 0, 0, 0), 0, 0, 0), (1, (0, 1, 3, 0, 2, 3, 1, 2), 0, 1, 2),
          (2, (1, 0, 3, 2, 1, 0, 3, 2), 1, 3, 0), (3, (0, 0, 1, 1, 2, 2, 3, 3), 0, 0, 2),
          (4, (0, 2, 0, 2, 0, 2, 0, 2), 0, 2, 0), (5, (2, 1, 1, 0, 0, 3, 3, 2), 2, 3, 2),
          (6, (1, 2, 3, 0, 1, 2, 3, 0), 1, 1, 0), (7, (2, 0, 3, 1, 0, 2, 1, 3), 2, 2, 2)]
print("Table 1: u, a^(*u), delta_u, f_(xi^u)(xi), f_(xi^u)(xi^4)")
for u in range(8):
    rowu = (u, pw[u], delta[u], f(u, 1), f(u, 4))
    print("  ", rowu)
    assert rowu == TABLE1[u]

# ---- Section 3.1
R = [g for g in range(n) if all(plus(word(g, 0), w) in C for w in C)]
ker = [x for x in C if all(plus(x, w) in C for w in C)]
print(f"Section 3.1: R = {['xi^%d' % g for g in R]}, |ker(C)| = {len(ker)}")
assert R == [0, 2, 4, 6] and len(ker) == 16

# ---- Proposition 3.13
J = [1, 2, 3, 4, 9]
assert len({proj(w, J) for w in img}) == 32
for b in range(k):                                    # each value is f(xi^u, xi) for two u, whose f(., xi^4) differ by 2
    us = [u for u in range(8) if f(u, 1) == b]
    assert len(us) == 2 and (f(us[0], 4) - f(us[1], 4)) % k == 2
info5 = [S for S in itertools.combinations(POS, 5) if len({proj(w, S) for w in img}) == 32]
lnorm = [S for S in info5 if S[:2] == (1, 2)]
ncand = sum(1 for S in itertools.combinations(POS, 5) if S[:2] == (1, 2))
print(f"Proposition 3.13: J = {J} is an information set; information sets: {len(lnorm)} of the {ncand} L-normal"
      f" candidates, {len(info5)} of the {len(list(itertools.combinations(POS, 5)))} sets of 5 coordinates")
assert (len(lnorm), ncand, len(info5)) == (136, 364, 1536)


# ---- Example 4.4: Algorithm 4.1 for J, with Table 1
def encode(m):
    m1, m2, m3, m4, m5 = m
    lam = GRAY_INV[(m1, m2)]
    c_xi = GRAY_INV[(m3, m4)]
    us = [u for u in range(8) if f(u, 1) == (c_xi - lam) % k]
    u = next(u for u in us if GRAY[(lam + f(u, 4)) % k][0] == m5)
    mu = (lam - delta[u]) % k
    assert plus(pw[u], tuple([mu] * n)) == word(u, lam)
    return Phi(word(u, lam)), lam, c_xi, us, u, mu


def enc_J(m):
    return encode(m)[0]


for m in itertools.product(range(2), repeat=5):
    x, *_ = encode(m)
    assert x in img and proj(x, J) == m
x, lam, c_xi, us, u, mu = encode((1, 0, 1, 1, 0))
print(f"Example 4.4: Algorithm 4.1 returns, for every message m, the codeword with x|_J = m; for m = (1,0,1,1,0):"
      f" lambda = {lam}, c(xi) = {c_xi}, u in {us}, u = {u}, mu = {mu}, x = Phi{word(u, lam)} = {x}")
assert (lam, c_xi, us, u, mu) == (3, 2, [2, 5], 5, 1) and word(u, lam) == (3, 2, 2, 1, 1, 0, 0, 3)
assert x == (1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0)


# ---- Example 5.13
def P_of(v):                                          # P_x(z, y) = (g z, y + x(z) mod 2), on positions
    g = C[v][0]
    return {2 * i + y + 1: 2 * ((g + i) % 8) + (y + v[i]) % 2 + 1 for i in range(8) for y in range(2)}


def psi(v, w):                                        # psi_x(w) = Phi(x) + w o P_x
    Fx, P = Phi(v), P_of(v)
    return tuple((Fx[q - 1] + w[P[q] - 1]) % 2 for q in POS)


def psi_inv(v, w):                                    # (w - Phi(x)) o P_x^(-1)
    Fx, P = Phi(v), P_of(v)
    out = [0] * N
    for q in POS:
        out[P[q] - 1] = (w[q - 1] - Fx[q - 1]) % 2
    return tuple(out)


def lift(g):                                          # pi~_g(w)(z, y) = w(g z, y), as w o P with P on positions
    return {2 * i + y + 1: 2 * ((g + i) % 8) + y + 1 for i in range(8) for y in range(2)}


def compose(p1, p2):                                  # p1 o p2
    return {q: p1[p2[q]] for q in POS}


for v in C:                                           # Theorem 5.5: psi_x(Phi(w)) = Phi(x * w); psi_x fixes Phi(C)
    for w in C:
        assert psi(v, Phi(w)) == Phi(star(v, w))
    assert {psi(v, w) for w in img} == set(img)
Pi = {tuple(sorted(P_of(v).items())) for v in C}
assert len(Pi) == 16 and len({P_of(v)[1] for v in C}) == 16              # order 16, regular on the 16 positions
assert all(P_of(star(v, w)) == compose(P_of(w), P_of(v)) for v in C for w in C)   # P_(x*y) = P_y o P_x
Pa, P1 = P_of(a), P_of(one)
for u in range(8):
    for mu_ in range(4):
        Pu = {q: q for q in POS}
        for _ in range(u):
            Pu = compose(Pa, Pu)
        for _ in range(mu_):
            Pu = compose(P1, Pu)
        assert Pu == P_of(plus(pw[u], tuple([mu_] * n)))                # P_x = P_1^mu o P_a^u
print(f"Example 5.13: every psi_x fixes Phi(C) and psi_x(Phi(v)) = Phi(x * v); Pi_E has order 16 and acts regularly;"
      f" P_a = {cycles(Pa)}, P_1 = {cycles(P1)}, and P_x = P_1^mu o P_a^u for x = a^(*u) + mu 1")
assert cycles(Pa) == "(1,3,6,7,9,11,14,15)(2,4,5,8,10,12,13,16)"
assert cycles(P1) == "".join(f"({2 * i + 1},{2 * i + 2})" for i in range(8))
for g in range(n):                                    # Corollary 5.2(b): pi~_g in PAut(Phi(C)) iff g in R
    inPAut = {tuple(w[lift(g)[q] - 1] for q in POS) for w in img} == set(img)
    assert inPAut == (g in R)
print(f"   pi~_g is in PAut(Phi(C)) exactly for g in R; pi~_(xi^2) = {cycles(lift(2))}")
assert cycles(lift(2)) == "(1,5,9,13)(2,6,10,14)(3,7,11,15)(4,8,12,16)"

r = (0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0)
assert [q for q in POS if r[q - 1] != x[q - 1]] == [1, 3]
_, lam1, cxi1, us1, u1, _ = encode(proj(r, J))
e1 = enc_J(proj(r, J))
print(f"   r = {r}: Step 1: r|_J = {proj(r, J)}, lambda = {lam1}, c(xi) = {cxi1}, u in {us1}, u = {u1},"
      f" enc_J(r|_J) = Phi{img[e1]} = {e1}, at distance {dist(r, e1)}")
assert proj(r, J) == (0, 0, 0, 1, 0) and (lam1, cxi1, us1, u1) == (0, 1, [1, 6], 6)
assert img[e1] == word(6, 0) == (0, 1, 2, 3, 0, 1, 2, 3)
assert e1 == (0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0) and dist(r, e1) == 6
assert pw[6] in ker                                   # a^(*6) has G-part xi^6 in R
eta = lift(6)                                         # eta(w)(xi^i, y) = w(xi^(i+6), y)
eta_of = lambda w: tuple(w[eta[q] - 1] for q in POS)
r2 = eta_of(r)
assert r2 == r[-4:] + r[:-4]                          # 4 positions to the right, cyclically
assert [q for q in POS if r2[q - 1] != eta_of(x)[q - 1]] == [5, 7]
_, lam2, cxi2, us2, u2, _ = encode(proj(r2, J))
e2 = enc_J(proj(r2, J))
print(f"   Step 2: r' = eta(r) = {r2}, errors at 5 and 7; r'|_J = {proj(r2, J)}, lambda = {lam2}, c(xi) = {cxi2},"
      f" u in {us2}, u = {u2}, enc_J(r'|_J) = Phi{img[e2]} = {e2}, at distance {dist(r2, e2)}")
assert r2 == (0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0) and proj(r2, J) == (0, 0, 1, 0, 1)
assert (lam2, cxi2, us2, u2) == (0, 3, [2, 5], 5) and img[e2] == word(5, 0) == (0, 3, 3, 2, 2, 1, 1, 0)
assert e2 == (0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0) and dist(r2, e2) == 2
eta2 = compose(eta, eta)
assert compose(eta2, eta2) == {q: q for q in POS} and eta2 != {q: q for q in POS}           # order 4
assert compose(eta, lift(2)) == {q: q for q in POS}                                          # eta^(-1) = pi~_(xi^2)
back = tuple(e2[lift(2)[q] - 1] for q in POS)
print(f"   Step 3: eta has order 4, eta^(-1) = pi~_(xi^2), and eta^(-1)(enc_J(r'|_J)) = {back} = x;"
      f" message {proj(back, J)}")
assert back == x and proj(back, J) == (1, 0, 1, 1, 0)


def succeeds_perm(P, w):                              # the trial w -> w o P
    wp = tuple(w[P[q] - 1] for q in POS)
    return dist(wp, enc_J(proj(wp, J))) <= t


def tau(sets):
    for size in range(1, N + 1):
        if any(all(set(U) & S for S in sets) for U in itertools.combinations(POS, size)):
            return size


ok_lifts = [g for g in R if succeeds_perm(lift(g), r)]
best = max(tau([{lift(g)[q] for q in S} for g in R]) - 1 for S in lnorm)
print(f"   among the pi~_g, g in R, only g in {['xi^%d' % g for g in ok_lifts]} succeed for r; with these four"
      f" permutations, the best L-normal information set guarantees the correction of {best} error(s)")
assert ok_lifts == [2, 6] and best == 1
order = [word(g, lam) for lam in range(k) for g in range(n)]                 # labels (0,1), (0,xi), (0,xi^2), ...
first = next(v for v in order if dist(psi(v, r), enc_J(proj(psi(v, r), J))) <= t)
print(f"   in the order (0,1), (0,xi), (0,xi^2), ... of the labels (lambda, g), the first trial that succeeds for r"
      f" has label ({C[first][1]}, xi^{C[first][0]}); P_(f_(xi^2)) = {cycles(P_of(word(2, 0)))}")
assert first == word(2, 0) and cycles(P_of(first)) == "(1,5,9,13)(2,6,10,14)(3,8,11,16)(4,7,12,15)"
trials = [word(g, lam) for g in range(n) for lam in (0, 1)]                   # the 2n trials of Proposition 5.9
sets = [{P_of(v)[q] for q in J} for v in trials]
print(f"   the 16 trials give the 16 permutations of Pi_E, and tau = {tau(sets)} for them and J")
assert tau(sets) == 4 and len({tuple(sorted(P_of(v).items())) for v in trials}) == 16


def decode(w):
    for v in trials:
        w2 = psi(v, w)
        c2 = enc_J(proj(w2, J))
        if dist(w2, c2) <= t:
            return psi_inv(v, c2)


count = 0
for c in img:                                         # every error of weight at most t = 3
    for size in range(t + 1):
        for supp in itertools.combinations(range(N), size):
            w = list(c)
            for q in supp:
                w[q] ^= 1
            assert decode(tuple(w)) == c
            count += 1
print(f"   Algorithm 5.8 with the 16 trials corrects every error of weight at most 3: {count} received words checked")
print("all checks passed")
