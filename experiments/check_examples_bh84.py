"""The BH(8,4) code of Examples 2.12, 4.4 and 5.13 and of Proposition 3.13 of the article.

p = 2, s = 2, k = 4, G = <xi> cyclic of order 8 (xi^i <-> i), and f(xi^i, xi^j) = M[i][j], the matrix of
Example 2.12.  pi_x(v)(z) = v(gz) and x * v = x + pi_x(v) for x = f_g + lam 1.  Gray map 0 -> 00, 1 -> 01, 2 -> 11,
3 -> 10.  The coordinate (xi^i, y) of Phi(C) has position 2i + y + 1.

  - Example 2.12: f is a normalized orthogonal cocycle, C has 32 words and is not additive, Phi(C) has minimum
    distance 8, and (C, *) is Z_8 x Z_4 with generators a = f_xi, of order 8, and 1.
  - Proposition 3.13: J = {1, 2, 3, 4, 9} is an information set, and the fact on the matrix used in its proof; 136 of
    the 364 L-normal candidates, and 1536 of the 4368 sets of 5 coordinates, are information sets.
  - Example 4.4: the steps of Algorithm 4.1 for J, on every message, and the message (1, 0, 1, 1, 0).
  - Example 5.13: the trials psi_x of Theorem 5.5 and their permutations P_x, the group Pi_E and its generators, the
    subgroup R and the permutations from the kernel, the decoding of the word r of the text, the number tau = 4, the
    correction of every error of weight at most t = 3 by the 16 trials of Proposition 5.9, the 3-PD-set formed by the
    8 trials psi_(f_g), and the fact that no 7 of the 16 trials form a 3-PD-set.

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
p, n, k, N = 2, 8, 4, 16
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


def balanced(row):
    """Lemma 2.9: the powers of zeta_k with the exponents of the row sum to zero iff N_c = N_(c + k/p) for every c,
    where N_c is the number of entries equal to c."""
    return all(row.count(c) == row.count((c + k // p) % k) for c in range(k))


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


# ---- Example 2.12
assert all((f(g, h) + f(g + h, l) - f(h, l) - f(g, h + l)) % k == 0
           for g in range(n) for h in range(n) for l in range(n))
assert all(f(0, g) == f(g, 0) == 0 for g in range(n))
assert all(balanced(word(g, 0)) for g in range(1, n))                                     # orthogonal
assert all(abs(sum(cmath.exp(2j * cmath.pi * (f(g, z) - f(h, z)) / k) for z in range(n))) < 1e-9
           for g in range(n) for h in range(n) if g != h)                                  # the same, numerically
C = {word(g, lam): (g, lam) for g in range(n) for lam in range(k)}
assert len(C) == 32
two_a = tuple(2 * b % k for b in word(1, 0))
assert two_a == (0, 2, 2, 0, 0, 2, 2, 0) and two_a not in C
img = {Phi(w): w for w in C}
d = min(dist(u, v) for u, v in itertools.combinations(img, 2))
t = (d - 1) // 2
assert (len(img), d, t) == (32, 8, 3)


def star(x, v):                                       # x * v = x + pi_x(v), pi_x(v)(xi^i) = v(xi^(g+i))
    g = C[x][0]
    return tuple((x[z] + v[(g + z) % n]) % k for z in range(n))


a, one = word(1, 0), (1,) * n
assert a == (0, 1, 3, 0, 2, 3, 1, 2)
powers = [(0,) * n]                                   # the powers of a in (C, *)
for u in range(8):
    powers.append(star(powers[-1], a))
assert powers[8] == (0,) * n
label = {plus(powers[u], (mu,) * n): (u, mu) for u in range(8) for mu in range(4)}
assert set(label) == set(C)                                                               # a bijection Z_8 x Z_4 -> C
assert all(label[star(x, y)] == ((label[x][0] + label[y][0]) % 8, (label[x][1] + label[y][1]) % 4)
           for x in C for y in C)                                                          # and an isomorphism
print(f"Example 2.12: f is a normalized cocycle and M_f is in BH(8,4); C has {len(C)} words; 2 f_xi = {two_a} is not"
      f" a codeword; Phi(C) has length 16, {len(img)} words, minimum distance {d}, t = {t}; a = f_xi = {a} has order 8,"
      f" and (u, mu) -> a^(*u) + mu 1 is an isomorphism Z_8 x Z_4 -> (C, *)")

# ---- Proposition 3.13
J = [1, 2, 3, 4, 9]
assert len({proj(w, J) for w in img}) == 32
for b in range(k):                                    # f(xi^u, xi) = b for two u, whose f(xi^u, xi^4) differ by 2
    us = [u for u in range(8) if f(u, 1) == b]
    assert len(us) == 2 and (f(us[0], 4) - f(us[1], 4)) % k == 2
info5 = [S for S in itertools.combinations(POS, 5) if len({proj(w, S) for w in img}) == 32]
lnorm = [S for S in info5 if S[:2] == (1, 2)]
ncand = sum(1 for S in itertools.combinations(POS, 5) if S[:2] == (1, 2))
print(f"Proposition 3.13: J = {J} is an information set; information sets: {len(lnorm)} of the {ncand} L-normal"
      f" candidates, {len(info5)} of the {len(list(itertools.combinations(POS, 5)))} sets of 5 coordinates")
assert (len(lnorm), ncand, len(info5)) == (136, 364, 1536)


# ---- Example 4.4: Algorithm 4.1 for J
def encode(m):
    m1, m2, m3, m4, m5 = m
    lam = GRAY_INV[(m1, m2)]                          # Step 1
    us = [u for u in range(8) if f(u, 1) == (GRAY_INV[(m3, m4)] - lam) % k]
    u = next(u for u in us if GRAY[(lam + f(u, 4)) % k][0] == m5)                         # Step 2
    return Phi(word(u, lam)), lam, us, u


def enc_J(m):
    return encode(m)[0]


for m in itertools.product(range(2), repeat=5):
    x, *_ = encode(m)
    assert x in img and proj(x, J) == m
x, lam, us, u = encode((1, 0, 1, 1, 0))
print(f"Example 4.4: Algorithm 4.1 returns, for every message m, the codeword with x|_J = m; for m = (1,0,1,1,0):"
      f" lambda = {lam}, u in {us}, u = {u}, x = Phi{word(u, lam)} = {x}")
assert (lam, us, u) == (3, [2, 5], 5) and word(u, lam) == (3, 2, 2, 1, 1, 0, 0, 3)
assert x == (1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0)


# ---- Example 5.13: the trials
def P_of(v):                                          # P_x(z, y) = (g z, y + x(z) mod 2), on positions
    g = C[v][0]
    return {2 * i + y + 1: 2 * ((g + i) % 8) + (y + v[i]) % 2 + 1 for i in range(8) for y in range(2)}


def apply(w, P):                                      # w o P
    return tuple(w[P[q] - 1] for q in POS)


def psi(v, w):                                        # psi_x(w) = Phi(x) + w o P_x
    return tuple((s + r) % 2 for s, r in zip(Phi(v), apply(w, P_of(v))))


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
assert len(Pi) == 16 and len({P_of(v)[1] for v in C}) == 16                  # order 16, regular on the 16 positions
assert all(P_of(star(v, w)) == compose(P_of(w), P_of(v)) for v in C for w in C)          # P_(x*x') = P_x' o P_x
Pa, P1 = P_of(a), P_of(one)
for u_ in range(8):
    for mu in range(4):
        Pu = {q: q for q in POS}
        for _ in range(u_):
            Pu = compose(Pa, Pu)
        for _ in range(mu):
            Pu = compose(P1, Pu)
        assert Pu == P_of(plus(powers[u_], (mu,) * n))                       # P_a and P_1 generate Pi_E
print(f"Example 5.13: every psi_x fixes Phi(C) and psi_x(Phi(v)) = Phi(x * v); Pi_E has order 16 and acts regularly;"
      f" it is generated by P_a = {cycles(Pa)} and P_1 = {cycles(P1)}")
assert cycles(Pa) == "(1,3,6,7,9,11,14,15)(2,4,5,8,10,12,13,16)"
assert cycles(P1) == "".join(f"({2 * i + 1},{2 * i + 2})" for i in range(8))

# ---- Example 5.13: the kernel
R = [g for g in range(n) if all(plus(word(g, 0), w) in C for w in C)]
ker = [v for v in C if all(plus(v, w) in C for w in C)]
assert R == [0, 2, 4, 6] and len(ker) == 16
for g in range(n):                                    # Corollary 5.2(b): pi~_g is in PAut(Phi(C)) iff g is in R
    assert ({apply(w, lift(g)) for w in img} == set(img)) == (g in R)
print(f"   R = {['xi^%d' % g for g in R]}, |ker(C)| = {len(ker)}; pi~_g is in PAut(Phi(C)) exactly for g in R;"
      f" pi~_(xi^2) = {cycles(lift(2))}")
assert cycles(lift(2)) == "(1,5,9,13)(2,6,10,14)(3,7,11,15)(4,8,12,16)"

# ---- Example 5.13: the word r, with errors at the positions 1, 9 and 13
r = (0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0)
errors = {q for q in POS if r[q - 1] != x[q - 1]}
assert errors == {1, 9, 13}
order = [word(g, lam) for lam in range(k) for g in range(n)]                 # labels (0,1), (0,xi), (0,xi^2), ...
succeeds = lambda v: dist(psi(v, r), enc_J(proj(psi(v, r), J))) <= t
assert order[1] == a and [succeeds(v) for v in order[:2]] == [False, True]
e1, lam1, us1, u1 = encode(proj(r, J))
print(f"   r = {r}, errors at {sorted(errors)}")
print(f"   first trial, the identity: r|_J = {proj(r, J)}, lambda = {lam1}, u in {us1}, u = {u1},"
      f" enc_J(r|_J) = Phi{img[e1]} = {e1}, at distance {dist(r, e1)}")
assert proj(r, J) == (0, 0, 1, 1, 1) and (lam1, us1, u1) == (0, [4, 7], 7)
assert img[e1] == word(7, 0) == (0, 2, 1, 3, 2, 0, 3, 1) and dist(r, e1) == 5
assert e1 == (0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1)
PaJ = {Pa[q] for q in J}
rPa, r2 = apply(r, Pa), psi(a, r)
e2, lam2, us2, u2 = encode(proj(r2, J))
back = psi_inv(a, e2)
print(f"   second trial, psi_a: P_a(J) = {sorted(PaJ)}; Phi(a) = {Phi(a)}, r o P_a = {rPa}, r' = {r2};"
      f" r'|_J = {proj(r2, J)}, lambda = {lam2}, u in {us2}, u = {u2}, enc_J(r'|_J) = Phi{img[e2]} = {e2},"
      f" at distance {dist(r2, e2)}; it returns {back} = x, with message {proj(back, J)}")
assert PaJ == {3, 4, 5, 6, 11} and not PaJ & errors
assert Phi(a) == (0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1)
assert rPa == (1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0)
assert r2 == (1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1) and proj(r2, J) == (1, 1, 1, 0, 1)
assert (lam2, us2, u2) == (2, [1, 6], 6) and img[e2] == word(6, 2) == (2, 3, 0, 1, 2, 3, 0, 1)
assert e2 == (1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1) and dist(r2, e2) == 3
assert back == x and proj(back, J) == (1, 0, 1, 1, 0)

# ---- Example 5.13: P_a is not in PAut(Phi(C)), and the permutations from the kernel fail for r
assert (Pa[3], Pa[4]) == (6, 5)                       # (xi, y) -> (xi^2, y + 1)
total = tuple((s + r_) % 2 for s, r_ in zip(Phi(a), Phi(one)))
assert {apply(w, Pa) for w in img} != set(img) and Phi(one) in img and total not in img
assert total[:6] == (0, 1, 0, 0, 1, 1) and not any(f(g, 1) == 3 and f(g, 2) == 1 for g in range(n))
kernel_sets = [{lift(g)[q] for q in J} for g in R]
assert kernel_sets == [{1, 2, 3, 4, 9}, {5, 6, 7, 8, 13}, {9, 10, 11, 12, 1}, {13, 14, 15, 16, 5}]
assert all(S & errors for S in kernel_sets)
assert not any(dist(apply(r, lift(g)), enc_J(proj(apply(r, lift(g)), J))) <= t for g in R)


def tau(sets):
    """The least size of a set of positions that meets every set of the list."""
    return next(size for size in POS
                if any(all(set(U) & S for S in sets) for U in itertools.combinations(POS, size)))


best = max(tau([{lift(g)[q] for q in S} for g in R]) - 1 for S in lnorm)
print(f"   P_a is not in PAut(Phi(C)); the four permutations pi~_g, g in R, map J to {[sorted(S) for S in kernel_sets]}"
      f" and fail for r; with them, the best L-normal information set guarantees the correction of {best} error(s)")
assert best == 1

# ---- Example 5.13: the 16 trials, and 3-PD-sets of trials
trials = [word(g, lam) for g in range(n) for lam in (0, 1)]                   # the 2n trials of Proposition 5.9
eight = [word(g, 0) for g in range(n)]
sets16 = [{P_of(v)[q] for q in J} for v in trials]
sets8 = [{P_of(v)[q] for q in J} for v in eight]
assert len({tuple(sorted(P_of(v).items())) for v in trials}) == 16
# a family of trials is a 3-PD-set iff no set U of 3 positions meets P_x(J) for every x of the family
meets = [frozenset(i for i, S in enumerate(sets16) if S & set(U)) for U in itertools.combinations(POS, 3)]
pd7 = sum(not any(set(F) <= m for m in meets) for F in itertools.combinations(range(16), 7))
bound = -(-16 * -(-15 * -(-14 // 9) // 10) // 11)     # Gordon-Schonheim, with rounding up
print(f"   tau = {tau(sets16)} for the 16 trials and J, and tau = {tau(sets8)} for the 8 trials psi_(f_g), a 3-PD-set;"
      f" 3-PD-sets among the 11440 families of 7 of the 16 trials: {pd7}; Gordon-Schonheim bound: {bound}")
assert tau(sets16) == tau(sets8) == 4 and pd7 == 0 and bound == 5


def decode(w, family):
    for v in family:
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
            assert decode(tuple(w), trials) == decode(tuple(w), eight) == c
            count += 1
print(f"   Algorithm 5.8 with the 16 trials, and with the 8 trials, corrects every error of weight at most 3:"
      f" {count} received words checked")
print("all checks passed")
