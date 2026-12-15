"""Replay of check_B_search.py for the row k = 5, n = 25, G = Z5^2, keeping the data of every code.

check_B_search.py stops each local search after a fixed time, and it stores only counts.  This script repeats its
search with the same seed, but it runs for each group exactly the number of rounds recorded in
results/check_B_search_output.txt instead of a time limit.  So the random generator follows the same path, and the
script finds the same codes on any machine.  For each group up to Z5^2 it compares its summary line with the stored
one (SAME or DIFFERENT).  For G = Z5^2 it prints |R| and whether Phi(C) has an L-normal information set for each of
the 29 codes.  The article uses this in Section 3.3: the code without an L-normal information set is the one with R
trivial, and, as s = 1, it is not systematic (Lemma 3.4(b)).  The 29 cocycles are saved in
results/check_B_replay_z5.npz, and in plain text in results/check_B_replay_z5_codes.txt.

Usage:  python experiments/check_B_replay.py > results/check_B_replay_output.txt
"""
import itertools
import re
import time
from collections import Counter

import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import (GROUPS, L_coords, central_product, cyclic, dicyclic, dihedral, direct, gray_words,
                           groups_of_order_16, heisenberg, kernel_subgroup, pauli, search_orthogonal, semidirect_cyclic,
                           systematic_mask)

rng = np.random.default_rng(20261125)          # the seed of check_B_search.py
Z2, Z4 = cyclic(2), cyclic(4)
D8, Q8 = GROUPS["D8"], GROUPS["Q8"]
G16 = groups_of_order_16()
G32 = {"Z2^5": direct(Z2, G16["Z2^4"]), "Z4xZ2^3": direct(Z4, direct(Z2, direct(Z2, Z2))),
       "Z4xZ4xZ2": direct(G16["Z4xZ4"], Z2), "Z8xZ4": direct(cyclic(8), Z4), "Z2^2xD8": direct(direct(Z2, Z2), D8),
       "Z2^2xQ8": direct(direct(Z2, Z2), Q8), "Z4xD8": direct(Z4, D8), "Z4xQ8": direct(Z4, Q8),
       "Z2xD16": direct(Z2, dihedral(8)), "Z2xQ16": direct(Z2, dicyclic(4)), "Z2xSD16": direct(Z2, G16["SD16"]),
       "D32": dihedral(16), "Q32": dicyclic(8), "SD32": semidirect_cyclic(16, 2, 7),
       "Z8:Z4": semidirect_cyclic(8, 4, 3), "D8oD8": central_product(D8, D8, 4, 4),
       "D8oQ8": central_product(D8, Q8, 4, 4), "Z2xZ4oD8": direct(Z2, pauli())}
G27 = {"Z27": cyclic(27), "Z9xZ3": direct(cyclic(9), cyclic(3)), "Z3^3": direct(cyclic(3), direct(cyclic(3), cyclic(3))),
       "3^(1+2)+": heisenberg(3), "3^(1+2)-": semidirect_cyclic(9, 3, 4)}
G25 = {"Z25": cyclic(25), "Z5^2": direct(cyclic(5), cyclic(5))}
CASES = [(2, 2, 1, G32), (3, 3, 1, G27), (5, 5, 1, G25)]       # the groups of check_B_search.py up to Z5^2, in order
TARGET = 100

stored = [line for line in (RESULTS / "check_B_search_output.txt").read_text().splitlines() if "rounds" in line]
ROUNDS = [int(re.search(r"\((\d+) rounds\)", line).group(1)) for line in stored]


def normal_search(B, n, p, s, rng, tries=2000):
    """As in check_B_search.py."""
    N = B.shape[1]
    m = round(np.log(n) / np.log(p))
    base = L_coords(p, s)
    rest = np.array([c for c in range(N) if c not in base])
    cands = np.array([np.concatenate([base, rng.choice(rest, m, replace=False)]) for _ in range(tries)])
    ok = systematic_mask(B, p, cands)
    return bool(ok.any()), float(ok.mean())


print(__doc__.split("\n\n")[0])
print()
idx = 0
for k, p, s, groups in CASES:
    for name, T in groups.items():
        n = len(T)
        t0 = time.time()
        found = {}
        for _ in range(ROUNDS[idx]):
            F = search_orthogonal(T, p, s, chains=300 if n <= 16 else 200, steps=60 * n, rng=rng)
            for f in F:
                found[f.tobytes()] = f
        F = list(found.values())[:TARGET]
        stats = []
        for f in F:
            W = np.array([(lam + f[g]) % k for lam in range(k) for g in range(n)])
            R = kernel_subgroup(f, k)
            B = gray_words(W, p, s)
            ok, frac = normal_search(B, n, p, s, rng)
            if not ok:                                   # as in check_B_search.py: try every L-normal candidate
                base = L_coords(p, s)
                rest = [c for c in range(B.shape[1]) if c not in base]
                m = round(np.log(n) / np.log(p))
                for chunk in itertools.combinations(rest, m):
                    if systematic_mask(B, p, np.array([base + list(chunk)])).any():
                        ok = True
                        break
            stats.append({"R": len(R), "add": len(R) == n, "ok": ok, "frac": frac})
        nadd = [x for x in stats if not x["add"]]
        line = (f"found {len(F):4d} orthogonal cocycles ({ROUNDS[idx]} rounds): additive {len(F) - len(nadd):4d}, "
                f"non-additive {len(nadd):4d} | with an L-normal information set {sum(x['ok'] for x in stats):4d} | "
                f"smallest estimated proportion of L-normal candidates that are information sets "
                f"{min((x['frac'] for x in stats), default=None)} | |R| of the non-additive "
                f"{dict(sorted(Counter(x['R'] for x in nadd).items()))}")
        print(f"k={k:2d} n={n:3d} {name:10s} {'SAME' if line in stored[idx] else 'DIFFERENT'} as in "
              f"check_B_search_output.txt ({time.time() - t0:.0f} s)", flush=True)
        if name == "Z5^2":
            Fa = np.array(F)
            Ra = np.array([x["R"] for x in stats])
            oka = np.array([x["ok"] for x in stats])
            np.savez(RESULTS / "check_B_replay_z5.npz", F=Fa, R=Ra, ok=oka)
            with open(RESULTS / "check_B_replay_z5_codes.txt", "w") as out:
                out.write("The 29 orthogonal cocycles of G = Z5^2 with values in Z5 found by check_B_search.py, in the "
                          "order found.\nG = Z5 x Z5, the element (a, b) with index 5a + b.  Each cocycle is a 25 x 25 "
                          "table f(g, h), row g, column h.\n")
                for i in range(len(Fa)):
                    out.write(f"\ncode {i}: |R| = {Ra[i]}, L-normal information set: {'yes' if oka[i] else 'no'}\n")
                    out.write("\n".join(" ".join(str(int(v)) for v in row) for row in Fa[i]) + "\n")
            print()
            print("G = Z5^2, code by code (index, |R|, L-normal information set):")
            for i in range(len(Fa)):
                print(f"  {i:2d}  |R| = {Ra[i]}  {'yes' if oka[i] else 'no'}")
            bad = [i for i in range(len(Fa)) if not oka[i]]
            print(f"codes without an L-normal information set: {bad}, with |R| = {[int(Ra[i]) for i in bad]}")
            print(f"codes with R trivial: {[i for i in range(len(Fa)) if Ra[i] == 1]}")
        idx += 1
