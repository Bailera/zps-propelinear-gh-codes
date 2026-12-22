"""The 29 codes over G = Z5 x Z5 with values in Z5 of Section 3.3 of the article (after Theorem 3.8), one by one.

The local search of check_B_search.py found them, and check_B_replay.py repeats that search.  This script reads the 29
cocycles from results/check_B_replay_z5_codes.txt and checks in a few seconds what the article says about them:
  - each one is a normalized cocycle (all the triples) and it is orthogonal (Lemma 2.9), and the 29 are different;
  - 28 of the codes have |R| = 5, so they are not additive, and they have an L-normal information set;
  - the other code has R trivial and no L-normal information set (all the C(24,2) = 276 candidates are tested).  As
    s = 1, its Gray image, which is the code itself, is not systematic (Lemma 3.4(b)).

Usage:  python experiments/check_B_z5_codes.py > results/check_B_z5_codes_output.txt
"""
import numpy as np

from _setup import RESULTS
from bhfp.gray_lib import cyclic, direct, kernel_subgroup, normal_combos, orthogonal_mask, systematic_mask, words

from bhfp.groups import is_cocycle

T = direct(cyclic(5), cyclic(5))
lines = (RESULTS / "check_B_replay_z5_codes.txt").read_text().splitlines()
starts = [i for i, line in enumerate(lines) if line.startswith("code ")]
F = np.array([[[int(v) for v in line.split()] for line in lines[i + 1:i + 26]] for i in starts])
candidates = normal_combos(25, 5, 1)
summary = []
for i, f in enumerate(F):
    ok = is_cocycle(f, T, 5) and bool(orthogonal_mask(f[None], 5, 5)[0])
    assert ok
    size = len(kernel_subgroup(f, 5))
    count = int(systematic_mask(words(f, 5), 5, candidates).sum())
    summary.append((size, count))
    print(f"code {i:2d}: normalized orthogonal cocycle {ok}, |R| = {size}, L-normal information sets: {count} of the"
          f" {len(candidates)} candidates")
none = [i for i, (size, count) in enumerate(summary) if count == 0]
print(f"{len(F)} codes, {len({f.tobytes() for f in F})} different; without an L-normal information set: {none},"
      f" with |R| = {[summary[i][0] for i in none]}")
assert len(F) == len({f.tobytes() for f in F}) == 29 and len(none) == 1 and summary[none[0]][0] == 1
assert all(size == 5 for i, (size, _) in enumerate(summary) if i != none[0])
print("all checks passed")
