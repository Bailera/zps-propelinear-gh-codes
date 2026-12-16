# Systematic encoding and permutation decoding for Z_{p^s}-propelinear generalized Hadamard codes: computations

Code, data and outputs of the computations of the article

> José Andrés Armario and Ivan Bailera, *Systematic encoding and permutation decoding for Z_{p^s}-propelinear
> generalized Hadamard codes*.

The Z_{p^s}-propelinear generalized Hadamard codes are the Gray images of the Butson Hadamard full propelinear
(BHFP) codes over Z_{p^s}.

Every result that the article says was checked by computer can be rerun from this repository, and so can every
example of the article. The numbers of results, tables and sections are those of the article.

## Requirements

Python 3 with NumPy.

## Contents

```
bhfp/            the library: gray_lib.py and groups.py
experiments/     the checks, one file per part
results/         the outputs used in the article and the data files
```

- `bhfp/gray_lib.py`: groups, cocycles, the generalized Gray map, information sets and the local search for
  orthogonal cocycles. A group of order n is its multiplication table (identity at index 0), and a normalized cocycle
  is an n x n integer array over Z_k.
- `bhfp/groups.py`: groups, and tests for cocycles and Butson matrices.
- `experiments/`: each file starts with a description and the command that writes its output.
- `results/*_output.txt`: the outputs. The `.json`, `.npy` and `.npz` files are data written by some scripts and read
  by others.
- `results/counterexample_k4_n32.txt`: the cocycle of Example 5.7, in plain text.
- `results/nonnormal_k4_Z4Z4Z2_777.txt`: the two cocycles of `results/nonnormal_k4_Z4Z4Z2_777.npy`, in plain text.
- `results/check_B_replay_z5_codes.txt`: the 29 cocycles of Z5 x Z5 with values in Z5 found by `check_B_search.py`,
  in plain text, with |R| and whether the Gray image has an L-normal information set.

## Where each result is checked

The scripts are in `experiments/`.

| Article | Scripts |
|---|---|
| Examples 2.9, 3.11, 4.2 and 5.11: the code over Z9 | `check_examples_z9.py` |
| Examples 2.10, 3.12 and 4.3: the code over Z4 with G = Z2 x Z4 | `check_examples_z2z4.py` |
| Example 2.11 (with the powers of the generator a), Proposition 3.13, Examples 4.4 and 5.13 (the set R and the trials): the BH(8,4) code | `check_examples_bh84.py` |
| Section 3.3, after Theorem 3.8: G = Z9 with values in Z3 | `check_A_exhaustive.py` (row k = 3, n = 9, Z9) |
| Section 3.3, after Theorem 3.8: G = Z5 x Z5 with values in Z5 (the search also covers other groups) | `check_B_search.py` (rows k = 9, n = 9, and k = 5, n = 25, Z5^2) |
| The 29 codes over Z5 x Z5 with values in Z5, one by one: the only one without an L-normal information set is the one with R trivial | `check_B_replay.py` |
| Example 3.9 | `check_G_nonsystematic.py` |
| Example 3.10: the two codes over Z4 x Z4 x Z2 whose Gray images are systematic but have no L-normal information set | `check_F3_directed_search.py` (search), `check_F4_verification.py` (check) |
| Example 5.7 | `check_B3_k4_n32.py` (the search that found the cocycle), `check_H_nonsystematic_k4.py` (no information set), `check_counterexample_formula.py` (the formula for the cocycle) |

## Running the checks

Run the commands from the root of the repository. The command for each script is at the start of its file, for
instance

```
python experiments/check_examples_bh84.py > results/check_examples_bh84_output.txt
python experiments/check_F3_directed_search.py 777 2400 > results/check_F3_directed_search_output.txt
```

The scripts read and write their data files in `results/`. Some read the data written by others:
`check_H_nonsystematic_k4.py` and `check_counterexample_formula.py` read the codes of `check_B3_k4_n32.py`, and
`check_F4_verification.py` those of `check_F3_directed_search.py`. The data used in the article are included, so
every script can also be run alone. A rerun overwrites the files in `results/`: `git diff results/` shows what
changed, and `git checkout results/` restores the files of the article.

The checks of the examples, `check_G_nonsystematic.py` and `check_counterexample_formula.py` take a few seconds.
`check_A_exhaustive.py`, `check_F4_verification.py` and `check_H_nonsystematic_k4.py` take a few minutes each. The
searches `check_B_search.py`, `check_B3_k4_n32.py`, `check_F3_directed_search.py` and `check_B_replay.py` take
between 15 minutes and an hour each.

The local searches use fixed seeds, but they stop after a fixed time. On another machine they may therefore find a
different number of codes. The data files keep the codes used in the article. `check_B_replay.py` repeats the search
of `check_B_search.py` with the numbers of rounds of its stored output instead of the time limit. So it finds the
same codes on any machine, it checks that its summary of each group is the stored one, and it keeps the codes of
Z5 x Z5.

## License

MIT. See `LICENSE`.
