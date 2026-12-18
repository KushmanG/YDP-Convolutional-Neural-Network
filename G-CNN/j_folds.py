'''
DATA SPLIT v4: 5-fold split by cell, liquid samples only        (full history and reasons: SPLITS.md)

A "cell" = one (Gamma, kappa) state point = all of its seeds. Seeds of one cell are near-copies of each other,
so a cell always goes to ONE side (train, val or test), never split across them.

How one run gets its split:
1. keep_liquid():   drop samples with Gamma >= 0.4 * Gamma_m(kappa). They are still changing at t = 60
                    (not equilibrated), proof in Analysis/Equilibration/margin_check.txt
2. fold_of_cells(): every cell gets a fold number 0-4:   fold = (i + j + offset) % 5
                    i, j = position of the cell's Gamma and kappa on the grid --> diagonal stripes,
                    so every fold gets every Gamma and every kappa value
3. get_split():     fold f = test, fold f+1 = val, the other 3 folds = train   (~60 / 20 / 20)

Run training for fold = 0, 1, 2, 3, 4 --> every cell is tested exactly once --> report mean +- std of the 5 runs
'''

import os
import csv
import argparse
import numpy as np
from collections import defaultdict

K_FOLDS = 5
SPLIT_SEED = 42


'''
Melting line, copy pasted from Simulator/b_sim.py (gamma_melt, MARGIN, is_liquid)
Copied and not imported cz CNN and Simulator are separate repos, the CNN has to run on its own.
If MARGIN changes in Simulator/b_sim.py, change it here too.

Gamma_m(kappa) = 131 / (1 - 0.388 k^2 + 0.138 k^3 - 0.0138 k^4)      [Hartmann et al., PRE 72, 026409 (2005)]
'''
MARGIN = 0.4

def gamma_melt(kappa):
    kappa = np.asarray(kappa, dtype = float)
    return 131 / (1 - 0.388*kappa**2 + 0.138*kappa**3 - 0.0138*kappa**4)

def is_liquid(gamma, kappa):
    return np.asarray(gamma, dtype = float) < MARGIN * gamma_melt(kappa)

def keep_liquid(rows):
    return [r for r in rows if is_liquid(r["gamma"], r["kappa"])]


# Gamma values come from np.logspace so they carry float noise (2.0000000000000004), so we round the cell key,
# otherwise one state point could turn into two cells
def cell_of(row):
    return (round(row["gamma"], 6), round(row["kappa"], 6))


''' Returns {cell: fold number} for every cell in rows '''
def fold_of_cells(rows, k = K_FOLDS, seed = SPLIT_SEED):
    gammas = sorted(set(cell_of(r)[0] for r in rows))
    kappas = sorted(set(cell_of(r)[1] for r in rows))

    # The seed only decides where the stripes START, the stripe pattern itself is fixed
    random = np.random.default_rng(seed = seed)
    offset = int(random.integers(k))

    folds = {}
    for r in rows:
        g, kap = cell_of(r)
        folds[(g, kap)] = (gammas.index(g) + kappas.index(kap) + offset) % k
    return folds


''' Returns (train_rows, val_rows, test_rows) for one fold. Rows keep the read_manifest() format '''
def get_split(rows, fold, k = K_FOLDS, seed = SPLIT_SEED):
    if not 0 <= fold < k:
        raise ValueError(f"fold must be 0 ... {k-1}, got {fold}")

    folds = fold_of_cells(rows, k, seed)
    train, val, test = [], [], []
    for r in rows:
        f = folds[cell_of(r)]
        if f == fold:
            test.append(r)
        elif f == (fold + 1) % k:
            val.append(r)
        else:
            train.append(r)
    return train, val, test


'''
Checks, same idea as the validation ladder in Simulator/c_test.py --> True iff all pass
1. No cell sits in two of train/val/test (in any fold)
2. No sample sits in two of train/val/test
3. Train + val + test = all rows
4. Every cell is a test cell exactly once across the k folds
'''
def check_folds(rows, k = K_FOLDS, seed = SPLIT_SEED, verbose = True):
    all_cells = set(cell_of(r) for r in rows)
    all_ids = set(r["sample_id"] for r in rows)
    flag1 = flag2 = flag3 = True
    times_tested = defaultdict(int)
    table = []

    for fold in range(k):
        train, val, test = get_split(rows, fold, k, seed)
        c_tr, c_va, c_te = (set(cell_of(r) for r in s) for s in (train, val, test))
        i_tr, i_va, i_te = (set(r["sample_id"] for r in s) for s in (train, val, test))

        if (c_tr & c_va) or (c_tr & c_te) or (c_va & c_te):
            flag1 = False
        if (i_tr & i_va) or (i_tr & i_te) or (i_va & i_te):
            flag2 = False
        if (i_tr | i_va | i_te) != all_ids or len(train) + len(val) + len(test) != len(rows):
            flag3 = False
        for c in c_te:
            times_tested[c] += 1
        table.append((fold, len(c_tr), len(c_va), len(c_te), len(train), len(val), len(test)))

    flag4 = all(times_tested[c] == 1 for c in all_cells)

    if verbose:
        print("\n========================= Data split v4 (5-fold by cell) =========================")
        print(f"{len(all_cells)} cells, {len(rows)} samples\n")
        print(" fold | cells train / val / test | samples train / val / test")
        for (f, a, b, c, d, e, g) in table:
            print(f"  {f}   |     {a:3d} / {b:3d} / {c:3d}       |     {d:4d} / {e:4d} / {g:4d}")
        print()
        names = ["No cell in two sets", "No sample in two sets", "Train + val + test = all rows", "Every cell tested exactly once"]
        for name, ok in zip(names, [flag1, flag2, flag3, flag4]):
            print(f"  {name:32s}: {'PASS' if ok else 'FAIL'}")
        print("==================================================================================\n")

    return all([flag1, flag2, flag3, flag4])


'''
The ONE function the pipeline calls (e_train, h_eval, g_eval_plots, r2_test), so every file splits the same way
phase = "liquid" (default, the paper) or "all" (every sample, only for comparison runs)
'''
def split_for_run(rows, phase, fold, k = K_FOLDS, seed = SPLIT_SEED):
    if phase == "liquid":
        rows = keep_liquid(rows)
    elif phase != "all":
        raise ValueError(f"phase must be 'liquid' or 'all', got {phase}")

    if not check_folds(rows, k, seed, verbose = False):
        raise SystemExit("Fold checks failed, run 'python3 j_folds.py --manifest <path>' to see which one")
    return get_split(rows, fold, k, seed)


'''
Sanity check without torch:   python3 j_folds.py --manifest <dataset>/manifest.csv
Prints the fold table and the 4 checks
'''
if __name__ == "__main__":
    p = argparse.ArgumentParser(description = "Check the v4 data split on a dataset")
    p.add_argument("--manifest", type = str, required = True, help = "Path to the dataset's manifest.csv")
    p.add_argument("--phase", type = str, default = "liquid", help = "liquid (default) or all")
    p.add_argument("--k", type = int, default = K_FOLDS, help = "Number of folds, default 5")
    args = p.parse_args()

    rows = []
    with open(args.manifest, newline = "") as f:
        for r in csv.DictReader(f):
            rows.append({"sample_id": int(r["sample_id"]), "gamma": float(r["gamma"]), "kappa": float(r["kappa"]), "seed": int(r["seed"])})

    if args.phase == "liquid":
        rows = keep_liquid(rows)
    ok = check_folds(rows, args.k)
    print("ALL SPLIT CHECKS PASSED" if ok else "SPLIT CHECKS FAILED")


# Program Completed
