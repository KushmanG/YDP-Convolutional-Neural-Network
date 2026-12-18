We have pivoted how to split the dataset 4 times till now:

## 1. Positional Slicing (16 Jul 2026, commit 88d75e3)

This was a basic split where the split() function reads the manifest and assigns the FIRST 70% samples to train, next 15% to val and the final 15% to test

### Problem: 
    The manifest is ordered in blocks of Gamma, so the cuts landed on block edges: train got all of Gamma = 2 and 49,
    val got only Gamma = 1200. The CNN was tested on a Gamma it had never seen, i.e Extrapolation instead of Generalisation

## 2. Stratified Split (16 Jul 2026, commit 94cda3d)

To solve the problem in the 1st split we decided to first split the dataset per cell, and then split each cell's seeds into Train, Val and Test. 
-> We have 20 seeds corresponding to (Gamma, Kappa), we give 70% seeds to Train, 15% to Val and 15% to Test

### Code:
```
def split(rows, train_fraction = 0.7, val_fraction = 0.15):
    cells = {}
    for row in rows:
        cells.setdefault((row["gamma"], row["kappa"]), []).append(row)
    for bucket in cells.values():           # each cell's SEEDS are split 70/15/15
        train.extend(bucket[:n_train])
        val.extend(bucket[n_train : n_train + n_val])
        test.extend(bucket[n_train + n_val:])
```

### Problem: 
The CNN only had to recognise a cell it had already seen. That causes Leakage.

#### Evidence: 
`./Experiments/experiment_0001` (20 Jul) scored κ R² = 0.505 under v2. The honest v3 split dropped it to 0.309 (`./Experiments/experiment_0002`). 

NOTE:
(However the code was changed along with the v3 split as well so the change is not completely dependant on the split, however it is a big factor)

## 3. Interpolation Split (3 Aug 2026, commit d62efea)

To solve that problem we made a dict with all (Gamma,Kappa) pairs as keys and their seeds listed as values. Then, extract all the G-K pairs into a list and shuffle it randomly. Thus giving the first 70% to Train, 15% to val and 15 to test.

### Code:
```
def split(manifest):
    # So we make buckets of gamma-kappa pairs, each bucket containing all the seeds
    buckets = {}
    for row in manifest:
        key = (row["gamma"], row["kappa"])
        buckets.setdefault(key, []).append(row)

    pairs = len(buckets)

    # Make a list of the Gama-Kappa pairs and shuffle them randomly
    cells = list(buckets.keys())
    np.random.default_rng(42).shuffle(cells)
    n1 = round(pairs*i_configs.TRAIN_FRAC)
    n2 = n1 + round(pairs*i_configs.VAL_FRAC)

    train_cells = cells[:n1]
    val_cells = cells[n1:n2]
    test_cells = cells[n2:]

    train = [r for c in train_cells for r in buckets[c]]
    val = [r for c in val_cells for r in buckets[c]]
    test = [r for c in test_cells for r in buckets[c]]

    return train, val, test
```

### Problem:
The whole result depends on a RANDOM draw of about 15 test cells.. which is not very reliable always because it is random. If those happen to be all easy or hard cells, the score shifts, and there’s no way to put an error bar on it.

Used for: `./Experiments/experiment_0002`, `0003` and `0004`

## 4. 5-Fold Split by Cell, Liquid Only (14 Dec 2026, `j_folds.py`)

### Why v3 was not enough
1. One random draw: the result depends on which ~15 cells the seed-42 shuffle picked. Another seed, another score.
2. No error bars: one test set gives one number, so we can't say "A beats B by more than the noise".
3. No balance: a random 15 can miss whole regions (e.g. no kappa = 3 cell in the test set).
4. Only 15 of 100 state points ever got tested.
5. It used samples that are not in equilibrium (crystals and near-melting liquids still change between t = 60 and t = 120).

### What v4 does
1. Keep only liquid samples: Gamma < 0.4 * Gamma_m(kappa), Gamma_m from Hartmann et al. 2005. Done BEFORE splitting.
   Proof that these are the equilibrated ones: `Analysis/Equilibration/margin_check.txt`. On 20x10x10 this keeps 138 of 200 cells.
2. Give every cell a fold number. If the cell is the i-th Gamma and the j-th kappa on the grid:

   $$\text{fold}(i, j) = (i + j + \text{offset}) \bmod 5$$

   offset is a fixed number from seed 42, it only shifts where the pattern starts. On the grid this draws diagonal stripes:
```
κ ↑   2 3 4 0 1 2
      1 2 3 4 0 1
      0 1 2 3 4 0
      └──────────→ Γ
```
3. Run training 5 times. In run f:
```
    cells with fold == f            → test
    cells with fold == f + 1        → validation  (4 wraps to 0), picks the best checkpoint
    the other 3 folds               → train       (about 60 / 20 / 20)
```
   All seeds of a cell always go together, same as v3.
4. Every cell is a test cell in exactly one run --> every state point gets scored, and the 5 runs give mean ± std.

### Why diagonal stripes and not random
- Balance: one step along a row or column changes the fold by 1, so every fold gets every Gamma and every kappa value.
  On the liquid cells of 20x10x10: 27-29 test cells per fold, all 10 kappa values in every fold.
- Honest interpolation: two test cells are never next to each other in a row or column, so every test cell has training cells beside it.
- Same folds every time: nothing random, anyone rerunning the code gets the same split.

### Checks (`check_folds()`, run automatically before every training/eval)
1. No cell in two of train / val / test
2. No sample in two of train / val / test
3. Train + val + test = all (liquid) samples
4. Every cell is tested exactly once across the 5 runs

### Limits (stated, not hidden)
- Test cells are unseen state points, but each test Gamma still shows up in training at other kappa values: this tests interpolation, not extrapolation.
- The liquid region is not a full rectangle, so folds are slightly uneven (27-29 test cells) and a few high Gamma values miss one fold.
- The spread over 5 folds slightly underestimates the real uncertainty, because the folds share training data (Bengio & Grandvalet 2004). So comparisons also get a bootstrap confidence interval.

### How to use
```
python3 j_folds.py --manifest <dataset>/manifest.csv      # prints the fold table + the 4 checks
python3 e_train.py --data-dir <dataset> --fold 0          # then --fold 1, 2, 3, 4
python3 h_eval.py  --data-dir <dataset> --fold 0          # evaluate with the SAME fold
```
`--phase all` turns the liquid filter off (only for comparison runs). Each fold saves its own checkpoint `checkpoints/best_fold<f>.pt`.

### Sources
- R. Kohavi, IJCAI (1995): k-fold with balanced folds gives steadier scores than one held-out split
- D. R. Roberts et al., Ecography 40, 913 (2017): when samples come in related groups (our cells), split by group
- Y. Bengio and Y. Grandvalet, JMLR 5, 1089 (2004): the spread over folds underestimates the real uncertainty
- P. Hartmann et al., PRE 72, 026409 (2005): melting line Gamma_m(kappa)
