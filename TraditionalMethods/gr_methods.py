'''
TRADITIONAL METHODS: what the pair correlation function g(r) of ONE snapshot can tell you

Same footing as the CNN:
- same input: one snapshot (raw positions at t = 60), nothing else
- same data split: the v4 folds from j_folds.py (liquid only by default)
- same rules: settings picked on VAL only, model fit on TRAIN only, TEST touched once

g(r) of a snapshot: 80 bins out to half the box, all kept (SKIP = 0)
--> 80 numbers per snapshot = the input of every method below

Methods
1. Peak      : height of g(r)'s first peak --> Gamma*, through a smooth increasing curve fitted on train
               (the classic Ott & Bonitz 2011 idea). Gives Gamma* only, a peak height can't separate Gamma and kappa
2. kNN       : average answer of the k most similar g(r) curves in train
3. Ridge     : straight-line fit on the 80 g(r) values, with a penalty so it doesn't chase noise
4. QuadRidge : same on g and g^2, so the fit can bend
5. GBTrees   : gradient boosted trees (scikit-learn), the strongest standard non-neural model
Floors (zero points for the table, not real methods)
6. Floor_mean          : always predict the training mean --> R2 = 0 by construction
7. Floor_kappa_from_GS : kappa from the TRUE Gamma* alone (smooth fit) --> how much kappa the grid's shape gives away

Outputs, in Predictions/<method>/ (same shared format as the CNNs' h_eval.py):
    fold<f>.csv     fold, sample_id, gamma, kappa, target, method, true, pred, experiment
    timing.json     speed: raw positions --> g(r) --> prediction, one snapshot at a time, CPU, 1 thread
    val_scores.json mean validation RMSE per target (k_compare.py uses it to pick the best traditional method
                    WITHOUT looking at test scores)
'''

import os
import sys
import csv
import json
import time
import platform
import numpy as np
from threadpoolctl import threadpool_limits

HERE = os.path.dirname(os.path.abspath(__file__))       # .../CNN/TraditionalMethods
CNN_DIR = os.path.dirname(HERE)                         # .../CNN
sys.path.insert(0, CNN_DIR)
from j_folds import split_for_run, K_FOLDS              # the SAME split the CNNs use

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    SKLEARN = True
except ImportError:
    SKLEARN = False

BINS = 80
SKIP = 0
TARGETS = ["log10_Gamma", "log10_Gamma_star", "kappa"]



# Data 

def read_manifest(data_dir):
    rows = []
    with open(os.path.join(data_dir, "manifest.csv"), newline = "") as f:
        for r in csv.DictReader(f):
            rows.append({"sample_id": int(r["sample_id"]), "gamma": float(r["gamma"]), "kappa": float(r["kappa"]), "seed": int(r["seed"])})
    return rows

# Same file picking as CNN/b_rasterize.py: positions_t=60.00.npy (new) or positions.npy (old), latest time wins
def load_positions(data_dir, sample_id):
    sample_dir = os.path.join(data_dir, f"sample_{sample_id:04d}")
    files = [f for f in os.listdir(sample_dir) if f.startswith("positions") and f.endswith(".npy")]
    files.sort(key = lambda f: float(f.split("t=")[1][:-4]) if "t=" in f else 0.0)
    return np.load(os.path.join(sample_dir, files[-1]))

def f_kappa(kappa):
    kappa = np.asarray(kappa, dtype = float)
    return (1 + kappa + kappa*kappa/2) * np.exp(-kappa)

def target_values(rows, target):
    g = np.array([r["gamma"] for r in rows])
    k = np.array([r["kappa"] for r in rows])
    if target == "log10_Gamma":
        return np.log10(g)
    if target == "log10_Gamma_star":
        return np.log10(g * f_kappa(k))
    return k


# Copy pasted from Simulator/b_sim.py radial_distribution_function() (one snapshot), so g(r) means the same thing
def gr_features(positions):
    N = len(positions)
    l = np.sqrt(N * np.pi)
    r_max = l / 2.0
    edges = np.linspace(0.0, r_max, BINS + 1)
    disp = positions[:, None, :] - positions[None, :, :]
    disp -= l * np.round(disp / l)                       # minimum image convention
    dist = np.sqrt(np.sum(disp * disp, axis = -1))[~np.eye(N, dtype = bool)]
    counts = np.histogram(dist[dist < r_max], bins = edges)[0]
    annulus = np.pi * (edges[1:]**2 - edges[:-1]**2)
    g = counts / (N * (N / (l * l)) * annulus)
    return g[SKIP:]


# Methods. Same interface for all: fit(X, y, h) and predict(X), h = one setting from .grid
# X is standardized with TRAIN statistics before it gets here (except Peak, which only uses the raw peak height)
class Peak:
    name = "Peak"
    targets = ["log10_Gamma_star"]
    grid = [None]                                         # nothing to tune
    uses_raw = True

    def fit(self, X, y, h):
        # Sort train by peak height, smooth the target with a running median, force it to only go up --> lookup curve
        peak = X.max(axis = 1)
        order = np.argsort(peak)
        self.peak_sorted = peak[order]
        y_sorted = y[order]
        w = 41
        smooth = np.array([np.median(y_sorted[max(0, i - w//2): i + w//2 + 1]) for i in range(len(y_sorted))])
        self.y_curve = np.maximum.accumulate(smooth)
        return self

    def predict(self, X):
        return np.interp(X.max(axis = 1), self.peak_sorted, self.y_curve)

class KNN:
    name = "kNN"
    targets = TARGETS
    grid = [1, 3, 5, 10, 20, 40]                          # h = number of neighbours
    uses_raw = False

    def fit(self, X, y, h):
        self.X, self.y, self.k = X, y, h
        return self

    def predict(self, X):
        d = (X*X).sum(1)[:, None] - 2 * X @ self.X.T + (self.X*self.X).sum(1)[None, :]
        nearest = np.argpartition(d, self.k - 1, axis = 1)[:, :self.k]
        return self.y[nearest].mean(axis = 1)

class Ridge:
    name = "Ridge"
    targets = TARGETS
    grid = list(np.logspace(-3, 3, 13))                   # h = penalty strength lambda
    uses_raw = False

    def expand(self, X):
        return X

    def fit(self, X, y, h):
        # Closed form: (A^T A + lambda I) w = A^T y, intercept not penalized
        A = np.c_[np.ones(len(X)), self.expand(X)]
        I = np.eye(A.shape[1])
        I[0, 0] = 0
        self.w = np.linalg.solve(A.T @ A + h * I, A.T @ y)
        return self

    def predict(self, X):
        return np.c_[np.ones(len(X)), self.expand(X)] @ self.w

class QuadRidge(Ridge):
    name = "QuadRidge"

    def expand(self, X):
        return np.c_[X, X*X]

class GBTrees:
    name = "GBTrees"
    targets = TARGETS
    grid = [(lr, leaves) for lr in (0.05, 0.1) for leaves in (15, 31)]   # h = (learning rate, leaves per tree)
    uses_raw = False

    def fit(self, X, y, h):
        lr, leaves = h
        self.model = HistGradientBoostingRegressor(learning_rate = lr, max_leaf_nodes = leaves, max_iter = 300,
                                                   early_stopping = False, random_state = 42)
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))



# Run everything


def write_rows(out_root, method, fold, rows_out):
    out_dir = os.path.join(out_root, method)
    os.makedirs(out_dir, exist_ok = True)
    with open(os.path.join(out_dir, f"fold{fold}.csv"), "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "sample_id", "gamma", "kappa", "target", "method", "true", "pred", "experiment"])
        writer.writerows(rows_out)


def run_all(data_dir, out_root, phase = "liquid", k = K_FOLDS):
    t_start = time.perf_counter()
    rows_all = read_manifest(data_dir)

    methods = [Peak(), KNN(), Ridge(), QuadRidge()]
    if SKLEARN:
        methods.append(GBTrees())
    else:
        print("[warn] scikit-learn missing - GBTrees skipped (pip install scikit-learn)")

    # g(r) of every snapshot ONCE (it doesn't depend on the split)
    ids = [r["sample_id"] for r in rows_all]
    feats = {sid: gr_features(load_positions(data_dir, sid)) for sid in ids}
    print(f"g(r) of {len(feats)} snapshots done ({time.perf_counter() - t_start:.1f} s)")

    val_scores = {m.name: {t: [] for t in m.targets} for m in methods}
    out = {name: {} for name in [m.name for m in methods] + ["Floor_mean", "Floor_kappa_from_GS"]}
    timing_models = {}

    with threadpool_limits(limits = 1):                  # 1 thread everywhere, fair against the CNN timing
        for fold in range(k):
            train, val, test = split_for_run(rows_all, phase, fold, k)
            X = {name: np.array([feats[r["sample_id"]] for r in part]) for name, part in [("tr", train), ("va", val), ("te", test)]}
            mu, sd = X["tr"].mean(axis = 0), X["tr"].std(axis = 0) + 1e-9       # standardize with TRAIN only
            Z = {name: (X[name] - mu) / sd for name in X}

            for m in methods:
                fold_rows = []
                for target in m.targets:
                    ytr, yva, yte = target_values(train, target), target_values(val, target), target_values(test, target)
                    Xin = X if m.uses_raw else Z

                    # Pick the setting on VAL, fit on TRAIN, predict TEST once
                    scores = [(rmse(yva, m.fit(Xin["tr"], ytr, h).predict(Xin["va"])), i) for i, h in enumerate(m.grid)]
                    best_val, best_i = min(scores)
                    m.fit(Xin["tr"], ytr, m.grid[best_i])
                    pred = m.predict(Xin["te"])
                    val_scores[m.name][target].append(best_val)

                    for r, yt, yp in zip(test, yte, pred):
                        fold_rows.append([fold, r["sample_id"], r["gamma"], r["kappa"], target, m.name, float(yt), float(yp), "traditional"])

                    # Keep the fold-0 log10 Gamma* model for the speed test (Gamma* is the one every method predicts)
                    if fold == 0 and target == "log10_Gamma_star":
                        timing_models[m.name] = (m.__class__().fit(Xin["tr"], ytr, m.grid[best_i]), mu, sd)
                write_rows(out_root, m.name, fold, fold_rows)

            # Floor 1: always the training mean
            fold_rows = []
            for target in TARGETS:
                ytr, yte = target_values(train, target), target_values(test, target)
                for r, yt in zip(test, yte):
                    fold_rows.append([fold, r["sample_id"], r["gamma"], r["kappa"], target, "Floor_mean", float(yt), float(ytr.mean()), "floor"])
            write_rows(out_root, "Floor_mean", fold, fold_rows)

            # Floor 2: kappa from the TRUE Gamma* only, smooth polynomial (degree 0-5) picked on val
            xs = {name: target_values(part, "log10_Gamma_star") for name, part in [("tr", train), ("va", val), ("te", test)]}
            ks = {name: target_values(part, "kappa") for name, part in [("tr", train), ("va", val), ("te", test)]}
            x_mu, x_sd = xs["tr"].mean(), xs["tr"].std()
            basis = lambda x, deg: np.vander((x - x_mu) / x_sd, deg + 1, increasing = True)
            best = None
            for deg in range(6):
                A = basis(xs["tr"], deg)
                w = np.linalg.lstsq(A, ks["tr"], rcond = None)[0]
                err = rmse(ks["va"], basis(xs["va"], deg) @ w)
                if best is None or err < best[0]:
                    best = (err, deg, w)
            pred = basis(xs["te"], best[1]) @ best[2]
            fold_rows = [[fold, r["sample_id"], r["gamma"], r["kappa"], "kappa", "Floor_kappa_from_GS", float(yt), float(yp), "floor"]
                         for r, yt, yp in zip(test, ks["te"], pred)]
            write_rows(out_root, "Floor_kappa_from_GS", fold, fold_rows)
            print(f"  fold {fold} done ({time.perf_counter() - t_start:.1f} s)")

        # Speed: raw positions --> g(r) --> prediction, one snapshot at a time (fold-0 test snapshots, first 10 = warm-up)
        _, _, test0 = split_for_run(rows_all, phase, 0, k)
        snapshots = [load_positions(data_dir, r["sample_id"]) for r in test0[:210]]
        for name, (model, mu, sd) in timing_models.items():
            times = []
            for i, positions in enumerate(snapshots):
                t0 = time.perf_counter()
                g = gr_features(positions)[None, :]
                model.predict(g if model.uses_raw else (g - mu) / sd)
                if i >= 10:
                    times.append(time.perf_counter() - t0)
            info = {"method": name, "ms_per_snapshot": 1000 * float(np.median(times)), "n_timed": len(times),
                    "how": "raw positions -> g(r) -> prediction (log10 Gamma* model), batch 1, CPU, 1 thread",
                    "machine": platform.platform(), "processor": platform.processor()}
            with open(os.path.join(out_root, name, "timing.json"), "w") as f:
                json.dump(info, f, indent = 1)

    for name, per_target in val_scores.items():
        with open(os.path.join(out_root, name, "val_scores.json"), "w") as f:
            json.dump({t: float(np.mean(v)) for t, v in per_target.items()}, f, indent = 1)

    print(f"Traditional methods done ({time.perf_counter() - t_start:.1f} s) --> {out_root}")


# Program Completed
