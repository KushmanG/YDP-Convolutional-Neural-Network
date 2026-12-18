'''
THE BENCHMARK: CNNs vs traditional g(r) methods, single snapshot, liquid 2D Yukawa

1. Runs the traditional methods (TraditionalMethods/gr_methods.py) on the same v4 folds   (skip: --skip-traditional)
2. Reads every method's saved TEST predictions: Predictions/<method>/fold<f>.csv
   The CNNs write theirs with h_eval.py, one fold at a time:  CNN/ = joint (log10 Gamma + kappa),  G-CNN/ = Gamma only
3. Checks every method was scored on EXACTLY the same samples in every fold. A method that wasn't is left out (and said so)
4. Table: R2 and RMSE for log10 Gamma, log10 Gamma*, kappa, each as mean +- std over the 5 folds, + speed
5. Winner test: is a CNN's RMSE really lower than the best traditional method's, or is it noise?
   - "best traditional" = lowest VALIDATION RMSE (picked without looking at test)
   - resample the test CELLS with replacement 5000 times, each time compute RMSE_CNN - RMSE_traditional
   - the middle 95% of those differences = the 95% confidence interval
     whole interval < 0 --> CNN better,  whole interval > 0 --> traditional better,  contains 0 --> tie
   Cells and not samples are resampled cz the seeds of one cell are near-copies, they don't count as independent
6. Writes Experiments/comparison_NNNN/:
     Comparison_Table.md / .tex (for the paper), per_fold.csv, winner_test.txt, error_vs_gamma_star.png, summary.json

Run:
    python3 k_compare.py --data-dir data_1frames_256particles_60.0s_sampling_time20x10x10
'''

import os
import sys
import csv
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "TraditionalMethods"))

TARGETS = ["log10_Gamma", "log10_Gamma_star", "kappa"]
TARGET_LABEL = {"log10_Gamma": "log$_{10}\\Gamma$", "log10_Gamma_star": "log$_{10}\\Gamma^*$", "kappa": "$\\kappa$"}

# Table order and the names that go in the paper
METHODS = [
    ("Peak",                "g(r) peak $\\to$ $\\Gamma^*$",      "g(r) peak → Γ*",         "traditional"),
    ("kNN",                 "g(r) + kNN",                        "g(r) + kNN",              "traditional"),
    ("Ridge",               "g(r) + ridge",                      "g(r) + ridge",            "traditional"),
    ("QuadRidge",           "g(r) + quadratic ridge",            "g(r) + quadratic ridge",  "traditional"),
    ("GBTrees",             "g(r) + boosted trees",              "g(r) + boosted trees",    "traditional"),
    ("CNN_joint",           "CNN, joint ($\\Gamma$, $\\kappa$)",  "CNN, joint (Γ, κ)",       "cnn"),
    ("CNN_gamma_only",      "CNN, $\\Gamma$ only",               "CNN, Γ only",             "cnn"),
    ("Floor_mean",          "Floor: training mean",              "Floor: training mean",    "floor"),
    ("Floor_kappa_from_GS", "Floor: $\\kappa$ from true $\\Gamma^*$", "Floor: κ from true Γ*", "floor"),
]
KIND = {m[0]: m[3] for m in METHODS}

def parse_args():
    p = argparse.ArgumentParser(description = "CNN vs traditional g(r) methods: comparison table")
    p.add_argument("--data-dir", type = str, default = "data_1frames_256particles_60.0s_sampling_time20x10x10",
                   help = "Dataset name (in datasets/ or ../YDP-Datasets/) or a full path, default the 20x10x10 60 s set")
    p.add_argument("--phase", type = str, default = "liquid", choices = ["liquid", "all"], help = "Default liquid")
    p.add_argument("--k", type = int, default = 5, help = "Number of folds, default 5")
    p.add_argument("--skip-traditional", action = "store_true", help = "Don't rerun the g(r) methods, use their saved predictions")
    p.add_argument("--predictions", type = str, nargs = "+",
                   default = [os.path.join(HERE, "Predictions"), os.path.join(HERE, "G-CNN", "Predictions")],
                   help = "Folders holding Predictions/<method>/fold<f>.csv, default CNN/Predictions and G-CNN/Predictions")
    p.add_argument("--bootstrap", type = int, default = 5000, help = "Resamples for the winner test, default 5000")
    p.add_argument("--out-dir", type = str, default = None, help = "Where to write the results, default Experiments/comparison_NNNN")
    return p.parse_args()

def resolve_data_dir(name):
    for place in [name, os.path.join(HERE, "datasets", name), os.path.join(os.path.dirname(HERE), "Datasets", name), os.path.join(os.path.dirname(HERE), "YDP-Datasets", name)]:
        if os.path.isdir(place):
            return place
    raise SystemExit(f"Dataset '{name}' not found in datasets/, ../Datasets/ or ../YDP-Datasets/")

def new_comparison_dir():
    exp = os.path.join(HERE, "Experiments")
    os.makedirs(exp, exist_ok = True)
    existing = sorted(d for d in os.listdir(exp) if d.startswith("comparison_") and d.split("_")[1].isdigit())
    n = int(existing[-1].split("_")[1]) + 1 if existing else 1
    path = os.path.join(exp, f"comparison_{n:04d}")
    os.makedirs(path)
    return path

def r2(y, p):
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1 - np.sum((y - p) ** 2) / ss_tot if ss_tot > 0 else 0.0

def rmse(y, p):
    return float(np.sqrt(np.mean((p - y) ** 2)))

def cell_of(gamma, kappa):
    return (round(gamma, 6), round(kappa, 6))


# ---------------------------------------------------------------------------------------------------------
# Step 2 + 3: read predictions, check they cover the same samples
# ---------------------------------------------------------------------------------------------------------

''' data[method][target] = {(fold, sample_id): (true, pred, gamma, kappa)} '''
def read_predictions(folders, k):
    data, timing, val_scores, problems = {}, {}, {}, []
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for method in sorted(os.listdir(folder)):
            mdir = os.path.join(folder, method)
            if not os.path.isdir(mdir) or method not in KIND:
                continue
            missing = [f for f in range(k) if not os.path.exists(os.path.join(mdir, f"fold{f}.csv"))]
            if missing:
                problems.append(f"{method}: missing folds {missing} --> left out")
                continue
            data[method] = {}
            for f in range(k):
                with open(os.path.join(mdir, f"fold{f}.csv"), newline = "") as fh:
                    for r in csv.DictReader(fh):
                        data[method].setdefault(r["target"], {})[(int(r["fold"]), int(r["sample_id"]))] = (
                            float(r["true"]), float(r["pred"]), float(r["gamma"]), float(r["kappa"]))
            times = []
            for name in os.listdir(mdir):
                if name.startswith("timing") and name.endswith(".json"):
                    times.append(json.load(open(os.path.join(mdir, name)))["ms_per_snapshot"])
            if times:
                timing[method] = float(np.median(times))
            if os.path.exists(os.path.join(mdir, "val_scores.json")):
                val_scores[method] = json.load(open(os.path.join(mdir, "val_scores.json")))
    return data, timing, val_scores, problems

def check_same_samples(data):
    # Reference = the training-mean floor, it exists for every target and every test sample
    ref = data.get("Floor_mean")
    if ref is None:
        raise SystemExit("Floor_mean predictions not found, run without --skip-traditional first")
    problems = []
    for method in list(data):
        for target, preds in list(data[method].items()):      # list() cz we may delete while looping
            if set(preds) != set(ref[target]):
                problems.append(f"{method} / {target}: test samples differ from the reference --> left out")
                del data[method][target]
                continue
            # same sample_id must mean the same state point, otherwise two different datasets got mixed
            bad = sum(cell_of(*preds[key][2:]) != cell_of(*ref[target][key][2:]) for key in preds)
            if bad:
                problems.append(f"{method} / {target}: {bad} samples have a different (Gamma, kappa) --> different dataset, left out")
                del data[method][target]
    return problems


# ---------------------------------------------------------------------------------------------------------
# Step 4 + 5: scores and winner test
# ---------------------------------------------------------------------------------------------------------

def fold_scores(preds, k):
    out = []
    for f in range(k):
        keys = [key for key in preds if key[0] == f]
        y = np.array([preds[key][0] for key in keys])
        p = np.array([preds[key][1] for key in keys])
        out.append({"fold": f, "r2": float(r2(y, p)), "rmse": rmse(y, p), "n": len(keys)})
    return out

def winner_test(pa, pb, n_boot, seed = 42):
    keys = sorted(pa)
    cells = {}
    for key in keys:
        cells.setdefault(cell_of(*pa[key][2:]), []).append(key)
    cell_list = list(cells.values())
    err_a = {key: (pa[key][1] - pa[key][0]) ** 2 for key in keys}
    err_b = {key: (pb[key][1] - pb[key][0]) ** 2 for key in keys}

    random = np.random.default_rng(seed = seed)
    diffs = []
    for _ in range(n_boot):
        picked = [key for i in random.integers(len(cell_list), size = len(cell_list)) for key in cell_list[i]]
        diffs.append(np.sqrt(np.mean([err_a[key] for key in picked])) - np.sqrt(np.mean([err_b[key] for key in picked])))
    observed = np.sqrt(np.mean(list(err_a.values()))) - np.sqrt(np.mean(list(err_b.values())))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    verdict = "CNN better" if hi < 0 else ("traditional better" if lo > 0 else "tie (no significant difference)")
    return float(observed), float(lo), float(hi), verdict


# ---------------------------------------------------------------------------------------------------------
# Figure: where each method wins (error vs Gamma*)
# ---------------------------------------------------------------------------------------------------------

def plot_error_vs_gamma_star(data, out_path):
    colors = {"Peak": "#898781", "kNN": "#c9a227", "Ridge": "#3a9e5c", "QuadRidge": "#8b5cc4", "GBTrees": "#52514e",
              "CNN_joint": "#2a78d6", "CNN_gamma_only": "#d6642a"}
    fig, axes = plt.subplots(1, 3, figsize = (16, 4.8))
    for ax, target in zip(axes, TARGETS):
        for method, _, label, kind in METHODS:
            if kind == "floor" or target not in data.get(method, {}):
                continue
            preds = data[method][target]
            gs = np.array([v[2] * (1 + v[3] + v[3]**2/2) * np.exp(-v[3]) for v in preds.values()])
            err2 = np.array([(v[1] - v[0]) ** 2 for v in preds.values()])
            edges = np.logspace(np.log10(gs.min()), np.log10(gs.max()) + 1e-9, 7)
            idx = np.digitize(gs, edges) - 1
            centers = np.sqrt(edges[1:] * edges[:-1])
            vals = [np.sqrt(err2[idx == b].mean()) if (idx == b).any() else np.nan for b in range(len(centers))]
            ax.plot(centers, vals, "o-", ms = 5, lw = 1.4, color = colors[method], label = label)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())     # no overlapping small tick labels
        ax.set_xlabel("$\\Gamma^* = \\Gamma f(\\kappa)$  (true)")
        ax.set_ylabel(f"RMSE of {TARGET_LABEL[target]}")
        ax.set_title(TARGET_LABEL[target])
        ax.grid(True, which = "both", lw = 0.4, alpha = 0.5)

    # One legend for the whole figure (not every method shows up in every panel, e.g. Peak only does Gamma*)
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc = "lower center", ncol = len(handles), fontsize = 9, frameon = False)
    fig.suptitle("Where each method wins: test error vs coupling (all 5 folds pooled)", fontweight = "bold")
    fig.tight_layout(rect = (0, 0.07, 1, 1))
    fig.savefig(out_path, dpi = 150, bbox_inches = "tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()

    # Step 1: traditional methods
    own_predictions = os.path.join(HERE, "Predictions")
    if not args.skip_traditional:
        from gr_methods import run_all
        run_all(resolve_data_dir(args.data_dir), own_predictions, args.phase, args.k)

    # Step 2 + 3
    data, timing, val_scores, problems = read_predictions(args.predictions, args.k)
    problems += check_same_samples(data)

    # Step 4: per fold scores --> mean +- std
    table, per_fold_rows = {}, []
    for method in data:
        table[method] = {}
        for target, preds in data[method].items():
            fs = fold_scores(preds, args.k)
            table[method][target] = {"r2_mean": float(np.mean([s["r2"] for s in fs])), "r2_std": float(np.std([s["r2"] for s in fs], ddof = 1)),
                                     "rmse_mean": float(np.mean([s["rmse"] for s in fs])), "rmse_std": float(np.std([s["rmse"] for s in fs], ddof = 1))}
            per_fold_rows += [[method, target, s["fold"], s["n"], s["r2"], s["rmse"]] for s in fs]

    # Step 5: winner test, each CNN vs the best traditional method (lowest VALIDATION RMSE) on each target
    winner_lines = []
    for target in TARGETS:
        candidates = [(val_scores[m][target], m) for m in val_scores if KIND.get(m) == "traditional" and target in val_scores[m] and target in data.get(m, {})]
        if not candidates:
            continue
        best_trad = min(candidates)[1]
        for cnn in [m for m in data if KIND[m] == "cnn" and target in data[m]]:
            obs, lo, hi, verdict = winner_test(data[cnn][target], data[best_trad][target], args.bootstrap)
            winner_lines.append(f"{target:17s} {cnn:15s} vs {best_trad:10s}  RMSE difference = {obs:+.4f}  "
                                f"95% CI [{lo:+.4f}, {hi:+.4f}]  -->  {verdict}")

    # Step 6: write everything
    out_dir = args.out_dir or new_comparison_dir()
    os.makedirs(out_dir, exist_ok = True)

    def cell(method, target, key):
        s = table.get(method, {}).get(target)
        if s is None:
            return "—"
        return f"{s[key + '_mean']:.3f} ± {s[key + '_std']:.3f}"

    md = ["| Method | log10 Γ: R² | log10 Γ: RMSE | log10 Γ*: R² | log10 Γ*: RMSE | κ: R² | κ: RMSE | ms per snapshot |",
          "|---|---|---|---|---|---|---|---|"]
    tex = ["\\begin{tabular}{lccccccc}", "\\hline",
           "Method & \\multicolumn{2}{c}{$\\log_{10}\\Gamma$} & \\multicolumn{2}{c}{$\\log_{10}\\Gamma^*$} & \\multicolumn{2}{c}{$\\kappa$} & Time \\\\",
           " & $R^2$ & RMSE & $R^2$ & RMSE & $R^2$ & RMSE & (ms) \\\\", "\\hline"]
    for method, tex_name, md_name, kind in METHODS:
        if method not in table:
            continue
        cells = [cell(method, t, key) for t in TARGETS for key in ("r2", "rmse")]
        speed = f"{timing[method]:.2f}" if method in timing else "—"
        md.append(f"| {md_name} | " + " | ".join(cells) + f" | {speed} |")
        tex.append(f"{tex_name} & " + " & ".join(c.replace("±", "$\\pm$").replace("—", "--") for c in cells) + f" & {speed.replace('—', '--')} \\\\")
    tex += ["\\hline", "\\end{tabular}"]

    notes = ["", f"Mean ± std over {args.k} test folds (v4 split, phase = {args.phase}). RMSE in units of the target (decades for log10).",
             "Speed: median time per snapshot from raw positions to prediction, batch 1, CPU, 1 thread.",
             "—: the method can't predict that target."]
    with open(os.path.join(out_dir, "Comparison_Table.md"), "w") as f:
        f.write("\n".join(md + notes) + "\n")
    with open(os.path.join(out_dir, "Comparison_Table.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    with open(os.path.join(out_dir, "per_fold.csv"), "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "target", "fold", "n_test", "r2", "rmse"])
        writer.writerows(per_fold_rows)
    with open(os.path.join(out_dir, "winner_test.txt"), "w") as f:
        f.write("Winner test: RMSE(CNN) - RMSE(best traditional), 95% bootstrap CI over test cells\n")
        f.write("Best traditional = lowest validation RMSE on that target\n\n")
        f.write("\n".join(winner_lines) if winner_lines else "No CNN predictions found yet.")
        f.write("\n")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"data": args.data_dir, "phase": args.phase, "k": args.k, "table": table, "timing_ms": timing,
                   "winner_test": winner_lines, "problems": problems}, f, indent = 1)
    plot_error_vs_gamma_star(data, os.path.join(out_dir, "error_vs_gamma_star.png"))

    print("\n" + "\n".join(md + notes))
    print("\n" + "\n".join(winner_lines))
    if problems:
        print("\nLeft out / warnings:\n  " + "\n  ".join(problems))
    print(f"\nWrote everything to {out_dir}")


# Program Completed
