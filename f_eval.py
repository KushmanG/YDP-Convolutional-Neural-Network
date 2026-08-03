"""
f_eval.py - paper-grade diagnostic of a trained CNN on the DISJOINT test split (as per my new split schema)

Run:  python3 f_eval.py          (after e_train.py has written a checkpoint)

WHAT THIS FILE IS FOR
    The point of this project is inference on OBSERVATIONAL plasma: parameters you
    did not choose, from one snapshot. So the only number that matters is error on
    (Gamma, kappa) cells the model has NEVER seen. c_dataset.split() holds out whole
    cells (all 20 seeds follow their pair), and everything headline here is measured
    on those held-out cells only.

WHAT IT WRITES (into Experiments/experiment_NNNN/)
    metrics.txt          headline numbers, physical units, + baselines
    pred_vs_true.png     (a) parity, Gamma log-log / kappa linear, with y=x
    residuals.png        (b) pred - true vs true on residual data
    error_trends.png     (c) how error varies along Gamma and along kappa for both methods, 
                             the error variation gives us important insights in usecases for both the methods
    generalization.png   (d) CNN over ALL 100 cells, held-out cells marked
    worst_samples.png    (e) the N worst snapshots, used to infer what pattern does poor prediction follow if any
    cnn_vs_baseline.png  (f) head-to-head against the classical g(r) methods
    predictions.csv      True value vs all g(r) methods vs CNN predictions

LEAKAGE RULE
    Baselines are fitted on TRAIN rows only (h_baseline.build_baselines). If a
    baseline were allowed to see the eval cells it would win by memorization and
    the comparison would be kinda invalid

UNCERTAINTY SLOT
    predict() below returns (mean, sigma). Today sigma is None. When the model grows
    a heteroscedastic head (4 outputs: 2 means + 2 log-variances) or MC-dropout,
    only predict() changes - plot_calibration() is already wired to fire.
"""
from a_imports import *
from b_rasterize import rasterize
from h_baseline import build_baselines, load_positions

# Style Tokens
INK     = "#0b0b0b"   # primary text
INK_2   = "#52514e"   # secondary text 
MUTED   = "#898781"   # tick labels/reference lines
GRID    = "#e1e0d9"   # gridlines
AXIS    = "#c3c2b7"   # spines
SURFACE = "#fcfcfb"   # figure/axes background, marker rings
BLUE    = "#2a78d6"   # the CNN series
SERIES  = ["#d6642a", "#3f8f5e", "#8a55c7", "#b8912a"]   # baselines, in order

# hue colour setting for error maps
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", [
    "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b",
])

# Plot text params

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.titleweight": "bold",
})

WORST_N = 12          # how many failure cases to draw
CELL_STAT = "median"  # per cell aggregation, median is robust to one bad seed


# INFERENCE

def predict(model, images):
    """
    Returns (mean, sigma) in MODEL space, sigma = None when the model is
    deterministic. A heteroscedastic head emits 4 numbers, 2 means and 2
    log-variances, and log-variance is what you regress because it
    is unconstrained in sign, so the network can't produce a negative variance and
    the exp() keeps it numerically stable near zero.
    """
    out = model(images)
    if out.shape[1] == 4:
        mean, log_var = out[:, :2], out[:, 2:]
        return mean, torch.exp(0.5 * log_var)
    return out, None


@torch.no_grad()
def run_inference(model, loader, device):
    """
    Returns (preds, trues, sigmas) in MODEL space; sigmas is None if the model
    has no uncertainty head. eval() matters. it switches dropout off and 
    makes batchnorm use its running statistics instead of the batch's own, otherwise
    your prediction would depend on which other samples happened to share the batch.
    """
    model.eval()
    preds, trues, sigmas = [], [], []
    for images, targets in loader:
        mean, sigma = predict(model, images.to(device))
        preds.append(mean.cpu().numpy())
        trues.append(targets.numpy())
        if sigma is not None:
            sigmas.append(sigma.cpu().numpy())
    return (np.concatenate(preds),
            np.concatenate(trues),
            np.concatenate(sigmas) if sigmas else None)


def to_physical(arr):
    """
    [N,2] model-space labels (log10(gamma), kappa) to (gammas, kappas) in physical units, via the
    dataset's own decode() so eval can never drift from training's convention
    """
    out = np.array([decode(row) for row in arr], dtype=float)
    return out[:, 0], out[:, 1]


@torch.no_grad()
def time_inference(model, loader, device, warmup=True):
    if warmup:
        for images, _ in loader:
            _ = predict(model, images.to(device))[0].cpu().numpy()
            break
    t0 = time.perf_counter()
    n = 0
    with torch.no_grad():
        for images, _ in loader:
            _ = predict(model, images.to(device))[0].cpu().numpy()
            n += images.shape[0]
    return (time.perf_counter() - t0) / max(n, 1)


# METRICS

def metrics_for(true, pred):
    """
    MAE / RMSE / R^2 for one target.

    R^2 = 1 - SS_res/SS_tot answers 'do I beat predicting the mean?'. On a DISJOINT
    split it is the honest headline: a model that memorized cells cannot fake it.
    Note it is computed against the spread of THIS split, so a narrow test range
    depresses R^2 even when absolute error is small - always read it next to RMSE.
    """
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    err = pred - true
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return {
        "mae":  float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2":   float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
    }


def all_metrics(g_true, k_true, g_pred, k_pred):
    """
    Gamma is reported in log10 space as well as physical because Gamma spans
    2 -> 1200: a physical RMSE is dominated entirely by the top decade and tells
    you nothing about the weakly-coupled half. RMSE in log10 is a RELATIVE error
    (0.1 dex ~ 26%), which is the number a plasma physicist can act on.
    """
    return {
        "gamma_physical": metrics_for(g_true, g_pred),
        "log10_gamma":    metrics_for(np.log10(g_true), np.log10(np.clip(g_pred, 1e-9, None))),
        "kappa":          metrics_for(k_true, k_pred),
    }


def fmt_metrics(name, m):
    return (f"{name:16s}  MAE = {m['mae']:10.4f}   RMSE = {m['rmse']:10.4f}"
            f"   R2 = {m['r2']:7.4f}")


# =============================================================================
# 3. FIGURES ~~ Claude Opus 5
# =============================================================================

def _parity_panel(ax, true, pred, name, m, log=False):
    """One square parity panel: equal limits, 45 degree identity line, stats box."""
    if log:
        ax.set_xscale("log"); ax.set_yscale("log")
        lo = min(true.min(), pred.min()) * 0.7
        hi = max(true.max(), pred.max()) * 1.4
    else:
        lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
        pad = max(0.15 * (hi - lo), 0.25)   # floor keeps degenerate ranges visible
        lo, hi = lo - pad, hi + pad

    ax.plot([lo, hi], [lo, hi], ls=(0, (4, 4)), lw=1, color=MUTED, zorder=2)
    ax.scatter(true, pred, s=46, color=BLUE, alpha=0.55,
               edgecolor=SURFACE, linewidth=0.8, zorder=3)

    # equal limits + equal aspect -> the identity line is truly 45 degrees
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal")

    ax.text(0.96, 0.05, "y = x", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color=MUTED)
    ax.text(0.05, 0.95, f"MAE {m['mae']:.3g}\nRMSE {m['rmse']:.3g}\nR² {m['r2']:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, color=INK_2,
            linespacing=1.5, bbox=dict(boxstyle="round,pad=0.4", fc=SURFACE, ec=GRID))
    ax.set_xlabel(f"true {name}")
    ax.set_ylabel(f"predicted {name}")


def plot_pred_vs_true(g_true, g_pred, k_true, k_pred, stats, out_path):
    """(a) parity."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    _parity_panel(ax[0], g_true, g_pred, "$\\Gamma$", stats["gamma_physical"], log=True)
    ax[0].set_title("$\\Gamma$  (log–log)")
    _parity_panel(ax[1], k_true, k_pred, "$\\kappa$", stats["kappa"])
    ax[1].set_title("$\\kappa$")
    fig.suptitle("Predicted vs true — held-out cells", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_residuals(g_true, g_pred, k_true, k_pred, out_path):
    """(b) residuals.

    Parity hides sign. Residual = pred - true against true is where BIAS shows up:
    a flat cloud around 0 is what you want; a tilt means the model regresses toward
    the mean (over-predicts low Gamma, under-predicts high Gamma - the classic
    squared-loss shrinkage), a fan means variance grows with the target.
    Gamma's residual is taken in log10 (dex) so both decades are weighted equally.
    """
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))

    r_g = np.log10(np.clip(g_pred, 1e-9, None)) - np.log10(g_true)
    ax[0].axhline(0, ls=(0, (4, 4)), lw=1, color=MUTED)
    ax[0].scatter(g_true, r_g, s=42, color=BLUE, alpha=0.55,
                  edgecolor=SURFACE, linewidth=0.8)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("true $\\Gamma$")
    ax[0].set_ylabel("residual  $\\log_{10}(\\Gamma_{pred}/\\Gamma_{true})$  [dex]")
    ax[0].set_title("$\\Gamma$ residual")
    ax[0].text(0.02, 0.96, f"bias {r_g.mean():+.3f} dex", transform=ax[0].transAxes,
               ha="left", va="top", fontsize=9, color=INK_2)

    r_k = k_pred - k_true
    ax[1].axhline(0, ls=(0, (4, 4)), lw=1, color=MUTED)
    ax[1].scatter(k_true, r_k, s=42, color=BLUE, alpha=0.55,
                  edgecolor=SURFACE, linewidth=0.8)
    ax[1].set_xlabel("true $\\kappa$")
    ax[1].set_ylabel("residual  $\\kappa_{pred} - \\kappa_{true}$")
    ax[1].set_title("$\\kappa$ residual")
    ax[1].text(0.02, 0.96, f"bias {r_k.mean():+.3f}", transform=ax[1].transAxes,
               ha="left", va="top", fontsize=9, color=INK_2)

    fig.suptitle("Residuals (pred − true) — held-out cells", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def _marginal(ax, x_vals, errs, xlabel, ylabel, logx=False):
    """Median error per distinct true value, with an interquartile band.

    Robust by construction: a disjoint test split may leave only 1-3 cells at a
    given Gamma, and a single unlucky seed would drag a MEAN off the chart. The
    median + IQR says 'typical error here' without a 20-seed sample to average.
    """
    groups = {}
    for x, e in zip(x_vals, errs):
        groups.setdefault(round(float(x), 6), []).append(float(e))
    xs = np.array(sorted(groups))
    med = np.array([np.median(groups[x]) for x in xs])
    q1  = np.array([np.percentile(groups[x], 25) for x in xs])
    q3  = np.array([np.percentile(groups[x], 75) for x in xs])
    n   = np.array([len(groups[x]) for x in xs])

    ax.fill_between(xs, q1, q3, color=BLUE, alpha=0.15, lw=0)
    ax.plot(xs, med, "-o", color=BLUE, lw=1.6, ms=6,
            markeredgecolor=SURFACE, markeredgewidth=1.2)
    for x, m, c in zip(xs, med, n):                     # honest sample counts
        ax.annotate(f"n={c}", (x, m), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=7, color=MUTED)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)


def plot_error_trends(g_true, k_true, g_pred, k_pred, out_path):
    """(c) marginal error trends. This is the figure that tells you WHERE to spend
    effort: e.g. error blowing up at high Gamma means the crystal-side snapshots
    are structurally saturated (all lattices look alike), which is a data/resolution
    problem, not an optimizer problem."""
    err_g = np.abs(np.log10(np.clip(g_pred, 1e-9, None)) - np.log10(g_true))
    err_k = np.abs(k_pred - k_true)

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    _marginal(ax[0, 0], g_true, err_g, "true $\\Gamma$", "|Δ$\\log_{10}\\Gamma$| [dex]", logx=True)
    ax[0, 0].set_title("$\\Gamma$ error vs $\\Gamma$")
    _marginal(ax[0, 1], k_true, err_g, "true $\\kappa$", "|Δ$\\log_{10}\\Gamma$| [dex]")
    ax[0, 1].set_title("$\\Gamma$ error vs $\\kappa$")
    _marginal(ax[1, 0], g_true, err_k, "true $\\Gamma$", "|Δ$\\kappa$|", logx=True)
    ax[1, 0].set_title("$\\kappa$ error vs $\\Gamma$")
    _marginal(ax[1, 1], k_true, err_k, "true $\\kappa$", "|Δ$\\kappa$|")
    ax[1, 1].set_title("$\\kappa$ error vs $\\kappa$")

    fig.suptitle("Where the error lives (median, IQR band)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_generalization(cells, gammas, kappas, held_out, val_cells, out_path):
    """(d) the generalization map: the CNN run over ALL 100 (Gamma, kappa) cells.

    Why run the model on cells it TRAINED on, when that error is meaningless as a
    score? Because the CONTRAST is the diagnostic. Train cells show what the model
    can do when it has seen the answer; held-out cells show what it does when it
    hasn't. A map that is uniformly dark except at the marked cells means the model
    memorized; a map that is smooth across the boundary means it learned the physics.
    Headline numbers still come from the marked cells ONLY.
    """
    gi = {g: i for i, g in enumerate(gammas)}
    ki = {k: i for i, k in enumerate(kappas)}

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    panels = [("gamma", "|Δ$\\log_{10}\\Gamma$| [dex]", "$\\Gamma$ error"),
              ("kappa", "|Δ$\\kappa$|", "$\\kappa$ error")]

    for ax, (key, cbar_label, title) in zip(axes, panels):
        grid = np.full((len(kappas), len(gammas)), np.nan)
        for (g, k), v in cells.items():
            grid[ki[k], gi[g]] = v[key]

        im = ax.imshow(grid, origin="lower", aspect="auto", cmap=SEQ_BLUE,
                       interpolation="nearest")
        ax.set_xticks(range(len(gammas)))
        ax.set_xticklabels([f"{g:.0f}" if g >= 100 else f"{g:.3g}" for g in gammas],
                           rotation=45, fontsize=8)
        ax.set_yticks(range(len(kappas)))
        ax.set_yticklabels([f"{k:.2f}" for k in kappas], fontsize=8)
        ax.set_xlabel("$\\Gamma$"); ax.set_ylabel("$\\kappa$")
        ax.set_title(title)
        ax.grid(False)

        # mark the split membership of every cell
        for (g, k) in held_out:
            ax.add_patch(plt.Rectangle((gi[g] - 0.5, ki[k] - 0.5), 1, 1,
                                       fill=False, ec="#d6642a", lw=2.4, zorder=4))
        for (g, k) in val_cells:
            ax.add_patch(plt.Rectangle((gi[g] - 0.5, ki[k] - 0.5), 1, 1, fill=False,
                                       ec=INK_2, lw=1.2, ls=(0, (3, 2)), zorder=4))

        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(cbar_label, color=INK_2)
        cb.ax.tick_params(color=MUTED, labelcolor=MUTED)
        cb.outline.set_edgecolor(AXIS)

    fig.suptitle("Generalization across the full phase plane  "
                 "(orange = held-out test cells, dashed = val; everything else was trained on)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_worst_samples(rows, g_true, k_true, g_pred, k_pred, data_dir, out_path, n=WORST_N):
    """(e) the highest-value debugger: LOOK at what the model gets wrong.

    Ranking uses |Δlog10 Gamma| + |Δkappa| so the two targets, which live on
    different scales, contribute comparably (both are ~O(0.1-1) when bad).
    Read these images asking: is the snapshot genuinely ambiguous (two states that
    look identical -> a data/physics limit), or is it clear to the eye and the model
    still missed it (-> a capacity/training limit)? Those two answers send you to
    completely different fixes.
    """
    score = (np.abs(np.log10(np.clip(g_pred, 1e-9, None)) - np.log10(g_true))
             + np.abs(k_pred - k_true))
    order = np.argsort(-score)[:n]

    cols = 4
    rowsn = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rowsn, cols, figsize=(3.1 * cols, 3.4 * rowsn))
    axes = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes, order):
        img = rasterize(load_positions(data_dir, rows[idx]["sample_id"]))
        ax.imshow(img, origin="lower", cmap="magma")
        ax.set_title(f"true  Γ={g_true[idx]:.4g}, κ={k_true[idx]:.2f}\n"
                     f"pred  Γ={g_pred[idx]:.4g}, κ={k_pred[idx]:.2f}",
                     fontsize=8, fontweight="normal", color=INK_2)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for ax in axes[len(order):]:
        ax.axis("off")

    fig.suptitle(f"{len(order)} worst held-out predictions", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_head_to_head(g_true, k_true, cnn, baseline_preds, out_path):
    """(f) CNN vs the classical g(r) methods.

    Left: parity overlay for Gamma - watch the nearest-template baseline snap to a
    discrete set of y-values. That banding IS the story: on a disjoint split it can
    only ever answer with a Gamma it was trained on.
    Right: RMSE bars. Gamma's bar is log10 RMSE (relative error) for the reason in
    all_metrics(); kappa's is linear. Lower is better; if the CNN's bar is not
    clearly under the baselines', the CNN is not yet worth its complexity.
    """
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))

    lo = min(g_true.min(), cnn[0].min()) * 0.7
    hi = max(g_true.max(), cnn[0].max()) * 1.4
    ax[0].plot([lo, hi], [lo, hi], ls=(0, (4, 4)), lw=1, color=MUTED, zorder=2)
    ax[0].scatter(g_true, cnn[0], s=40, color=BLUE, alpha=0.6, label="CNN",
                  edgecolor=SURFACE, linewidth=0.7, zorder=4)
    for i, (label, (bg, _)) in enumerate(baseline_preds.items()):
        ax[0].scatter(g_true, bg, s=26, color=SERIES[i % len(SERIES)], alpha=0.45,
                      label=label, marker="^", zorder=3)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi); ax[0].set_aspect("equal")
    ax[0].set_xlabel("true $\\Gamma$"); ax[0].set_ylabel("predicted $\\Gamma$")
    ax[0].set_title("$\\Gamma$ parity — all methods")
    ax[0].legend(fontsize=8, frameon=False, loc="upper left")

    names = ["CNN"] + list(baseline_preds)
    preds = [cnn] + list(baseline_preds.values())
    rmse_g = [metrics_for(np.log10(g_true), np.log10(np.clip(p[0], 1e-9, None)))["rmse"]
              for p in preds]
    rmse_k = [metrics_for(k_true, p[1])["rmse"] for p in preds]

    x = np.arange(len(names)); w = 0.38
    ax[1].bar(x - w / 2, rmse_g, w, color=BLUE, label="$\\log_{10}\\Gamma$ RMSE [dex]")
    ax[1].bar(x + w / 2, rmse_k, w, color=SERIES[0], label="$\\kappa$ RMSE")
    for xi, (a, b) in enumerate(zip(rmse_g, rmse_k)):
        ax[1].text(xi - w / 2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=8, color=INK_2)
        ax[1].text(xi + w / 2, b, f"{b:.3f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, fontsize=9)
    ax[1].set_ylabel("RMSE (lower is better)")
    ax[1].set_title("Head-to-head error")
    ax[1].legend(fontsize=8, frameon=False)

    fig.suptitle("CNN vs classical g(r) baselines — held-out cells", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_calibration(true_enc, pred_enc, sigma, out_path):
    """Reliability curve for a future uncertainty head. Not called while sigma is
    None. The test: of the samples the model claims to be 68% sure about, are 68%
    actually within 1 sigma? A curve under y=x means the model is overconfident -
    the single most common failure of heteroscedastic regression heads.
    """
    from scipy.special import erfinv

    z = np.abs(pred_enc - true_enc) / np.clip(sigma, 1e-9, None)
    expected = np.linspace(0.01, 0.99, 40)
    # for a Gaussian, the two-sided interval covering p is |z| <= sqrt(2)*erfinv(p)
    thresh = np.sqrt(2) * erfinv(expected)
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot([0, 1], [0, 1], ls=(0, (4, 4)), lw=1, color=MUTED)
    for i, name in enumerate(["$\\log_{10}\\Gamma$", "$\\kappa$"]):
        observed = [np.mean(z[:, i] <= t) for t in thresh]
        ax.plot(expected, observed, "-o", ms=4, color=[BLUE, SERIES[0]][i], label=name)
    ax.set_xlabel("expected coverage"); ax.set_ylabel("observed coverage")
    ax.set_title("Calibration"); ax.legend(frameon=False, fontsize=9)
    ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out_path}")


# =============================================================================
# 4. MAIN
# =============================================================================

if __name__ == "__main__":
    EXP_DIR = g_configs.experiment_dir()          # latest experiment_NNNN
    print(f"writing outputs to {EXP_DIR}\n")

    # --- split (disjoint by cell; ONE argument - see c_dataset.split) ----------
    rows = read_manifest(g_configs.MANIFEST)
    train_rows, val_rows, test_rows = split(rows)
    eval_rows = test_rows if len(test_rows) > 0 else val_rows
    split_name = "test" if len(test_rows) > 0 else "val"

    cell = lambda r: (round(float(r["gamma"]), 6), round(float(r["kappa"]), 6))
    train_cells = {cell(r) for r in train_rows}
    val_cells   = {cell(r) for r in val_rows}
    test_cells  = {cell(r) for r in eval_rows}
    print(f"split: {len(train_cells)} train / {len(val_cells)} val / {len(test_cells)} test cells")
    print(f"evaluating on {len(eval_rows)} samples ({split_name} split)\n")

    # --- model ----------------------------------------------------------------
    model = CNN().to(g_configs.DEVICE)
    model.load_state_dict(torch.load(g_configs.CKPT_PATH, map_location=g_configs.DEVICE))

    eval_ds = dataset(eval_rows, g_configs.DATA_DIR, augment=False)
    eval_loader = DataLoader(eval_ds, batch_size=g_configs.BATCH_SIZE, shuffle=False)

    preds, trues, sigmas = run_inference(model, eval_loader, g_configs.DEVICE)
    g_pred, k_pred = to_physical(preds)
    g_true, k_true = to_physical(trues)
    cnn_seconds = time_inference(model, eval_loader, g_configs.DEVICE)

    stats = all_metrics(g_true, k_true, g_pred, k_pred)
    print("=== CNN on held-out cells (physical units) ===")
    for name, m in stats.items():
        print("  " + fmt_metrics(name, m))

    # --- classical baselines, fitted on TRAIN ONLY ----------------------------
    print("\n=== baselines (fitted on train rows only) ===")
    baselines = build_baselines(train_rows, g_configs.DATA_DIR)

    baseline_preds, baseline_stats, baseline_seconds = {}, {}, {}
    for b in baselines:
        t0 = time.perf_counter()
        bg, bk = [], []
        for row in eval_rows:
            pg, pk = b.predict(load_positions(g_configs.DATA_DIR, row["sample_id"]))
            bg.append(pg); bk.append(pk)
        baseline_seconds[b.label] = (time.perf_counter() - t0) / len(eval_rows)
        baseline_preds[b.label] = (np.array(bg, float), np.array(bk, float))
        baseline_stats[b.label] = all_metrics(g_true, k_true, *baseline_preds[b.label])
        m = baseline_stats[b.label]
        print(f"  {b.label:24s} log10Γ RMSE = {m['log10_gamma']['rmse']:.4f}"
              f"   κ RMSE = {m['kappa']['rmse']:.4f}")

    # --- (d) CNN over ALL 100 cells ------------------------------------------
    print("\nrunning the CNN over all 100 cells for the generalization map ...")
    all_ds = dataset(rows, g_configs.DATA_DIR, augment=False)
    all_loader = DataLoader(all_ds, batch_size=g_configs.BATCH_SIZE, shuffle=False)
    all_preds, all_trues, _ = run_inference(model, all_loader, g_configs.DEVICE)
    ag_pred, ak_pred = to_physical(all_preds)
    ag_true, ak_true = to_physical(all_trues)

    agg = np.median if CELL_STAT == "median" else np.mean
    per_cell = {}
    for row, gp, kp in zip(rows, ag_pred, ak_pred):
        per_cell.setdefault(cell(row), {"gamma": [], "kappa": []})
        per_cell[cell(row)]["gamma"].append(
            abs(np.log10(max(gp, 1e-9)) - np.log10(row["gamma"])))
        per_cell[cell(row)]["kappa"].append(abs(kp - row["kappa"]))
    cells = {c: {"gamma": float(agg(v["gamma"])), "kappa": float(agg(v["kappa"]))}
             for c, v in per_cell.items()}
    gammas = sorted({c[0] for c in cells})
    kappas = sorted({c[1] for c in cells})

    # --- figures --------------------------------------------------------------
    print()
    plot_pred_vs_true(g_true, g_pred, k_true, k_pred, stats,
                      os.path.join(EXP_DIR, "pred_vs_true.png"))
    plot_residuals(g_true, g_pred, k_true, k_pred,
                   os.path.join(EXP_DIR, "residuals.png"))
    plot_error_trends(g_true, k_true, g_pred, k_pred,
                      os.path.join(EXP_DIR, "error_trends.png"))
    plot_generalization(cells, gammas, kappas, test_cells, val_cells,
                        os.path.join(EXP_DIR, "generalization.png"))
    plot_worst_samples(eval_rows, g_true, k_true, g_pred, k_pred, g_configs.DATA_DIR,
                       os.path.join(EXP_DIR, "worst_samples.png"))
    plot_head_to_head(g_true, k_true, (g_pred, k_pred), baseline_preds,
                      os.path.join(EXP_DIR, "cnn_vs_baseline.png"))
    if sigmas is not None:
        plot_calibration(trues, preds, sigmas, os.path.join(EXP_DIR, "calibration.png"))

    # --- metrics.txt ----------------------------------------------------------
    train_only = [c for c in cells if c in train_cells]
    held_only  = [c for c in cells if c in test_cells]
    metrics_path = os.path.join(EXP_DIR, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(f"experiment: {os.path.basename(EXP_DIR)}\n")
        f.write(f"date: {time.strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"checkpoint: {g_configs.CKPT_PATH}\n")
        f.write(f"split: DISJOINT by (gamma, kappa) cell — "
                f"{len(train_cells)} train / {len(val_cells)} val / {len(test_cells)} test cells\n")
        f.write(f"headline split: {split_name} ({len(eval_rows)} samples, "
                f"{len(test_cells)} unseen cells)\n\n")

        f.write("=== CNN — HELD-OUT CELLS (the honest number) ===\n")
        for name, m in stats.items():
            f.write(fmt_metrics(name, m) + "\n")

        f.write("\n=== baselines — same held-out cells, fitted on train only ===\n")
        for label, m in baseline_stats.items():
            f.write(f"[{label}]\n")
            for name, mm in m.items():
                f.write("  " + fmt_metrics(name, mm) + "\n")

        f.write("\n=== memorization check (median |Δlog10 Γ| per cell) ===\n")
        f.write(f"  trained-on cells : {np.median([cells[c]['gamma'] for c in train_only]):.4f} dex\n")
        if held_only:
            f.write(f"  held-out cells   : {np.median([cells[c]['gamma'] for c in held_only]):.4f} dex\n")
        f.write("  (a large gap = memorization; a small gap = the model learned the physics)\n")

        f.write("\n=== per-sample inference time ===\n")
        f.write(f"  CNN ({g_configs.DEVICE}, batch {g_configs.BATCH_SIZE}) : "
                f"{1000 * cnn_seconds:.2f} ms\n")
        for label, s in baseline_seconds.items():
            f.write(f"  {label:24s} : {1000 * s:.2f} ms\n")
    print(f"wrote {metrics_path}")

    # --- predictions.csv ------------------------------------------------------
    csv_path = os.path.join(EXP_DIR, "predictions.csv")
    with open(csv_path, "w") as f:
        header = ["sample_id", "true_gamma", "true_kappa", "cnn_gamma", "cnn_kappa"]
        for b in baselines:
            header += [f"{b.name}_gamma", f"{b.name}_kappa"]
        f.write(",".join(header) + "\n")

        for i, row in enumerate(eval_rows):
            line = [str(row["sample_id"]), f"{g_true[i]:.6g}", f"{k_true[i]:.6g}",
                    f"{g_pred[i]:.6g}", f"{k_pred[i]:.6g}"]
            for b in baselines:
                bg, bk = baseline_preds[b.label]
                line += [f"{bg[i]:.6g}", f"{bk[i]:.6g}"]
            f.write(",".join(line) + "\n")

        # footer: '#' so pandas reads it with comment='#'
        f.write(f"# split: {split_name}, {len(eval_rows)} samples over {len(test_cells)} unseen cells\n")
        f.write(f"# RMSE log10(gamma): CNN = {stats['log10_gamma']['rmse']:.4f}"
                + "".join(f", {b.name} = {baseline_stats[b.label]['log10_gamma']['rmse']:.4f}"
                          for b in baselines) + "\n")
        f.write(f"# RMSE kappa:        CNN = {stats['kappa']['rmse']:.4f}"
                + "".join(f", {b.name} = {baseline_stats[b.label]['kappa']['rmse']:.4f}"
                          for b in baselines) + "\n")
        f.write(f"# per-sample time:   CNN = {1000 * cnn_seconds:.2f} ms"
                + "".join(f", {b.name} = {1000 * baseline_seconds[b.label]:.2f} ms"
                          for b in baselines) + "\n")
    print(f"wrote {csv_path}\n")
    print("done.")
