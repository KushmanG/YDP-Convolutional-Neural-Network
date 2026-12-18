from a_imports import *
from f_eval_comp import *

# For metrics.txt

def compute_r2(y_true, y_pred):
    """
    Compute the R-squared value for the given true and predicted values.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

def compute_correlation(y_true, y_pred):
    correlation_matrix = np.corrcoef(y_true, y_pred)
    r = correlation_matrix[0,1]
    return r**2

def get_important_metrics(model, eval_loader, device):
    AVERAGE_INFERENCE_TIME_PER_SAMPLE = time_inference(model, eval_loader, device)

    # Get the predictions and true values using the run_inference function
    predictions, true_values, _ = run_inference(model, eval_loader, device)

    decoded_predictions = np.array([decode(row) for row in predictions])
    g_predictions = decoded_predictions[:, 0]
    k_predictions = decoded_predictions[:, 1]
    log_g_predictions = predictions[:, 0]

    decoded_true_values = np.array([decode(row) for row in true_values])
    g_true_values = decoded_true_values[:, 0]
    k_true_values = decoded_true_values[:, 1]
    log_g_true_values = true_values[:, 0]

    g_error = g_predictions - g_true_values
    k_error = k_predictions - k_true_values
    log_g_error = log_g_predictions - log_g_true_values

    g_mae = float(np.mean(np.abs(g_error)))
    k_mae = float(np.mean(np.abs(k_error)))
    log_g_mae = float(np.mean(np.abs(log_g_error)))

    g_rmse = float(np.sqrt(np.mean(g_error ** 2)))
    k_rmse = float(np.sqrt(np.mean(k_error ** 2)))
    log_g_rmse = float(np.sqrt(np.mean(log_g_error ** 2)))

    g_r2 = float(compute_r2(g_true_values, g_predictions))
    k_r2 = float(compute_r2(k_true_values, k_predictions))
    log_g_r2 = float(compute_r2(log_g_true_values, log_g_predictions))

    g_correlation = float(compute_correlation(g_true_values, g_predictions))
    k_correlation = float(compute_correlation(k_true_values, k_predictions))
    log_g_correlation = float(compute_correlation(log_g_true_values, log_g_predictions))

    return {
        "g_true": g_true_values,
        "g_pred": g_predictions,
        "k_true": k_true_values,
        "k_pred": k_predictions,
        "log_g_true": log_g_true_values,
        "log_g_pred": log_g_predictions,
        "g_mae": g_mae,
        "k_mae": k_mae,
        "log_g_mae": log_g_mae,
        "g_rmse": g_rmse,
        "k_rmse": k_rmse,
        "log_g_rmse": log_g_rmse,
        "g_r2": g_r2,
        "k_r2": k_r2,
        "log_g_r2": log_g_r2,
        "g_corr": g_correlation,
        "k_corr": k_correlation,
        "log_g_corr": log_g_correlation,
        "time_per_sample": AVERAGE_INFERENCE_TIME_PER_SAMPLE

    }

def write_metrics(metrics, metrics_path, model, eval_loader, device):
    # Segregrating the data points that ONLY showed up in train OR in val/test based of len(test_rows) for better diagnostics
    rows = read_manifest(i_configs.MANIFEST)
    train_rows, val_rows, test_rows = split_for_run(rows, i_configs.PHASE, i_configs.FOLD, i_configs.K_FOLDS)
    eval_rows = test_rows if len(test_rows) > 0 else val_rows   

    cell = lambda r: (round(float(r["gamma"]), 6), round(float(r["kappa"]), 6))
    train_cells = {cell(r) for r in train_rows}
    val_cells   = {cell(r) for r in val_rows}
    test_cells  = {cell(r) for r in eval_rows}

    cells = train_cells | val_cells | test_cells
    train_only = [c for c in cells if c in train_cells and c not in val_cells and c not in test_cells]
    held_out = [c for c in cells if c in test_cells]

    # Calculate Δ(log10 Γ) for held out cells and train only cells
    held_out_log_g_error = metrics["log_g_pred"] - metrics["log_g_true"]

    train_only_rows = [r for r in train_rows if cell(r) in train_only]
    train_only_ds = dataset(train_only_rows, i_configs.DATA_DIR, augment=False)
    train_only_loader = DataLoader(train_only_ds, batch_size=i_configs.BATCH_SIZE, shuffle=False)

    train_preds, train_trues, _ = run_inference(model, train_only_loader, device)
    train_log_g_error = train_preds[:, 0] - train_trues[:, 0] 

    train_median_error = np.median(np.abs(train_log_g_error))
    held_out_median_error = np.median(np.abs(held_out_log_g_error))

    with open(metrics_path, "w") as f:
        f.write("Experiment: {}\n".format(os.path.basename(metrics_path).replace("Metrics.txt", "")))
        f.write("\nDate: {}\n\n".format(time.strftime('%Y-%m-%d %H:%M')))
        f.write("\n =============================== CNN Metrics =============================== \n")
        f.write("Gamma:       Mean Average Error = {:.6f}, Root Mean Square Error = {:.6f}, Coefficient of Determination = {:.6f}, Squared Correlation = {:.6f}, |R2 - r2| = {:6f}\n".format(metrics["g_mae"], metrics["g_rmse"], metrics["g_r2"], metrics["g_corr"], np.abs(metrics["g_r2"] - metrics["g_corr"])))
        f.write("Kappa:       Mean Average Error = {:.6f}, Root Mean Square Error = {:.6f}, Coefficient of Determination = {:.6f}, Squared Correlation = {:.6f}, |R2 - r2| = {:6f}\n".format(metrics["k_mae"], metrics["k_rmse"], metrics["k_r2"], metrics["k_corr"], np.abs(metrics["k_r2"] - metrics["k_corr"])))
        f.write("Log(Gamma):  Mean Average Error = {:.6f}, Root Mean Square Error = {:.6f}, Coefficient of Determination = {:.6f}, Squared Correlation = {:.6f}, |R2 - r2| = {:6f}\n".format(metrics["log_g_mae"], metrics["log_g_rmse"], metrics["log_g_r2"], metrics["log_g_corr"], np.abs(metrics["log_g_r2"] - metrics["log_g_corr"])))
        f.write("============================================================================== \n")
        f.write(f" Per Sample Inference Time: {metrics['time_per_sample']:.6f} seconds\n")
        f.write("\n============================ Memorization Check (Median |Δ(log10 Γ)| per cell) ============================\n")
        f.write(f"  Trained on cells  :  {train_median_error:.4f} decades\n")
        if held_out:
            f.write(f"  Held out cells    : {held_out_median_error:.4f} decades\n")
        f.write("  Trained on cells are the Gamma-Kappa-Seed sets the model was trained on during Train Phase too\n Held out cells are those data points which are totally new to the model and were not seen during training or validation\n If there is memorizaton, the model will perform well on trained cells but poorly on held out cells\n")
        f.write("If the gap between the median errors for trained and held out cells is large, it indicates that the model has memorized the training data and is not generalizing well to unseen data\n")
        f.write("=============================================================================================================\n")

    print("Wrote Metrics.txt to {}".format(metrics_path))

def write_csv(metrics, model, eval_loader, device, out_path, eval_rows):
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "g_true", "k_true", "log_g_true", "g_pred", "k_pred", "log_g_pred"])

        for i, rows in enumerate(eval_rows):
            sample_id = rows["sample_id"]
            g_true = metrics["g_true"][i]
            k_true = metrics["k_true"][i]
            log_g_true = metrics["log_g_true"][i]
            g_pred = metrics["g_pred"][i]
            k_pred = metrics["k_pred"][i]
            log_g_pred = metrics["log_g_pred"][i]
            writer.writerow([sample_id, g_true, k_true, log_g_true, g_pred, k_pred, log_g_pred])

    print(f"Wrote Predictions.csv to {out_path}")

# Data Graphics
def parity_panel(ax, true, predicted, mae, rmse, r2, name, log=False):
    if log:
        ax.set_xscale("log"); ax.set_yscale("log")
        lo = min(true.min(), predicted.min()) * 0.7
        hi = max(true.max(), predicted.max()) * 1.4
    else:
        lo = min(true.min(), predicted.min())
        hi = max(true.max(), predicted.max())
        pad = max(0.15 * (hi - lo), 0.25)   # floor keeps degenerate ranges visible
        lo, hi = lo - pad, hi + pad

    ax.plot([lo, hi], [lo, hi], ls = (0, (4, 4)), lw = 1, color = "#898781", zorder = 2)
    ax.scatter(true, predicted, s = 46, color = "#2a78d6", alpha = 0.55, edgecolor = "#fcfcfb", linewidth = 0.8, zorder = 3)

    # equal limits + equal aspect -> the identity line is truly 45 degrees
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal")

    ax.text(0.05, 0.95, f"MAE {mae:.3g}\nRMSE {rmse:.3g}\nR² {r2:.3f}",transform = ax.transAxes, ha = "left", 
            va = "top", fontsize = 9, color = "#52514e", linespacing = 1.5, 
            bbox = dict(boxstyle = "round,pad=0.4", fc = "#fcfcfb", ec = "#e1e0d9", lw = 0.8, alpha = 0.9))

    ax.set_xlabel(f"True {name}")
    ax.set_ylabel(f"Predicted {name}")

def plot_pred_vs_true(metrics, out_path, model, eval_loader, device):
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))

    parity_panel(ax[0], metrics["g_true"], metrics["g_pred"], metrics["g_mae"], metrics["g_rmse"], metrics["g_r2"], "$\\Gamma$", log = True)
    ax[0].set_title("Coupling Parameter $\\Gamma$")

    parity_panel(ax[1], metrics["k_true"], metrics["k_pred"], metrics["k_mae"], metrics["k_rmse"], metrics["k_r2"], "$\\kappa$", log = False)
    ax[1].set_title("Screening Parameter $\\kappa$")

    fig.suptitle("Predicted vs True Values", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")

    plt.close(fig)
    print(f"Wrote Predictions_vs_True.png to {out_path}")


