from f_eval_comp import *
from g_eval_plots import *
from b_rasterize import load_sample, rasterize

'''
BENCHMARK OUTPUT (read by CNN/k_compare.py)
1. save_benchmark(): every test prediction in ONE shared format, so the CNNs and the g(r) methods get compared
   sample by sample:   fold, sample_id, gamma, kappa, target, method, true, pred, experiment
   A joint model gives log10 Gamma and kappa, so log10 Gamma* = log10 Gamma + log10 f(kappa) is built from those two
2. time_end_to_end(): speed from raw positions --> rasterize --> CNN --> prediction, one snapshot at a time,
   on CPU with 1 thread (same footing as the g(r) methods). Median over the snapshots after 10 warm-up ones
'''
BENCHMARK_METHOD = "CNN_gamma_only"

def f_kappa(kappa):
    return (1 + kappa + kappa*kappa/2) * np.exp(-kappa)

def save_benchmark(model, eval_loader, eval_rows, device):
    preds, _, _ = run_inference(model, eval_loader, device)
    if len(preds) != len(eval_rows):
        raise SystemExit("Prediction count doesn't match the test rows, benchmark file NOT saved")

    joint = preds.shape[1] >= 2      # joint model = [log10 Gamma, kappa], gamma only model = [log10 Gamma]
    experiment = os.path.basename(i_configs.experiment_dir(new = False))
    lines = []
    for r, p in zip(eval_rows, preds):
        g, k = r["gamma"], r["kappa"]
        common = [i_configs.FOLD, r["sample_id"], g, k]
        lines.append(common + ["log10_Gamma", BENCHMARK_METHOD, np.log10(g), float(p[0]), experiment])
        if joint:
            lines.append(common + ["kappa", BENCHMARK_METHOD, k, float(p[1]), experiment])
            lines.append(common + ["log10_Gamma_star", BENCHMARK_METHOD, np.log10(g * f_kappa(k)), float(p[0] + np.log10(f_kappa(p[1]))), experiment])

    out_dir = os.path.join(i_configs.HERE, "Predictions", BENCHMARK_METHOD)
    os.makedirs(out_dir, exist_ok = True)
    path = os.path.join(out_dir, f"fold{i_configs.FOLD}.csv")
    with open(path, "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "sample_id", "gamma", "kappa", "target", "method", "true", "pred", "experiment"])
        writer.writerows(lines)
    print(f"Wrote benchmark predictions to {path}")


def time_end_to_end(model, eval_rows, n = 210):
    import json, platform
    snapshots = [load_sample(os.path.join(i_configs.DATA_DIR, f"sample_{r['sample_id']:04d}"))[-1] for r in eval_rows[:n]]

    torch.set_num_threads(1)
    model = model.cpu().eval()
    times = []
    with torch.no_grad():
        for i, positions in enumerate(snapshots):
            t0 = time.perf_counter()
            img = torch.from_numpy(np.ascontiguousarray(rasterize(positions))).unsqueeze(0).unsqueeze(0)
            model(img).numpy()
            if i >= 10:          # first 10 = warm-up
                times.append(time.perf_counter() - t0)

    out = {"method": BENCHMARK_METHOD, "fold": i_configs.FOLD, "ms_per_snapshot": 1000 * float(np.median(times)),
           "n_timed": len(times), "how": "raw positions -> rasterize -> CNN -> prediction, batch 1, CPU, 1 thread",
           "machine": platform.platform(), "processor": platform.processor()}
    path = os.path.join(i_configs.HERE, "Predictions", BENCHMARK_METHOD, f"timing_fold{i_configs.FOLD}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent = 1)
    print(f"Speed: {out['ms_per_snapshot']:.3f} ms per snapshot --> {path}")


if __name__ == "__main__":
    device = i_configs.DEVICE

    rows = read_manifest(i_configs.MANIFEST)
    train_rows, val_rows, test_rows = split_for_run(rows, i_configs.PHASE, i_configs.FOLD, i_configs.K_FOLDS)

    eval_rows = test_rows if len(test_rows) > 0 else val_rows
    eval_ds = dataset(eval_rows, i_configs.DATA_DIR, augment = False)
    eval_loader = DataLoader(eval_ds, batch_size=i_configs.BATCH_SIZE, shuffle=False)

    model = CNN().to(i_configs.DEVICE)
    model.load_state_dict(torch.load(i_configs.CKPT_PATH, map_location = device))

    metrics = get_important_metrics(model, eval_loader, device)
    
    metrics_path = os.path.join(i_configs.experiment_dir(new=False), "Metrics.txt")
    pred_vs_true_path = os.path.join(i_configs.experiment_dir(new=False), "Predictions_vs_True.png")
    predictions_csv_path = os.path.join(i_configs.experiment_dir(new=False), "Predictions_vs_True.csv")

    # Write the metrics to a text file in the experiment directory
    write_metrics(metrics, metrics_path, model, eval_loader, device)
    plot_pred_vs_true(metrics, pred_vs_true_path, model, eval_loader, device)
    write_csv(metrics, model, eval_loader, device, predictions_csv_path, eval_rows)

    # Benchmark files for CNN/k_compare.py
    save_benchmark(model, eval_loader, eval_rows, device)
    time_end_to_end(model, eval_rows)
