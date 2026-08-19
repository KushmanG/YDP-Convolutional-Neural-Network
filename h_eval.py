from f_eval_comp import *
from g_eval_plots import *

if __name__ == "__main__":
    device = i_configs.DEVICE

    rows = read_manifest(i_configs.MANIFEST)
    train_rows, val_rows, test_rows = split(rows)

    eval_rows = test_rows if len(test_rows) > 0 else val_rows
    eval_ds = dataset(eval_rows, i_configs.DATA_DIR, augment = False)
    eval_loader = DataLoader(eval_ds, batch_size=i_configs.BATCH_SIZE, shuffle=False)

    model = CNN().to(i_configs.DEVICE)
    model.load_state_dict(torch.load(i_configs.CKPT_PATH, map_location = device))
    
    metrics_path = os.path.join(i_configs.experiment_dir(new=False), "Metrics.txt")
    pred_vs_true_path = os.path.join(i_configs.experiment_dir(new=False), "Predictions_vs_True.png")

    # Write the metrics to a text file in the experiment directory
    write_metrics(metrics_path, model, eval_loader, device)
    plot_pred_vs_true(pred_vs_true_path, model, eval_loader, device)
    write_csv(os.path.join(i_configs.experiment_dir(new=False), "Predictions_vs_True.csv"), eval_rows)
