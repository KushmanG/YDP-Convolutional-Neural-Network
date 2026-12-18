from g_eval_plots import *
from f_eval_comp import *

def plot_y_vs_x(points, path):
    x = [p[1] for p in points]
    y = [p[0] for p in points]

    plt.figure()
    plt.plot(x, y)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

device = i_configs.DEVICE

rows = read_manifest(i_configs.MANIFEST)
train_rows, val_rows, test_rows = split_for_run(rows, i_configs.PHASE, i_configs.FOLD, i_configs.K_FOLDS)

eval_rows = test_rows if len(test_rows) > 0 else val_rows
eval_ds = dataset(eval_rows, i_configs.DATA_DIR, augment = False)
eval_loader = DataLoader(eval_ds, batch_size=i_configs.BATCH_SIZE, shuffle=False)

model = CNN().to(i_configs.DEVICE)
model.load_state_dict(torch.load(i_configs.CKPT_PATH, map_location = device))

metrics = get_important_metrics(model, eval_loader, device)

g_true = metrics["g_true"]
g_pred = metrics["g_pred"]
log_g_true = metrics["log_g_true"]
log_g_pred = metrics["log_g_pred"]

order = sorted(range(len(g_true)), key=lambda i: g_true[i])

g_true     = [g_true[i]     for i in order]
g_pred     = [g_pred[i]     for i in order]
log_g_true = [log_g_true[i] for i in order]
log_g_pred = [log_g_pred[i] for i in order]

gamma_r2 = []
log_gamma_r2 = []

for n in range(2, len(g_true)+1):
    g_true_n = g_true[0:n]
    g_pred_n = g_pred[0:n]

    log_g_true_n = log_g_true[0:n]
    log_g_pred_n = log_g_pred[0:n]

    g_r2 = compute_r2(g_true_n, g_pred_n)
    log_g_r2 = compute_r2(log_g_true_n, log_g_pred_n)

    gamma_r2.append([g_r2, n])
    log_gamma_r2.append([log_g_r2, n])

g_r2_path = os.path.join(i_configs.experiment_dir(new=False), "Gamma_R2_vs_n.png")
log_g_r2_path = os.path.join(i_configs.experiment_dir(new=False), "Log_Gamma_R2_vs_n.png")


plot_y_vs_x(gamma_r2, g_r2_path)
plot_y_vs_x(log_gamma_r2, log_g_r2_path)

