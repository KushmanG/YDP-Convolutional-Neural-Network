'''
HYPERPARAMETER SEARCH with Optuna (instead of trial and error)

What it does:
1. Optuna picks a setting (learning rate, weight decay, batch size, dropout, kernel size, channels, blob sigma)
2. It trains the CNN with that setting by running e_train.py on fold 0 --> the exact same training code as the final runs
3. While training, it reads the validation loss every epoch. Clearly bad settings get stopped early ("pruned")
   by Hyperband, so the time goes to the promising ones
4. After each trial, Optuna's TPE sampler uses all the results so far to pick the next setting
   (it learns which regions are good, so it needs far fewer runs than a full grid)
5. Best setting --> Tuning/<model>/best_config.json, + the exact command to train the 5 final folds with it

Rules (so it doesn't cheat):
- Only fold 0's TRAIN and VAL are used. Fold 0's TEST cells are never touched
- Honest leftover, write it in the paper: the cells used for tuning are the TEST cells of folds 1-4,
  so those folds' scores can be very slightly optimistic. The fully clean fix (tuning inside every fold) costs 5x the time
- Score = best validation loss (Smooth L1), the same number e_train.py uses to pick its checkpoint

Same file in CNN/ (tunes the joint model) and G-CNN/ (tunes the Gamma only model), it tells from its folder name.
Everything is saved to Tuning/<model>/study.db --> if the Mac sleeps or you stop it, rerun the same command and it continues.

Run (needs: pip install optuna):
    python3 l_tune.py --data-dir data_1frames_256particles_60.0s_sampling_time20x10x10 --trials 40
'''

import os
import re
import sys
import json
import time
import argparse
import subprocess
from collections import deque

import optuna

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "CNN_joint" if os.path.basename(HERE) == "CNN" else "CNN_gamma_only"
TUNE_DIR = os.path.join(HERE, "Tuning", MODEL)

# The search space. Every setting not listed here stays at e_train.py's default
SEARCH_SPACE = {
    "learning-rate": "1e-4 to 3e-3 (log scale)",
    "weight-decay":  "1e-6 to 1e-2 (log scale)",
    "batch-size":    "16 or 32",
    "dropout":       "0.0 to 0.5",
    "kernel-size":   "3 or 5",
    "base-channels": "16, 32 or 48 (doubled every block)",
    "blob-sigma":    "0.5 to 2.0 pixels",
}

def suggest(trial):
    return {
        "learning-rate": trial.suggest_float("learning-rate", 1e-4, 3e-3, log = True),
        "weight-decay":  trial.suggest_float("weight-decay", 1e-6, 1e-2, log = True),
        "batch-size":    trial.suggest_categorical("batch-size", [16, 32]),
        "dropout":       trial.suggest_float("dropout", 0.0, 0.5),
        "kernel-size":   trial.suggest_categorical("kernel-size", [3, 5]),
        "base-channels": trial.suggest_categorical("base-channels", [16, 32, 48]),
        "blob-sigma":    trial.suggest_float("blob-sigma", 0.5, 2.0),
    }

def parse_args():
    p = argparse.ArgumentParser(description = f"Optuna hyperparameter search for {MODEL}")
    p.add_argument("--data-dir", type = str, required = True, help = "Same dataset as the final runs")
    p.add_argument("--trials", type = int, default = 40, help = "Total trials (finished ones count, so a rerun continues), default 40")
    p.add_argument("--epochs", type = int, default = 150, help = "Max epochs per trial, default 150")
    p.add_argument("--patience", type = int, default = 25, help = "Early stopping inside each trial, default 25")
    p.add_argument("--fold", type = int, default = 0, help = "Fold used for tuning, default 0")
    p.add_argument("--seed", type = int, default = 0, help = "Training seed for every trial, default 0")
    return p.parse_args()


def objective(trial, args):
    params = suggest(trial)
    cmd = [sys.executable, "e_train.py", "--data-dir", args.data_dir, "--fold", str(args.fold),
           "--epochs", str(args.epochs), "--patience", str(args.patience), "--seed", str(args.seed),
           "--experiments-dir", os.path.join(TUNE_DIR, "trials"), "--ckpt-tag", "_tune"]
    for name, value in params.items():
        cmd += [f"--{name}", str(value)]

    # Run e_train.py and read its output line by line while it trains
    proc = subprocess.Popen(cmd, cwd = HERE, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, bufsize = 1)
    last_lines = deque(maxlen = 15)          # kept to show the error if a trial crashes
    best, epoch = float("inf"), 0
    for line in proc.stdout:
        last_lines.append(line.rstrip())
        if line.startswith("Logging this run to"):
            trial.set_user_attr("experiment", os.path.basename(line.split("to", 1)[1].strip()))
        m = re.match(r"EPOCH: \[(\d+)/", line)
        if m:
            epoch = int(m.group(1))
        m = re.match(r"VALIDATION LOSS: ([0-9.eE+-]+)", line)
        if m:
            best = min(best, float(m.group(1)))
            trial.report(best, epoch)             # best-so-far, cz the raw val loss jumps around a lot
            if trial.should_prune():
                proc.kill()
                proc.wait()
                raise optuna.TrialPruned()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"e_train.py crashed in trial {trial.number}:\n" + "\n".join(last_lines))
    return best


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(TUNE_DIR, exist_ok = True)

    study = optuna.create_study(
        study_name = MODEL,
        storage = f"sqlite:///{os.path.join(TUNE_DIR, 'study.db')}",
        load_if_exists = True,                                            # rerun = continue where it stopped
        direction = "minimize",
        sampler = optuna.samplers.TPESampler(seed = 42),
        pruner = optuna.pruners.HyperbandPruner(min_resource = min(10, args.epochs), max_resource = args.epochs, reduction_factor = 3),
    )
    done = len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)])
    print(f"{MODEL}: {done} trials already done, running {max(0, args.trials - done)} more")

    t0 = time.perf_counter()
    if args.trials > done:
        study.optimize(lambda trial: objective(trial, args), n_trials = args.trials - done, catch = (RuntimeError,))

    # Save the result
    trials = study.trials
    complete = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    # h_eval.py MUST get the same settings: it rebuilds the model (channels, kernel) and the images (blob sigma) from them,
    # otherwise the saved checkpoint doesn't fit the model it builds
    best_flags = " ".join(f"--{k} {v}" for k, v in best.params.items())
    final_cmd = ("for f in 0 1 2 3 4; do python3 e_train.py --data-dir " + args.data_dir + " --fold $f --epochs 300 --patience 40 "
                 + best_flags + " && python3 h_eval.py --data-dir " + args.data_dir + " --fold $f " + best_flags + "; done")
    result = {
        "model": MODEL, "best_val_loss": best.value, "best_params": best.params, "best_trial": best.number,
        "best_trial_experiment": best.user_attrs.get("experiment"),
        "trials_total": len(trials), "trials_complete": len(complete),
        "trials_pruned": len([t for t in trials if t.state == optuna.trial.TrialState.PRUNED]),
        "trials_failed": len([t for t in trials if t.state == optuna.trial.TrialState.FAIL]),
        "search_space": SEARCH_SPACE, "tuned_on": f"fold {args.fold} train + val only, test untouched",
        "per_trial": f"max {args.epochs} epochs, early stopping patience {args.patience}, seed {args.seed}",
        "method": "Optuna TPE sampler (seed 42) + Hyperband pruning (min 10 epochs, factor 3)",
        "final_command": final_cmd,
    }
    with open(os.path.join(TUNE_DIR, "best_config.json"), "w") as f:
        json.dump(result, f, indent = 1)

    with open(os.path.join(TUNE_DIR, "trials.csv"), "w") as f:
        f.write("trial,state,best_val_loss,epochs_run," + ",".join(SEARCH_SPACE) + ",experiment\n")
        for t in trials:
            epochs_run = max(t.intermediate_values) if t.intermediate_values else 0
            value = "" if t.value is None else f"{t.value:.5f}"
            f.write(f"{t.number},{t.state.name},{value},{epochs_run}," + ",".join(str(t.params.get(k, "")) for k in SEARCH_SPACE)
                    + f",{t.user_attrs.get('experiment', '')}\n")

    print("\n=============================== Tuning done ===============================")
    print(f"{len(trials)} trials: {result['trials_complete']} finished, {result['trials_pruned']} stopped early, {result['trials_failed']} failed")
    print(f"Best val loss {best.value:.4f} (trial {best.number}), settings:")
    for k, v in best.params.items():
        print(f"   --{k} {v}")
    print(f"\nTrain the 5 final folds with:\n{final_cmd}")
    print(f"\nSaved to {TUNE_DIR}  ({time.perf_counter() - t0:.0f} s this session)")
    print("===========================================================================")


# Program Completed
