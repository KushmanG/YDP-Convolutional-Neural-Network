# YDP-CNN: Γ and κ of 2D Yukawa liquids from a single snapshot
 
Code for the paper *Inferring Coupling and Screening Parameters of Two-Dimensional Yukawa Liquids from Single Snapshots using Convolutional Neural Networks and Radial Distribution Functions* (K. Goyal, 2026, arXiv link: TBD).
 
A CNN reads one image of a 2D dusty plasma and predicts the coupling parameter Γ and the screening parameter κ. It is compared against five methods that use the radial distribution function g(r) of the same snapshot. The physics, the methods and the results are explained in the paper. This README only says what each file does and how to run it.
 
The snapshots come from the companion simulator, [Yukawa-Dusty-Plasma-Molecular-Dynamics-Engine](https://github.com/KushmanG/Yukawa-Dusty-Plasma-Molecular-Dynamics-Engine). The exact dataset used in the paper is in [YDP-Datasets](https://github.com/KushmanG/YDP-Datasets) (link: TBD).
 
---
 
## What is in here
 
### Code (run in this order)
 
| File | What it does |
|---|---|
| `a_imports.py` | One place for every import. Every other file starts with `from a_imports import *` |
| `b_rasterize.py` | Turns particle positions into a 2D image (histogram on a grid, periodic Gaussian blur, rescaled to unit mean). Run it directly to see what the CNN eats |
| `c_dataset.py` | Reads `manifest.csv`, encodes the targets as (log₁₀Γ, κ), and holds the PyTorch dataset with the box-symmetry augmentation (90° rotations, reflections, periodic shifts) |
| `d_model.py` | The CNN. Three blocks of conv → batch norm → ReLU → max pool, then global average pooling, dropout and two linear layers. Circular padding so the network sees the box as periodic |
| `e_train.py` | Trains one fold. Smooth L1 loss, AdamW, cosine learning rate schedule, keeps the weights with the lowest validation loss |
| `f_eval_comp.py` | Runs the trained model on a data loader and times it |
| `g_eval_plots.py` | Metrics (MAE, RMSE, R²), the memorization check, predicted vs true plots and the per-sample CSV |
| `h_eval.py` | Evaluates one trained fold on its test set and writes the shared prediction file used by `k_compare.py`, plus the speed test |
| `i_configs.py` | Every setting in one place. Command line flags plus the constants built from them |
| `j_folds.py` | The data split. Liquids only (Γ < 0.4 Γ_m), five folds by state point, fold = (i + j + offset) mod 5. Run it directly to check a split |
| `k_compare.py` | The benchmark. Runs the g(r) methods, reads every method's test predictions, builds the comparison table and the bootstrap winner test |
| `l_tune.py` | **Optuna** hyperparameter search (TPE sampler, Hyperband pruning). This is the only place Optuna is used |
| `TraditionalMethods/gr_methods.py` | The five g(r) methods (Peak, kNN, Ridge, QuadRidge, GBTrees) and the two floors, on exactly the same folds as the CNN |
 
### Folders
 
| Folder | What it holds |
|---|---|
| `G-CNN/` | The same CNN, changed only to predict log₁₀Γ alone (one output instead of two). Same pipeline and file names. Run it from inside `G-CNN/` |
| `Experiments/` | One numbered folder per training run (`experiment_NNNN/`) with its settings, training log, loss curves, metrics and predictions. `comparison_0001/` holds the paper's final comparison table |
| `Predictions/` | Test predictions of every method in one shared format, `Predictions/<method>/fold<f>.csv`, plus timing files. `k_compare.py` reads these |
| `Tuning/` | Optuna results per network. `study.db` (resumable), `trials.csv` (every trial) and `best_config.json` (the chosen settings) |
| `checkpoints/` | Trained weights, `best_fold<f>.pt`. Not in the repo because of size. The paper's weights are on Zenodo (DOI: TBD) |
| `datasets/` | Optional local place for data. Not in the repo |
 
### Other files
 
| File | What it holds |
|---|---|
| `SPLITS.md` | History of the four data splits and why the first three were dropped |
| `requirements.txt` | Pinned package versions |
| `LICENSE` | MIT |
 
---
 
## How to use
 
### 0. Set up
 
```bash
git clone https://github.com/KushmanG/YDP-Convolutional-Neural-Network.git CNN
cd CNN
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install optuna                 # only needed for l_tune.py
```
 
The code picks the device by itself (Apple `mps`, then `cuda`, then `cpu`).
 
### 1. Get the data
 
Either download the paper's dataset
 
```bash
cd ..
git clone https://github.com/KushmanG/YDP-Datasets.git Datasets
cd CNN
```
 
or make your own with the simulator. A dataset is a folder holding `manifest.csv` (`sample_id, gamma, kappa, seed`) and one `sample_NNNN/` folder per snapshot with `positions_t=60.00.npy` (N × 2 positions in units of a, box side √(πN)) and `metadata_t=60.00.npy` ([Γ, κ, N]).
 
`--data-dir` takes a folder name inside `datasets/`, a folder name inside `../YDP-Datasets/`, or any path. The examples below use
 
```bash
DATA=../Datasets/data_1frames_256particles_60.0s_sampling_time20x10x10
```
 
### 2. Look at the split and the input
 
```bash
python j_folds.py --manifest $DATA/manifest.csv       # checks the split, prints fold sizes
python b_rasterize.py --data-dir $DATA                # positions -> histogram -> blurred image (needs one experiment folder to write into)
```
 
### 3. Train and evaluate one fold
 
`e_train.py` and `h_eval.py` take the same flags. Give `h_eval.py` the same model and image flags you trained with.
 
```bash
python e_train.py --data-dir $DATA --fold 0
python h_eval.py  --data-dir $DATA --fold 0
```
 
Results go to the newest `Experiments/experiment_NNNN/`, weights to `checkpoints/best_fold0.pt`, and test predictions to `Predictions/CNN_joint/fold0.csv`.
 
### 4. Reproduce the paper
 
Joint network, all five folds, tuned settings, no early stopping:
 
```bash
J="--data-dir $DATA --epochs 300 --patience 0 --learning-rate 0.002708160864249967 --weight-decay 0.002136832907235877 --batch-size 16 --dropout 0.09170225492671691 --kernel-size 5 --base-channels 48 --resolution 128 --blob-sigma 0.7092407909780627"
for f in 0 1 2 3 4; do python e_train.py $J --fold $f && python h_eval.py $J --fold $f; done
```
 
Γ-only network (from inside `G-CNN/`):
 
```bash
cd G-CNN
G="--data-dir ../$DATA --epochs 300 --patience 0 --learning-rate 0.0015526935712298123 --weight-decay 0.0002356186067262451 --batch-size 16 --dropout 0.032628691228307916 --kernel-size 5 --base-channels 48 --resolution 128 --blob-sigma 1.0370505083741854"
for f in 0 1 2 3 4; do python e_train.py $G --fold $f && python h_eval.py $G --fold $f; done
cd ..
```
 
g(r) methods and the comparison table:
 
```bash
python k_compare.py --data-dir $DATA --predictions Predictions G-CNN/Predictions
```
 
This writes `Experiments/comparison_NNNN/` with `Comparison_Table.md` and `.tex`, `per_fold.csv`, `winner_test.txt`, `error_vs_gamma_star.png` and `summary.json`. Add `--skip-traditional` to reuse saved g(r) predictions, `--bootstrap N` to change the number of resamples.
 
Five folds take about 2 to 3 hours per network on an Apple M4 Pro. The g(r) methods take minutes.
 
### 5. Tune with Optuna
 
```bash
python l_tune.py --data-dir $DATA --trials 40                 # joint network
cd G-CNN && python l_tune.py --data-dir ../$DATA --trials 40  # Γ-only network
```
 
Tuning uses fold 0's training and validation sets only. The search space is set in `SEARCH_SPACE` and `suggest()` inside `l_tune.py`. Stopping it is safe, since running the same command again continues from `Tuning/<model>/study.db`. The result is `Tuning/<model>/best_config.json`, which also holds the command for the five final folds.
 
Other flags are `--epochs` (per trial, default 150), `--patience` (per trial, default 25), `--fold` and `--seed`.
 
### 6. Change things
 
All flags are listed by `python e_train.py --help`. The useful ones are below.
 
| Flag | Default | Use it to |
|---|---|---|
| `--resolution` | 128 | change the image size in pixels |
| `--blob-sigma` | 1.0 | change the blur width in pixels (keep `σ × resolution` fixed to keep the same physical blur) |
| `--phase` | liquid | `all` also uses the unequilibrated near-melting and crystal samples |
| `--fold`, `--k` | 0, 5 | choose the test fold and the number of folds |
| `--kernel-size`, `--base-channels`, `--dropout` | 3, 16, 0.3 | change the network |
| `--learning-rate`, `--weight-decay`, `--batch-size`, `--epochs` | 1e-3, 1e-4, 16, 300 | change training |
| `--scheduler` | cosine | `none` for a constant learning rate |
| `--patience` | 0 | stop after this many epochs without improvement (0 = off) |
| `--seed` | 0 | repeat a run with different starting weights and shuffling |
| `--experiments-dir` | Experiments | send runs to another folder |
| `--ckpt-tag` | none | add a tag to the checkpoint name so it doesn't overwrite another run |
 
The defaults are the hand-picked first model, not the paper's settings. For the paper's settings, use the commands in step 4.
 
`h_eval.py` overwrites `Predictions/<method>/fold<f>.csv`. When you run side experiments, use `--experiments-dir` and `--ckpt-tag`, and back up `Predictions/` first.
 
### 7. Predict Γ and κ for your own snapshot
 
Positions must be in units of a, with the density 1/π (box side √(πN)), the same as the simulator. Save the snippet below as `predict_one.py` in this folder and run it with the flags of the trained model.
 
```python
from a_imports import *
from b_rasterize import rasterize
 
positions = np.load("my_positions.npy")                         # N x 2
model = CNN()
model.load_state_dict(torch.load("checkpoints/best_fold0.pt", map_location = "cpu"))
model.eval()
 
img = torch.from_numpy(rasterize(positions)).unsqueeze(0).unsqueeze(0)
with torch.no_grad():
    out = model(img)[0].numpy()
print("Gamma =", 10**out[0], " kappa =", out[1])
```
 
```bash
python predict_one.py --kernel-size 5 --base-channels 48 --dropout 0.0917 --resolution 128 --blob-sigma 0.709
```
 
### 8. Outputs of one run
 
| File in `experiment_NNNN/` | Holds |
|---|---|
| `experiment_parameters.txt` | every setting of the run |
| `training.txt` | train and validation loss per epoch |
| `loss_curves.png` | the same as a plot |
| `Metrics.txt` | MAE, RMSE, R² on the test fold, inference time, memorization check |
| `Predictions_vs_True.png` / `.csv` | parity plots and every test prediction |
 
---
 
## Cite
 
If you use this code, please cite the paper (reference: TBD) and the Zenodo archive (DOI: TBD).
 
## License
 
MIT, see `LICENSE`.
 