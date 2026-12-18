# CodeExplainer

This file teaches the ideas behind the code in this repo, one at a time, and shows how to write code like it yourself. Each section says what the idea is, why it is needed here, how the repo does it, and how to do it in your own project. Read the sections in order the first time. Later, jump to the one you need.

Contents

1. How the project is laid out
2. One config file and the command line
3. The physics units the code assumes
4. From positions to an image (rasterization)
5. What the network predicts, and why in log space
6. Feeding data to PyTorch (the dataset class)
7. Augmentation from symmetry
8. The CNN, layer by layer
9. Counting parameters and reading the receptive field
10. The training loop
11. Loss, optimizer and learning rate schedule
12. Saving the best model and early stopping
13. Train mode, eval mode and no_grad
14. Seeds and repeatable runs
15. Splitting data without leaking it
16. Metrics and what they mean
17. The g(r) methods
18. A fair speed test
19. Is the difference real? The bootstrap
20. Hyperparameter search with Optuna
21. The lab notebook pattern
22. How to write a project like this from scratch

---

## 1. How the project is laid out

The files are named `a_imports.py`, `b_rasterize.py`, `c_dataset.py` and so on, in the order data flows through them. Reading the folder from top to bottom is reading the pipeline from raw positions to the final table.

```
positions --> b_rasterize --> c_dataset --> d_model --> e_train --> h_eval --> k_compare
                                   ^                                            ^
                             j_folds (split)                     TraditionalMethods/gr_methods
```

`a_imports.py` is the single import hub. Every other file starts with

```python
from a_imports import *
```

so numpy, torch, matplotlib, the config and the shared helpers are always there under the same names. The benefit is that no file has a different import list to keep in sync. The cost is that `import *` hides where a name came from, so keep the hub small and obvious.

**Do it yourself.** Name files by pipeline stage, keep one import hub, and make each file do one job. If you can't say what a file does in one line, split it.

---

## 2. One config file and the command line

Every setting lives in `i_configs.py`. It does two things.

1. `parse_args()` defines one command line flag per setting with `argparse`, each with a default and a help string.
2. Below it, the flags are copied into UPPER_CASE constants (`RESOLUTION`, `LR`, `KERNEL_SIZE` …) that every other file reads as `i_configs.RESOLUTION`.

```python
p.add_argument("--resolution", type = int, default = 128, help = "...")
args = parse_args()
RESOLUTION = args.resolution
```

The model reads its layer sizes from the same file, so changing `--base-channels` changes the network without touching `d_model.py`.

One thing to know is that `args = parse_args()` runs the moment `i_configs` is imported. Any script that imports it, even indirectly, accepts the same flags. That is why `e_train.py` and `h_eval.py` take identical flags, and why a small script of your own can import the model and still be configured from the command line.

**Do it yourself.** Put every number you might change into one config file, give each a flag and a help string, and never hard-code a setting inside a function. `python e_train.py --help` then doubles as documentation.

---

## 3. The physics units the code assumes

The simulator works in reduced units. Lengths are in units of the Wigner–Seitz radius a, so the density is 1/π particles per unit area and the box side for N particles is

$$L = \sqrt{\pi N}.$$

Temperature is T = 1/Γ. Every file that needs the box size recomputes it from N this way (`l = np.sqrt(N * np.pi)`). If you feed in positions from somewhere else, scale them so the density is 1/π first, or every length the network learned will be wrong.

The box is periodic. A particle leaving on the right comes back on the left. Two consequences show up everywhere in the code.

1. **Minimum image.** The distance between two particles is the shortest one across the wrap-around.

   ```python
   d = x_i - x_j
   d -= L * np.round(d / L)      # fold into [-L/2, L/2]
   ```

2. **Wrap-around in every operation that looks at neighbours**, such as the blur, the convolution padding and the shift augmentation (sections 4, 7, 8).

---

## 4. From positions to an image (rasterization)

A CNN needs a grid of numbers, not a list of points. `rasterize()` in `b_rasterize.py` builds one in three steps.

**Step 1. Count particles per pixel.**

```python
x, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins = RESOLUTION, range = [[0, L], [0, L]])
img = x.T
```

`histogram2d` returns an array indexed `[x, y]`. Images are indexed `[row, column]`, which is `[y, x]`, hence the transpose.

**Step 2. Blur.** A single count in one pixel is a hard, noisy spike. A Gaussian blur turns each particle into a smooth blob of width σ_b pixels.

```python
img = gaussian_filter(img, sigma = BLOB_SIGMA, mode = "wrap")
```

`mode = "wrap"` makes a blob near the right edge spill onto the left edge, which matches the periodic box.

**Step 3. Normalize.** The image is rescaled so its mean pixel value is 1.

```python
img = img * (img.size / img.sum())
```

Every snapshot then has the same overall brightness, so the network can only use where the particles are, not how many there are.

The pixel size is Δ = L / RESOLUTION. At 128 pixels that is 0.22 a, and neighbours are about 1.9 a, or 9 pixels, apart. The blur in physical units is σ_b × Δ. If you change the resolution and want the same physical blur, scale σ_b with it.

**Do it yourself.** Check the transpose and the boundary mode with a picture before training. `python b_rasterize.py` draws positions, counts and blurred image side by side for exactly this reason.

---

## 5. What the network predicts, and why in log space

The targets are encoded in `c_dataset.py`.

```python
def encode(gamma, kappa):
    return [np.log10(gamma), kappa]

def decode(label):
    return [10**label[0], label[1]]
```

Γ runs from 2 to over 400 and is spaced evenly in log Γ. If the network predicted Γ directly, an error of 10 would be huge at Γ = 2 and tiny at Γ = 400, and the loss would be dominated by the largest Γ. In log₁₀ space, an error of 0.1 means "off by 26 %" at every Γ. κ is spaced evenly from 1 to 3, so it stays linear.

The rule is to make the network predict the quantity whose errors you care about equally across the whole range, and convert back afterwards. "Model space" is what the network sees. "Human space" is what you report.

The G-CNN folder has the same pair with only Γ (`encode(gamma)` returns one number), and the last linear layer has one output instead of two. That is the whole difference between the two networks.

---

## 6. Feeding data to PyTorch (the dataset class)

PyTorch trains from a `Dataset` (how to get item i) wrapped in a `DataLoader` (batches, shuffling). A dataset class needs three methods.

```python
class dataset(torch.utils.data.Dataset):
    def __init__(self, rows, data_dir, augment = False): ...
    def __len__(self): ...
    def __getitem__(self, i): ...
```

There are three ways to fill them.

| Style | What `__init__` stores | What `__getitem__` does | Good for |
|---|---|---|---|
| Lazy | file paths only | loads, rasterizes, augments every time | data too big for RAM |
| Eager | finished tensors | just returns one | validation and test |
| Hybrid | base images | augments a copy, then returns it | training data that fits in RAM |

This repo uses the hybrid style. Rasterizing 800 snapshots once at the start takes seconds. Doing it every epoch would cost minutes, and augmentation still has to be fresh every epoch, so the base image is cached and the random transform is applied in `__getitem__`.

```python
img, target = self.cache[i]
if self.augment:
    img = augment(img, self.resolution)
img = torch.from_numpy(img).unsqueeze(0)       # (H, W) -> (1, H, W), one channel
```

Two details matter. `.unsqueeze(0)` adds the channel axis that convolution layers expect. Targets are made `float32` because the network's weights are `float32`, and numpy's default `float64` would either fail or waste memory.

The loaders are made in `e_train.py`.

```python
train_loader = DataLoader(train_dataset, batch_size = BATCH_SIZE, shuffle = True)
val_loader   = DataLoader(val_dataset,   batch_size = BATCH_SIZE, shuffle = False)
```

Only training data is shuffled and augmented. Validation and test data must stay fixed so their scores can be compared across epochs and runs.

---

## 7. Augmentation from symmetry

Augmentation means showing the network transformed copies of the training images so it learns what doesn't matter. The safe transforms are exactly the symmetries of the problem, the operations that leave the answer unchanged.

For a square periodic box, Γ and κ don't change if you

1. rotate by 0°, 90°, 180° or 270°,
2. mirror the image,
3. shift it by any number of pixels with wrap-around.

```python
img = np.rot90(img, np.random.randint(4))
if np.random.rand() < 0.5:
    img = np.fliplr(img)
img = np.roll(img, shift = (np.random.randint(R), np.random.randint(R)), axis = (0, 1))
img = np.ascontiguousarray(img)
```

Rotations by other angles are not used, because rotating a square box by 30° cuts off corners and breaks the periodicity. `np.ascontiguousarray` is needed because `rot90` and `fliplr` return views with odd memory strides, and `torch.from_numpy` refuses those.

**Do it yourself.** List what leaves your labels unchanged and augment with exactly that. Something that changes the answer, like scaling the image when the label depends on density, is not augmentation. It corrupts the data.

---

## 8. The CNN, layer by layer

`d_model.py` builds this.

```
input 1 x 128 x 128
 -> [conv k x k -> batch norm -> ReLU -> max pool 2x2]   b channels,  64 x 64
 -> [conv k x k -> batch norm -> ReLU -> max pool 2x2]   2b channels, 32 x 32
 -> [conv k x k -> batch norm -> ReLU -> max pool 2x2]   4b channels, 16 x 16
 -> global average pooling                                4b numbers
 -> dropout -> linear 4b->4b -> ReLU -> linear 4b->2       (log10 Γ, κ)
```

What each piece does:

- **Convolution** (`nn.Conv2d`) slides a small k × k filter over the image and responds where its pattern appears. Early filters find blobs and pairs of blobs. Later ones, working on the earlier outputs, find larger arrangements such as rings of neighbours.
- **Circular padding** (`padding_mode = "circular"`). Near the edge, the filter needs pixels that are outside the image. Circular padding takes them from the opposite edge, which is exactly the periodic box. Zero padding would invent an empty border that isn't physical.
- **Batch normalization** rescales each channel to zero mean and unit spread across the batch. Training is faster and less sensitive to the learning rate.
- **ReLU**, max(0, x), is the non-linearity. Without it, stacked layers collapse into one linear map.
- **Max pooling 2 × 2** keeps the strongest response in each 2 × 2 patch and halves the image side. Later layers then see a wider area for the same cost.
- **Global average pooling** averages each channel over the whole image, giving one number per channel. A pattern is counted the same wherever in the box it sits, which suits a periodic system with no special position. It also makes the network accept any image size.
- **Dropout** randomly zeroes some of these numbers during training only, so the network can't rely on any single feature.
- **Two linear layers** turn the feature vector into the two outputs.

The number of channels doubles every block (`b, 2b, 4b`). As pooling shrinks the image, more channels keep the amount of information per layer roughly constant.

---

## 9. Counting parameters and reading the receptive field

A convolution from C_in to C_out channels with a k × k kernel has C_in · C_out · k² weights plus C_out biases. Batch norm adds 2 per channel, and a linear layer from n to m has n·m + m.

For b = 48 and k = 5:

| Layer | Parameters |
|---|---|
| conv1 1→48 | 1·48·25 + 48 = 1,248 |
| BN 48 | 96 |
| conv2 48→96 | 48·96·25 + 96 = 115,296 |
| BN 96 | 192 |
| conv3 96→192 | 96·192·25 + 192 = 460,992 |
| BN 192 | 384 |
| linear 192→192 | 37,056 |
| linear 192→2 | 386 |
| **Total** | **615,650** |

You can check it in one line.

```python
sum(p.numel() for p in model.parameters())
```

The **receptive field** is how large a patch of the input one output of the last conv layer can see. Each k × k conv adds (k − 1) × (current pixel spacing), each 2 × 2 pool adds one more spacing and then doubles it. Here that is 5 + 1 + 4·2 + 2 + 4·4 = 32 input pixels at the last conv, about 7 a, or three to four neighbour shells. Patterns larger than that can only be combined by the global average at the end.

---

## 10. The training loop

Every PyTorch training loop has the same five lines at its core.

```python
predictions = model(images)              # forward pass
loss = criterion(predictions, targets)   # how wrong
optimizer.zero_grad()                    # clear old gradients
loss.backward()                          # compute new gradients
optimizer.step()                         # move the weights
```

`zero_grad()` is needed because PyTorch adds gradients up by default. Without it, each step would use the sum of all previous gradients.

Around it, `e_train.py` does this once per epoch.

1. Training pass over all batches, with `model.train()`.
2. Average training loss, weighted by batch size so a smaller last batch counts correctly.

   ```python
   running_loss += loss.item() * images.size(0)
   running_loss /= len(train_dataset)
   ```

3. Validation pass with `model.eval()` and no gradients.
4. Save the weights if validation loss is the lowest so far.
5. Log the epoch to the screen and to `training.txt`.
6. Step the learning rate schedule.

`.item()` turns a one-number tensor into a Python float. Use it when logging, or every logged loss keeps its whole computation graph in memory.

---

## 11. Loss, optimizer and learning rate schedule

**Smooth L1 loss.**

$$\ell = \begin{cases}\tfrac12 (\hat y - y)^2 & |\hat y - y| < 1 \\ |\hat y - y| - \tfrac12 & \text{otherwise}\end{cases}$$

It behaves like squared error for small mistakes (smooth near zero, so training settles nicely) and like absolute error for large ones (one bad sample can't dominate the gradient). With two outputs, PyTorch averages over both outputs and the batch.

**AdamW.** Adam keeps a running average of each weight's gradient and its size, and gives each weight its own step size. Weight decay pulls weights towards zero to prevent overfitting. In plain Adam the decay is mixed into the gradient and gets rescaled with it, which weakens it. AdamW applies it to the weights directly, which is what you actually want.

```python
optimizer = torch.optim.AdamW(model.parameters(), lr = LR, weight_decay = WEIGHT_DECAY)
```

**Cosine schedule.** The learning rate starts at LR and slides down along half a cosine to nearly zero by the last epoch. Large steps early explore, and tiny steps late settle into a minimum.

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = EPOCHS)
...
scheduler.step()      # once per epoch, after the optimizer steps
```

---

## 12. Saving the best model and early stopping

The weights at the last epoch are not necessarily the best. The network may have started memorizing the training set. So after every epoch the code checks the validation loss and saves only on improvement.

```python
if validation_loss < best_validation_loss:
    best_validation_loss = validation_loss
    torch.save(model.state_dict(), CKPT_PATH)
```

`state_dict()` is a dictionary of all weights. Loading it back needs a model built with the same architecture, which is why `h_eval.py` takes the same flags as `e_train.py`.

Early stopping ends training after `PATIENCE` epochs without a new best. In the paper it is off (`--patience 0`). The cosine schedule only reaches its small final steps if the run goes to the end, and the best checkpoint is saved either way, so stopping early would only save time. During the Optuna search it is on (25 epochs), because there time matters more than the last bit of accuracy.

---

## 13. Train mode, eval mode and no_grad

```python
model.train()    # dropout on, batch norm uses this batch's statistics and updates its running ones
model.eval()     # dropout off, batch norm uses the stored running statistics
with torch.no_grad():
    ...          # don't record operations for backprop: faster, less memory
```

Forgetting `model.eval()` before testing is a classic bug. Predictions then change with whatever else is in the batch, and dropout makes them random. `f_eval_comp.run_inference()` sets it every time, and the decorator `@torch.no_grad()` does the same as the `with` block for a whole function.

---

## 14. Seeds and repeatable runs

Starting weights, shuffling and augmentation are random. Fixing the seeds makes a run repeatable.

```python
torch.manual_seed(SEED)
np.random.seed(SEED)
```

On GPUs (`mps`, `cuda`) some operations are still not bit-for-bit identical between runs, so expect small differences. That is also why one run is not enough to compare two settings. Run a few seeds and look at the spread before calling a difference real.

---

## 15. Splitting data without leaking it

The most important rule in machine learning is that the test data must be something the model has truly never seen. This repo's split (`j_folds.py`) is built around three facts about the data.

1. **Runs of one state point are near-copies.** All 10 runs of one (Γ, κ) are the same liquid. If some went to training and some to test, the network would be tested on a liquid it already knows. So a whole state point (a "cell") always goes to one side. The earlier split by seed made exactly this mistake, and κ looked better than it was (`SPLITS.md`).
2. **Every fold should cover the whole range.** Cells are numbered by their position (i, j) on the Γ × κ grid and get fold (i + j + offset) mod 5. That makes diagonal stripes, so every fold has every Γ and every κ. A random draw could leave a fold with no large Γ.
3. **Unequilibrated samples are dropped.** Samples with Γ ≥ 0.4 Γ_m were still changing at the snapshot time, so their labels don't describe their structure.

Each round tests on fold f, validates on f + 1 and trains on the other three. Running f = 0 … 4 tests every cell exactly once, and the score is reported as mean ± spread over the five rounds. This is k-fold cross-validation with groups.

One small trap is that the grid values come from `np.logspace` and carry float noise like 2.0000000000000004. Cells are found by rounding to 6 digits, otherwise one state point could split into two.

```python
def cell_of(row):
    return (round(row["gamma"], 6), round(row["kappa"], 6))
```

Running `j_folds.py` directly checks that no cell or sample appears on two sides, that nothing is lost, and that every cell is tested exactly once. Writing such checks once saves you from the worst possible bug, a result that looks good because of a leak.

---

## 16. Metrics and what they mean

For predictions ŷ and true values y over n test samples,

$$\text{RMSE} = \sqrt{\tfrac1n \sum (\hat y_i - y_i)^2}, \qquad R^2 = 1 - \frac{\sum (\hat y_i - y_i)^2}{\sum (y_i - \bar y)^2}.$$

RMSE is in the target's units. For log₁₀Γ it is in decades, so 0.18 means a typical factor of 10^0.18 ≈ 1.5. R² is the share of the target's spread the model explains. 1 is perfect, 0 is no better than always guessing the mean, and below 0 is worse than that.

The effective coupling Γ* = Γ f(κ) is not predicted directly. It is calculated from the two outputs,

```python
log10_gamma_star = pred_log10_gamma + np.log10(f_kappa(pred_kappa))
```

so its error is the sum of the two errors (they partly cancel when they have opposite signs).

`g_eval_plots.py` also runs a **memorization check**. It compares the median error on cells the model trained on with cells it never saw. A large gap would mean the network is memorizing state points rather than learning structure.

---

## 17. The g(r) methods

`TraditionalMethods/gr_methods.py` is the baseline, written to be as fair as possible to the CNN, with the same snapshots, the same folds and the same rules.

**Computing g(r).** All pair distances (minimum image), a histogram into 80 shells out to L/2, and each count divided by what an ideal gas of the same density would give in that shell.

```python
counts = np.histogram(dist[dist < r_max], bins = edges)[0]
annulus = np.pi * (edges[1:]**2 - edges[:-1]**2)
g = counts / (N * (N / L**2) * annulus)
```

Every pair is counted twice (i–j and j–i), and so is the ideal gas expectation N · n · area, so g(r) → 1 at large r.

**The methods.**

- **Peak** uses one number, the first peak height, mapped to Γ* through a smooth increasing curve fitted on training data.
- **kNN** finds the k training snapshots with the most similar g(r) and averages their answers.
- **Ridge** is linear regression on the 80 numbers with an L2 penalty α‖w‖², which keeps the weights small when the inputs are strongly correlated (neighbouring g(r) bins always are).
- **QuadRidge** is Ridge on [g, g²], so the fit can bend.
- **GBTrees** are gradient-boosted decision trees, each new tree fitting what the previous ones got wrong.

**Two rules that make it fair.**

1. **Standardize with training statistics only.** Mean and spread of each feature are computed on the training fold and applied to all three sets. Using test statistics would leak test information.
2. **Pick settings on validation, test once.** Each method tries its grid of settings (k, α, tree depth …), keeps the one with the lowest validation error, refits it, and predicts the test fold exactly once. The CNN follows the same rule through its checkpoint selection and Optuna.

**Floors.** Two trivial predictors put the scores in context. *Training mean* always predicts the training average, so its R² is about 0. *κ from true Γ** fits κ as a polynomial in the exact log Γ*. It shows how much κ you get for free just from the shape of the grid, and F_κ in the paper is measured against it.

---

## 18. A fair speed test

Timing is only meaningful under equal conditions. Both `gr_methods.py` and `h_eval.py`

1. start from raw positions (so rasterizing or computing g(r) is included),
2. predict one snapshot at a time (batch size 1, like a live experiment),
3. use one CPU thread (`torch.set_num_threads(1)`, `threadpool_limits(limits = 1)`),
4. skip the first 10 calls as warm-up (caches, lazy initialization),
5. report the median, which ignores the odd slow call caused by the operating system.

```python
t0 = time.perf_counter()
...
times.append(time.perf_counter() - t0)
ms = 1000 * np.median(times)
```

`time.perf_counter()` is the right clock for short intervals. `time.time()` can jump when the system clock is adjusted.

---

## 19. Is the difference real? The bootstrap

The CNN's RMSE for log Γ is 0.184 and the best g(r) method's is 0.187. Is that a real win or luck in which state points ended up in the test sets? `k_compare.py` answers with a bootstrap.

1. Take the 138 test state points.
2. Draw 138 of them **with replacement** (some appear twice, some not at all).
3. On that resample, compute Δ = RMSE_CNN − RMSE_g(r).
4. Repeat 5000 times.
5. The middle 95 % of the Δ values is the 95 % interval.

If the whole interval is below 0, the CNN is better. If it is above 0, g(r) is better. If it contains 0, it's a tie.

Whole state points are resampled, not single snapshots, because the 10 runs of one state point are not independent (section 15). Resampling them separately would pretend there is 10 times more independent data and make the interval far too narrow. This is called a cluster bootstrap.

**Do it yourself.** Whenever you compare two models on the same test data, bootstrap the *difference* on the same resamples rather than comparing two separate error bars. The shared randomness cancels and the test becomes much sharper.

---

## 20. Hyperparameter search with Optuna

`l_tune.py` chooses seven settings (learning rate, weight decay, batch size, dropout, kernel size, base channels, blur) instead of guessing them.

**The loop.**

1. Optuna proposes a setting through `trial.suggest_*`.

   ```python
   "learning-rate": trial.suggest_float("learning-rate", 1e-4, 3e-3, log = True),
   "kernel-size":   trial.suggest_categorical("kernel-size", [3, 5]),
   ```

   `log = True` samples evenly in the exponent, which is right for quantities that matter by orders of magnitude.

2. The script runs `e_train.py` with those flags as a subprocess, so tuning uses exactly the training code of the final runs, and reads the validation loss from its output after each epoch.
3. It reports the best loss so far to Optuna with `trial.report(best, epoch)` (the best so far, because the raw loss jumps around). If `trial.should_prune()` says the trial is clearly worse than earlier ones at the same epoch, it stops it (`raise optuna.TrialPruned()`).
4. The score of a trial is its best validation loss.

**TPE sampler.** Rather than a grid, the Tree-structured Parzen Estimator splits past trials into good and bad ones and proposes settings that are likely under the good ones and unlikely under the bad ones. It needs far fewer trials than a grid.

**Hyperband pruner.** It gives many trials a short budget (here from 10 epochs), keeps the best third, gives those more epochs, and repeats. Most of the time goes to promising settings. In the paper, 30 of 40 trials were pruned.

**Resuming.** The study is stored in an SQLite file.

```python
optuna.create_study(storage = f"sqlite:///{TUNE_DIR}/study.db", load_if_exists = True, ...)
```

If the machine sleeps, running the same command again continues where it stopped.

**Rules.** Only fold 0's training and validation sets are used, never a test set. One honest leftover is that fold 0's validation and training cells are test cells in rounds 1–4, so those rounds can be very slightly optimistic. Tuning inside every round would remove this at five times the cost.

---

## 21. The lab notebook pattern

Every training run makes its own numbered folder.

```python
def experiment_dir(new = False):
    existing = sorted(d for d in os.listdir(EXP_DIR) if d.startswith("experiment_"))
    if new:
        n = int(existing[-1].split("_")[1]) + 1 if existing else 1
        ...
```

`e_train.py` calls it with `new = True`, and `h_eval.py` calls it without, to write into the newest folder. Each folder records every setting (`experiment_parameters.txt`), the training log, plots and results. Months later you can still tell exactly how a number was made, which a paper needs.

Two practical rules come with it. Give side experiments their own folder (`--experiments-dir`) and their own checkpoint name (`--ckpt-tag`), so they can never overwrite the runs the paper is built on. And never edit an old experiment folder. Make a new run instead.

---

## 22. How to write a project like this from scratch

1. **Start from the question, not the model.** Here it was "does one snapshot hold more than g(r)?". That decided everything else, including the baseline, the split and the metrics.
2. **Build the data path first and look at it.** Load, convert, plot. Most bugs are transposes, units and boundaries, and they are visible in a picture.
3. **Write the split before the model**, with checks that nothing leaks.
4. **Make the simplest baseline that could work** (here g(r) + Ridge) and the trivial floors. A model is only good relative to these.
5. **Put every setting in one config with flags.**
6. **Write the standard training loop** (sections 10–13), save on best validation, log everything to a per-run folder.
7. **Evaluate in one shared format** (`fold, sample_id, …, true, pred`) for every method, so one script can compare them all on the same samples.
8. **Tune only after everything else works**, and only on validation data.
9. **Test differences with a paired bootstrap**, resampling the independent units.
10. **Keep old code, don't delete it.** Move it to `aLegacyCode/` with an `x` prefix and write down why it was replaced (`SPLITS.md` does this for the split).

### Further reading

- PyTorch tutorials, "Learn the Basics" and "Datasets & DataLoaders" (pytorch.org/tutorials)
- Goodfellow, Bengio and Courville, *Deep Learning*, chapters 7 (regularization) and 9 (convolutional networks)
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, chapters 3.4 (ridge), 7.10 (cross-validation) and 10 (boosting)
- Efron and Tibshirani, *An Introduction to the Bootstrap*
- The Optuna documentation, "Key Features" and "Pruners"
- Allen and Tildesley, *Computer Simulation of Liquids*, for g(r), periodic boxes and the minimum image
