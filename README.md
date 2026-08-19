# CNN for Predicting the Coupling and Screening Parameters of a Dusty Plasma Sample

This is the baseline code for a CNN that can be used to predict Coupling and Screening Parameters of a Dusty Plasma Sample. I call it a "baseline code" because this can be and will be edited in many ways to work better on different types of fata. This CNN uses datasets generated from my YDP-Simulator Physics Engine (One of my pinned github repositories), so when I say "different types of data" it means different N-values and Frames per sample. These different types of data are important because the standard method of predicting Coupling and Screening Parameters for Dusty Plasma, i.e g(r)-fitting, works better when there are more time averaged frames per sample and even better when there are a larger number of particles (great N-value), however, that is very vague description, I want to rigorously verify the physical circumstances and use cases where CNNs/GNNs perform better as compared to the standard algorithm. 

My first aim will be to make a robust CNN that takes only a single Plasma snapshot and infers the Gamma (Coupling parameter) and Kappa (Screening Parameter).

------

## Model Flow

Here is a flowchart representing the Model Architecture we use in the first, most primitive (doesn't mean the smallest) complete version of our CNN:

```mermaid
flowchart LR
    IN["Input snapshot<br>1 × 128 × 128<br>1 Channel In"] --> B1
    subgraph B1["Block 1"]
        direction TB
        CHIN1["1 Channel In"] --> C1["Convolutional Layer with a 3x3 Kernel<br>1 Layer of Circular Padding"] --> N1["16 Chanel In BatchNorm"] --> R1["ReLU activation function"] --> P1["MaxPool with<br>2x2 Pooling Matrix"] --> CHOUT1["16 Channels Out"]
    end

    B1 --> B2
    subgraph B2["Block 2"]
        direction TB
        CHIN2["16 Channels In"] --> C2["Convolutional Layer with a 3x3 Kernel<br>1 Layer of Circular Padding"] --> N2["32 Chanel In BatchNorm"] --> R2["ReLU activation function"] --> P2["MaxPool with<br>2x2 Pooling Matrix"] --> CHOUT2["32 Channels Out"]
    end

    B2 --> B3
    subgraph B3["Block 3"]
        direction TB
        CHIN3["32 Channel In"] --> C3["Convolutional Layer with a 3x3 Kernel<br>1 Layer of Circular Padding"] --> N3["64 Chanel In BatchNorm"] --> R3["ReLU activation function"] --> P3["MaxPool with<br>2x2 Pooling Matrix"] --> CHOUT3["64 Channels Out"]
    end

    B3 --> GAP["Global Average Pooling<br>Using<br>nn.AdaptiveAvgPool2d(1)"]
    GAP --> FC["Flatten/Linearize the Output"]
    FC --> DROP["30% Dropout"]
    DROP --> LIN1["1st Linear Layer<br>64 → 64"]
    LIN1 --> RELU["Apply ReLU Activation<br>Function on the<br>Linear Layer"]
    RELU --> LIN2["2nd Linear Layer<br>64 → 2 outputs"]
    LIN2 --> OUT["The '2' in the end<br>are the two output values<br>log₁₀Γ , κ"]
```


#### Design Choices
- **Circular padding**: The simulation box is periodic, i.e one particle "exits" from the left, another particle "enters" from the right. So convolutions wrap around exactly as the physics does. A particle at the left edge genuinely neighbors one at the right edge with the help of Circular Padding.

- **Regression in $\log_{10}\Gamma$**: $\Gamma$ spans three orders of magnitude (2 → 1200). Regressing raw values would let High-$\Gamma$ samples dominate the loss. Log-space makes every decade count equally. 

- **Global Average Pooling instead of flatten**: With periodic boundaries, absolute position carries no information since the system is translation-invariant, and GAP averages spatial information away which fits perfectly with the periodic boundaries. It also cuts the parameter count drastically, which reduces inference time of the CNN.

- **Three blocks with 16/32/64 channels**: These choices are defaults, not optimized choices.

- **30% Dropout**: This choice is again a default, not an optimized choice

-------

## How to Run

Requires Python 3.11. 

From the repository root:
```bash
# One Time Setup
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Train
python3 e_train.py

# 2. Evaluate the Best Checkpoint 
python3 h_eval.py
```

Also make sure to set these arguments for each run (BOTH train and eval.py runs!!)

| Args | What it does | Default |
|---|---|---|
| `--data-dir` | Selects the data folder in the datasets/ directory on which the CNN has to be trained and evaluated | datastes/data_27pts |
| `--epochs` | Set the number of epochs you what the CNN to be trained for | 300 |
| `--help` | To get to know about the other arguments | cqeoufwou | 

Rest of the arguments are just Model/Rasterization/Data-Split hyperparameter setters, do "python3 e_train.py --help" to get to know about those arguments

Every run is a numbered experiment. `e_train.py` opens `Experiments/experiment_NNNN/` and writes the exact hyperparameters it ran with; `f_eval.py` finds the latest folder and drops its results next to the training log they belong to, so a result can never be separated from the settings that produced it.

Dataset location, resolution, split fractions, and all hyperparameters are set in `i_configs.py` or via CLI Arguments.

-------

## The Data

Samples are generated by the molecular-dynamics simulator in the sibling `Simulator/` directory (methodology follows Vollmayr-Lee 2020 [4], in the tradition of Rahman 1964 [5]) and are **not tracked in this repository** — regenerate them locally and point `i_configs.py` at the folder.

```text
datasets/
├── data_27pts/                                 # Pilot dataset — 27 samples (3×3 grid × 3 seeds)
├── data_2000pts/                               # First full dataset — 2000 samples
└── data_5frames_256particles_10x10x20          # Sample data name as per 19/08/26 data naming regime 
    ├── manifest.csv                            # Index: sample_id, gamma, kappa, seed
    ├── sample_0000/
    ├── sample_0001/
    ├── ...
    └── sample_1999/
        ├── metadata_t=12s.npy                  # Standard Experiment Time = 60s, 5 frames per sample
        ├── positions_t=12s.npy   
        ├── snapshot_t=12s.png  
        ├── metadata_t=24s.npy
        ├── positions_t=24s.npy 
        ├── snapshot_t=24s.png  
        ├── metadata_t=36s.npy
        ├── positions_t=36s.npy 
        ├── snapshot_t=36s.png  
        ├── metadata_t=48s.npy
        ├── positions_t=48s.npy 
        ├── snapshot_t=48s.png  
        ├── metadata_t=60s.npy  
        ├── positions_t=60s.npy 
        └── snapshot_t=60s.png  
    
```

The full DEFAULT dataset covers a 10 × 10 grid of the phase plane with log-spaced $\Gamma$ from 2 to 1200 and linearly spaced $\kappa$ from 1 to 3 with 20 independent seeds per $\Gamma$-$\kappa$ pair.

Each sample consists of three files:

1. **`metadata.npy`** — Contain the true $\Gamma$ (coupling parameter), $\kappa$ (screening parameter), and $N$ (particle count).

2. **`positions.npy`** — An $(N, 2)$ array of particle coordinates. This is what gets rasterized and fed to the CNN.

3. **`snapshot.png`** — Image of the plasma, only for human review, not generated unless the "--save_snapshots" argument is used in the simulator. Generated using matplotlib scatter plot. CNN doesn't touch this at all btw.

-------

## Repository Structure

Eight modules, prefixed `a_` through `i_` in pipeline order:

| file | role |
| ---------- | ---------- |
| `a_imports.py`   | Single import hub, contains all libraries/files that are used |
| `b_rasterize.py` | Converts each sample's `positions.npy` into an image the CNN can ingest |
| `c_dataset.py`   | Reads the manifest, performs the stratified train/val/test split, and serves `(image, target)` pairs to the model |
| `d_model.py`     | The CNN itself |
| `e_train.py`     | Builds datasets and data loaders, sets the loss criterion and optimizer, and runs the train/val loop |
| `f_eval_comp_.py`| Runs all the computational part of Model Evaluation, loads the model, runs inference and calculates time of inference by CNN |
| ` g_eval_plots.py` | Holds the code to making all the diagnostic curves/.txt files |
| ` h_eval.py`  | Only has the main function for model evaluation, runs everything |
| `i_configs.py`   | Has all variables used around the codebase, also has the argparse function and a function to make a new experiment directory |

---


## Rasterization

<p align="center">
  <img src="Experiments/experiment_0005/rasterize_check.png" width="760" alt="raw positions vs hard histogram vs blurred CNN input, for a liquid and a crystal">
</p>

We deliberately do **not** train on `snapshot.png` because an input pipeline should be lossless and under our control up to the last moment, not shaped by a plotting library's choices. Instead, `b_rasterize.py` builds the image from raw positions:

1. **2D histogram** — The periodic simulation box (side length $L = \sqrt{\pi N}$, from the Wigner–Seitz normalization) is divided into a `RESOLUTION × RESOLUTION` grid (default 128) and particles are binned into pixels.

2. **Gaussian blur** — Each particle is smeared into a blob of width `BLOB_SIGMA` (in pixels, default 1.0). This is a tunable sharpness dial, more blur suppresses seed specific noise, less blur preserves the sharp lattice signal that distinguishes crystals.

3. **Fixed normalization** — The image is rescaled so its mean pixel value is 1.

A guide for tuning Resolution and Gaussian Blur is in the comments of `b_rasterize.py`.

---


## The Training Loop

`e_train.py` follows the standard PyTorch training loop per batch
```mermaid
flowchart LR
    S1["Load Model to Device"] --> S2["Load Images and Targets to the Device"] --> S3["Get predictions from model"] --> S4["Run the zero gradient optimizer"] --> S5["Run the backward pass"] --> S6["Run the Optimizer step"] --> S7["Calculate the Loss"]
```
- **Loss: Smooth L1.** 
- **Optimizer: Adam** 

Both choices follow Liang et al. [1], who used exactly this pairing (Smooth L1 + default Adam) for CNN-based $\kappa$ regression in dusty plasmas. As we improve the model the Loss function and Optimizer may change

Running the script prints per-epoch train/validation losses and saves the best-on-validation weights to `checkpoints/best.pt`.

---

## Diagnostics

Every run produces its own numbered folder — settings, log, and results together:

```text
Experiments/experiment_0005/
├── experiment_parameters.txt       # All hyperparameters this run used
├── inferences.txt                  # Self written inferences from the diagnostics
├── loss_curves.png                 # A plot that graphically represents training and validation loss
├── Metrics.txt                     # Error rates, Memorization check, timing
├── predictions.csv                 # Table of True values vs CNN predictions per sample
└── Predictions_vs_True.png         # Parity plot showing error, greater error means greater distance from y = x
```

------
## Author

**Kushman Goyal**: Sophomore student at International Institute of Information Technology, Bangalore persuing Bachelors in Computer Science and Engineering


### References

[1] C. Liang, D. Huang, S. Lu, and Y. Feng, *Determining global property of dusty plasma from single particle dynamics using machine learning*, [Phys. Rev. Research **5**, 033086 (2023)](https://doi.org/10.1103/PhysRevResearch.5.033086).

[2] T. Ott and M. Bonitz, *Effective coupling parameter for 2D Yukawa liquids and non-invasive measurement of plasma parameters*, [Phys. Plasmas **18**, 063701 (2011)](https://arxiv.org/abs/1010.6193).

[3] M. L. Mitu et al., *Machine learning-based prediction of microparticle dynamics in externally driven strongly-coupled dusty plasmas*, [Mach. Learn.: Sci. Technol. **6**, 045009 (2025)](https://doi.org/10.1088/2632-2153/ae0c54).

[4] K. Vollmayr-Lee, *Introduction to molecular dynamics simulations*, [Am. J. Phys. **88**, 401 (2020)](https://doi.org/10.1119/10.0000654).

[5] A. Rahman, *Correlations in the Motion of Atoms in Liquid Argon*, [Phys. Rev. **136**, A405 (1964)](https://doi.org/10.1103/PhysRev.136.A405).