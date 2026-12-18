
from a_imports import *

def parse_args():
    p = argparse.ArgumentParser(description="Edit the CNN Parameters, Please edit model parameters in the i_configs.py file, not using args, because the Model architecture could be changed")
    p.add_argument("--data-dir", type=str, default="data_27pts", help="Directory containing the dataset on which training is to be performed, pilot dataset 'data_27pts' by default")
    p.add_argument("--resolution", type=int, default=128, help="Resolution of the rasterized images, default is 128")
    p.add_argument("--blob-sigma", type=float, default=1.0, help="Standard deviation of the Gaussian kernel used for rasterization, default is 1.0")
    p.add_argument("--fold", type = int, default = 0, help = "Which fold is the TEST fold (0-4), train all 5 for the full result, default 0")
    p.add_argument("--k", type = int, default = 5, help = "Number of folds, default 5")
    p.add_argument("--phase", type = str, default = "liquid", choices = ["liquid", "all"], help = "liquid = only equilibrated samples (Gamma < 0.4 Gamma_m), default liquid")
    p.add_argument("--dropout", type = float, default = 0.3, help = "Dropout before the linear layers, default 0.3")
    p.add_argument("--kernel-size", type = int, default = 3, help = "Convolution kernel size (odd number), default 3")
    p.add_argument("--base-channels", type = int, default = 16, help = "Channels of the first block, doubled every block (16 --> 16/32/64), default 16")
    p.add_argument("--patience", type = int, default = 0, help = "Early stopping: stop when val loss hasn't improved for this many epochs, 0 = off, default 0 (off)")
    p.add_argument("--scheduler", type = str, default = "cosine", choices = ["cosine", "none"], help = "Learning rate schedule, default cosine")
    p.add_argument("--seed", type = int, default = 0, help = "Seed for starting weights, shuffling and augmentation, default 0")
    p.add_argument("--experiments-dir", type = str, default = "Experiments", help = "Where experiment_NNNN folders go, default Experiments (l_tune.py uses Tuning/...)")
    p.add_argument("--ckpt-tag", type = str, default = "", help = "Extra tag in the checkpoint name, e.g. _tune or _seed1, default none")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size for training, default is 16")
    p.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate for the optimizer, default is 1e-3")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for the optimizer, default is 1e-4")
    p.add_argument("--epochs", type=int, default=300, help="Number of epochs for training, default is 300")
    p.add_argument("--frames", type = int, default = 1, help = "Please make sure to enter the number of frames in your dataset because frames affect the .npy file naming convention")

    return p.parse_args()

args = parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))

# Data storage and access directory name

# You can change the name of the directory frm which you want the data frm here
# Make sure any dataset you are using is in a "datasets" folder
# --data-dir can be: a folder name inside datasets/, a folder name inside ../YDP-Datasets/ (the data repo), or a full path
DATA_DIR = args.data_dir
for place in [os.path.join(HERE, "datasets", args.data_dir), os.path.join(os.path.dirname(HERE), "datasets", args.data_dir), os.path.join(os.path.dirname(os.path.dirname(HERE)), "Datasets", args.data_dir), os.path.join(os.path.dirname(os.path.dirname(HERE)), "YDP-Datasets", args.data_dir)]:
    if os.path.isdir(place):
        DATA_DIR = place
        break
MANIFEST = os.path.join(DATA_DIR, "manifest.csv")

# Rasterization Parameters
RESOLUTION = args.resolution
BLOB_SIGMA = args.blob_sigma
NORMALIZE = True

# Data split v4 (j_folds.py, SPLITS.md)
FOLD    = args.fold
K_FOLDS = args.k
PHASE   = args.phase

# Training recipe (e_train.py)
PATIENCE  = args.patience
SCHEDULER = args.scheduler
SEED      = args.seed

# Training vars
BATCH_SIZE   = args.batch_size
LR           = args.learning_rate
WEIGHT_DECAY = args.weight_decay
EPOCHS       = args.epochs  

# Model parameters
# Defaults = the original hand-picked model, l_tune.py searches over these through the CLI
KERNEL_SIZE = args.kernel_size
PADDING = KERNEL_SIZE // 2          # keeps the image size after each convolution (1 for k = 3, 2 for k = 5)
POOLING_MATRIX_SIZE = 2
DROPOUT_RATE = args.dropout
CONV1_IN = 1
CONV1_OUT = CONV2_IN = BATCHNORM_1 = args.base_channels          # channels double every block: b, 2b, 4b
CONV2_OUT = CONV3_IN = BATCHNORM_2 = 2 * args.base_channels
CONV3_OUT = CONV4_IN = BATCHNORM_3 = 4 * args.base_channels

LIN1_IN = CONV3_OUT
LIN1_OUT = LIN2_IN = CONV3_OUT
LIN2_OUT = LIN3_IN = 1



# Output Directories
CKPT_DIR  = os.path.join(HERE, "checkpoints")
# One checkpoint per fold, otherwise training fold 1 overwrites the model of fold 0
CKPT_PATH = os.path.join(CKPT_DIR, f"best_fold{FOLD}{args.ckpt_tag}.pt")
EXP_DIR = os.path.join(HERE, args.experiments_dir)      # a full path also works

# Device selection
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

'''
Every run gets its own Experiments/experiment_NNNN/ folder (the lab notebook).
e_train.py calls this with new = True at the start of a run to create the next
numbered folder; f_eval.py calls it with no argument to find the latest one,
so its metrics and plots land next to the training log they belong to.
'''
def experiment_dir(new = False):
    os.makedirs(EXP_DIR, exist_ok = True)
    existing = sorted(d for d in os.listdir(EXP_DIR)
                      if d.startswith("experiment_") and d.split("_")[1].isdigit())
    if new:
        n = int(existing[-1].split("_")[1]) + 1 if existing else 1
        path = os.path.join(EXP_DIR, f"experiment_{n:04d}")
        os.makedirs(path)
        return path
    if not existing:
        raise FileNotFoundError("No experiment_NNNN folder found - run e_train.py first")
    return os.path.join(EXP_DIR, existing[-1])

