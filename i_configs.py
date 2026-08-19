
from a_imports import *

def parse_args():
    p = argparse.ArgumentParser(description="Edit the CNN Parameters, Please edit model parameters in the i_configs.py file, not using args, because the Model architecture could be changed")
    p.add_argument("--data-dir", type=str, default="data_27pts", help="Directory containing the dataset on which training is to be performed, pilot dataset 'data_27pts' by default")
    p.add_argument("--resolution", type=int, default=128, help="Resolution of the rasterized images, default is 128")
    p.add_argument("--blob-sigma", type=float, default=1.0, help="Standard deviation of the Gaussian kernel used for rasterization, default is 1.0")
    p.add_argument("--train-frac", type=float, default=0.7, help="Fraction of the dataset to be used for training, default is 0.7")
    p.add_argument("--val-frac", type=float, default=0.15, help="Fraction of the dataset to be used for validation, default is 0.15")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size for training, default is 16")
    p.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate for the optimizer, default is 1e-3")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for the optimizer, default is 1e-4")
    p.add_argument("--epochs", type=int, default=300, help="Number of epochs for training, default is 300")

    return p.parse_args()

args = parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))

# Data storage and access directory name

# You can change the name of the directory frm which you want the data frm here
# Make sure any dataset you are using is in a "datasets" folder
DATA_DIR = os.path.join(HERE, "datasets", args.data_dir) 
MANIFEST = os.path.join(DATA_DIR, "manifest.csv")

# Rasterization Parameters
RESOLUTION = args.resolution
BLOB_SIGMA = args.blob_sigma
NORMALIZE = True

# Split percentages
TRAIN_FRAC = args.train_frac
VAL_FRAC   = args.val_frac

# Training vars
BATCH_SIZE   = args.batch_size
LR           = args.learning_rate
WEIGHT_DECAY = args.weight_decay
EPOCHS       = args.epochs  

# Model parameters
KERNEL_SIZE = 3
PADDING = 1
POOLING_MATRIX_SIZE = 2
DROPOUT_RATE = 0.3
CONV1_IN = 1
CONV1_OUT = CONV2_IN = BATCHNORM_1 = 16
CONV2_OUT = CONV3_IN = BATCHNORM_2 = 32
CONV3_OUT = CONV4_IN = BATCHNORM_3 = 64

LIN1_IN = 64
LIN1_OUT = LIN2_IN = 64
LIN2_OUT = LIN3_IN = 2



# Output Directories
CKPT_DIR  = os.path.join(HERE, "checkpoints")
CKPT_PATH = os.path.join(CKPT_DIR, "best.pt")
EXP_DIR = os.path.join(HERE, "Experiments")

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

