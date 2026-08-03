
from a_imports import *

HERE = os.path.dirname(os.path.abspath(__file__))

# Data storage and access directory name

# You can change the name of the directory frm which you want the data frm here
DATA_DIR = os.path.join(HERE, "datasets", "data_2000pts") 
MANIFEST = os.path.join(DATA_DIR, "manifest.csv")

# Rasterization 0arameters
RESOLUTION = 128
BLOB_SIGMA = 1.0
NORMALIZE = True

# Split percentages
TRAIN_FRAC = 0.7
VAL_FRAC   = 0.15

# Training vars
BATCH_SIZE   = 16
LR           = 1e-3
WEIGHT_DECAY = 1e-4      
EPOCHS       = 300     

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
EXPERIMENTS_DIR = os.path.join(HERE, "Experiments")

'''
Every run gets its own Experiments/experiment_NNNN/ folder (the lab notebook).
e_train.py calls this with new = True at the start of a run to create the next
numbered folder; f_eval.py calls it with no argument to find the latest one,
so its metrics and plots land next to the training log they belong to.
'''
def experiment_dir(new = False):
    os.makedirs(EXPERIMENTS_DIR, exist_ok = True)
    existing = sorted(d for d in os.listdir(EXPERIMENTS_DIR)
                      if d.startswith("experiment_") and d.split("_")[1].isdigit())
    if new:
        n = int(existing[-1].split("_")[1]) + 1 if existing else 1
        path = os.path.join(EXPERIMENTS_DIR, f"experiment_{n:04d}")
        os.makedirs(path)
        return path
    if not existing:
        raise FileNotFoundError("No experiment_NNNN folder found - run e_train.py first")
    return os.path.join(EXPERIMENTS_DIR, existing[-1])

# Device selection
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
