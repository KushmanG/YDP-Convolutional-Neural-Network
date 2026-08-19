from a_imports import *
from b_rasterize import *

# Manifest.csv Reader, converts the manifest.csv into a local array
def read_manifest(manifest_path):
    manifest = []
    with open(manifest_path, newline = "") as f:
        reader = csv.DictReader(f)

        for row in reader:
            manifest.append(
                {
                "sample_id": int(row["sample_id"]), 
                "gamma": float(row["gamma"]), 
                "kappa": float(row["kappa"]), 
                "seed": int(row["seed"])
                }
                )

        return manifest

# Interpolation split:
'''
We give 70 random gamma kappa pairs to train, 15 to val, 15 to test
The only thing is that the gamma kappa pairs in train shouldn't be in val or test
'''
def split(manifest):
    # So we make buckets of gamma-kappa pairs, each bucket containing all the seeds
    buckets = {}
    for row in manifest:
        key = (row["gamma"], row["kappa"])
        buckets.setdefault(key, []).append(row)

    pairs = len(buckets)
    cells = list(buckets.keys())
    np.random.default_rng(42).shuffle(cells)
    n1 = round(pairs*i_configs.TRAIN_FRAC)
    n2 = n1 + round(pairs*i_configs.VAL_FRAC)

    train_cells = cells[:n1]
    val_cells = cells[n1:n2]
    test_cells = cells[n2:]

    train = [r for c in train_cells for r in buckets[c]]
    val = [r for c in val_cells for r in buckets[c]]
    test = [r for c in test_cells for r in buckets[c]]

    return train, val, test

'''
As per the gamma and kappa spacing being logarithmic and linear respectively
if we don't encode, the model predicts raw gamma, linear by default, so the loss
is meant to be higher, we don't want that unnecessary loss due to a data design decision

So we convert each gamma value to log10(gamma) for the model, so that it can predict
raw log10(gamma) values [Model space data modelling]
'''
def encode(gamma, kappa):
    return [np.log10(gamma), kappa]

'''
However to return the output we need true gamma values so we just revert it
in the decode step, i.e antilog10 yk

label is the output gamma and kappa values by the model
label[0] is gamma and label[1] is kappa as per our convention set in manifest, followed everywhere
'''
def decode(label):
    return [10**label[0], label[1]]

'''
This is the dataset class to transfer data from the disk to PyTorch, i.e our training loop
So, the rest of this file basically classifies data for training in manifest.csv
Here, this split is actually accessed and per epoch data is transferred to the DataLoader in e_train.py
'''

# The augment function for the dataset class:
def augment(img, resolution):
    # Symmetries of the square periodic box — none of these change (gamma, kappa):
    img = np.rot90(img, np.random.randint(4))          # rotation: 0/90/180/270
    if np.random.rand() < 0.5:
        img = np.fliplr(img)                           # reflection
    img = np.roll(img, shift=(np.random.randint(resolution),
                              np.random.randint(resolution)), axis=(0, 1))  # periodic shift
    return np.ascontiguousarray(img)                   # contiguous, for torch.from_numpy

# Using the general blueprint for making the dataset class
class dataset(torch.utils.data.Dataset):
    # Augment is false by default make sure to make it true while making a train DataLoader
    # __init__ is for storing all the vars and configs of the dataset
    def __init__(self, rows, data_dir, augment = False):
        self.rows = rows
        self.resolution = i_configs.RESOLUTION
        self.augment = augment

        self.cache = []
        for row in rows:
            sample_dir = os.path.join(data_dir, f"sample_{row['sample_id']:04d}")

            '''
                Here the load function is already made in the rasterize.py file, otherwise we have to make
                it in the dataset.py file usually
        
                In general any load function only imports data in any form, either by accessing the directory and
                directly defining local variables = the thing, or if it is an image, convert it to an image using 
                np.to_tensor() and define an array after it, or like in our case, it is an ndarray stored in .npy format
                so we load it using np.load(os-dir-path) and define local variables as the entries at different positions 
                in the array
            '''
            gamma, kappa, N, positions = load_sample(sample_dir)
            img = rasterize(positions)
            target = torch.tensor(encode(gamma, kappa), dtype = torch.float32)

            self.cache.append((img, target))

    # For the sampel count
    def __len__(self):
        return len(self.rows)

    # To fetch a single datapoint
    def __getitem__(self, i):
        img, target = self.cache[i]

        # Augmentation (iff making the train DataLoader)
        if self.augment:
            img = augment(img, self.resolution)   

        img = torch.from_numpy(img).unsqueeze(0)

        return img, target

            
'''
Learning Notes:
TARGET is what we give, the true value, loaded in from our dataset
LABEL is what the model returns, the predicted value

Also pls don't copy paste any of these programs and think they wiull run, the backets and syntax might be off track

1. Three types of data loading based off efficiency (speed) and their application:

        1. LAZY LOAD:

        __init__ function holds references, vars and paths

        def __len__(self):
            return len(self.items)

        General __getitem__ blueprint [Lazy Loading Approach]:
    
        def __getitem__(self,i):
            x1 = self.items[i] --> To locate the item
            sample_location = os.path.join(here, [File Name])
            x2 = load(sample_location) --> Load the sample
            x3 = preprocess_function(x2) --> Preprocess the loaded data (if needed)
    
            --> We have to augment the data for the train data split
            --> So make sure that when writing the train data loader put augment = True as the last variable in the train.py file
            if self.augment == True:
                x3 = augment(x3)
            
            --> If required, process the img again
            x3 = process(x3)

            --> To retrieve the target values
            x4 = make_target(x1) 
            [So yea you also need to make a function to retrieve target values like we have the encode/decode]
            [Now here we have a different model and human data space, for model it is a log space for gamma and linear space for kappa
            while for humans we have a linear space for both so we are using encode otherwise we could directly put the [gamma, kappa] array or
            whatever we have, also, make sure to turn it into a tensor because models deal with tensors not arrays, so, np.to_tensor([gamma, kappa], dtype = float32) ##hypothetical case where model and human space dont need encoding
            and also the dtype must be float32 for efficiency as the default for ndarrays is float64]


            return x3, x4

            So for our case the function will be:
                def __init__(self, rows, data_dir, augment = False):
                    self.rows = rows
                    self.data_dir = data_dir
                    self.resolution = g_config.RESOLUTION
                    self.sigma = i_configs.BLOB_SIGMA
                    self.augment = augment
            
                def __len__(self):
                    return len(self.rows)
                
                def __getitem__(self, i):
                    row = self.rows[i]
                    sample_dir = os.join.path(self.data_dir, f"sample_{rows["sample_id"]:04d}")
                    gamma, kappa, N, positions = load_sample(sample_dir)

                    img = rasterize(positions)
                    if self.augment == True:
                        img = augment(img)
                    
                    img = torch.from_numpy(img).unsqueeze(0)
                    target = torch.to_tensor(encode(gamma, kappa), dtype = torch.float32)

                    return img, target

    
            This way we get the image and target data input for the model
            The model on the other hand outputs the image and the LABEL
        
            Here, all computation happens in the __getitem__ function so it is very computation heavy

            - Re-does all work every epoch thus the slowest per epoch
            - The inverse (Eager) approach is RAM intensive, so if you wanna save the RAM, or don't have enough RAM for the data
              this method proves to be better
            - Here, RAM holds only the current batch

        2. EAGER LOAD:

        General __init__ blueprint [Eager Loading Approach]:

        def __init__(self, items, data_dir, augment = False):
            1. Declare all the self params required like:
            self.augment = augment
            self.a = a
            self.b = b

            self.data = []
            for item in items:
                sample_dir = os.join.path(data_dir, "~~~")
                x1 = load(data_dir)
                x2 = preprocess(x1)
                target = make_target(x1)

                self.data.append(x2, target)
            
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, i):
            return self.data[i]   # Eager: item is the FINISHED tensor -> pure lookup, NO augment (that's Hybrid)

    
        
        So for our case the functions will be:

            def __init__(self, rows, data_dir, augment = False):
            self.augment = augment
            self.resolution = i_configs.RESOLUTION
            self.data = []
            for row in rows:
                sample_dir = os.join.path(data_dir, f"sample_{row["sample_id"]:04d}")
                gamma, kappa, N, positions = load_sample(sample_dir)
                img = rasterize(positions)
                target = torch.tensor(encode(gamma, kappa), dtype = torch.float32)
                # Eager: finish the tensor NOW so __getitem__ has nothing left to do
                image = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0)
                self.data.append((image, target))
                    

            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, i):
                return self.data[i]   # Eager: already-finished (image, target) -> pure lookup, NO augment

        3. HYBRID
            In Eager we store the FINISHED tensor in __init__, so __getitem__ is a pure lookup: fastest,
            but that tensor is frozen -> it CAN'T re-augment per epoch, so Eager is for val/test only
            In Lazy RAM deals with one datapoint at a time, slowest but least heavy method
            In Hybrid we cache the BASE image in __init__ and augment inside __getitem__: fast AND fresh
            augmentation every epoch, so Hybrid is for train
            (Both Eager and Hybrid live in RAM -- the real difference is FINISHED-vs-BASE, NOT RAM-vs-cache)

            General format -> (similar to Eager but with slight differences as show below)

            For our usecase:
                def __init__(self, rows, data_dir, augment = False):
                    self.rows = rows      <--- DIFFERENCE 1
                    self.augment = augment
                    self.resolution = i_configs.RESOLUTION
                    self.cache = []      <--- DIFFERENCE

                    for row in rows:
                        sample_dir = os.join.path(data_dir, f"sample{[row["sample_id"]:04d]}) 
                        gamma, kappa, N, positions = load_sample(sample_dir)
                        img = rasterize(positions)
                        target  = torch.tensor(encode(gamma, kappa), dtype = np.float32)
                        self.cache.append(img, target)  

                def __len__(self):
                    return len(self.rows)   <---- DIFFERENCE
                
                def __getitem__(self, i):
                    img, target = self.cache[i]
                    if self.augment == True:
                        img = augment(img, self.resolution)
                    
                    else:
                        img = np.ascontiguousarray(img)
                    
                    img = torch.from_numpy(img).unsqueeze(0)

                    return img, target
                 
            
        
        
## TO DO: Study Augmentation and Preprocess functions (Your generated course pdf)

2. How to make an augment function:
    Augment function are problem specific not universal so we need a general pattern to write an augment function for any problem:

3. How to figure out the process/preprocess functions to be used:


'''