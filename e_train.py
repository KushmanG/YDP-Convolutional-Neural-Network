from a_imports import *

# Same seed --> same starting weights, same shuffling, same augmentation --> a run can be repeated
torch.manual_seed(i_configs.SEED)
np.random.seed(i_configs.SEED)


# Get all the data from manifest
rows = read_manifest(i_configs.MANIFEST)
train_rows, val_rows, test_rows = split_for_run(rows, i_configs.PHASE, i_configs.FOLD, i_configs.K_FOLDS)

# Make dataset and data loaders
train_dataset = dataset(train_rows, i_configs.DATA_DIR, augment = True)
val_dataset = dataset(val_rows, i_configs.DATA_DIR, augment = False)

train_loader = DataLoader(train_dataset, batch_size = i_configs.BATCH_SIZE, shuffle = True)
val_loader = DataLoader(val_dataset, batch_size = i_configs.BATCH_SIZE, shuffle = False)

# Load CNN
model = CNN().to(i_configs.DEVICE)

# Using Smooth L1 Loss criterion 
criterion = nn.SmoothL1Loss()

# Using AdamW Optimizer
# AdamW = Adam with weight decay applied straight to the weights (Loshchilov & Hutter 2019), plain Adam mixes it into the gradient and weakens it
optimizer = torch.optim.AdamW(model.parameters(), lr = i_configs.LR, weight_decay = i_configs.WEIGHT_DECAY)

# Cosine schedule: learning rate slides smoothly from LR to ~0 over the run --> big steps early, fine steps late
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = i_configs.EPOCHS) if i_configs.SCHEDULER == "cosine" else None

# Make the checkpoint dir
os.makedirs(i_configs.CKPT_DIR, exist_ok = True)


# Every run is an experiment: make Experimntss/experiment_NNNN/ for this one
current_experiment_dir = i_configs.experiment_dir(new = True)
print(f"Logging this run to {current_experiment_dir}")

LOG_PATH = os.path.join(current_experiment_dir, "training.txt")

''' 
TO EDIT THE experiment_parameters.txt FILE in the experiment output folder
'''
experiment_parameters_path = os.path.join(current_experiment_dir, "experiment_parameters.txt")
with open(experiment_parameters_path, "w") as f:
    f.write(f"Experiment: {os.path.basename(current_experiment_dir)}\n")
    f.write(f"Performed using {i_configs.DEVICE} device\n")
    f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M')}\n")
    f.write(f"Data Used: {os.path.basename(i_configs.DATA_DIR)}\n\n")

    f.write(f"Data split (v4, see SPLITS.md):\n   Phase = {i_configs.PHASE} (liquid = Gamma < {MARGIN} Gamma_m)\n   Test fold = {i_configs.FOLD} of {i_configs.K_FOLDS}\n   Samples train / val / test = {len(train_rows)} / {len(val_rows)} / {len(test_rows)}\n\n")
    f.write("Rasterization Parameters:\n")
    f.write(f"Resolution   = {i_configs.RESOLUTION}\n")
    f.write(f"Sigma        = {i_configs.BLOB_SIGMA}\n")
    f.write(f"Normalize    = {i_configs.NORMALIZE}\n\n")

    f.write("Training Parameters:\n")
    f.write(f"Batch Size    = {i_configs.BATCH_SIZE}\n")
    f.write(f"Learning Rate = {i_configs.LR}\n")
    f.write(f"Weight Decay  = {i_configs.WEIGHT_DECAY}\n")
    f.write(f"Epochs        = {i_configs.EPOCHS} (max)\n")
    f.write(f"Optimizer     = AdamW, scheduler = {i_configs.SCHEDULER}, early stopping patience = {i_configs.PATIENCE}, seed = {i_configs.SEED}\n\n")
    
    f.write("Model Parameters:\n")
    f.write(f"Kernel Size    = {i_configs.KERNEL_SIZE}\n")
    f.write(f"Padding        = {i_configs.PADDING}\n")
    f.write(f"Pooling Matrix = {i_configs.POOLING_MATRIX_SIZE}\n")
    f.write(f"Dropout Rate   = {i_configs.DROPOUT_RATE}\n\n")

    f.write(f"Number of Inputs and Outputs for each Convolutional Layer:\n")
    f.write(f"Number of inputs for first convolutional layer = {i_configs.CONV1_IN}\n")
    f.write(f"Number of outputs for first convolutional layer = {i_configs.CONV1_OUT}\n")
    f.write(f"Number of inputs for second convolutional layer = {i_configs.CONV2_IN}\n")
    f.write(f"Number of outputs for second convolutional layer = {i_configs.CONV2_OUT}\n")
    f.write(f"Number of inputs for third convolutional layer = {i_configs.CONV3_IN}\n")
    f.write(f"Number of outputs for third convolutional layer = {i_configs.CONV3_OUT}\n\n")
    f.write("NOTE:\n")
    f.write("1. The number of inputs for the first convolutional layer is 1 because the input images are grayscale (single channel).\n")
    f.write("2. The input size for each Batch Normalization layer is equal to the number of output channels from the previous convolutional layer.\n\n")

    f.write(f"Number of Inputs and Outputs for each Linear Layer:\n")
    f.write(f"Number of inputs for first linear layer = {i_configs.LIN1_IN}\n")
    f.write(f"Number of outputs for first linear layer = {i_configs.LIN1_OUT}\n")
    f.write(f"Number of inputs for second linear layer = {i_configs.LIN2_IN}\n")
    f.write(f"Number of outputs for second linear layer = {i_configs.LIN2_OUT}\n")    


    '''
        Please rewrite the above section if any edit is made in the model architecture, so that the number of 
        inputs and outputs for each layer is correctly reflected in this file.

        experiment_parameters.txt is very important for enhancing the CNN model architecture, so please make 
        sure to update it.
    '''



# Training Loop
'''
We follow the standard training loop using Adam optimizer and Smooth L1 Loss
1. Call the model
2. Initialize the total loss (that has to be minimized) at the current iteration
3. Load images and targets to the GPU 
4. Standard 5 lines for every training loop:
        predictions = model(images)
        loss = criterion(predictions, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
5. Running Loss Arithmetic:
    Our aim is to compute the average mean loss per epoch
    So for that we simply compute the weighted loss, i.e loss for one item times number of items
    and then divide it by total number of items in the entire dataset

    So, for each batch, running_loss(current_batch) = running_loss(prev_batch)+ loss.item()*images.size() {images is the 
    array of items in a batch}

    Our aim is to compare the total avg loss per epoch, it should be lesser than the previous one each time
'''


best_validation_loss = float("inf")
best_training_loss = float("inf")
best_val_epoch = 1
best_train_epoch = 1

train_losses = []
val_losses = []
for epochs in range(i_configs.EPOCHS):
    # Training Loop
    model.train()
    running_loss = 0.0

    for images, targets in train_loader:
        images = images.to(i_configs.DEVICE)
        targets = targets.to(i_configs.DEVICE)

        predictions = model(images)
        loss = criterion(predictions, targets)

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)
    running_loss /= len(train_dataset)
    # Append the calculated train loss to the array for plotting the training loss curve
    train_losses.append(running_loss)

    # Validation Loop
    model.eval()
    validation_loss = 0.0
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(i_configs.DEVICE)
            targets = targets.to(i_configs.DEVICE)

            predictions = model(images)
            validation_loss += criterion(predictions, targets).item() * images.size(0)
    validation_loss /= len(val_dataset)
    # Append the calculated val loss to the array for plotting the val loss curve
    val_losses.append(validation_loss)

    '''
    Now we need the output of the main thing we need to diagnose in every iteration:
    1. Epoch Number
    2. Training Loss Value
    3. Validation Loss Value
    4. Gamma and kappa values

    Now if the Validation loss value is lesser than the Lowest (yet) Validation loss, it becomes
    the new lowest and we save the kernel values and all in the checkpoint (config.CKPT_PATH) directory
    '''

    # I initialized the best validation loss right before the loop as + infinity so that first epoch's val loss becomes the best at first 
    # and then the next best becomes the best, ykwim?
    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        best_val_epoch = epochs+1
        torch.save(model.state_dict(), i_configs.CKPT_PATH)

    if running_loss < best_training_loss:
        best_training_loss = running_loss
        best_train_epoch = epochs+1

    # I decided to put the print part in the end so that we can also get the updated best val loss
    report = f"\nEPOCH: [{epochs+1}/{i_configs.EPOCHS}]\nTRAIN LOSS: {running_loss:.4f}\nVALIDATION LOSS: {validation_loss:.4f}\nLeast Validation Loss Yet: {best_validation_loss:.4f} [{best_val_epoch}], Minima attained {epochs + 1 - best_val_epoch} epochs ago\nLeast Training Loss Yet: {best_training_loss:.4f} [{best_train_epoch}], Minima attained {epochs + 1 - best_train_epoch} epochs ago\nVal Loss difference: {(validation_loss - best_validation_loss):.4f}\nTrain Loss difference: {(running_loss - best_training_loss):.4f}"
    print(report)

    # Write every print to training.txt file aswell for experiment record
    with open(LOG_PATH, "a") as f:
        f.write(report + "\n")

    if scheduler is not None:
        scheduler.step()

    # Early stopping: no val improvement for PATIENCE epochs --> more epochs only overfit, stop (best checkpoint is already saved)
    if i_configs.PATIENCE > 0 and epochs + 1 - best_val_epoch >= i_configs.PATIENCE:
        stop_note = f"\nEARLY STOP at epoch {epochs+1}: no val improvement for {i_configs.PATIENCE} epochs, best epoch = {best_val_epoch}"
        print(stop_note)
        with open(LOG_PATH, "a") as f:
            f.write(stop_note + "\n")
        break


# Plotting the loss curves for train and val losses
epochs_axis = range(1, len(train_losses) + 1) # Size of the epoch axis

fig, ax = plt.subplots(figsize = (12, 7))

# Formatting the plot, setting the colors, linewidths, labels, etc. for the train and val loss curves
ax.plot(epochs_axis, train_losses, color = "#0073ff", lw = 1.5, label = "Train")
ax.plot(epochs_axis, val_losses, color = "#d6642a", lw = 1.5, label = "Val")


# Mark the epoch where the best validation loss was attained 
ax.scatter([best_val_epoch], [best_validation_loss], color = "#000000", zorder = 3)
ax.annotate(f"Best Val Loss = {best_validation_loss:.4f} at {best_val_epoch}", (best_val_epoch, best_validation_loss), textcoords = "offset points", xytext = (8, -12), fontsize = 9)

# Mark the epoch where the best training loss was attained
ax.scatter([best_train_epoch], [best_training_loss], color = "#000000", zorder = 3)
ax.annotate(f"Best Train Loss = {best_training_loss:.4f} at {best_train_epoch}", (best_train_epoch, best_training_loss), textcoords = "offset points", xytext = (8, 12), fontsize = 9)

# Set the y-axis to log scale 
ax.set_yscale("log")

# Set the axis labels and graph title
ax.set_xlabel("Epoch Number")
ax.set_ylabel("Smooth L1 Loss")
ax.set_title("Loss Function Outputs")

# Set the gridline opacity and line width for both major and minor gridlines
ax.grid(True, which = "both", lw = 0.4, alpha = 0.5)

# Set the legend for the graph 
ax.legend()

# Using tight layout to avoid overlapping of the graph elements and save the figure to the experiment directory
fig.tight_layout()

# Misc shit
graph_path = os.path.join(current_experiment_dir, "loss_curves.png")
fig.savefig(graph_path, dpi = 150)
plt.close(fig)

print("=============================================================================================================")
print(f"Wrote the Loss curves in {graph_path}")
print("=============================================================================================================")

# Program Completed 





