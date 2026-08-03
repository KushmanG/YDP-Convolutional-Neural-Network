from a_imports import *

# Get all the data from manifest
rows = read_manifest(g_configs.MANIFEST)
train_rows, val_rows, test_rows = split(rows)

# Make dataset and data loaders
train_dataset = dataset(train_rows, g_configs.DATA_DIR, augment = True)
val_dataset = dataset(val_rows, g_configs.DATA_DIR, augment = False)

train_loader = DataLoader(train_dataset, batch_size = g_configs.BATCH_SIZE, shuffle = True)
val_loader = DataLoader(val_dataset, batch_size = g_configs.BATCH_SIZE, shuffle = False)

# Load CNN
model = CNN().to(g_configs.DEVICE)

# Using Smooth L1 Loss criterion 
criterion = nn.SmoothL1Loss()

# Using Adam Optimizer 
optimizer = torch.optim.Adam(model.parameters(), lr=g_configs.LR, weight_decay=g_configs.WEIGHT_DECAY)

# Make the checkpoint dir
os.makedirs(g_configs.CKPT_DIR, exist_ok = True)

# Every run is an experiment: make Experimntss/experiment_NNNN/ for this one
EXP_DIR = g_configs.experiment_dir(new = True)
print(f"Logging this run to {EXP_DIR}")

# Store every variable as it was for THIS run, so that I can review what variables caused flaws
with open(os.path.join(EXP_DIR, "experiment_variables.txt"), "w") as f:
    f.write(f"experiment: {os.path.basename(EXP_DIR)}\n")
    f.write(f"date: {time.strftime('%Y-%m-%d %H:%M')}\n")
    f.write(f"data: {os.path.basename(g_configs.DATA_DIR)}\n")
    f.write(f"samples: train = {len(train_dataset)}, val = {len(val_dataset)}, test = {len(test_rows)}\n\n")
    f.write(f"RESOLUTION   = {g_configs.RESOLUTION}\n")
    f.write(f"BLOB_SIGMA   = {g_configs.BLOB_SIGMA}\n")
    f.write(f"TRAIN_FRAC   = {g_configs.TRAIN_FRAC}\n")
    f.write(f"VAL_FRAC     = {g_configs.VAL_FRAC}\n")
    f.write(f"BATCH_SIZE   = {g_configs.BATCH_SIZE}\n")
    f.write(f"LR           = {g_configs.LR}\n")
    f.write(f"WEIGHT_DECAY = {g_configs.WEIGHT_DECAY}\n")
    f.write(f"EPOCHS       = {g_configs.EPOCHS}\n")
    f.write(f"DEVICE       = {g_configs.DEVICE}\n")

LOG_PATH = os.path.join(EXP_DIR, "training.txt")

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
for epochs in range(g_configs.EPOCHS):
    # Training Loop
    model.train()
    running_loss = 0.0

    for images, targets in train_loader:
        images = images.to(g_configs.DEVICE)
        targets = targets.to(g_configs.DEVICE)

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
            images = images.to(g_configs.DEVICE)
            targets = targets.to(g_configs.DEVICE)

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
        torch.save(model.state_dict(), g_configs.CKPT_PATH)

    if running_loss < best_training_loss:
        best_training_loss = running_loss
        best_train_epoch = epochs+1

    # I decided to put the print part in the end so that we can also get the updated best val loss
    report = f"\nEPOCH: [{epochs+1}/{g_configs.EPOCHS}]\nTRAIN LOSS: {running_loss:.4f}\nVALIDATION LOSS: {validation_loss:.4f}\nLeast Validation Loss Yet: {best_validation_loss:.4f} [{best_val_epoch}], Minima attained {epochs + 1 - best_val_epoch} epochs ago\nLeast Training Loss Yet: {best_training_loss:.4f} [{best_train_epoch}], Minima attained {epochs + 1 - best_train_epoch} epochs ago\nVal Loss difference: {(validation_loss - best_validation_loss):.4f}\nTrain Loss difference: {(running_loss - best_training_loss):.4f}"
    print(report)

    # Write every print to training.txt file aswell for experiment record
    with open(LOG_PATH, "a") as f:
        f.write(report + "\n")


# plot of both loss curves 
epochs_axis = range(1, len(train_losses) + 1)
fig, ax = plt.subplots(figsize = (9, 5))
ax.plot(epochs_axis, train_losses, color = "#0073ff", lw = 1.5, label = "Train")
ax.plot(epochs_axis, val_losses, color = "#d6642a", lw = 1.5, alpha = 0.85, label = "Val")

# Mark the epoch whose weights actually got checkpointed
ax.scatter([best_val_epoch], [best_validation_loss], color = "#d6642a", zorder = 3)

ax.annotate(f"best val {best_validation_loss:.4f} at {best_val_epoch}", (best_val_epoch, best_validation_loss), textcoords = "offset points", xytext = (8, -12), fontsize = 9)

ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("Smooth L1 loss")
ax.set_title("Loss function outputs")
ax.grid(True, which = "both", lw = 0.4, alpha = 0.5)

ax.legend()

fig.tight_layout()

graph_path = os.path.join(EXP_DIR, "loss_graphs.png")

fig.savefig(graph_path, dpi = 150)

plt.close(fig)
print(f"Wrote the Loss curves in {graph_path}")

# Program Completed 





