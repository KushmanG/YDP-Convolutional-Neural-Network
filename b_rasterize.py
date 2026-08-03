'''
Here we rasterize the positions.npy file from each sample into an image that is consumable
by the CNN.

We are not using the snapshot.png file firstly because matplotlib outputs RGB images so that just
increases the batch size from 1 to 3, also using a self designed rasterizer I can edit the blob sizes
to enhance the functioning of the CNN
'''

from a_imports import *

# So first we need to load the positions.npy file into a local array

def load_sample(sample_dir):
    positions = np.load(os.path.join(sample_dir, "positions.npy"))
    metadata = np.load(os.path.join(sample_dir, "metadata.npy"))

    gamma = metadata[0]
    kappa = metadata[1]
    N = metadata[2]
    return gamma, kappa, N, positions

def rasterize(positions):
    N = len(positions)
    l = np.sqrt(N * np.pi) # box length

    # Single rasterization line
    x, _, _ = np.histogram2d(positions[:,0], positions[:,1], bins = g_configs.RESOLUTION, range = [[0.0,l],[0.0,l]])
    img = x.T 
    # np.histogram2d() gives things in (x,y) format for the img we need it in (y,x) so transpose it

    # Now to convert the pixel-intensity grid into a particles-in-box image we use gaussian filter
    img = gaussian_filter(img, sigma = g_configs.BLOB_SIGMA, mode = "wrap") 
    # we use mode = wrap cz we are using a periodic boundary

    # Normalization
    normalize = g_configs.NORMALIZE
    if normalize:
            total = float(img.sum())
            if total > 0.0: #If the img is not empty
                img = img * (img.size / total)

    return img.astype(np.float32) # Default for numpy is float64, which consumes unnecessary memory here


'''
Sanity check: run this file directly to see what the CNN actually eats.

Two rows, a weakly-coupled liquid and a strongly-coupled crystal, each shown as
raw positions -> hard histogram -> blurred + normalized (the real input). The
point is to confirm by eye that the blur preserves the structural difference the
model has to learn: if sigma is too large both rows look like the same grey mush,
and no amount of training will recover Gamma from that.
'''
if __name__ == "__main__":
    EXP_DIR = g_configs.experiment_dir()
    cases = [(0, "weakly coupled (liquid)"), (1800, "strongly coupled (crystal)")]

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4))
    for ax_row, (sample_id, caption) in zip(axes, cases):
        gamma, kappa, N, positions = load_sample(
            os.path.join(g_configs.DATA_DIR, f"sample_{sample_id:04d}"))
        l = np.sqrt(len(positions) * np.pi)

        ax_row[0].scatter(positions[:, 0], positions[:, 1], s=6, color="#2a78d6")
        ax_row[0].set_xlim(0, l); ax_row[0].set_ylim(0, l)
        ax_row[0].set_aspect("equal")
        ax_row[0].set_title("raw positions", fontsize=10)

        hard, _, _ = np.histogram2d(positions[:, 0], positions[:, 1],
                                    bins=g_configs.RESOLUTION,
                                    range=[[0.0, l], [0.0, l]])
        ax_row[1].imshow(hard.T, origin="lower", cmap="magma")
        ax_row[1].set_title(f"hard histogram ({g_configs.RESOLUTION}²)", fontsize=10)

        ax_row[2].imshow(rasterize(positions), origin="lower", cmap="magma")
        ax_row[2].set_title(f"blurred σ={g_configs.BLOB_SIGMA} + normalized "
                            "→ CNN input", fontsize=10)

        ax_row[0].set_ylabel(f"{caption}\nΓ = {gamma:.4g}, κ = {kappa:.2f}", fontsize=9)
        for ax in ax_row[1:]:
            ax.set_xticks([]); ax.set_yticks([])
        for ax in ax_row:
            ax.grid(False)

    fig.suptitle("Rasterization check — from positions to CNN input", fontweight="bold")
    fig.tight_layout()
    out = os.path.join(EXP_DIR, "rasterize_check.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


