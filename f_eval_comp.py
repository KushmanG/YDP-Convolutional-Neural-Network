from a_imports import *

def predict(model, images):
    """
    Returns (mean, sigma) in MODEL space, sigma = None when the model is
    deterministic. A heteroscedastic head emits 4 numbers, 2 means and 2
    log-variances, and log-variance is what you regress because it
    is unconstrained in sign, so the network can't produce a negative variance and
    the exp() keeps it numerically stable near zero.
    """
    out = model(images)
    if out.shape[1] == 4:
        mean, log_var = out[:, :2], out[:, 2:]
        return mean, torch.exp(0.5 * log_var)
    return out, None


@torch.no_grad()
def run_inference(model, loader, device):
    """
    Returns (preds, trues, sigmas) in MODEL space; sigmas is None if the model
    has no uncertainty head. eval() matters. it switches dropout off and 
    makes batchnorm use its running statistics instead of the batch's own, otherwise
    your prediction would depend on which other samples happened to share the batch.
    """
    model.eval()
    preds, trues, sigmas = [], [], []
    for images, targets in loader:
        mean, sigma = predict(model, images.to(device))
        preds.append(mean.cpu().numpy())
        trues.append(targets.numpy())
        if sigma is not None:
            sigmas.append(sigma.cpu().numpy())
    return (np.concatenate(preds),
            np.concatenate(trues),
            np.concatenate(sigmas) if sigmas else None)


# Calculate time of inference for the entire dataset, and return the average time per sample
'''
This is an important metric for my Research paper as I will be comparing the inference time of my CNN model 
with the inference time of the traditional method of calculating gamma and kappa values from the images
'''
@torch.no_grad()
def time_inference(model, loader, device, warmup=True):
    if warmup:
        for images, _ in loader:
            _ = predict(model, images.to(device))[0].cpu().numpy()
            break
    t0 = time.perf_counter()
    n = 0
    with torch.no_grad():
        for images, _ in loader:
            _ = predict(model, images.to(device))[0].cpu().numpy()
            n += images.shape[0]
    return (time.perf_counter() - t0) / max(n, 1)

