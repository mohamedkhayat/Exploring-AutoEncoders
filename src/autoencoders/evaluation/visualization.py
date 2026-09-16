import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_losses(train_loss, val_loss):
    x = np.arange(0, len(train_loss), 1)
    plt.plot(x, train_loss, label="train loss", color="red", linestyle="-")
    plt.plot(x, val_loss, label="val loss", color="blue", linestyle="--")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    plt.show()


@torch.no_grad()
def plot_interpolation(model, encoded_images, steps=6):
    z1, z2 = encoded_images[0], encoded_images[1]

    z_alphas = []
    for step in range(steps + 1):
        alpha = step / steps
        z_alphas.append(alpha * z1 + (1 - alpha) * z2)

    n = len(z_alphas)
    fig, axes = plt.subplots(1, n, figsize=(2.5 * n, 3))
    for ax, z in zip(axes, z_alphas):
        recon = model.decode(z).clamp(0, 1)[0].cpu().numpy()
        if recon.shape[0] == 1:  # grayscale (H, W)
            recon = recon[0]
        else:  # RGB (H, W, 3)
            recon = recon.transpose(1, 2, 0)
        ax.imshow(recon, cmap="gray")
        ax.axis("off")

    plt.suptitle("Latent interpolation: z1 -> z2")
    plt.tight_layout()
    plt.show()

def plot_recon_residual(x, x_hat, n=4, titles=None):
    #x and x_hat shape : N x C x H x W
    residual = (x - x_hat).abs()
    x, x_hat, residual = x[:n], x_hat[:n], residual[:n]
    fig, axes = plt.subplots(n, 3, figsize=(7, 7 * n / 3))
    vmax = residual.max().item()
    for i in range(n):
        axes[i, 0].imshow(x[i, 0], cmap="gray")
        axes[i, 0].set_title("Input")
        axes[i, 1].imshow(x_hat[i, 0], cmap="gray")
        axes[i, 1].set_title("Recnonstruction")
        axes[i, 2].imshow(residual[i, 0], cmap="hot", vmin=0, vmax=vmax)
        axes[i, 2].set_title(f"Error MSE={ (residual[i] ** 2).mean():.4f}")
        for ax in axes[i]: 
            ax.axis("off")
    plt.tight_layout()
    plt.show()
