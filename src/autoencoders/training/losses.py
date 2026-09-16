import torch.nn.functional as F


def mse_loss(x_hat, x):
    return F.mse_loss(x_hat, x)
