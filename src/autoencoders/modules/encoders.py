from typing import List

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
            ),
            # probaly should be able to dynamically choose what norm to use, batch or layer or group
            nn.BatchNorm2d(out_channels),
            # same for activation function
            nn.LeakyReLU(),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(
        self, img_size: int, in_channels: int, channels: List[int], latent_dim: int
    ):
        super().__init__()

        assert img_size % (2 ** len(channels)) == 0, (
            f"img_size {img_size} must be divisible by 2^{len(channels)}"
        )

        self.blocks = nn.Sequential()
        # this will keep halving the spacial dimensions with stride 2 and padding 1
        # removes need for max pooling since spacial deminsions shrink
        # but in a way the network gets to influence
        self.blocks.append(ConvBlock(in_channels, channels[0], stride=2))
        for i in range(len(channels) - 1):
            self.blocks.append(ConvBlock(channels[i], channels[i + 1], stride=2))

        dummy = torch.zeros(1, in_channels, img_size, img_size)
        out = self.blocks(dummy)

        self.last_spatial_dim = out.shape[-1]
        self.flat_dim = out.numel()

        self.blocks.append(nn.Flatten())

        self.blocks.append(nn.Linear(self.flat_dim, latent_dim))

    def forward(self, x):
        return self.blocks(x)


if __name__ == "__main__":
    test = torch.randn(1, 3, 32, 32)
    ch = [32, 64, 128]
    latent_dim = 64
    model = Encoder(32, 3, ch, latent_dim)
    out = model(test)
    print(f"out : {out}")
    print(f"out shape : {out.shape}")
    print(f"last spacial dim : {model.last_spatial_dim}")
    print(f"flat dim : {model.flat_dim}")
