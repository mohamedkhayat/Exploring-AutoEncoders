from typing import List

import torch
import torch.nn as nn


class ConvTransposeBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1, last_conv=False
    ):
        super().__init__()

        self.block = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                output_padding=1 if stride == 2 else 0,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU() if not last_conv else nn.Sigmoid(),
        )

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    def __init__(
        self,
        last_spatial_dim: int,
        in_channels: int,
        channels: List[int],
        latent_dim: int,
        flat_dim: int,
    ):
        super().__init__()

        self.last_enc_channel = channels[0]
        self.last_spatial_dim = last_spatial_dim
        self.blocks = nn.Sequential()
        # enc output shape is B x latent_dim
        # so first we proj from that latent_dim to flat_dim (which is last_spatial_dim^2 * last_enc_channel)
        self.flat_proj = nn.Linear(latent_dim, flat_dim)

        for i in range(len(channels) - 1):
            self.blocks.append(
                ConvTransposeBlock(channels[i], channels[i + 1], stride=2)
            )

        self.blocks.append(
            ConvTransposeBlock(channels[-1], in_channels, stride=2, last_conv=True)
        )

    def forward(self, z):
        # here I "reverse" the last linear layer in the encoder
        z_proj = self.flat_proj(z)
        # here I "reverse" the flattening
        z_proj = z_proj.reshape(
            -1, self.last_enc_channel, self.last_spatial_dim, self.last_spatial_dim
        )
        # now I "reverse" the convolutions, untill I get a B x IMSIZE x IMSIZE  tensor
        return self.blocks(z_proj)


if __name__ == "__main__":
    latent_dim = 64
    last_spatial_dim = 4
    flat_dim = 2048

    test = torch.randn(1, latent_dim)
    ch = [i for i in reversed([32, 64, 128])]

    model = Decoder(last_spatial_dim, 3, ch, latent_dim, flat_dim)
    out = model(test)

    print(f"out : {out}")
    print(f"out shape : {out.shape}")
