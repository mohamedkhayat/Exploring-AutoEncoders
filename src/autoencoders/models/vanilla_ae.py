from autoencoders.modules.encoders import Encoder
from autoencoders.modules.decoders import Decoder
from autoencoders.training.losses import mse_loss
from autoencoders.models.base import BaseAutoencoder


class VanillaAutoEncoder(BaseAutoencoder):
    def __init__(self, img_size, in_channels, channels, latent_dim):
        super().__init__()
        self.enc = Encoder(img_size, in_channels, channels, latent_dim)
        last_spatial_dim = self.enc.last_spatial_dim
        flat_dim = self.enc.flat_dim
        self.dec = Decoder(
            last_spatial_dim,
            in_channels,
            list(reversed(channels)),
            latent_dim,
            flat_dim,
        )

    def encode(self, x):
        return self.enc(x)

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        z = self.encode(x)
        return self.dec(z), z

    def loss(self, **kwargs):
        return mse_loss(x_hat=kwargs["x_hat"], x=kwargs["x"])
