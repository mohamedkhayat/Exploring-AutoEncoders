import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class BaseAutoencoder(ABC, nn.Module):
    """
    Abstract base class for autoencoder models.

    This class defines the interface that all autoencoder implementations must follow.
    Subclasses must implement the encode, decode, forward, and loss methods.
    """

    def __init__(
        self,
    ):
        """Initialize the BaseAutoencoder."""
        super().__init__()

    @abstractmethod
    def encode(self, x):
        """
        Encode input data to latent representation.

        Args:
            x: Input tensor to encode.

        Returns:
            Latent representation tensor.
        """
        raise NotImplementedError

    @abstractmethod
    def decode(self, z):
        """
        Decode latent representation to reconstruction.

        Args:
            z: Latent representation tensor.

        Returns:
            Reconstructed tensor.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, x):
        """
        Forward pass through the autoencoder.

        Args:
            x: Input tensor.

        Returns:
            Output tensor (typically the reconstruction).
        """
        raise NotImplementedError

    @abstractmethod
    def loss(self, out):
        """
        Compute the loss for the autoencoder.

        Args:
            out: Output tensor from forward pass.

        Returns:
            Loss value.
        """
        raise NotImplementedError
