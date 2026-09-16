from typing import Callable

from autoencoders.models.vanilla_ae import VanillaAutoEncoder
from autoencoders.models.base import BaseAutoencoder


def _make_vanilla_ae(cfg) -> VanillaAutoEncoder:
    return VanillaAutoEncoder(
        cfg.dataset.img_size,
        cfg.dataset.in_channels,
        cfg.model.encoder.channels,
        cfg.model.encoder.latent_dim,
    )


_REGISTRY: dict[str, Callable] = {
    "vanilla_ae": _make_vanilla_ae,
}


def get_model(cfg) -> BaseAutoencoder:
    if cfg.model.name not in _REGISTRY:
        available = list(_REGISTRY.keys())
        raise ValueError(
            f"Model '{cfg.model.name}' not found in registry. Available models: {available}"
        )

    return _REGISTRY[cfg.model.name](cfg)


def list_models() -> list[str]:
    return list(_REGISTRY.keys())
