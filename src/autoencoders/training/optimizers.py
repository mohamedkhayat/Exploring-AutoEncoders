import torch.optim as optim
from omegaconf import DictConfig
from torch.nn import Module

_OPTIMIZER_REGISTRY = {
    "adam": optim.Adam,
    "adamw": optim.AdamW,
    "sgd": optim.SGD,
}


def build_optimizer(cfg: DictConfig, model: Module) -> optim.Optimizer:
    name = cfg.training.optimizer
    if name not in _OPTIMIZER_REGISTRY:
        raise ValueError(
            f"Optimizer '{name}' not found. "
            f"Available: {list(_OPTIMIZER_REGISTRY.keys())}"
        )
    return _OPTIMIZER_REGISTRY[name](
        model.parameters(),
        lr=cfg.training.lr,
    )


def list_optimizers() -> list[str]:
    return list(_OPTIMIZER_REGISTRY.keys())
