"""
Dataset registry.

HOW TO ADD A NEW DATASET:
1. Write a factory function _make_<name>(root, train, transform) -> Dataset
2. Add it to _REGISTRY with a string key
3. Add a corresponding YAML in conf/datasets/
That's it. Nothing else needs to change.
"""

from collections.abc import Callable

import torchvision.transforms.v2 as transforms
from torch.utils.data import Dataset
from torchvision.datasets import FashionMNIST

DatasetFactory = Callable[[str, bool, transforms.Compose], Dataset]


def _make_fashionmnist(
    root: str, train: bool, transform: transforms.Compose
) -> Dataset:
    return FashionMNIST(root=root, train=train, download=True, transform=transform)


_REGISTRY: dict[str, DatasetFactory] = {
    "fashionmnist": _make_fashionmnist,
}


def get_dataset(
    name: str, root: str, train: bool, transform: transforms.Compose
) -> Dataset:
    """
    Retrieve a dataset by name from the registry.

    Args:
        name:      Dataset name (must match a key in _REGISTRY and conf/datasets/)
        root:      Root directory where data is stored / will be downloaded
        train:     If True, return training split; else test split
        transform: Transform pipeline to apply

    Returns:
        A PyTorch Dataset

    Raises:
        ValueError: If the dataset name is not in the registry
    """
    if name not in _REGISTRY:
        available = list(_REGISTRY.keys())
        raise ValueError(
            f"Dataset '{name}' not found in registry. Available datasets: {available}"
        )

    return _REGISTRY[name](root=root, train=train, transform=transform)


def list_datasets() -> list[str]:
    """Return all registered dataset names."""
    return list(_REGISTRY.keys())


if __name__ == "__main__":
    get_dataset("fashionmnist", "./data", True, None)
