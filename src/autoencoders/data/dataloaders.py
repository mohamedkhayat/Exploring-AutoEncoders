import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, random_split

from autoencoders.data.datasets import get_dataset
from autoencoders.data.transforms import get_transforms


def get_dataloaders(
    cfg: DictConfig,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train, val, and test dataloaders from a Hydra config.

    Expects cfg.dataset to have:
        name:        str   — dataset name (must be in registry)
        img_size:    int   — spatial resize target
        in_channels: int   — 1 for grayscale, 3 for RGB
        batch_size:  int
        num_workers: int
        val_split:   float — fraction of training data for validation (e.g. 0.2)
        seed:        int   — for reproducible train/val split
        data_dir:    str   — where to store/look for data
        norm_mean:   list  — (optional) per-channel normalization mean
        norm_std:    list  — (optional) per-channel normalization std

    Returns:
        (train_loader, val_loader, test_loader)
    """
    transform = get_transforms(
        img_size=cfg.dataset.img_size,
        in_channels=cfg.dataset.in_channels,
        mean=cfg.dataset.get("norm_mean"),
        std=cfg.dataset.get("norm_std"),
    )

    train_full = get_dataset(
        name=cfg.dataset.name,
        root=cfg.dataset.data_dir,
        train=True,
        transform=transform,
    )
    test_ds = get_dataset(
        name=cfg.dataset.name,
        root=cfg.dataset.data_dir,
        train=False,
        transform=transform,
    )

    n_total = len(train_full)
    n_val = int(n_total * cfg.dataset.val_split)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(cfg.dataset.seed)
    train_ds, val_ds = random_split(
        train_full,
        lengths=[n_train, n_val],
        generator=generator,
    )

    pin_memory = torch.cuda.is_available()

    shared_kwargs = dict(
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
        pin_memory=pin_memory,
        persistent_workers=cfg.dataset.num_workers > 0,
    )

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        drop_last=True,
        **shared_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        drop_last=False,
        **shared_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        shuffle=False,
        drop_last=False,
        **shared_kwargs,
    )

    return train_loader, val_loader, test_loader
