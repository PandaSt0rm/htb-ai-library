"""
CIFAR-10 dataset loading utilities.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

__all__ = ["get_cifar10_loaders", "get_cifar10_transform"]


def get_cifar10_transform() -> transforms.Compose:
    """Return standard CIFAR-10 normalization transform."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])


def get_cifar10_loaders(
    batch_size: int = 256,
    download: bool = True,
    data_root: str = "./data"
) -> Tuple[torchvision.datasets.CIFAR10, torchvision.datasets.CIFAR10, DataLoader, DataLoader]:
    """
    Load CIFAR-10 dataset and create data loaders.

    Parameters
    ----------
    batch_size : int, optional
        Batch size for data loaders, by default 256.
    download : bool, optional
        Whether to download the dataset if not found, by default True.
    data_root : str, optional
        Root directory for dataset storage, by default "./data".

    Returns
    -------
    train_dataset : CIFAR10
        Training dataset.
    test_dataset : CIFAR10
        Test dataset.
    train_loader : DataLoader
        Training data loader.
    test_loader : DataLoader
        Test data loader.
    """
    transform = get_cifar10_transform()

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=download, transform=transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=download, transform=transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    return train_dataset, test_dataset, train_loader, test_loader
