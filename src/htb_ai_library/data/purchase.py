"""
Purchase-100 dataset loading and splitting.

Purchase-100 is the shopping-history dataset used by Shokri et al. (2017) to
demonstrate membership inference. Each record holds 600 binary purchase
indicators, and the label is one of 100 customer clusters. The high feature
count and large class count make each prediction vector far more informative
about the individual behind it than a low-dimensional binary task, which is
why membership inference succeeds here.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np

__all__ = ["load_purchase100"]

_PURCHASE_URL = (
    "https://github.com/privacytrustlab/datasets/raw/master/dataset_purchase.tgz"
)
_NUM_FEATURES = 600
_NUM_CLASSES = 100


def _download_purchase_data(data_dir: str = "./data") -> Tuple[np.ndarray, np.ndarray]:
    """Download Purchase-100 if needed and return (features, labels)."""
    path = Path(data_dir)
    path.mkdir(parents=True, exist_ok=True)

    cache = path / "purchase100.npz"
    if cache.exists():
        blob = np.load(cache)
        return blob["X"], blob["y"]

    archive = path / "dataset_purchase.tgz"
    raw = path / "dataset_purchase"

    if not raw.exists():
        if not archive.exists():
            urllib.request.urlretrieve(_PURCHASE_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extract("dataset_purchase", path=path)

    table = np.loadtxt(raw, delimiter=",", dtype=np.int16)
    X = table[:, 1:].astype(np.uint8)
    y = (table[:, 0] - 1).astype(np.int64)  # shipped labels are 1-100

    np.savez_compressed(cache, X=X, y=y)
    return X, y


def load_purchase100(
    target_size: int = 5000,
    shadow_pool_size: int = 10000,
    eval_pool_size: int = 10000,
    random_state: int = 1337,
    data_dir: str = "./data",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, int, int]:
    """
    Load Purchase-100 and create three disjoint splits for membership inference.

    Parameters
    ----------
    target_size : int, optional
        Records used to train the target model. These are the members,
        by default 10000.
    shadow_pool_size : int, optional
        Records reserved for shadow models. Each shadow model splits this pool
        in half, so a pool of twice `target_size` gives every shadow model the
        same training-set size as the target. By default 20000.
    eval_pool_size : int, optional
        Records reserved as non-members for attack evaluation, by default 20000.
    random_state : int, optional
        Seed for the split, by default 1337.
    data_dir : str, optional
        Directory to cache the downloaded data, by default "./data".

    Returns
    -------
    X_target : ndarray
        Target model training features (members).
    y_target : ndarray
        Target model training labels.
    X_shadow : ndarray
        Shadow pool features.
    y_shadow : ndarray
        Shadow pool labels.
    X_attack_eval : ndarray
        Attack evaluation features (non-members).
    y_attack_eval : ndarray
        Attack evaluation labels.
    num_features : int
        Number of input features (600).
    num_classes : int
        Number of output classes (100).

    Raises
    ------
    ValueError
        If the requested splits exceed the size of the dataset.
    """
    X, y = _download_purchase_data(data_dir)

    needed = target_size + shadow_pool_size + eval_pool_size
    if needed > len(X):
        raise ValueError(
            f"requested {needed} records but Purchase-100 holds {len(X)}"
        )

    rng = np.random.default_rng(random_state)
    order = rng.permutation(len(X))

    a = order[:target_size]
    b = order[target_size:target_size + shadow_pool_size]
    c = order[target_size + shadow_pool_size:needed]

    X = X.astype(np.float32)
    return (X[a], y[a], X[b], y[b], X[c], y[c], _NUM_FEATURES, _NUM_CLASSES)
