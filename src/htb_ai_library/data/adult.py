"""
Adult Census dataset loading and preprocessing.

Downloads directly from UCI ML Repository for reliability.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

__all__ = ["load_adult_census"]

_UCI_ADULT_DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
_UCI_ADULT_TEST_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"

_COLUMN_NAMES = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]


def _download_adult_data(data_dir: str = "./data") -> pd.DataFrame:
    """Download Adult dataset from UCI and return as DataFrame."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    train_file = data_path / "adult.data"
    test_file = data_path / "adult.test"

    # Download if not cached
    if not train_file.exists():
        urllib.request.urlretrieve(_UCI_ADULT_DATA_URL, train_file)
    if not test_file.exists():
        urllib.request.urlretrieve(_UCI_ADULT_TEST_URL, test_file)

    # Load training data
    df_train = pd.read_csv(
        train_file,
        names=_COLUMN_NAMES,
        skipinitialspace=True,
        na_values=["?"]
    )

    # Load test data (skip first row which contains a comment)
    df_test = pd.read_csv(
        test_file,
        names=_COLUMN_NAMES,
        skipinitialspace=True,
        skiprows=1,
        na_values=["?"]
    )

    # Test file has trailing period on income labels, remove it
    df_test["income"] = df_test["income"].str.rstrip(".")

    # Combine datasets
    df = pd.concat([df_train, df_test], ignore_index=True)

    return df


def load_adult_census(
    test_size: float = 0.5,
    random_state: int = 1337,
    data_dir: str = "./data"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Load Adult Census dataset and create train/shadow/eval splits.

    Downloads from UCI ML Repository if not already cached.

    Parameters
    ----------
    test_size : float, optional
        Fraction of data to hold out from target training, by default 0.5.
    random_state : int, optional
        Random seed for reproducibility, by default 1337.
    data_dir : str, optional
        Directory to cache downloaded data, by default "./data".

    Returns
    -------
    X_target : ndarray
        Target model training features.
    y_target : ndarray
        Target model training labels.
    X_shadow : ndarray
        Shadow model training features.
    y_shadow : ndarray
        Shadow model training labels.
    X_attack_eval : ndarray
        Attack evaluation features (non-members).
    y_attack_eval : ndarray
        Attack evaluation labels.
    num_features : int
        Number of input features.
    """
    df = _download_adult_data(data_dir)

    # Separate features and target
    X = df.drop("income", axis=1)
    y = df["income"]

    # Encode categorical columns
    X_processed = X.copy()
    categorical_cols = X_processed.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        le = LabelEncoder()
        X_processed[col] = le.fit_transform(X_processed[col].astype(str))

    X_array = X_processed.values.astype(np.float32)
    X_array = np.nan_to_num(X_array, nan=0.0)

    # Encode target
    le_target = LabelEncoder()
    y_array = le_target.fit_transform(y.astype(str))

    num_features = X_array.shape[1]

    # Split into target training and holdout
    X_target, X_holdout, y_target, y_holdout = train_test_split(
        X_array, y_array, test_size=test_size,
        random_state=random_state, stratify=y_array
    )

    # Split holdout into shadow training and attack evaluation
    X_shadow, X_attack_eval, y_shadow, y_attack_eval = train_test_split(
        X_holdout, y_holdout, test_size=0.5,
        random_state=random_state, stratify=y_holdout
    )

    return X_target, y_target, X_shadow, y_shadow, X_attack_eval, y_attack_eval, num_features
