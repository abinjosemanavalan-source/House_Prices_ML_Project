"""
cross_validation.py
Dataset loading and shared 5-fold KFold cross-validation split generator.
Ensures every AI competitor receives identical raw features and fold indices.
"""

from __future__ import annotations
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


CV_N_SPLITS = 5
CV_SHUFFLE = True
CV_RANDOM_STATE = 42


def load_training_data(raw_dir: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Load train.csv, separate SalePrice, and return (X, y_log)."""
    train_path = raw_dir / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found at {train_path}")

    df = pd.read_csv(train_path)
    if "SalePrice" not in df.columns:
        raise ValueError("Target column 'SalePrice' not found in train.csv")

    X = df.drop(columns=["SalePrice"]).copy()
    y_log = pd.Series(np.log1p(df["SalePrice"].values), index=df.index, name="log_SalePrice")
    return X, y_log


def get_cv_splits(
    n_samples: int,
    n_splits: int = CV_N_SPLITS,
    shuffle: bool = CV_SHUFFLE,
    random_state: int = CV_RANDOM_STATE,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return deterministic KFold (train_idx, val_idx) splits."""
    kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    return [(train_idx, val_idx) for train_idx, val_idx in kf.split(np.arange(n_samples))]

