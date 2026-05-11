from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


def split_features_target(
    df: pd.DataFrame,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Veriyi X/y olarak ayırır."""
    return df.drop(columns=[target_column]), df[target_column]


def train_baseline_model(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
    **model_params: Any,
) -> RandomForestRegressor:
    """İlk karşılaştırma için RandomForestRegressor eğitir."""
    model = RandomForestRegressor(random_state=random_state, **model_params)
    model.fit(X, y)
    return model


def make_validation_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Train/validation ayrımı oluşturur."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

