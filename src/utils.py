from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import mean_squared_error


def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error hesaplar."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def append_experiment_log(
    log_path: Path,
    model_name: str,
    params: dict[str, Any],
    rmse_score: float,
) -> None:
    """Deney sonucunu CSV log dosyasına ekler."""
    file_exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["model_name", "params", "rmse"])
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "model_name": model_name,
                "params": params,
                "rmse": rmse_score,
            }
        )

