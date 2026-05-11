from __future__ import annotations

import pandas as pd


def add_sleep_score(df: pd.DataFrame) -> pd.DataFrame:
    """Uyku süresi ve uyku kalitesi varsa basit bir uyku skoru üretir."""
    result = df.copy()
    if {"sleep_duration", "sleep_quality"}.issubset(result.columns):
        result["sleep_score"] = result["sleep_duration"] * result["sleep_quality"]
    return result


def add_physical_load(df: pd.DataFrame) -> pd.DataFrame:
    """Aktivite ve yorgunluk bilgisi varsa fiziksel yük değişkeni üretir."""
    result = df.copy()
    if {"physical_activity", "fatigue"}.issubset(result.columns):
        result["physical_load"] = result["physical_activity"] * result["fatigue"]
    return result


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model öncesi türetilmiş değişkenleri ekler."""
    df = add_sleep_score(df)
    df = add_physical_load(df)
    return df

