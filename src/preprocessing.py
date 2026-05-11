from __future__ import annotations

import pandas as pd


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Sayısal sütunları medyan, kategorik sütunları mod ile doldurur."""
    result = df.copy()

    numeric_columns = result.select_dtypes(include="number").columns
    categorical_columns = result.select_dtypes(exclude="number").columns

    for column in numeric_columns:
        result[column] = result[column].fillna(result[column].median())

    for column in categorical_columns:
        if result[column].mode().empty:
            result[column] = result[column].fillna("Unknown")
        else:
            result[column] = result[column].fillna(result[column].mode()[0])

    return result


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Kategorik sütunları one-hot encoding ile modele hazırlar."""
    return pd.get_dummies(df, drop_first=True)


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Temel eksik veri doldurma ve kategorik dönüştürme adımlarını uygular."""
    df = fill_missing_values(df)
    df = encode_categorical_features(df)
    return df

