from __future__ import annotations

from typing import Iterable, Optional, Sequence

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def print_dataset_overview(df: pd.DataFrame) -> None:
    print(f"Dataset size: {df.shape}")
    print("\nData types:")
    print(df.dtypes)
    print("\nType counts:")
    print(df.dtypes.value_counts())


def compute_cardinality(df: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> pd.Series:
    """Compute unique value counts per column.

    If `columns` is None, computes for all columns.
    """
    cols = columns if columns is not None else df.columns
    return df[list(cols)].nunique(dropna=False).sort_values(ascending=False)


def plot_categorical_counts(df: pd.DataFrame, column: str, figsize=(8, 4)) -> None:
    plt.figure(figsize=figsize)
    df[column].value_counts().sort_values().plot(kind="barh", color=sns.color_palette("Dark2"))
    plt.title(column)
    sns.despine()
    plt.tight_layout()
    plt.show()


def plot_histograms(df: pd.DataFrame, columns: Iterable[str], bins: int = 20, figsize=(6, 4)) -> None:
    for col in columns:
        plt.figure(figsize=figsize)
        df[col].plot(kind="hist", bins=bins, title=col)
        sns.despine()
        plt.tight_layout()
        plt.show()


def correlation_heatmap(df: pd.DataFrame, figsize=(10, 8), annot: bool = False) -> None:
    plt.figure(figsize=figsize)
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=annot, cmap="vlag", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()


