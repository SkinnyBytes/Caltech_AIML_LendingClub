from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def histograms(df: pd.DataFrame, columns: Iterable[str], bins: int = 20, figsize=(6, 4)) -> None:
    for col in columns:
        plt.figure(figsize=figsize)
        df[col].plot(kind="hist", bins=bins, title=col)
        sns.despine()
        plt.tight_layout()
        plt.show()


def categorical_counts(df: pd.DataFrame, column: str, figsize=(8, 4)) -> None:
    plt.figure(figsize=figsize)
    df[column].value_counts().sort_values().plot(kind="barh", color=sns.color_palette("Dark2"))
    plt.title(column)
    sns.despine()
    plt.tight_layout()
    plt.show()


