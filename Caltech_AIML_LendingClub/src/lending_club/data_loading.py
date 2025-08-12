from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from .config import DEFAULT_DATA_FILENAMES, project_root


@dataclass
class DatasetInfo:
    path: Path
    num_rows: int
    num_columns: int


def locate_dataset(preferred_path: Optional[str] = None,
                   candidate_filenames: Sequence[str] = DEFAULT_DATA_FILENAMES) -> Path:
    """Locate the dataset file.

    Search order:
      1) If `preferred_path` is provided and exists, use it.
      2) Try known filenames in the current working directory.
      3) Glob for files starting with "loan_data" and ending with ".csv".

    Raises FileNotFoundError if nothing is found.
    """
    root = project_root()

    if preferred_path is not None:
        p = Path(preferred_path)
        if not p.is_absolute():
            p = root / p
        if p.exists():
            return p

    for name in candidate_filenames:
        p = root / name
        if p.exists():
            return p

    # Fall back to a glob search
    candidates = list(root.glob("loan_data*.csv"))
    if candidates:
        # Choose the most recently modified
        candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        return candidates[0]

    raise FileNotFoundError(
        f"Could not find dataset. Looked for {candidate_filenames} and glob 'loan_data*.csv' in {root}"
    )


def load_loan_data(file_path: Optional[str] = None) -> pd.DataFrame:
    """Load the LendingClub dataset with robust path resolution.

    Parameters
    ----------
    file_path: Optional[str]
        Optional path to the dataset. If None, auto-discovery is used.
    """
    path = locate_dataset(file_path)
    df = pd.read_csv(path)
    return df


def summarize_dataframe(df: pd.DataFrame) -> DatasetInfo:
    """Return basic dataset information encapsulated in a dataclass."""
    return DatasetInfo(
        path=Path("<in-memory>") if getattr(df, "__dataframe_path__", None) is None else Path(df.__dataframe_path__),
        num_rows=df.shape[0],
        num_columns=df.shape[1],
    )


