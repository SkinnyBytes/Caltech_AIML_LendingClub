from pathlib import Path
from typing import List


# Candidate dataset filenames to look for in the workspace
DEFAULT_DATA_FILENAMES: List[str] = [
    "loan_data.csv",
    "loan_data (2).csv",
    "input.csv",
]


def project_root() -> Path:
    """Return the current working directory as project root.

    In notebook environments, this resolves to the directory where the
    notebook kernel is running.
    """
    return Path.cwd()


