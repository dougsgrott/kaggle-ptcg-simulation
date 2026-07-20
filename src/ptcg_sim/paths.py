"""Locates the downloaded competition data (git-ignored) on disk.

Download it with:
    kaggle competitions download -c pokemon-tcg-ai-battle -p data
    unzip -q data/pokemon-tcg-ai-battle.zip -d data

The path can be overridden with the PTCG_DATA_DIR environment variable,
e.g. for a Kaggle notebook where the dataset is mounted elsewhere.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    override = os.environ.get("PTCG_DATA_DIR")
    return Path(override) if override else REPO_ROOT / "data"


def sample_submission_dir() -> Path:
    return data_dir() / "sample_submission" / "sample_submission"


def cg_package_parent() -> Path:
    """Directory that contains the `cg/` package (the compiled engine + its ctypes bindings)."""
    return sample_submission_dir()


def sample_deck_csv() -> Path:
    return sample_submission_dir() / "deck.csv"


def ensure_cg_importable() -> None:
    """Put the vendored `cg` package on sys.path so `import cg` / `from cg.game import ...` work."""
    parent = str(cg_package_parent())
    if parent not in sys.path:
        sys.path.insert(0, parent)
