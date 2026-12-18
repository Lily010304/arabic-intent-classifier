"""Load the ArBanking77 splits (SinaLab, Birzeit University, CC BY-SA 4.0)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PREFIX = "Banking77_Arabized_"
TRAIN = "MSA_PAL_train"
VAL = "MSA_PAL_val"
# Test sets by dialect. The training data holds Modern Standard Arabic and Palestinian, so the
# other three dialects are never seen during training.
TEST_SETS = {
    "msa": "MSA_test",
    "palestinian": "PAL_test",
    "saudi": "Saudi_test",
    "moroccan": "Moroccan_test",
    "tunisian": "Tunisian_test",
}
SEEN_DIALECTS = ("msa", "palestinian")


class DataError(Exception):
    """A dataset file is missing or does not have the expected columns."""


def load_split(data_dir: str | Path, name: str) -> pd.DataFrame:
    path = Path(data_dir) / f"{PREFIX}{name}.csv"
    if not path.exists():
        raise DataError(f"{path} not found. Run: uv run python scripts/download_data.py")
    df = pd.read_csv(path)
    if not {"label", "text"} <= set(df.columns):
        raise DataError(f"{path} must have 'label' and 'text' columns, found {list(df.columns)}")
    df = df.dropna(subset=["label", "text"]).copy()
    df["label"] = df["label"].astype(str).str.strip()
    df["text"] = df["text"].astype(str)
    return df.reset_index(drop=True)


def load_test_sets(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    return {dialect: load_split(data_dir, name) for dialect, name in TEST_SETS.items()}


def label_list(*frames: pd.DataFrame) -> list[str]:
    return sorted(set().union(*(set(f["label"]) for f in frames)))
