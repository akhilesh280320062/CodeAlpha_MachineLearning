"""Download and cache the Statlog German Credit dataset locally."""

from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_PATH = DATA_DIR / "german_credit.csv"


def download_german_credit(output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    """Fetch the Statlog German Credit dataset from OpenML and save as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    df = dataset.frame.copy()
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    df = download_german_credit()
    print(f"Saved {len(df)} rows x {df.shape[1]} columns to {OUTPUT_PATH}")
    print("Target distribution:")
    print(df["class"].value_counts())
