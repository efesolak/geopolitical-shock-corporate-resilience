"""Resilient DataFrame I/O helper (always writes CSV + writes Parquet when pyarrow is available)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def save_df(df: pd.DataFrame, directory: Path, stem: str, index: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"{stem}.csv"
    pq_path = directory / f"{stem}.parquet"
    df.to_csv(csv_path, index=index)
    try:
        df.to_parquet(pq_path, index=index)
    except Exception:
        if pq_path.exists():
            pq_path.unlink(missing_ok=True)
    return csv_path


def load_df(directory: Path, stem: str, **csv_kwargs) -> pd.DataFrame:
    pq = directory / f"{stem}.parquet"
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except Exception:
            pass
    return pd.read_csv(directory / f"{stem}.csv", **csv_kwargs)
