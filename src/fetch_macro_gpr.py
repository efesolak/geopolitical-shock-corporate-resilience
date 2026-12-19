"""
Macro & Geopolitical Risk Data Fetcher (v4.0 — Zero Paid API Keys Required)
Sources:
  1. Caldara & Iacoviello (2022, updated 2026) GPR Index (GPR, GPRT, GPRA, GPRC_TUR, GPRC_USA)
  2. Federal Reserve Economic Data (FRED) direct CSV endpoints (Brent, VIX, US10Y, DXY)
  3. Yahoo Finance USD/TRY FX rate (fallback normalization for BIST TRY statements)
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import requests

import config
from src.io_utils import save_df

logger = logging.getLogger(__name__)


def download_gpr_monthly(save_path: Path | None = None) -> pd.DataFrame:
    """Download and clean monthly Caldara-Iacoviello GPR dataset (GPR, GPRT, GPRA, GPRC_TUR)."""
    save_path = save_path or (config.DATA_RAW / "data_gpr_export.xls")
    logger.info("Downloading monthly GPR index from %s", config.GPR_MONTHLY_URL)
    resp = requests.get(config.GPR_MONTHLY_URL, timeout=45)
    resp.raise_for_status()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(resp.content)

    raw = pd.read_excel(io.BytesIO(resp.content))
    date_col = next((c for c in raw.columns if str(c).strip().lower() in ("month", "date")), raw.columns[0])
    df = raw.copy()
    df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")

    col_map = {}
    for col in df.columns:
        u = str(col).strip().upper()
        if u == "GPR":
            col_map[col] = "gpr"
        elif u == "GPRT":
            col_map[col] = "gprt"
        elif u == "GPRA":
            col_map[col] = "gpra"
        elif u in ("GPRC_TUR", "GPRC_TR", "GPR_TUR"):
            col_map[col] = "gprc_tur"
        elif u in ("GPRC_USA", "GPRC_US"):
            col_map[col] = "gprc_usa"

    df = df.rename(columns=col_map)
    keep = ["date"] + [c for c in ["gpr", "gprt", "gpra", "gprc_tur", "gprc_usa"] if c in df.columns]
    df = df[keep].copy()
    for c in keep[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[(df["date"] >= config.START_DATE) & (df["date"] <= config.END_DATE)].reset_index(drop=True)
    return df


def download_fred_series(series_id: str, col_name: str) -> pd.DataFrame:
    """Fetch a public FRED time series directly via CSV endpoint (no API key needed)."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    logger.info("Downloading FRED series %s (%s)", series_id, col_name)
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df = df.rename(columns={df.columns[0]: "date", df.columns[1]: col_name})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df = df[(df["date"] >= config.START_DATE) & (df["date"] <= config.END_DATE)]
    return df


def download_usdtry() -> pd.DataFrame:
    """Fetch daily USD/TRY exchange rate via yfinance (handles MultiIndex safely)."""
    import yfinance as yf

    logger.info("Downloading USD/TRY FX rate via yfinance")
    fx = yf.download("TRY=X", start=config.START_DATE, end=config.END_DATE, progress=False, auto_adjust=True)
    if fx is None or fx.empty:
        return pd.DataFrame(columns=["date", "usdtry"])
    if isinstance(fx.columns, pd.MultiIndex):
        close = fx["Close"].iloc[:, 0] if "Close" in fx.columns.get_level_values(0) else fx.iloc[:, 0]
    else:
        close = fx["Close"] if "Close" in fx.columns else fx.iloc[:, 0]
    df = close.reset_index()
    df.columns = ["date", "usdtry"]
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    return df.dropna()


def build_macro_quarterly() -> pd.DataFrame:
    """Merge GPR, FRED macro series, and USD/TRY into a standardized quarterly panel."""
    gpr_m = download_gpr_monthly()
    save_df(gpr_m, config.DATA_PROCESSED, "gpr_monthly", index=False)

    gpr_m["quarter"] = gpr_m["date"].dt.to_period("Q").astype(str)
    gpr_q = gpr_m.groupby("quarter", as_index=False).mean(numeric_only=True)

    macro_dfs = []
    for col_name, fred_id in config.FRED_SERIES.items():
        try:
            s_df = download_fred_series(fred_id, col_name)
            s_df["quarter"] = s_df["date"].dt.to_period("Q").astype(str)
            macro_dfs.append(s_df.groupby("quarter", as_index=False)[col_name].mean())
        except Exception as exc:
            logger.warning("Failed to fetch FRED %s: %s", fred_id, exc)

    try:
        fx_df = download_usdtry()
        if not fx_df.empty:
            fx_df["quarter"] = fx_df["date"].dt.to_period("Q").astype(str)
            macro_dfs.append(fx_df.groupby("quarter", as_index=False)["usdtry"].mean())
    except Exception as exc:
        logger.warning("Failed to fetch USD/TRY: %s", exc)

    out = gpr_q.copy()
    for m_df in macro_dfs:
        out = out.merge(m_df, on="quarter", how="outer")

    out = out.sort_values("quarter").reset_index(drop=True)
    # Restrict quarterly macro panel to completed quarters so Z-scores exclude partial/provisional quarters
    out = out[out["quarter"] <= config.MAX_COMPLETED_QUARTER].reset_index(drop=True)

    for col in ["gpr", "gprt", "gpra", "gprc_tur", "vix"]:
        if col in out.columns:
            std = out[col].std()
            out[f"{col}_z"] = (out[col] - out[col].mean()) / (std if std and std > 0 else 1.0)
            out[f"d_{col}"] = out[col].diff()

    if "brent_usd" in out.columns:
        out["brent_qoq_pct"] = out["brent_usd"].pct_change() * 100.0
        out["ln_brent"] = np.log(out["brent_usd"].clip(lower=1.0))

    save_df(out, config.DATA_PROCESSED, "macro_quarterly", index=False)
    logger.info("Saved macro_quarterly (%d quarters)", len(out))
    return out
