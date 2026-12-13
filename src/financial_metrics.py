"""
Corporate Financial Resilience & Balance Sheet Metrics Engine (v2.0)
Computes:
  - Profitability: Gross Margin, Operating Margin, EBITDA Margin, ROIC (TTM)
  - Liquidity & Working Capital: Cash Ratio, Current Ratio, Cash Conversion Cycle (CCC)
  - Solvency & Distress: Net Debt / EBITDA (TTM), Altman Z''-Score (Emerging Markets / Non-Mfg Standard)
  - Accounting Regime Control: TMS 29 (IAS 29) Hyperinflation Flag for BIST (>= 2023Q4)
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

import config
from src.io_utils import save_df

logger = logging.getLogger(__name__)


def _winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    valid = series.dropna()
    if len(valid) < 10:
        return series
    lo, hi = valid.quantile(lower), valid.quantile(upper)
    return series.clip(lower=lo, upper=hi)


def compute_resilience_metrics(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute full suite of corporate financial resilience ratios on the quarterly panel."""
    df = panel.copy().sort_values(["ticker", "quarter"]).reset_index(drop=True)

    # Guard against non-positive revenue artifacts (e.g., TMS 29 restatement edge quarters)
    rev = df["revenue_usd"].where(df["revenue_usd"] > 0, np.nan)

    # D&A: prefer reported depreciation, conservative 4.5% of revenue fallback only when missing
    da = df["depreciation_usd"].abs().fillna(rev * 0.045)
    df["ebitda_usd"] = df["operating_income_usd"] + da

    # 1. Quarterly Margins (%)
    df["gross_margin"] = (df["gross_profit_usd"] / rev) * 100.0
    df["operating_margin"] = (df["operating_income_usd"] / rev) * 100.0
    df["ebitda_margin"] = (df["ebitda_usd"] / rev) * 100.0
    df["net_margin"] = (df["net_income_usd"] / rev) * 100.0

    # 2. Trailing Twelve Months (TTM) Flows for Stock-to-Flow Ratios
    df["ebitda_ttm"] = df.groupby("ticker")["ebitda_usd"].transform(lambda s: s.rolling(4, min_periods=2).sum())
    df["ebit_ttm"] = df.groupby("ticker")["operating_income_usd"].transform(lambda s: s.rolling(4, min_periods=2).sum())
    df["revenue_ttm"] = df.groupby("ticker")["revenue_usd"].transform(lambda s: s.rolling(4, min_periods=2).sum())

    # 3. Leverage & Liquidity
    df["net_debt_usd"] = df["total_debt_usd"] - df["cash_usd"].fillna(0.0)
    df["net_debt_to_ebitda"] = df["net_debt_usd"] / df["ebitda_ttm"].where(df["ebitda_ttm"].abs() > 1e-6, np.nan)
    df["cash_ratio"] = df["cash_usd"] / df["current_liabilities_usd"].where(df["current_liabilities_usd"] > 0, np.nan)
    df["current_ratio"] = df["current_assets_usd"] / df["current_liabilities_usd"].where(df["current_liabilities_usd"] > 0, np.nan)

    # 4. Return on Invested Capital (ROIC %)
    nopat_ttm = df["ebit_ttm"] * (1.0 - 0.25)
    invested_capital = df["total_debt_usd"].fillna(0.0) + df["equity_usd"].fillna(0.0) - df["cash_usd"].fillna(0.0)
    df["roic"] = (nopat_ttm / invested_capital.where(invested_capital > 0, np.nan)) * 100.0

    # 5. Cash Conversion Cycle (Days)
    cogs_q = (rev - df["gross_profit_usd"]).where(df["gross_profit_usd"].notna(), rev * 0.72)
    cogs_q = cogs_q.where(cogs_q > 0, np.nan)
    dso = (df["receivables_usd"] / rev) * 90.0
    dio = (df["inventories_usd"] / cogs_q) * 90.0
    dpo = (df["payables_usd"] / cogs_q) * 90.0
    has_wc = df[["receivables_usd", "inventories_usd", "payables_usd"]].notna().any(axis=1)
    df["ccc_days"] = np.where(has_wc, dso.fillna(0.0) + dio.fillna(0.0) - dpo.fillna(0.0), np.nan)

    # 6. Altman Z''-Score (Emerging Markets & Cross-Sector Standard, Altman 2005)
    ta = df["total_assets_usd"].where(df["total_assets_usd"] > 0, np.nan)
    tl = df["total_liabilities_usd"].where(df["total_liabilities_usd"] > 0, np.nan)
    x1 = (df["current_assets_usd"] - df["current_liabilities_usd"]) / ta
    x2 = df["retained_earnings_usd"].fillna(df["equity_usd"] * 0.50) / ta
    x3 = df["ebit_ttm"] / ta
    x4 = df["equity_usd"] / tl
    df["altman_z_em"] = 3.25 + 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4

    # 7. Accounting Regime Control: TMS 29 Hyperinflation Accounting for BIST >= 2023Q4
    df["tms29_regime"] = ((df["market"] == "BIST") & (df["quarter"] >= config.TMS29_START_PERIOD)).astype(int)
    df["is_bist"] = (df["market"] == "BIST").astype(int)

    # 8. Winsorize extreme ratio outliers (1st–99th pct) to guard econometric inference
    ratio_cols = [
        "gross_margin", "operating_margin", "ebitda_margin", "net_margin",
        "net_debt_to_ebitda", "cash_ratio", "roic", "ccc_days", "altman_z_em",
    ]
    for col in ratio_cols:
        if col in df.columns:
            df[col] = _winsorize(df[col])

    # 9. Composite Balance Sheet Resilience Index (0–100 scale, higher = more shock-proof)
    def _z(s: pd.Series) -> pd.Series:
        sd = s.std()
        return ((s - s.mean()) / (sd if pd.notna(sd) and sd > 0 else 1.0)).fillna(0.0)

    raw_score = 0.30 * (-_z(df["net_debt_to_ebitda"])) + 0.25 * _z(df["cash_ratio"]) + 0.25 * _z(df["roic"]) + 0.20 * _z(df["altman_z_em"])
    df["resilience_index"] = 50.0 + 15.0 * raw_score.clip(-3.0, 3.0)

    # Pre-shock lagged balance sheet controls (t-1) to mitigate simultaneity/endogeneity bias
    for col in ["net_debt_to_ebitda", "cash_ratio", "resilience_index", "resilience_gov_score"]:
        if col in df.columns:
            df[f"{col}_lag1"] = df.groupby("ticker")[col].shift(1)

    save_df(df, config.DATA_PROCESSED, "panel_dataset", index=False)
    logger.info("Computed resilience metrics and saved panel_dataset (%d rows)", len(df))
    return df
