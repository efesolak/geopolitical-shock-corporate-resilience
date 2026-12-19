"""
Corporate Financial Resilience & Balance Sheet Metrics Engine (v3.1 Final)
Key Financial Integrity Rules:
  1. Completed-quarter cutoff (`config.MAX_COMPLETED_QUARTER = 2026Q3`) prevents partial-quarter distortion.
  2. Strict 4Q TTM (`min_periods=4`) prevents early-period flow inflation.
  3. Negative-EBITDA Leverage Guard: Whenever 4Q TTM EBITDA <= 0, `net_debt_to_ebitda` is set to `NaN`
     (displayed as `N/M — Not Meaningful`) rather than producing a misleading negative ratio that looks
     like net cash. `net_debt_to_ebitda_raw` preserves un-winsorized ratios for transparent display.
  4. Honest Distress Scoring: In `resilience_index`, negative TTM EBITDA combined with positive Net Debt
     receives an explicit distress penalty (-2.0 SD) instead of a neutral 0 or false net-cash bonus.
  5. Standardized 25% marginal corporate tax rate for cross-country ROIC comparability & 90-day WC convention.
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


def build_data_quality_audit(panel: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate firm-level coverage audit and comprehensive v3.1 data reliability report."""
    max_cutoff = getattr(config, "MAX_COMPLETED_QUARTER", "2026Q3")
    coverage = (
        panel.groupby(["market", "sector", "ticker"], as_index=False)
        .agg(
            total_quarters=("quarter", "count"),
            first_quarter=("quarter", "min"),
            last_quarter=("quarter", "max"),
            valid_ebitda=("ebitda_margin", lambda s: int(s.notna().sum())),
            valid_roic=("roic", lambda s: int(s.notna().sum())),
            valid_leverage=("net_debt_to_ebitda", lambda s: int(s.notna().sum())),
            avg_ebitda_pct=("ebitda_margin", "mean"),
            avg_roic_pct=("roic", "mean"),
            avg_lev=("net_debt_to_ebitda", "mean"),
        )
        .round(2)
    )

    quality_rows = []
    for (market, sector, ticker), grp in panel.groupby(["market", "sector", "ticker"]):
        inv_cap = grp["total_debt_usd"].fillna(0.0) + grp["equity_usd"].fillna(0.0) - grp["cash_usd"].fillna(0.0)
        debt_cov = float(grp["total_debt_usd"].notna().mean() * 100.0) if "total_debt_usd" in grp.columns else 0.0
        rev_nonpos = int((grp["revenue_usd"] <= 0).sum()) if "revenue_usd" in grp.columns else 0
        neg_ebitda_ttm_q = int((grp["ebitda_ttm"] <= 0).sum()) if "ebitda_ttm" in grp.columns else 0
        min_q = str(grp["quarter"].min())
        max_q = str(grp["quarter"].max())
        complete_cutoff = max_q >= max_cutoff
        high_cov = (debt_cov >= 80.0) and (len(grp) >= 40) and complete_cutoff
        primary_source = "İş Yatırım (IAS-21 USD)" if market == "BIST" else "SEC EDGAR XBRL"

        flags = []
        if debt_cov < 50.0:
            flags.append(f"Sparse XBRL debt tag ({debt_cov:.1f}% coverage)")
        if not complete_cutoff:
            flags.append(f"Ends early at {max_q} (cutoff {max_cutoff})")
        if rev_nonpos > 0:
            flags.append(f"{rev_nonpos} non-positive revenue quarters masked")
        if int((inv_cap <= 0).sum()) > 0:
            flags.append(f"{int((inv_cap <= 0).sum())} non-positive invested-capital quarters")
        if neg_ebitda_ttm_q > 0:
            flags.append(f"{neg_ebitda_ttm_q} negative TTM EBITDA quarters (Net Debt/EBITDA = N/M)")
        if len(grp) < 40:
            flags.append(f"Shorter quarterly history ({len(grp)}q)")

        quality_rows.append({
            "market": market,
            "sector": sector,
            "ticker": ticker,
            "primary_source": primary_source,
            "quarters": int(len(grp)),
            "min_quarter": min_q,
            "max_quarter": max_q,
            "complete_through_cutoff": bool(complete_cutoff),
            "high_coverage_flag": bool(high_cov),
            "rev_missing_or_nonpos": int(grp["revenue_usd"].isna().sum() + rev_nonpos),
            "ebit_missing": int(grp["operating_income_usd"].isna().sum()),
            "debt_coverage_pct": round(debt_cov, 1),
            "valid_ttm_quarters": int(grp["ebit_ttm"].notna().sum()),
            "neg_ebitda_ttm_q": neg_ebitda_ttm_q,
            "nonpos_invested_cap_q": int((inv_cap <= 0).sum()),
            "quality_notes": "; ".join(flags) if flags else "Clean",
        })
    quality_df = pd.DataFrame(quality_rows)

    if save:
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        coverage.to_csv(config.OUTPUTS_DIR / "company_coverage_audit.csv", index=False)
        quality_df.to_csv(config.OUTPUTS_DIR / "data_quality_audit.csv", index=False)
        logger.info("Saved company_coverage_audit.csv and data_quality_audit.csv")

    return coverage, quality_df


def compute_resilience_metrics(
    panel: pd.DataFrame,
    save: bool = True,
    min_periods_ttm: int = 4,
    max_quarter: str | None = None,
) -> pd.DataFrame:
    """Compute full suite of corporate financial resilience ratios on the quarterly panel."""
    cutoff = max_quarter if max_quarter is not None else getattr(config, "MAX_COMPLETED_QUARTER", "2026Q3")
    df = panel.copy()
    if cutoff and "quarter" in df.columns:
        before_n = len(df)
        df = df[df["quarter"].astype(str) <= cutoff].copy()
        dropped = before_n - len(df)
        if dropped > 0:
            logger.info("Excluded %d incomplete/provisional rows beyond MAX_COMPLETED_QUARTER (%s)", dropped, cutoff)

    df = df.sort_values(["ticker", "quarter"]).reset_index(drop=True)

    rev = df["revenue_usd"].where(df["revenue_usd"] > 0, np.nan)
    da = df["depreciation_usd"].abs().fillna(rev * 0.045)
    df["ebitda_usd"] = df["operating_income_usd"] + da

    df["gross_margin"] = (df["gross_profit_usd"] / rev) * 100.0
    df["operating_margin"] = (df["operating_income_usd"] / rev) * 100.0
    df["ebitda_margin"] = (df["ebitda_usd"] / rev) * 100.0
    df["net_margin"] = (df["net_income_usd"] / rev) * 100.0

    # Strict 4Q TTM flows (min_periods=4)
    df["ebitda_ttm"] = df.groupby("ticker")["ebitda_usd"].transform(
        lambda s: s.rolling(4, min_periods=min_periods_ttm).sum()
    )
    df["ebit_ttm"] = df.groupby("ticker")["operating_income_usd"].transform(
        lambda s: s.rolling(4, min_periods=min_periods_ttm).sum()
    )
    df["revenue_ttm"] = df.groupby("ticker")["revenue_usd"].transform(
        lambda s: s.rolling(4, min_periods=min_periods_ttm).sum()
    )

    # Leverage & Liquidity: Net Debt / EBITDA is N/M (NaN) whenever TTM EBITDA <= 0
    df["net_debt_usd"] = df["total_debt_usd"] - df["cash_usd"].fillna(0.0)
    df["ebitda_ttm_nonpos"] = (df["ebitda_ttm"] <= 0).astype(int)
    df["net_debt_to_ebitda_raw"] = df["net_debt_usd"] / df["ebitda_ttm"].where(df["ebitda_ttm"] > 1e-6, np.nan)
    df["net_debt_to_ebitda"] = df["net_debt_to_ebitda_raw"]
    df["cash_ratio"] = df["cash_usd"] / df["current_liabilities_usd"].where(df["current_liabilities_usd"] > 0, np.nan)
    df["current_ratio"] = df["current_assets_usd"] / df["current_liabilities_usd"].where(df["current_liabilities_usd"] > 0, np.nan)

    # ROIC (%) using standardized marginal tax rate (25%)
    nopat_ttm = df["ebit_ttm"] * (1.0 - config.STANDARD_TAX_RATE)
    invested_capital = df["total_debt_usd"].fillna(0.0) + df["equity_usd"].fillna(0.0) - df["cash_usd"].fillna(0.0)
    df["roic"] = (nopat_ttm / invested_capital.where(invested_capital > 0, np.nan)) * 100.0

    # Cash Conversion Cycle (90-day quarterly convention)
    q_days = config.QUARTER_DAYS_CONVENTION
    cogs_q = (rev - df["gross_profit_usd"]).where(df["gross_profit_usd"].notna(), rev * 0.72)
    cogs_q = cogs_q.where(cogs_q > 0, np.nan)
    dso = (df["receivables_usd"] / rev) * q_days
    dio = (df["inventories_usd"] / cogs_q) * q_days
    dpo = (df["payables_usd"] / cogs_q) * q_days
    has_wc = df[["receivables_usd", "inventories_usd", "payables_usd"]].notna().any(axis=1)
    df["ccc_days"] = np.where(has_wc, dso.fillna(0.0) + dio.fillna(0.0) - dpo.fillna(0.0), np.nan)

    # Altman Z''-Score (Emerging Markets & Cross-Sector Standard, Altman 2005)
    ta = df["total_assets_usd"].where(df["total_assets_usd"] > 0, np.nan)
    tl = df["total_liabilities_usd"].where(df["total_liabilities_usd"] > 0, np.nan)
    x1 = (df["current_assets_usd"] - df["current_liabilities_usd"]) / ta
    x2 = df["retained_earnings_usd"].fillna(df["equity_usd"] * 0.50) / ta
    x3 = df["ebit_ttm"] / ta
    x4 = df["equity_usd"] / tl
    df["altman_z_em"] = 3.25 + 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4

    df["tms29_regime"] = ((df["market"] == "BIST") & (df["quarter"] >= config.TMS29_START_PERIOD)).astype(int)
    df["is_bist"] = (df["market"] == "BIST").astype(int)

    # Winsorize econometric ratios (1st–99th pct) while keeping net_debt_to_ebitda_raw un-clipped for display
    ratio_cols = [
        "gross_margin", "operating_margin", "ebitda_margin", "net_margin",
        "net_debt_to_ebitda", "cash_ratio", "roic", "ccc_days", "altman_z_em",
    ]
    for col in ratio_cols:
        if col in df.columns:
            df[col] = _winsorize(df[col])

    # Composite Balance Sheet Resilience Index (0–100) with honest distress penalty for negative TTM EBITDA + positive Net Debt
    def _z(s: pd.Series) -> pd.Series:
        sd = s.std()
        return (s - s.mean()) / (sd if pd.notna(sd) and sd > 0 else 1.0)

    lev_z = (-_z(df["net_debt_to_ebitda"])).copy()
    distress_mask = (df["ebitda_ttm"] <= 0) & (df["net_debt_usd"] > 0)
    netcash_loss_mask = (df["ebitda_ttm"] <= 0) & (df["net_debt_usd"] <= 0)
    lev_z = lev_z.mask(distress_mask, -2.0).mask(netcash_loss_mask, 0.5).fillna(0.0)

    raw_score = (
        0.30 * lev_z
        + 0.25 * _z(df["cash_ratio"]).fillna(0.0)
        + 0.25 * _z(df["roic"]).fillna(0.0)
        + 0.20 * _z(df["altman_z_em"]).fillna(0.0)
    )
    df["resilience_index"] = 50.0 + 15.0 * raw_score.clip(-3.0, 3.0)

    for col in ["net_debt_to_ebitda", "cash_ratio", "resilience_index", "resilience_gov_score"]:
        if col in df.columns:
            df[f"{col}_lag1"] = df.groupby("ticker")[col].shift(1)

    if save:
        save_df(df, config.DATA_PROCESSED, "panel_dataset", index=False)
        build_data_quality_audit(df, save=True)
        logger.info("Computed resilience metrics (v3.1 N/M guard, cutoff %s) and saved panel_dataset (%d rows)", cutoff, len(df))

    return df
