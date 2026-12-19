"""
Corporate Financial Resilience & Balance Sheet Metrics Engine (v3.3 Audit-Hardened)
Key Institutional Financial Integrity Rules:
  1. Completed-quarter cutoff (`config.MAX_COMPLETED_QUARTER = 2026Q3`) prevents partial-quarter distortion.
  2. Strict 4Q TTM (`min_periods=4`) prevents early-period flow inflation.
  3. Negative-EBITDA Leverage Guard: Whenever 4Q TTM EBITDA <= 0, `net_debt_to_ebitda` is set to `NaN`
     (displayed as `N/M — Not Meaningful`) rather than producing a misleading negative ratio.
  4. Accurate IAS 21 / TMS 29 Functional Currency Regime: Under Turkish accounting standards, USD/EUR-functional
     BIST companies (THYAO, PGSUS, EREGL) are exempt from TMS 29 inflation accounting; `tms29_regime = 1` applies
     strictly to TRY-functional BIST companies (ASELS, OTKAR, TUPRS, PETKM, FROTO) from 2023Q4 onward.
  5. Missing-Debt ROIC Integrity: `invested_capital` requires non-missing `total_debt_usd` and `equity_usd`
     (never fills missing debt tags with $0, eliminating Ford's artificial denominator shrinkage).
  6. Zero-Overlap Robustness Metrics: Computes pure stock-based leverage (`net_debt_to_cap`, `debt_to_assets`)
     and standalone annualized quarterly ROIC (`roic_q_ann`) alongside 4-quarter lagged ratios (`lag4`).
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

import config
from src.io_utils import save_df

logger = logging.getLogger(__name__)

TRY_FUNCTIONAL_BIST_TICKERS = frozenset({"ASELS", "OTKAR", "TUPRS", "PETKM", "FROTO"})
BIST_FUNCTIONAL_CURRENCY = {
    "ASELS": "TRY",
    "OTKAR": "TRY",
    "TUPRS": "TRY",
    "PETKM": "TRY",
    "FROTO": "TRY",
    "THYAO": "USD",
    "PGSUS": "EUR",
    "EREGL": "USD",
}


def _winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    valid = series.dropna()
    if len(valid) < 10:
        return series
    lo, hi = valid.quantile(lower), valid.quantile(upper)
    return series.clip(lower=lo, upper=hi)


def build_data_quality_audit(panel: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate firm-level coverage audit and comprehensive v3.2 data reliability report."""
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
        inv_cap = grp["total_debt_usd"] + grp["equity_usd"] - grp["cash_usd"].fillna(0.0)
        debt_cov = float(grp["total_debt_usd"].notna().mean() * 100.0) if "total_debt_usd" in grp.columns else 0.0
        rev_nonpos = int((grp["revenue_usd"] <= 0).sum()) if "revenue_usd" in grp.columns else 0
        neg_ebitda_ttm_q = int((grp["ebitda_ttm"] <= 0).sum()) if "ebitda_ttm" in grp.columns else 0
        min_q = str(grp["quarter"].min())
        max_q = str(grp["quarter"].max())
        complete_cutoff = max_q >= max_cutoff
        high_cov = (debt_cov >= 80.0) and (len(grp) >= 40) and complete_cutoff
        primary_source = "İş Yatırım (IAS-21 USD)" if market == "BIST" else "SEC EDGAR XBRL"
        func_ccy = BIST_FUNCTIONAL_CURRENCY.get(str(ticker), "USD")
        tms29_subj = str(ticker) in TRY_FUNCTIONAL_BIST_TICKERS

        flags = []
        if debt_cov < 50.0:
            flags.append(f"Sparse XBRL debt tag ({debt_cov:.1f}% coverage; ROIC/IC masked when debt missing)")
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
            "functional_ccy": func_ccy,
            "tms29_subject": bool(tms29_subj),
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
            "valid_roic_quarters": int(grp["roic"].notna().sum()),
            "neg_ebitda_ttm_q": neg_ebitda_ttm_q,
            "nonpos_invested_cap_q": int((inv_cap <= 0).sum()),
            "quality_notes": "; ".join(flags) if flags else "Clean",
        })
    quality_df = pd.DataFrame(quality_rows)

    if save:
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        coverage.to_csv(config.OUTPUTS_DIR / "company_coverage_audit.csv", index=False)
        quality_df.to_csv(config.OUTPUTS_DIR / "data_quality_audit.csv", index=False)
        logger.info("Saved company_coverage_audit.csv and data_quality_audit.csv (v3.2)")

    return coverage, quality_df


def compute_resilience_metrics(
    panel: pd.DataFrame,
    save: bool = True,
    min_periods_ttm: int = 4,
    max_quarter: str | None = None,
) -> pd.DataFrame:
    """Compute full suite of corporate financial resilience ratios on the quarterly panel (v3.2)."""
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
    df["da_imputed_flag"] = (df["depreciation_usd"].isna() & rev.notna()).astype(int)
    da = df["depreciation_usd"].abs().fillna(rev * 0.045)
    df["ebitda_usd"] = df["operating_income_usd"] + da

    df["gross_margin"] = (df["gross_profit_usd"] / rev) * 100.0
    df["operating_margin"] = (df["operating_income_usd"] / rev) * 100.0
    df["ebitda_margin"] = (df["ebitda_usd"] / rev) * 100.0
    df["net_margin"] = (df["net_income_usd"] / rev) * 100.0

    df["ebitda_ttm"] = df.groupby("ticker")["ebitda_usd"].transform(
        lambda s: s.rolling(4, min_periods=min_periods_ttm).sum()
    )
    df["ebit_ttm"] = df.groupby("ticker")["operating_income_usd"].transform(
        lambda s: s.rolling(4, min_periods=min_periods_ttm).sum()
    )
    df["revenue_ttm"] = df.groupby("ticker")["revenue_usd"].transform(
        lambda s: s.rolling(4, min_periods=min_periods_ttm).sum()
    )

    df["net_debt_usd"] = df["total_debt_usd"] - df["cash_usd"].fillna(0.0)
    df["ebitda_ttm_nonpos"] = (df["ebitda_ttm"] <= 0).astype(int)
    df["net_debt_to_ebitda_raw"] = df["net_debt_usd"] / df["ebitda_ttm"].where(df["ebitda_ttm"] > 1e-6, np.nan)
    df["net_debt_to_ebitda"] = df["net_debt_to_ebitda_raw"]
    df["cash_ratio"] = df["cash_usd"] / df["current_liabilities_usd"].where(df["current_liabilities_usd"] > 0, np.nan)
    df["current_ratio"] = df["current_assets_usd"] / df["current_liabilities_usd"].where(df["current_liabilities_usd"] > 0, np.nan)

    ta = df["total_assets_usd"].where(df["total_assets_usd"] > 0, np.nan)
    total_capital = (df["total_debt_usd"] + df["equity_usd"]).where(lambda s: s > 0, np.nan)
    df["debt_to_assets"] = df["total_debt_usd"] / ta
    df["net_debt_to_cap"] = df["net_debt_usd"] / total_capital

    nopat_ttm = df["ebit_ttm"] * (1.0 - config.STANDARD_TAX_RATE)
    invested_capital = df["total_debt_usd"] + df["equity_usd"] - df["cash_usd"].fillna(0.0)
    valid_ic = invested_capital.where(invested_capital > 0, np.nan)
    df["invested_capital_usd"] = valid_ic
    ic_lag4 = df.groupby("ticker")["invested_capital_usd"].shift(4)
    avg_ic = ((valid_ic + ic_lag4) / 2.0).where((valid_ic > 0) & (ic_lag4 > 0), np.nan)
    df["roic"] = (nopat_ttm / valid_ic) * 100.0
    df["roic_avg_ic"] = (nopat_ttm / avg_ic) * 100.0
    df["roic_q_ann"] = ((df["operating_income_usd"] * 4.0 * (1.0 - config.STANDARD_TAX_RATE)) / valid_ic) * 100.0

    q_days = config.QUARTER_DAYS_CONVENTION
    cogs_q = (rev - df["gross_profit_usd"]).where(df["gross_profit_usd"].notna(), rev * 0.72)
    cogs_q = cogs_q.where(cogs_q > 0, np.nan)
    dso = (df["receivables_usd"] / rev) * q_days
    dio = (df["inventories_usd"] / cogs_q) * q_days
    dpo = (df["payables_usd"] / cogs_q) * q_days
    # Require both trade receivables & trade payables (inventories may legitimately be 0/minimal in aviation)
    has_core_wc = df["receivables_usd"].notna() & df["payables_usd"].notna() & rev.notna() & cogs_q.notna()
    df["ccc_days"] = np.where(has_core_wc, dso + dio.fillna(0.0) - dpo, np.nan)

    tl = df["total_liabilities_usd"].where(df["total_liabilities_usd"] > 0, np.nan)
    x1 = (df["current_assets_usd"] - df["current_liabilities_usd"]) / ta
    df["re_imputed_flag"] = (df["retained_earnings_usd"].isna() & df["equity_usd"].notna()).astype(int)
    x2 = df["retained_earnings_usd"].fillna(df["equity_usd"] * 0.50) / ta
    x3 = df["ebit_ttm"] / ta
    x4 = df["equity_usd"] / tl
    df["altman_z_em"] = 3.25 + 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4

    df["functional_ccy"] = df["ticker"].map(lambda tk: BIST_FUNCTIONAL_CURRENCY.get(str(tk), "USD"))
    df["is_bist"] = (df["market"] == "BIST").astype(int)
    df["tms29_regime"] = (
        df["ticker"].isin(TRY_FUNCTIONAL_BIST_TICKERS) & (df["quarter"] >= config.TMS29_START_PERIOD)
    ).astype(int)

    ratio_cols = [
        "gross_margin", "operating_margin", "ebitda_margin", "net_margin",
        "net_debt_to_ebitda", "debt_to_assets", "net_debt_to_cap",
        "cash_ratio", "roic", "roic_avg_ic", "roic_q_ann", "ccc_days", "altman_z_em",
    ]
    for col in ratio_cols:
        if col in df.columns:
            df[col] = _winsorize(df[col])

    def _z(s: pd.Series) -> pd.Series:
        sd = s.std()
        return (s - s.mean()) / (sd if pd.notna(sd) and sd > 0 else 1.0)

    # Ex-post full-sample standardized Composite Resilience Index (descriptive benchmark — not for out-of-sample forecasting).
    # Dynamically re-weights across observed pillars rather than silently imputing missing ROIC/leverage as 0.0 (mean).
    lev_z = (-_z(df["net_debt_to_ebitda"])).copy()
    distress_mask = (df["ebitda_ttm"] <= 0) & (df["net_debt_usd"] > 0)
    netcash_loss_mask = (df["ebitda_ttm"] <= 0) & (df["net_debt_usd"] <= 0)
    lev_z = lev_z.mask(distress_mask, -2.0).mask(netcash_loss_mask, 0.5)

    pillars = [
        (0.30, lev_z),
        (0.25, _z(df["cash_ratio"])),
        (0.25, _z(df["roic"])),
        (0.20, _z(df["altman_z_em"])),
    ]
    weighted_sum = pd.Series(0.0, index=df.index)
    weight_avail = pd.Series(0.0, index=df.index)
    for w, s in pillars:
        mask = s.notna()
        weighted_sum = weighted_sum + np.where(mask, w * s.fillna(0.0), 0.0)
        weight_avail = weight_avail + np.where(mask, w, 0.0)
    raw_score = (weighted_sum / weight_avail.where(weight_avail >= 0.45, np.nan))
    df["resilience_index"] = 50.0 + 15.0 * raw_score.clip(-3.0, 3.0)

    for col in ["net_debt_to_ebitda", "net_debt_to_cap", "debt_to_assets", "cash_ratio", "resilience_index", "resilience_gov_score"]:
        if col in df.columns:
            df[f"{col}_lag1"] = df.groupby("ticker")[col].shift(1)
    for col in ["net_debt_to_ebitda", "cash_ratio"]:
        if col in df.columns:
            df[f"{col}_lag4"] = df.groupby("ticker")[col].shift(4)

    if save:
        save_df(df, config.DATA_PROCESSED, "panel_dataset", index=False)
        build_data_quality_audit(df, save=True)
        logger.info("Computed resilience metrics (v3.2 IAS-21/TMS-29 + Clean IC + N/M, cutoff %s) and saved panel_dataset (%d rows)", cutoff, len(df))

    return df
