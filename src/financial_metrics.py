"""
Corporate Financial Resilience & Balance Sheet Metrics Engine (v4.0 — Verified Accounting Integrity)
Strict Non-Fabrication & Separation Rules:
  1. Completed-quarter cutoff (`config.MAX_COMPLETED_QUARTER = 2026Q3`) prevents partial-quarter distortion.
  2. Strict 4Q TTM (`min_periods=4`) prevents early-period flow inflation.
  3. Zero Missing-Cash Fabrication: Missing `cash_usd` is NEVER filled with $0 in `net_debt_usd` or
     `invested_capital_usd` (missing cash yields `NaN` rather than falsely overstating net debt).
  4. Negative-EBITDA Leverage Guard: Whenever 4Q TTM EBITDA <= 0, `net_debt_to_ebitda` is `NaN` (`N/M`).
  5. Accurate IAS 21 / TMS 29 Functional Currency Regime: Applies strictly to TRY-functional BIST firms
     (`ASELS, OTKAR, TUPRS, PETKM, FROTO >= 2023Q4`); USD/EUR-functional `THYAO, PGSUS, EREGL` are exempt.
  6. Strict Separation of Reported vs. Imputed Ratios:
       - `altman_z_em`: strictly requires observed `retained_earnings_usd` (`NaN` if missing);
         proxy version (`50% * equity`) is isolated in `altman_z_em_est` with `re_imputed_flag`.
       - `ccc_days`: strictly requires observed `gross_profit_usd`, `receivables_usd`, and `payables_usd`;
         72%-COGS proxy is isolated in `ccc_days_est` with `cogs_imputed_flag`.
       - `ebitda_margin_reported`: strictly requires observed `depreciation_usd`;
         4.5%-revenue D&A proxy is isolated with `da_imputed_flag`.
       - `roic` (period-end IC) & `roic_avg_ic` (2-point average IC) are computed side-by-side.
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
    """Generate firm-level coverage audit and comprehensive v4.0 data reliability & imputation report."""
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
        # True invested capital requires observed debt, equity, AND cash (never fill missing cash/debt with 0)
        inv_cap = grp["total_debt_usd"] + grp["equity_usd"] - grp["cash_usd"]
        debt_cov = float(grp["total_debt_usd"].notna().mean() * 100.0) if "total_debt_usd" in grp.columns else 0.0
        cash_missing_q = int(grp["cash_usd"].isna().sum()) if "cash_usd" in grp.columns else 0
        rev_nonpos = int((grp["revenue_usd"] <= 0).sum()) if "revenue_usd" in grp.columns else 0
        neg_ebitda_ttm_q = int((grp["ebitda_ttm"] <= 0).sum()) if "ebitda_ttm" in grp.columns else 0
        da_imp_q = int(grp["da_imputed_flag"].sum()) if "da_imputed_flag" in grp.columns else 0
        cogs_imp_q = int(grp["cogs_imputed_flag"].sum()) if "cogs_imputed_flag" in grp.columns else 0
        re_miss_q = int(grp["re_imputed_flag"].sum()) if "re_imputed_flag" in grp.columns else 0
        ebit_der_q = int(grp["ebit_derived_flag"].sum()) if "ebit_derived_flag" in grp.columns else 0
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
        if cash_missing_q > 0:
            flags.append(f"{cash_missing_q} missing cash quarters (Net Debt/IC masked)")
        if not complete_cutoff:
            flags.append(f"Ends early at {max_q} (cutoff {max_cutoff})")
        if rev_nonpos > 0:
            flags.append(f"{rev_nonpos} non-positive revenue quarters masked")
        if int((inv_cap <= 0).sum()) > 0:
            flags.append(f"{int((inv_cap <= 0).sum())} non-positive invested-capital quarters")
        if neg_ebitda_ttm_q > 0:
            flags.append(f"{neg_ebitda_ttm_q} negative TTM EBITDA quarters (Net Debt/EBITDA = N/M)")
        if ebit_der_q > 0:
            flags.append(f"{ebit_der_q} EBIT quarters derived via PreTax+Interest proxy")
        if re_miss_q > 0:
            flags.append(f"{re_miss_q} missing retained earnings quarters (primary Altman Z'' = NaN)")
        if da_imp_q > 0:
            flags.append(f"{da_imp_q} D&A quarters imputed (4.5% rev fallback)")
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
            "ebit_derived_q": ebit_der_q,
            "cash_missing_q": cash_missing_q,
            "debt_coverage_pct": round(debt_cov, 1),
            "da_imputed_q": da_imp_q,
            "cogs_imputed_q": cogs_imp_q,
            "re_missing_q": re_miss_q,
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
        logger.info("Saved company_coverage_audit.csv and data_quality_audit.csv (v4.0)")

    return coverage, quality_df


def compute_resilience_metrics(
    panel: pd.DataFrame,
    save: bool = True,
    min_periods_ttm: int = 4,
    max_quarter: str | None = None,
) -> pd.DataFrame:
    """Compute corporate financial resilience ratios with strict reported vs. imputed separation (v4.0)."""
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
    if "ebit_derived_flag" not in df.columns:
        df["ebit_derived_flag"] = 0

    # Strictly separate reported D&A EBITDA from 4.5%-revenue D&A fallback
    df["da_imputed_flag"] = (df["depreciation_usd"].isna() & rev.notna()).astype(int)
    da_reported = df["depreciation_usd"].abs()
    da_with_fallback = da_reported.fillna(rev * 0.045)

    df["ebitda_reported_usd"] = df["operating_income_usd"] + da_reported
    df["ebitda_usd"] = df["operating_income_usd"] + da_with_fallback

    df["gross_margin"] = (df["gross_profit_usd"] / rev) * 100.0
    df["operating_margin"] = (df["operating_income_usd"] / rev) * 100.0
    df["ebitda_margin_reported"] = (df["ebitda_reported_usd"] / rev) * 100.0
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

    # STRICT NON-FABRICATION: Never fill missing cash_usd with $0!
    df["net_debt_usd"] = df["total_debt_usd"] - df["cash_usd"]
    df["ebitda_ttm_nonpos"] = (df["ebitda_ttm"] <= 0).astype(int)
    df["net_debt_to_ebitda_raw"] = df["net_debt_usd"] / df["ebitda_ttm"].where(df["ebitda_ttm"] > 1e-6, np.nan)
    df["net_debt_to_ebitda"] = df["net_debt_to_ebitda_raw"]
    df["cash_ratio"] = df["cash_usd"] / df["current_liabilities_usd"].where(df["current_liabilities_usd"] > 0, np.nan)
    df["current_ratio"] = df["current_assets_usd"] / df["current_liabilities_usd"].where(df["current_liabilities_usd"] > 0, np.nan)

    # Pure stock-based leverage ratios (zero earnings/EBITDA denominator overlap)
    ta = df["total_assets_usd"].where(df["total_assets_usd"] > 0, np.nan)
    total_capital = (df["total_debt_usd"] + df["equity_usd"]).where(lambda s: s > 0, np.nan)
    df["debt_to_assets"] = df["total_debt_usd"] / ta
    df["net_debt_to_cap"] = df["net_debt_usd"] / total_capital

    # Operating Invested Capital: strictly requires observed debt, equity, AND cash
    nopat_ttm = df["ebit_ttm"] * (1.0 - config.STANDARD_TAX_RATE)
    invested_capital = df["total_debt_usd"] + df["equity_usd"] - df["cash_usd"]
    valid_ic = invested_capital.where(invested_capital > 0, np.nan)
    df["invested_capital_usd"] = valid_ic
    ic_lag4 = df.groupby("ticker")["invested_capital_usd"].shift(4)
    avg_ic = ((valid_ic + ic_lag4) / 2.0).where((valid_ic > 0) & (ic_lag4 > 0), np.nan)
    df["roic"] = (nopat_ttm / valid_ic) * 100.0
    df["roic_avg_ic"] = (nopat_ttm / avg_ic) * 100.0
    df["roic_q_ann"] = ((df["operating_income_usd"] * 4.0 * (1.0 - config.STANDARD_TAX_RATE)) / valid_ic) * 100.0

    # Cash Conversion Cycle: primary `ccc_days` requires OBSERVED gross_profit_usd (zero 72% COGS guess!)
    q_days = config.QUARTER_DAYS_CONVENTION
    df["cogs_imputed_flag"] = (df["gross_profit_usd"].isna() & rev.notna()).astype(int)
    cogs_reported = (rev - df["gross_profit_usd"]).where(lambda s: s > 0, np.nan)
    cogs_est = cogs_reported.where(cogs_reported.notna(), rev * 0.72).where(lambda s: s > 0, np.nan)

    dso = (df["receivables_usd"] / rev) * q_days
    dio_rep = (df["inventories_usd"] / cogs_reported) * q_days
    dpo_rep = (df["payables_usd"] / cogs_reported) * q_days
    has_rep_wc = df["receivables_usd"].notna() & df["payables_usd"].notna() & rev.notna() & cogs_reported.notna()
    df["ccc_days"] = np.where(has_rep_wc, dso + dio_rep.fillna(0.0) - dpo_rep, np.nan)

    dio_est = (df["inventories_usd"] / cogs_est) * q_days
    dpo_est = (df["payables_usd"] / cogs_est) * q_days
    has_est_wc = df["receivables_usd"].notna() & df["payables_usd"].notna() & rev.notna() & cogs_est.notna()
    df["ccc_days_est"] = np.where(has_est_wc, dso + dio_est.fillna(0.0) - dpo_est, np.nan)

    # Altman Z''-Score (Altman 2005): primary `altman_z_em` requires OBSERVED retained_earnings_usd (NO 50% equity imputation!)
    tl = df["total_liabilities_usd"].where(df["total_liabilities_usd"] > 0, np.nan)
    x1 = (df["current_assets_usd"] - df["current_liabilities_usd"]) / ta
    df["re_imputed_flag"] = (df["retained_earnings_usd"].isna() & df["equity_usd"].notna()).astype(int)
    x2_reported = df["retained_earnings_usd"] / ta
    x2_imputed = df["retained_earnings_usd"].fillna(df["equity_usd"] * 0.50) / ta
    x3 = df["ebit_ttm"] / ta
    x4 = df["equity_usd"] / tl
    df["altman_z_em"] = 3.25 + 6.56 * x1 + 3.26 * x2_reported + 6.72 * x3 + 1.05 * x4
    df["altman_z_em_est"] = 3.25 + 6.56 * x1 + 3.26 * x2_imputed + 6.72 * x3 + 1.05 * x4

    # Accurate IAS 21 / TMS 29 control: strictly TRY-functional BIST firms from 2023Q4 onward
    df["functional_ccy"] = df["ticker"].map(lambda tk: BIST_FUNCTIONAL_CURRENCY.get(str(tk), "USD"))
    df["is_bist"] = (df["market"] == "BIST").astype(int)
    df["tms29_regime"] = (
        df["ticker"].isin(TRY_FUNCTIONAL_BIST_TICKERS) & (df["quarter"] >= config.TMS29_START_PERIOD)
    ).astype(int)

    ratio_cols = [
        "gross_margin", "operating_margin", "ebitda_margin", "ebitda_margin_reported", "net_margin",
        "net_debt_to_ebitda", "debt_to_assets", "net_debt_to_cap",
        "cash_ratio", "roic", "roic_avg_ic", "roic_q_ann", "ccc_days", "ccc_days_est",
        "altman_z_em", "altman_z_em_est",
    ]
    for col in ratio_cols:
        if col in df.columns:
            df[col] = _winsorize(df[col])

    # Ex-post full-sample standardized Composite Resilience Index (descriptive benchmark, dynamically re-weighted)
    def _z(s: pd.Series) -> pd.Series:
        sd = s.std()
        return (s - s.mean()) / (sd if pd.notna(sd) and sd > 0 else 1.0)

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
    raw_score = weighted_sum / weight_avail.where(weight_avail >= 0.45, np.nan)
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
        logger.info("Computed resilience metrics (v4.0 strict non-imputation, cutoff %s) and saved panel_dataset (%d rows)", cutoff, len(df))

    return df
