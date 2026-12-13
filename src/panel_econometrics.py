"""
Panel Econometrics Engine (v2.0 Audited — Zero Imputation Bias + Sector Elasticities)
Uses linearmodels.PanelOLS with Driscoll-Kraay (kernel) standard errors when available,
with automatic fallback to statsmodels Entity Fixed Effects with firm-clustered SEs.

Specifications:
  M1: Baseline Geopolitical Risk -> EBITDA Margin (Full 16-firm panel)
  M2: Threats (GPRT) vs. Acts (GPRA) + Turkey GPR (GPRC_TUR x BIST) -> EBITDA Margin
  M3: Balance Sheet Shield Interactions (GPR x Leverage, Cash, Export Share) -> EBITDA Margin
  M4: Capital Efficiency Shield -> ROIC (Full 16-firm panel, no NLP imputation)
  M5: Corporate Risk-Governance NLP Readiness -> ROIC (Strictly US SEC 10-K subsample)
  Sector Models: Sector-specific GPRT/GPRA/Oil shock sensitivities for C-Suite Simulator
"""

from __future__ import annotations

import json
import logging
from typing import Any
import numpy as np
import pandas as pd
import statsmodels.api as sm

import config

logger = logging.getLogger(__name__)


def _stars(pval: float) -> str:
    if not np.isfinite(pval):
        return ""
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""


def _fit_panel_fe(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    model_name: str,
) -> dict[str, Any]:
    """Fit Entity Fixed Effects panel regression and return structured summary."""
    req = ["ticker", "quarter_idx", y_col] + x_cols
    sub = df[req].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(sub) < 20 or sub["ticker"].nunique() < 2:
        raise ValueError(f"Insufficient observations ({len(sub)}) or firms ({sub['ticker'].nunique()}) for {model_name}")

    # Drop any regressor with zero within-firm variance
    valid_x = []
    for col in x_cols:
        within_std = (sub[col] - sub.groupby("ticker")[col].transform("mean")).std()
        if pd.notna(within_std) and within_std > 1e-9:
            valid_x.append(col)
    if not valid_x:
        raise ValueError(f"No within-firm varying regressors left for {model_name}")

    try:
        from linearmodels.panel import PanelOLS

        panel_idx = sub.set_index(["ticker", "quarter_idx"])
        mod = PanelOLS(panel_idx[y_col], panel_idx[valid_x], entity_effects=True, drop_absorbed=True)
        res = mod.fit(cov_type="kernel", kernel="bartlett")
        params = res.params.to_dict()
        se = res.std_errors.to_dict()
        pvals = res.pvalues.to_dict()
        r2_within = float(res.rsquared_within)
        cov_label = "Driscoll-Kraay (Bartlett)"
    except Exception:
        sub_fe = sub.copy()
        for col in [y_col] + valid_x:
            sub_fe[col] = sub_fe[col] - sub_fe.groupby("ticker")[col].transform("mean")
        res = sm.OLS(sub_fe[y_col], sub_fe[valid_x]).fit(cov_type="cluster", cov_kwds={"groups": sub_fe["ticker"]})
        params = res.params.to_dict()
        se = res.bse.to_dict()
        pvals = res.pvalues.to_dict()
        r2_within = float(res.rsquared)
        cov_label = "Firm-Clustered SE (FE Within)"

    return {
        "model_name": model_name,
        "dep_var": y_col,
        "n_obs": int(len(sub)),
        "n_firms": int(sub["ticker"].nunique()),
        "r2_within": r2_within,
        "cov_type": cov_label,
        "params": {k: float(v) for k, v in params.items()},
        "std_errors": {k: float(v) for k, v in se.items()},
        "pvalues": {k: float(v) for k, v in pvals.items()},
    }


def run_panel_regressions(panel: pd.DataFrame) -> dict[str, Any]:
    """Estimate M1–M5 Fixed Effects panel specifications plus sector-specific elasticities."""
    df = panel.copy().sort_values(["ticker", "quarter"]).reset_index(drop=True)

    q_map = {q: i for i, q in enumerate(sorted(df["quarter"].dropna().unique()))}
    df["quarter_idx"] = df["quarter"].map(q_map)

    # Pre-shock lagged balance sheet interaction terms
    df["gpr_x_lev"] = df["gpr_z"] * df["net_debt_to_ebitda_lag1"]
    df["gpr_x_cash"] = df["gpr_z"] * df["cash_ratio_lag1"]
    df["gpr_x_export"] = df["gpr_z"] * df["export_share_est"]
    df["gprc_tur_x_bist"] = df["gprc_tur_z"] * df["is_bist"]
    df["vix_z"] = (df["vix"] - df["vix"].mean()) / (df["vix"].std() or 1.0)
    df["brent_chg_10"] = df["brent_qoq_pct"].fillna(0.0) / 10.0

    # Zero-imputation governance interaction (strictly observed US 10-K NLP rows)
    if "resilience_gov_score_lag1" in df.columns:
        df["gpr_x_gov"] = df["gpr_z"] * df["resilience_gov_score_lag1"]
    else:
        df["gpr_x_gov"] = np.nan

    specs = [
        (
            "M1_Baseline_EBITDA",
            df,
            "ebitda_margin",
            ["gpr_z", "brent_chg_10", "vix_z", "tms29_regime"],
        ),
        (
            "M2_Threats_vs_Acts",
            df,
            "ebitda_margin",
            ["gprt_z", "gpra_z", "gprc_tur_x_bist", "brent_chg_10", "vix_z", "tms29_regime"],
        ),
        (
            "M3_BalanceSheet_Shield",
            df,
            "ebitda_margin",
            [
                "gprt_z", "gpra_z", "net_debt_to_ebitda_lag1", "cash_ratio_lag1",
                "gpr_x_lev", "gpr_x_cash", "gpr_x_export", "brent_chg_10", "tms29_regime",
            ],
        ),
        (
            "M4_ROIC_Shield",
            df,
            "roic",
            [
                "gprt_z", "gpra_z", "net_debt_to_ebitda_lag1", "cash_ratio_lag1",
                "gpr_x_lev", "gpr_x_cash", "brent_chg_10", "tms29_regime",
            ],
        ),
        (
            "M5_US_Governance_NLP",
            df[df["market"] == "US"].copy(),
            "roic",
            ["gprt_z", "gpra_z", "net_debt_to_ebitda_lag1", "cash_ratio_lag1", "gpr_x_gov", "brent_chg_10"],
        ),
    ]

    results: dict[str, Any] = {}
    for name, sub_df, dep, xs in specs:
        avail_x = [c for c in xs if c in sub_df.columns and sub_df[c].notna().sum() >= 20]
        try:
            results[name] = _fit_panel_fe(sub_df, dep, avail_x, name)
            logger.info("Estimated %s (N=%d, R2_within=%.3f)", name, results[name]["n_obs"], results[name]["r2_within"])
        except Exception as exc:
            logger.warning("Skipping %s: %s", name, exc)

    # Estimate sector-specific shock sensitivities (Defense, Aviation, Energy, Industrials)
    sector_models: dict[str, Any] = {}
    for sec in ["Defense", "Aviation", "Energy", "Industrials"]:
        sec_df = df[df["sector"] == sec].copy()
        try:
            sec_res = _fit_panel_fe(
                sec_df,
                "ebitda_margin",
                ["gprt_z", "gpra_z", "brent_chg_10", "gpr_x_lev", "gpr_x_cash"],
                f"Sector_{sec}",
            )
            sector_models[sec] = sec_res["params"]
        except Exception as exc:
            logger.warning("Sector elasticity skipped for %s: %s", sec, exc)

    export_payload = dict(results)
    export_payload["sector_elasticities"] = sector_models
    (config.OUTPUTS_DIR / "model_coefficients.json").write_text(json.dumps(export_payload, indent=2), encoding="utf-8")

    # Build publication-style Markdown regression table
    all_vars = [
        ("gpr_z", "Global GPR (Z-Score)"),
        ("gprt_z", "GPR Threats — GPRT (Z-Score)"),
        ("gpra_z", "GPR Acts — GPRA (Z-Score)"),
        ("gprc_tur_x_bist", "Turkey GPR × BIST Firm"),
        ("net_debt_to_ebitda_lag1", "Net Debt / EBITDA (t-1)"),
        ("cash_ratio_lag1", "Cash Ratio (t-1)"),
        ("gpr_x_lev", "GPR × Net Debt/EBITDA (t-1)"),
        ("gpr_x_cash", "GPR × Cash Ratio (t-1)"),
        ("gpr_x_export", "GPR × FX/Export Revenue Share"),
        ("gpr_x_gov", "GPR × 10-K Risk-Governance NLP (US)"),
        ("brent_chg_10", "Brent Oil QoQ Surge (+10%)"),
        ("vix_z", "VIX Volatility (Z-Score)"),
        ("tms29_regime", "TMS 29 Inflation Acct. Control"),
    ]

    model_keys = [k for k in ["M1_Baseline_EBITDA", "M2_Threats_vs_Acts", "M3_BalanceSheet_Shield", "M4_ROIC_Shield", "M5_US_Governance_NLP"] if k in results]
    label_map = {
        "M1_Baseline_EBITDA": "(1) Baseline EBITDA",
        "M2_Threats_vs_Acts": "(2) Threats vs Acts",
        "M3_BalanceSheet_Shield": "(3) Balance Sheet Shield",
        "M4_ROIC_Shield": "(4) ROIC Shield",
        "M5_US_Governance_NLP": "(5) US 10-K Gov NLP",
    }
    headers = ["Variable"] + [label_map[k] for k in model_keys]
    cov_used = results[model_keys[0]]["cov_type"] if model_keys else "N/A"
    md_lines = [
        "# Panel Fixed Effects Econometric Results",
        "",
        f"*Estimation Method: Firm Fixed Effects | Standard Errors: {cov_used}*",
        "*Significance levels: *** p<0.01, ** p<0.05, * p<0.10*",
        "",
        "| " + " | ".join(headers) + " |",
        "|---" + "|---:" * len(model_keys) + "|",
    ]

    for var_key, var_label in all_vars:
        row_cells = [f"**{var_label}**"]
        for mk in model_keys:
            m = results[mk]
            if var_key in m["params"]:
                b = m["params"][var_key]
                s = m["std_errors"][var_key]
                st = _stars(m["pvalues"][var_key])
                row_cells.append(f"{b:+.3f}{st} ({s:.3f})")
            else:
                row_cells.append("—")
        md_lines.append("| " + " | ".join(row_cells) + " |")

    md_lines.append("| **Firm Fixed Effects** | " + " | ".join(["Yes"] * len(model_keys)) + " |")
    md_lines.append("| **Observations (Firm-Quarters)** | " + " | ".join(str(results[k]["n_obs"]) for k in model_keys) + " |")
    md_lines.append("| **Firms** | " + " | ".join(str(results[k]["n_firms"]) for k in model_keys) + " |")
    md_lines.append("| **Within R²** | " + " | ".join(f"{results[k]['r2_within']:.3f}" for k in model_keys) + " |")

    (config.OUTPUTS_DIR / "regression_results.md").write_text("\n".join(md_lines), encoding="utf-8")
    return results
