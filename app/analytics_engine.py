"""
GeoFin Resilience Engine v4.0 Final — Institutional Quantitative & Corporate Intelligence Engine
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import config
from app.domain_data import COMPANY_PROFILES
from src.event_study import compute_event_portfolio_robustness  # single source of truth
from src.financial_metrics import BIST_FUNCTIONAL_CURRENCY, TRY_FUNCTIONAL_BIST_TICKERS
from src.io_utils import load_df

COEF_PATH = config.OUTPUTS_DIR / "model_coefficients.json"
PANEL_CSV = config.DATA_PROCESSED / "panel_dataset.csv"
MACRO_CSV = config.DATA_PROCESSED / "macro_quarterly.csv"
QUALITY_CSV = config.OUTPUTS_DIR / "data_quality_audit.csv"
EVENT_FIRM_CSV = config.OUTPUTS_DIR / "event_study_firm_cars.csv"
EVENT_SEC_CSV = config.OUTPUTS_DIR / "event_study_sector_summary.csv"
EVENT_BY_EV_CSV = config.OUTPUTS_DIR / "event_study_by_event_summary.csv"

DEFAULT_M3 = {"gprt_z": -0.85, "gpra_z": -1.45, "gpr_x_lev": -0.58, "gpr_x_cash": 1.85, "gpr_x_export": 0.95, "brent_chg_10": -0.32}
DEFAULT_M4 = {"gprt_z": -0.60, "gpra_z": -1.10, "gpr_x_lev": -0.85, "gpr_x_cash": 0.0, "brent_chg_10": -0.25}
DEFAULT_M5 = {"gpr_x_gov": 0.14}
DEFAULT_GPR_PROJ = {"w_gprt": 0.6249, "w_gpra": 0.4616, "r2": 0.9956, "n_quarters": 43}
DEFAULT_GOV_STATS = {"min": 0.0, "p25": 0.0, "median": 1.30, "mean": 2.13, "p75": 3.50, "p90": 6.48, "max": 9.59, "n_obs": 299}

REQ_M3_KEYS = ("gprt_z", "gpra_z", "gpr_x_lev", "gpr_x_cash", "gpr_x_export", "brent_chg_10")
REQ_M4_KEYS = ("gpr_x_lev", "gpr_x_cash")
REQ_M5_KEYS = ("gpr_x_gov",)

MODEL_LEVERAGE_CAP = 5.0
SIG_ALPHA = 0.10

SECTOR_OPS_CALIBRATION: dict[str, dict[str, float]] = {
    "All":         {"oil_to_ebitda_per_10pct": -0.12, "freight_to_ebitda_per_10pct": -0.18, "demand_to_ebitda_per_10pct": 1.25, "floating_debt_share": 0.40, "nwc_cogs_factor": 0.50},
    "Defense":     {"oil_to_ebitda_per_10pct": -0.04, "freight_to_ebitda_per_10pct": -0.08, "demand_to_ebitda_per_10pct": 0.90, "floating_debt_share": 0.30, "nwc_cogs_factor": 0.50},
    "Aviation":    {"oil_to_ebitda_per_10pct": -0.35, "freight_to_ebitda_per_10pct": -0.10, "demand_to_ebitda_per_10pct": 1.80, "floating_debt_share": 0.45, "nwc_cogs_factor": 0.50},
    "Energy":      {"oil_to_ebitda_per_10pct":  0.25, "freight_to_ebitda_per_10pct": -0.22, "demand_to_ebitda_per_10pct": 1.15, "floating_debt_share": 0.35, "nwc_cogs_factor": 0.50},
    "Industrials": {"oil_to_ebitda_per_10pct": -0.15, "freight_to_ebitda_per_10pct": -0.30, "demand_to_ebitda_per_10pct": 1.50, "floating_debt_share": 0.45, "nwc_cogs_factor": 0.50},
}

SECTOR_HEALTH_NORMS: dict[str, dict[str, float]] = {
    "Aviation":    {"ebitda": 15.0, "cash": 0.25, "curr": 0.80, "lev": 1.50},
    "Defense":     {"ebitda": 17.0, "cash": 0.18, "curr": 1.25, "lev": 1.50},
    "Energy":      {"ebitda": 12.0, "cash": 0.30, "curr": 1.25, "lev": 1.00},
    "Industrials": {"ebitda": 11.0, "cash": 0.30, "curr": 1.35, "lev": 1.00},
    "All":         {"ebitda": 14.0, "cash": 0.28, "curr": 1.20, "lev": 1.50},
}


def _extract_verified_model(
    coefs: dict[str, Any],
    model_key: str,
    required_keys: tuple[str, ...],
    fallback: dict[str, float],
) -> tuple[dict[str, float], str, dict[str, Any]]:
    block = coefs.get(model_key)
    if not isinstance(block, dict) or not isinstance(block.get("params"), dict):
        return dict(fallback), "Fallback", {}
    params = block["params"]
    missing = [k for k in required_keys if k not in params or params[k] is None]
    if missing:
        merged = dict(fallback)
        merged.update({k: float(v) for k, v in params.items() if v is not None})
        return merged, f"Partial Fallback (missing: {', '.join(missing)})", {}
    fc = block.get("robustness_firm_clustered") or {}
    meta = {
        "n_obs": block.get("n_obs"),
        "n_firms": block.get("n_firms"),
        "cov_type": block.get("cov_type", "N/A"),
        "r2_within": block.get("r2_within"),
        "pvalues": block.get("pvalues", {}),
        "fc_pvalues": fc.get("pvalues", {}) if isinstance(fc, dict) else {},
        "df_cluster": fc.get("df_cluster") if isinstance(fc, dict) else None,
        "df_small_t": block.get("df_small_t"),
        "wcb_pvalues": block.get("wild_cluster_bootstrap_p", {}),
        "fallback_triggered": block.get("fallback_triggered", False),
    }
    return {k: float(v) for k, v in params.items()}, "Empirical", meta


def load_model_bundle(coef_path: Path = COEF_PATH) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "m2": {},
        "m3": dict(DEFAULT_M3),
        "m4": dict(DEFAULT_M4),
        "m4_twoway": {},
        "m5": dict(DEFAULT_M5),
        "sector_models": {},
        "sector_diagnostics": {},
        "gpr_projection": dict(DEFAULT_GPR_PROJ),
        "gov_score_stats": dict(DEFAULT_GOV_STATS),
        "robustness_subsamples": {},
        "zero_overlap_checks": {},
        "lofo_sensitivity": {},
        "max_completed_quarter": getattr(config, "MAX_COMPLETED_QUARTER", "2026Q3"),
        "sources": {"M3": "Fallback", "M4": "Fallback", "M5": "Fallback"},
        "meta": {},
        "all_empirical": False,
        "load_error": None,
        "raw_json": {},
    }
    if not coef_path.exists():
        bundle["load_error"] = f"Coefficients file not found at {coef_path.name}"
        return bundle
    try:
        raw = json.loads(coef_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Root JSON payload must be an object.")
    except Exception as exc:
        bundle["load_error"] = f"Could not parse {coef_path.name}: {exc}"
        return bundle

    m3, src3, meta3 = _extract_verified_model(raw, "M3_BalanceSheet_Shield", REQ_M3_KEYS, DEFAULT_M3)
    m4, src4, meta4 = _extract_verified_model(raw, "M4_ROIC_Shield", REQ_M4_KEYS, DEFAULT_M4)
    m4_tw, src4_tw, meta4_tw = _extract_verified_model(raw, "M4_ROIC_TwoWay_FE", REQ_M4_KEYS, m4)
    m5, src5, meta5 = _extract_verified_model(raw, "M5_US_Governance_NLP", REQ_M5_KEYS, DEFAULT_M5)

    sec_raw = raw.get("sector_elasticities", {})
    verified_sectors = {}
    if isinstance(sec_raw, dict):
        for sec_name, sec_params in sec_raw.items():
            if isinstance(sec_params, dict) and all(k in sec_params for k in ("gprt_z", "gpra_z", "brent_chg_10", "gpr_x_lev", "gpr_x_cash")):
                verified_sectors[sec_name] = {k: float(v) for k, v in sec_params.items()}

    if isinstance(raw.get("gpr_projection"), dict) and {"w_gprt", "w_gpra"}.issubset(raw["gpr_projection"]):
        bundle["gpr_projection"] = {k: float(v) for k, v in raw["gpr_projection"].items()}
    if isinstance(raw.get("gov_score_stats"), dict) and {"min", "median", "max"}.issubset(raw["gov_score_stats"]):
        bundle["gov_score_stats"] = {k: float(v) for k, v in raw["gov_score_stats"].items()}
    if isinstance(raw.get("robustness_subsamples"), dict):
        bundle["robustness_subsamples"] = raw["robustness_subsamples"]
    if isinstance(raw.get("zero_overlap_checks"), dict):
        bundle["zero_overlap_checks"] = raw["zero_overlap_checks"]
    if isinstance(raw.get("lofo_sensitivity"), dict):
        bundle["lofo_sensitivity"] = raw["lofo_sensitivity"]
    if isinstance(raw.get("sector_diagnostics"), dict):
        bundle["sector_diagnostics"] = raw["sector_diagnostics"]
    if raw.get("max_completed_quarter"):
        bundle["max_completed_quarter"] = str(raw["max_completed_quarter"])

    bundle["m2"] = raw.get("M2_Threats_vs_Acts", {})
    bundle["m3"] = m3
    bundle["m4"] = m4
    bundle["m4_twoway"] = m4_tw if src4_tw == "Empirical" else m4
    bundle["m5"] = m5
    bundle["sector_models"] = verified_sectors
    bundle["sources"] = {"M3": src3, "M4": src4, "M4_TW": src4_tw, "M5": src5}
    bundle["meta"] = {"M3": meta3, "M4": meta4, "M4_TW": meta4_tw if src4_tw == "Empirical" else meta4, "M5": meta5}
    bundle["all_empirical"] = (src3 == "Empirical" and src4 == "Empirical" and src5 == "Empirical")
    bundle["raw_json"] = raw
    return bundle


def load_workspace_data() -> dict[str, Any]:
    data: dict[str, Any] = {"bundle": load_model_bundle(COEF_PATH)}
    data["panel"] = load_df(config.DATA_PROCESSED, "panel_dataset") if PANEL_CSV.exists() else pd.DataFrame()
    data["macro"] = load_df(config.DATA_PROCESSED, "macro_quarterly") if MACRO_CSV.exists() else pd.DataFrame()
    data["quality"] = pd.read_csv(QUALITY_CSV) if QUALITY_CSV.exists() else pd.DataFrame()
    data["ev_firm"] = pd.read_csv(EVENT_FIRM_CSV) if EVENT_FIRM_CSV.exists() else pd.DataFrame()
    data["ev_sector"] = pd.read_csv(EVENT_SEC_CSV) if EVENT_SEC_CSV.exists() else pd.DataFrame()
    data["ev_by_event"] = pd.read_csv(EVENT_BY_EV_CSV) if EVENT_BY_EV_CSV.exists() else pd.DataFrame()
    ep_path = config.OUTPUTS_DIR / "event_study_portfolio_robustness.csv"
    data["ev_portfolio"] = pd.read_csv(ep_path) if ep_path.exists() else pd.DataFrame()
    return data


def evaluate_baseline_health(
    *,
    ebitda_margin: float,
    roic: float | None,
    net_debt_to_ebitda: float | None,
    cash_ratio: float,
    current_ratio: float = 1.25,
    altman_z_em: float | None = 5.50,
    sector: str = "All",
    is_neg_ebitda_distress: bool = False,
) -> dict[str, Any]:
    sec = sector if sector in SECTOR_HEALTH_NORMS else "All"
    norm = SECTOR_HEALTH_NORMS[sec]

    lev_valid = (net_debt_to_ebitda is not None) and np.isfinite(net_debt_to_ebitda)
    lev = float(net_debt_to_ebitda) if lev_valid else np.nan
    roic_valid = (roic is not None) and np.isfinite(roic)
    roic_v = float(roic) if roic_valid else 8.0

    if is_neg_ebitda_distress:
        p_lev = 0.0
    elif not lev_valid:
        p_lev = 10.0
    elif lev <= 0.0:
        p_lev = 25.0
    else:
        p_lev = float(np.clip(25.0 - (lev / max(1.0, norm["lev"])) * 7.5, 0.0, 25.0))

    p_cash_rel = float(np.clip((cash_ratio / max(0.15, norm["cash"])) * 8.0, 0.0, 10.0))
    p_curr_rel = float(np.clip((current_ratio / max(0.60, norm["curr"])) * 8.0, 0.0, 10.0))
    p_liq = p_cash_rel + p_curr_rel

    p_roic = float(np.clip((roic_v / 15.0) * 15.0, 0.0, 15.0)) if roic_valid else 7.5
    p_eb = float(np.clip((ebitda_margin / max(8.0, norm["ebitda"])) * 8.0, 0.0, 10.0))
    p_prof = p_roic + p_eb

    z_valid = (altman_z_em is not None) and np.isfinite(altman_z_em)
    z_v = float(altman_z_em) if z_valid else np.nan
    p_z = float(np.clip(((z_v - 2.2) / 5.5) * 20.0, 0.0, 20.0)) if z_valid else 10.0
    p_abs_cash = float(np.clip((cash_ratio / 0.45) * 10.0, 0.0, 10.0))

    score = round(p_lev + p_liq + p_prof + p_z + p_abs_cash, 1)

    if is_neg_ebitda_distress or (lev_valid and lev >= 5.0) or (roic_valid and roic_v < 0.0) or (z_valid and z_v < 3.0):
        tier = "FRAGILE"
    elif score >= 82.0 and lev_valid and lev <= 1.2 and cash_ratio >= 0.40 and roic_valid and roic_v >= 10.0:
        tier = "FORTRESS"
    elif score >= 64.0 and (not lev_valid or lev <= 2.5) and (not roic_valid or roic_v >= 4.0):
        tier = "RESILIENT"
    elif score >= 46.0:
        tier = "MODERATE"
    else:
        tier = "FRAGILE"

    return {
        "score": score,
        "tier": tier,
        "pillars": {
            "leverage": round(p_lev, 1),
            "liquidity": round(p_liq, 1),
            "profitability": round(p_prof, 1),
            "altman_z": round(p_z, 1),
            "cash_buffer": round(p_abs_cash, 1),
        },
    }


def get_entity_baseline(panel: pd.DataFrame, ticker: str | None, quality: pd.DataFrame | None = None) -> dict[str, Any]:
    default_base = {
        "ticker": "CUSTOM",
        "name": "Custom Corporate Profile",
        "market": "Global",
        "sector": "All",
        "functional_ccy": "USD",
        "tms29_subject": False,
        "latest_quarter": "2026Q3",
        "base_ebitda": 16.0,
        "base_roic": 12.5,
        "raw_roic": 12.5,
        "roic_display": "12.50%",
        "net_debt_ebitda": 1.8,
        "raw_net_debt_ebitda": 1.8,
        "leverage_display": "1.80x",
        "is_neg_ebitda_distress": False,
        "is_leverage_capped": False,
        "debt_coverage_pct": 100.0,
        "cash_ratio": 0.40,
        "current_ratio": 1.35,
        "altman_z_em": 5.80,
        "export_share": 0.45,
        "revenue_ttm_m": 4000.0,
        "cash_m": 600.0,
        "current_liab_m": 1500.0,
        "total_debt_m": 1752.0,
        "net_debt_m": 1152.0,
        "ebitda_ttm_m": 640.0,
        "baseline_warning": None,
    }
    if not ticker or ticker == "CUSTOM" or panel.empty:
        default_base["baseline_health"] = evaluate_baseline_health(
            ebitda_margin=default_base["base_ebitda"],
            roic=default_base["raw_roic"],
            net_debt_to_ebitda=default_base["raw_net_debt_ebitda"],
            cash_ratio=default_base["cash_ratio"],
            current_ratio=default_base["current_ratio"],
            altman_z_em=default_base["altman_z_em"],
            sector=default_base["sector"],
        )
        return default_base

    sub = panel[panel["ticker"] == ticker].sort_values("quarter")
    if sub.empty:
        return get_entity_baseline(pd.DataFrame(), None)

    last = sub.iloc[-1]
    recent = sub.tail(8)

    def _pick(col: str, fallback: float) -> float:
        v = last.get(col)
        if pd.notna(v) and np.isfinite(v):
            return float(v)
        m = recent[col].dropna() if col in recent.columns else pd.Series(dtype=float)
        return float(m.iloc[-1]) if len(m) > 0 else fallback

    rev_ttm_m = max(100.0, _pick("revenue_ttm", 4e9) / 1e6)
    raw_ebitda_ttm_m = float(last["ebitda_ttm"] / 1e6) if ("ebitda_ttm" in last and pd.notna(last["ebitda_ttm"])) else (_pick("ebitda_ttm", rev_ttm_m * 0.16 * 1e6) / 1e6)
    cash_m = max(1.0, _pick("cash_usd", 6e8) / 1e6)
    cl_m = max(10.0, _pick("current_liabilities_usd", 1.5e9) / 1e6)
    has_latest_debt = ("total_debt_usd" in last) and pd.notna(last["total_debt_usd"])
    debt_m = float(last["total_debt_usd"] / 1e6) if has_latest_debt else np.nan
    net_debt_m = (debt_m - cash_m) if pd.notna(debt_m) else np.nan

    debt_cov_pct = 100.0
    if quality is not None and not quality.empty and (quality["ticker"] == ticker).any():
        debt_cov_pct = float(quality[quality["ticker"] == ticker].iloc[0].get("debt_coverage_pct", 100.0))

    is_neg_ebitda = raw_ebitda_ttm_m <= 0.0
    is_neg_ebitda_distress = is_neg_ebitda and (pd.notna(net_debt_m) and net_debt_m > 0.0)
    is_leverage_capped = False
    baseline_warning = None

    if is_neg_ebitda:
        raw_lev = np.nan
        leverage_display = "N/M"
        if is_neg_ebitda_distress:
            model_lev = MODEL_LEVERAGE_CAP
            baseline_warning = "negative_ebitda_distress"
            is_leverage_capped = True
        else:
            model_lev = -0.5
    elif pd.isna(net_debt_m):
        raw_lev = np.nan
        leverage_display = "N/A"
        model_lev = 2.2
        baseline_warning = "missing_debt"
    else:
        raw_lev = float(net_debt_m / raw_ebitda_ttm_m)
        leverage_display = f"{raw_lev:.2f}x"
        if raw_lev > MODEL_LEVERAGE_CAP:
            model_lev = MODEL_LEVERAGE_CAP
            is_leverage_capped = True
            baseline_warning = "leverage_capped"
        else:
            model_lev = float(np.clip(raw_lev, -1.0, MODEL_LEVERAGE_CAP))

    base_ebitda = float(_pick("ebitda_margin", 16.0))
    has_latest_roic = ("roic" in last) and pd.notna(last["roic"]) and np.isfinite(last["roic"])
    raw_roic = float(last["roic"]) if has_latest_roic else np.nan
    roic_display = f"{raw_roic:.2f}%" if pd.notna(raw_roic) else "N/A"
    slider_roic = float(np.clip(raw_roic, -40.0, 50.0)) if pd.notna(raw_roic) else 8.0

    cash_ratio = float(np.clip(_pick("cash_ratio", 0.40), 0.01, 2.50))
    current_ratio = float(np.clip(_pick("current_ratio", 1.30), 0.15, 6.00))
    has_latest_z = ("altman_z_em" in last) and pd.notna(last["altman_z_em"]) and np.isfinite(last["altman_z_em"])
    altman_z_em = float(last["altman_z_em"]) if has_latest_z else np.nan
    sector = str(last.get("sector", "All"))

    bh = evaluate_baseline_health(
        ebitda_margin=base_ebitda,
        roic=None if pd.isna(raw_roic) else raw_roic,
        net_debt_to_ebitda=None if pd.isna(raw_lev) else raw_lev,
        cash_ratio=cash_ratio,
        current_ratio=current_ratio,
        altman_z_em=altman_z_em,
        sector=sector,
        is_neg_ebitda_distress=is_neg_ebitda_distress,
    )

    return {
        "ticker": str(ticker),
        "name": str(last.get("name", ticker)),
        "market": str(last.get("market", "US")),
        "sector": sector,
        "functional_ccy": BIST_FUNCTIONAL_CURRENCY.get(str(ticker), "USD"),
        "tms29_subject": str(ticker) in TRY_FUNCTIONAL_BIST_TICKERS,
        "latest_quarter": str(last.get("quarter", "2026Q3")),
        "base_ebitda": base_ebitda,
        "base_roic": slider_roic,
        "raw_roic": raw_roic,
        "roic_display": roic_display,
        "net_debt_ebitda": model_lev,
        "raw_net_debt_ebitda": raw_lev,
        "leverage_display": leverage_display,
        "is_neg_ebitda_distress": is_neg_ebitda_distress,
        "is_leverage_capped": is_leverage_capped,
        "debt_coverage_pct": debt_cov_pct,
        "cash_ratio": cash_ratio,
        "current_ratio": current_ratio,
        "altman_z_em": altman_z_em,
        "export_share": float(np.clip(_pick("export_share_est", 0.45), 0.0, 1.0)),
        "revenue_ttm_m": round(rev_ttm_m, 1),
        "cash_m": round(cash_m, 1),
        "current_liab_m": round(cl_m, 1),
        "total_debt_m": round(debt_m, 1) if pd.notna(debt_m) else np.nan,
        "net_debt_m": round(net_debt_m, 1) if pd.notna(net_debt_m) else np.nan,
        "ebitda_ttm_m": round(raw_ebitda_ttm_m, 1),
        "baseline_warning": baseline_warning,
        "baseline_health": bh,
    }


def _sig_coef(params: dict[str, float], pvals: dict[str, float], key: str, strict_sig_filter: bool) -> float:
    val = float(params.get(key, 0.0))
    if not strict_sig_filter:
        return val
    p = pvals.get(key)
    if p is None or not np.isfinite(p):
        return 0.0
    return val if float(p) < SIG_ALPHA else 0.0


def _evaluate_post_shock_tier(
    *,
    baseline_health: dict[str, Any],
    roic_delta: float,
    total_ebitda_delta: float,
    stressed_roic: float,
    stressed_ebitda: float,
    post_net_debt_ebitda: float,
    post_cash_ratio: float,
    base_cash_m: float,
    post_cash_m: float,
    is_zero_shock: bool,
    is_neg_ebitda_distress: bool = False,
) -> tuple[float, str]:
    base_score = float(baseline_health["score"])
    base_tier = str(baseline_health["tier"])
    if is_zero_shock:
        return base_score, base_tier

    cash_drain_pct = max(0.0, (base_cash_m - post_cash_m) / max(1.0, base_cash_m))
    delta_score = (
        roic_delta * 2.4
        + total_ebitda_delta * 1.6
        - cash_drain_pct * 22.0
        - max(0.0, post_net_debt_ebitda - 2.5) * 4.0
    )
    post_score = round(float(np.clip(base_score + delta_score, 0.0, 100.0)), 1)

    if (
        is_neg_ebitda_distress
        or stressed_roic < 0.0
        or stressed_ebitda < 3.0
        or post_net_debt_ebitda > 4.5
        or post_cash_ratio < 0.04
        or post_score < 46.0
    ):
        post_tier = "FRAGILE"
    elif post_score >= 82.0 and post_net_debt_ebitda <= 1.5 and post_cash_ratio >= 0.35 and stressed_roic >= 10.0:
        post_tier = "FORTRESS"
    elif post_score >= 64.0 and post_net_debt_ebitda <= 2.8 and stressed_roic >= 4.0:
        post_tier = "RESILIENT"
    else:
        post_tier = "MODERATE"
    return post_score, post_tier


def run_scenario_simulation(
    bundle: dict[str, Any],
    *,
    dgprt: float,
    dgpra: float,
    oil_chg: float,
    usdtry_chg: float,
    freight_chg: float,
    rate_shock_bps: float,
    export_demand_chg: float,
    supply_delay_days: float,
    base_ebitda: float,
    base_roic: float,
    net_debt_ebitda: float,
    cash_ratio: float,
    export_share: float,
    sector_choice: str = "All 16 Firms (Pooled M3)",
    market: str = "Global",
    revenue_ttm_m: float = 4000.0,
    current_liab_m: float = 1500.0,
    current_ratio: float = 1.30,
    altman_z_em: float = 5.50,
    raw_net_debt_ebitda: float | None = None,
    raw_roic: float | None = None,
    is_neg_ebitda_distress: bool = False,
    include_m5_gov: bool = False,
    gov_score: float = 1.30,
    strict_sig_filter: bool = True,
    custom_ops_params: dict[str, float] | None = None,
) -> dict[str, Any]:
    m3 = bundle["m3"]
    m4_firm = bundle["m4"]
    m4_active = bundle.get("m4_twoway") or m4_firm
    m5 = bundle["m5"]
    meta = bundle.get("meta", {})
    p_m3 = meta.get("M3", {}).get("pvalues", {})
    p_m4_active = meta.get("M4_TW", meta.get("M4", {})).get("pvalues", {})
    p_m4_firm = meta.get("M4", {}).get("pvalues", {})

    sector_models = bundle.get("sector_models", {})
    gpr_proj = bundle.get("gpr_projection", DEFAULT_GPR_PROJ)
    gov_med = float(bundle.get("gov_score_stats", DEFAULT_GOV_STATS).get("median", 1.30))

    w_gprt = float(gpr_proj.get("w_gprt", 0.6249))
    w_gpra = float(gpr_proj.get("w_gpra", 0.4616))
    dgpr = w_gprt * dgprt + w_gpra * dgpra
    oil_10 = oil_chg / 10.0

    model_lev = float(np.clip(net_debt_ebitda, -1.0, MODEL_LEVERAGE_CAP))

    eff_raw_lev = net_debt_ebitda if raw_net_debt_ebitda is None else raw_net_debt_ebitda
    eff_raw_roic = base_roic if raw_roic is None else raw_roic
    baseline_health = evaluate_baseline_health(
        ebitda_margin=base_ebitda,
        roic=None if (eff_raw_roic is None or (isinstance(eff_raw_roic, float) and np.isnan(eff_raw_roic))) else eff_raw_roic,
        net_debt_to_ebitda=None if (eff_raw_lev is None or (isinstance(eff_raw_lev, float) and np.isnan(eff_raw_lev))) else eff_raw_lev,
        cash_ratio=cash_ratio,
        current_ratio=current_ratio,
        altman_z_em=altman_z_em,
        sector=sector_choice if sector_choice in SECTOR_HEALTH_NORMS else "All",
        is_neg_ebitda_distress=is_neg_ebitda_distress,
    )

    using_sector = sector_choice in sector_models
    if using_sector:
        active_m = sector_models[sector_choice]
        eff_threat = float(active_m["gprt_z"]) * dgprt
        eff_act = float(active_m["gpra_z"]) * dgpra
        eff_oil_ebitda = float(active_m["brent_chg_10"]) * oil_10
        eff_lev_ebitda = float(active_m["gpr_x_lev"]) * dgpr * model_lev
        eff_cash_ebitda = float(active_m["gpr_x_cash"]) * dgpr * cash_ratio
        eff_fx_ebitda = 0.0
    elif strict_sig_filter:
        # Strict Econometric Discipline: Pooled M3 balance-sheet interactions are insignificant (p > 0.30)
        # and pooled GPRT (+1.83**) reflects Defense/Energy sample composition rather than a generic firm gain.
        # Therefore Layer 1 acts strictly via Two-Way FE Model 4 (ROIC), while generic EBITDA stress is driven
        # cleanly and monotonically by Layer 2 operational channels (energy, freight, export demand, FX).
        eff_threat = 0.0
        eff_act = 0.0
        eff_oil_ebitda = 0.0
        eff_lev_ebitda = 0.0
        eff_cash_ebitda = 0.0
        eff_fx_ebitda = 0.0
    else:
        # Unrestricted raw M3 point estimates (un-centered export_share to match exact regression specification)
        eff_threat = float(m3.get("gprt_z", 0.0)) * dgprt
        eff_act = float(m3.get("gpra_z", 0.0)) * dgpra
        eff_oil_ebitda = float(m3.get("brent_chg_10", 0.0)) * oil_10
        eff_lev_ebitda = float(m3.get("gpr_x_lev", 0.0)) * dgpr * model_lev
        eff_cash_ebitda = float(m3.get("gpr_x_cash", 0.0)) * dgpr * cash_ratio
        eff_fx_ebitda = float(m3.get("gpr_x_export", 0.0)) * dgpr * export_share

    empirical_ebitda_delta = eff_threat + eff_act + eff_oil_ebitda + eff_lev_ebitda + eff_cash_ebitda + eff_fx_ebitda

    med_lev, med_cash = 1.5, 0.40
    b_roic_oil = _sig_coef(m4_firm, p_m4_firm, "brent_chg_10", strict_sig_filter)
    b_roic_lev = _sig_coef(m4_active, p_m4_active, "gpr_x_lev", strict_sig_filter)
    if strict_sig_filter and not p_m4_active:
        b_roic_lev = float(m4_active.get("gpr_x_lev", -0.85))
    b_roic_cash = _sig_coef(m4_active, p_m4_active, "gpr_x_cash", strict_sig_filter)

    roic_oil = b_roic_oil * oil_10
    roic_lev = b_roic_lev * dgpr * (model_lev - med_lev)
    roic_cash = b_roic_cash * dgpr * (cash_ratio - med_cash)
    roic_gov = (float(m5.get("gpr_x_gov", 0.0)) * dgpr * (gov_score - gov_med)) if include_m5_gov else 0.0
    roic_delta = roic_oil + roic_lev + roic_cash + roic_gov
    stressed_roic = base_roic + roic_delta

    sec_key = sector_choice if sector_choice in SECTOR_OPS_CALIBRATION else "All"
    cal = dict(SECTOR_OPS_CALIBRATION[sec_key])
    if custom_ops_params:
        cal.update({k: float(v) for k, v in custom_ops_params.items() if k in cal and v is not None})

    ops_oil_pp = ((oil_chg / 10.0) * cal["oil_to_ebitda_per_10pct"]) if (not using_sector and strict_sig_filter) else 0.0
    ops_freight_pp = (freight_chg / 10.0) * cal["freight_to_ebitda_per_10pct"]
    ops_demand_pp = (export_demand_chg / 10.0) * cal["demand_to_ebitda_per_10pct"] * max(0.35, export_share)
    fx_sensitivity_factor = 0.06 if market == "BIST" else 0.02
    ops_fx_pp = (usdtry_chg / 10.0) * (export_share - 0.50) * 10.0 * fx_sensitivity_factor
    ops_ebitda_delta = ops_oil_pp + ops_freight_pp + ops_demand_pp + ops_fx_pp

    total_ebitda_delta = empirical_ebitda_delta + ops_ebitda_delta
    stressed_ebitda = base_ebitda + total_ebitda_delta

    base_ebitda_m = max(10.0, revenue_ttm_m * (max(1.0, base_ebitda) / 100.0))
    base_cash_m = max(1.0, cash_ratio * current_liab_m)
    base_net_debt_m = model_lev * base_ebitda_m
    implied_total_debt_m = max(0.0, base_net_debt_m + base_cash_m)

    cogs_ttm_m = revenue_ttm_m * (1.0 - float(np.clip(base_ebitda / 100.0, 0.05, 0.50)))
    nwc_factor = float(cal["nwc_cogs_factor"])
    wc_need_m = (cogs_ttm_m / 360.0) * max(0.0, supply_delay_days) * nwc_factor
    floating_share = float(cal["floating_debt_share"])
    extra_interest_m = implied_total_debt_m * floating_share * (max(0.0, rate_shock_bps) / 10000.0)
    total_cash_drain_m = wc_need_m + extra_interest_m
    post_cash_m = max(0.0, base_cash_m - total_cash_drain_m)
    post_cash_ratio = post_cash_m / max(10.0, current_liab_m)

    stressed_rev_m = revenue_ttm_m * max(0.5, 1.0 + (export_demand_chg / 100.0) * export_share)
    stressed_ebitda_m = stressed_rev_m * (stressed_ebitda / 100.0)
    post_net_debt_m = base_net_debt_m + total_cash_drain_m
    if stressed_ebitda_m <= 0.0 or is_neg_ebitda_distress:
        post_net_debt_ebitda = float("nan")
        post_leverage_display = "N/M"
        post_lev_for_tier = 12.0 if post_net_debt_m > 0 else -1.0
    else:
        post_net_debt_ebitda = float(np.clip(post_net_debt_m / stressed_ebitda_m, -3.0, 25.0))
        post_leverage_display = f"{post_net_debt_ebitda:.2f}x"
        post_lev_for_tier = post_net_debt_ebitda

    is_zero_shock = (
        abs(dgprt) < 1e-6 and abs(dgpra) < 1e-6 and abs(oil_chg) < 1e-6
        and abs(usdtry_chg) < 1e-6 and abs(freight_chg) < 1e-6
        and abs(rate_shock_bps) < 1e-6 and abs(export_demand_chg) < 1e-6
        and abs(supply_delay_days) < 1e-6
    )

    post_score, post_tier = _evaluate_post_shock_tier(
        baseline_health=baseline_health,
        roic_delta=roic_delta,
        total_ebitda_delta=total_ebitda_delta,
        stressed_roic=stressed_roic,
        stressed_ebitda=stressed_ebitda,
        post_net_debt_ebitda=post_lev_for_tier,
        post_cash_ratio=post_cash_ratio,
        base_cash_m=base_cash_m,
        post_cash_m=post_cash_m,
        is_zero_shock=is_zero_shock,
        is_neg_ebitda_distress=is_neg_ebitda_distress,
    )

    return {
        "dgpr": dgpr,
        "w_gprt": w_gprt,
        "w_gpra": w_gpra,
        "using_sector": using_sector,
        "strict_sig_filter": strict_sig_filter,
        "model_leverage_used": model_lev,
        "baseline_health": baseline_health,
        "baseline_score": baseline_health["score"],
        "baseline_tier": baseline_health["tier"],
        "eff_threat": eff_threat,
        "eff_act": eff_act,
        "eff_oil_ebitda": eff_oil_ebitda,
        "eff_lev_ebitda": eff_lev_ebitda,
        "eff_cash_ebitda": eff_cash_ebitda,
        "eff_fx_ebitda": eff_fx_ebitda,
        "empirical_ebitda_delta": empirical_ebitda_delta,
        "roic_oil": roic_oil,
        "roic_lev": roic_lev,
        "roic_cash": roic_cash,
        "roic_gov": roic_gov,
        "roic_delta": roic_delta,
        "stressed_roic": stressed_roic,
        "ops_oil_pp": ops_oil_pp,
        "ops_freight_pp": ops_freight_pp,
        "ops_demand_pp": ops_demand_pp,
        "ops_fx_pp": ops_fx_pp,
        "ops_ebitda_delta": ops_ebitda_delta,
        "total_ebitda_delta": total_ebitda_delta,
        "stressed_ebitda": stressed_ebitda,
        "wc_need_m": wc_need_m,
        "extra_interest_m": extra_interest_m,
        "total_cash_drain_m": total_cash_drain_m,
        "base_cash_m": base_cash_m,
        "post_cash_m": post_cash_m,
        "post_cash_ratio": post_cash_ratio,
        "cash_ratio_delta": post_cash_ratio - cash_ratio,
        "post_net_debt_ebitda": post_net_debt_ebitda,
        "post_leverage_display": post_leverage_display,
        "floating_debt_share": floating_share,
        "nwc_cogs_factor": nwc_factor,
        "resilience_score": post_score,
        "score_delta": round(post_score - baseline_health["score"], 1),
        "verdict_code": post_tier,
        "regime_shift": f"{baseline_health['tier']} → {post_tier}",
    }


def build_three_case_comparison(
    bundle: dict[str, Any],
    base_params: dict[str, Any],
    custom_shocks: dict[str, float],
) -> pd.DataFrame:
    cases = [
        ("Base Case", {"dgprt": 0.0, "dgpra": 0.0, "oil_chg": 0.0, "usdtry_chg": 0.0, "freight_chg": 0.0, "rate_shock_bps": 0.0, "export_demand_chg": 0.0, "supply_delay_days": 0.0}),
        ("Adverse Case (Active)", dict(custom_shocks)),
        (
            "Severe Case (Tail Shock)",
            {
                "dgprt": min(3.5, max(2.2, custom_shocks["dgprt"] * 1.5)),
                "dgpra": min(3.5, max(2.5, custom_shocks["dgpra"] * 1.5)),
                "oil_chg": min(100.0, max(55.0, custom_shocks["oil_chg"] * 1.6)),
                "usdtry_chg": min(80.0, max(30.0, custom_shocks["usdtry_chg"] * 1.5)),
                "freight_chg": min(120.0, max(60.0, custom_shocks["freight_chg"] * 1.6)),
                "rate_shock_bps": min(1000.0, max(500.0, custom_shocks["rate_shock_bps"] * 1.5)),
                "export_demand_chg": max(-35.0, min(-15.0, custom_shocks["export_demand_chg"] * 1.5)),
                "supply_delay_days": min(60.0, max(30.0, custom_shocks["supply_delay_days"] * 1.6)),
            },
        ),
    ]
    rows = []
    for label, shocks in cases:
        res = run_scenario_simulation(bundle, **shocks, **base_params)
        rows.append({
            "Scenario": label,
            "Projected GPR (SD)": round(res["dgpr"], 2),
            "Oil Shock (%)": round(shocks["oil_chg"], 0),
            "Supply Delay (d)": round(shocks["supply_delay_days"], 0),
            "Stressed ROIC (%)": round(res["stressed_roic"], 2),
            "ROIC Δ (pp)": round(res["roic_delta"], 2),
            "Stressed EBITDA (%)": round(res["stressed_ebitda"], 2),
            "EBITDA Δ (pp)": round(res["total_ebitda_delta"], 2),
            "WC Cash Need ($M)": round(res["wc_need_m"], 1),
            "Post Cash Ratio (x)": round(res["post_cash_ratio"], 2),
            "Post Net Debt/EBITDA": res["post_leverage_display"],
            "Score (/100)": round(res["resilience_score"], 1),
            "Regime": res["verdict_code"],
        })
    return pd.DataFrame(rows)


def compute_roic_sensitivity_matrix(
    bundle: dict[str, Any],
    oil_chg: float,
    cash_ratio: float,
    strict_sig_filter: bool = True,
) -> tuple[list[float], list[float], np.ndarray]:
    m4_active = bundle.get("m4_twoway") or bundle["m4"]
    m4_firm = bundle["m4"]
    meta = bundle.get("meta", {})
    p_m4_act = meta.get("M4_TW", meta.get("M4", {})).get("pvalues", {})
    p_m4_f = meta.get("M4", {}).get("pvalues", {})

    b_lev = _sig_coef(m4_active, p_m4_act, "gpr_x_lev", strict_sig_filter) if p_m4_act else float(m4_active.get("gpr_x_lev", -0.85))
    b_cash = _sig_coef(m4_active, p_m4_act, "gpr_x_cash", strict_sig_filter)
    b_oil = _sig_coef(m4_firm, p_m4_f, "brent_chg_10", strict_sig_filter)

    med_lev, med_cash = 1.5, 0.40
    levs = [0.5, 1.0, 1.5, 2.5, 3.5, 4.5]
    gprs = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    grid = np.zeros((len(levs), len(gprs)), dtype=float)
    oil_eff = b_oil * (oil_chg / 10.0)
    for i, lv in enumerate(levs):
        for j, gp in enumerate(gprs):
            grid[i, j] = round(oil_eff + gp * (b_lev * (lv - med_lev) + b_cash * (cash_ratio - med_cash)), 2)
    return levs, gprs, grid


def compute_liquidity_sensitivity_matrix(
    revenue_ttm_m: float,
    base_cash_m: float,
    current_liab_m: float,
    total_debt_m: float,
    floating_share: float = 0.40,
    base_ebitda_pct: float = 16.0,
    nwc_cogs_factor: float = 0.50,
) -> tuple[list[int], list[int], np.ndarray]:
    delays = [0, 10, 20, 30, 45]
    bps_list = [0, 200, 400, 600, 800]
    cogs_m = revenue_ttm_m * (1.0 - float(np.clip(base_ebitda_pct / 100.0, 0.05, 0.50)))
    grid = np.zeros((len(delays), len(bps_list)), dtype=float)
    for i, d in enumerate(delays):
        wc = (cogs_m / 360.0) * d * nwc_cogs_factor
        for j, bps in enumerate(bps_list):
            intr = total_debt_m * floating_share * (bps / 10000.0)
            post_c = max(0.0, base_cash_m - wc - intr)
            grid[i, j] = round(post_c / max(10.0, current_liab_m), 2)
    return delays, bps_list, grid


def compute_ebitda_oil_freight_sensitivity(
    bundle: dict[str, Any],
    *,
    sector_choice: str = "All",
    dgpr: float = 1.5,
    net_debt_ebitda: float = 2.0,
    cash_ratio: float = 0.40,
    export_share: float = 0.45,
    strict_sig_filter: bool = True,
    freight_sens: float | None = None,
    oil_sens: float | None = None,
) -> tuple[list[int], list[int], np.ndarray]:
    sector_models = bundle.get("sector_models", {})
    using_sec = sector_choice in sector_models
    m3 = bundle["m3"]
    p_m3 = bundle.get("meta", {}).get("M3", {}).get("pvalues", {})

    sec_key = sector_choice if sector_choice in SECTOR_OPS_CALIBRATION else "All"
    cal = SECTOR_OPS_CALIBRATION[sec_key]
    f_slope = float(freight_sens) if freight_sens is not None else cal["freight_to_ebitda_per_10pct"]

    if using_sec:
        active_m = sector_models[sector_choice]
        b_oil = float(active_m["brent_chg_10"])
        bs_base = (
            float(active_m["gpr_x_lev"]) * dgpr * min(net_debt_ebitda, MODEL_LEVERAGE_CAP)
            + float(active_m["gpr_x_cash"]) * dgpr * cash_ratio
        )
    elif strict_sig_filter:
        b_oil = float(oil_sens) if oil_sens is not None else float(cal["oil_to_ebitda_per_10pct"])
        bs_base = 0.0
    else:
        b_oil = float(m3.get("brent_chg_10", 0.0))
        bs_base = (
            float(m3.get("gpr_x_lev", 0.0)) * dgpr * min(net_debt_ebitda, MODEL_LEVERAGE_CAP)
            + float(m3.get("gpr_x_cash", 0.0)) * dgpr * cash_ratio
            + float(m3.get("gpr_x_export", 0.0)) * dgpr * export_share
        )

    oils = [-10, 10, 30, 50, 80]
    freights = [0, 20, 40, 70, 100]
    grid = np.zeros((len(oils), len(freights)), dtype=float)
    for i, oil in enumerate(oils):
        oil_eff = b_oil * (oil / 10.0)
        for j, frt in enumerate(freights):
            frt_eff = (frt / 10.0) * f_slope
            grid[i, j] = round(bs_base + oil_eff + frt_eff, 2)
    return oils, freights, grid


def build_data_reliability_indicator(
    panel: pd.DataFrame,
    quality: pd.DataFrame,
    ticker: str,
    max_cutoff: str = "2026Q3",
    lang: str = "en",
) -> dict[str, Any]:
    is_tr = str(lang).lower().startswith("tr")
    sub = panel[panel["ticker"] == ticker].sort_values("quarter") if not panel.empty else pd.DataFrame()
    q_match = quality[quality["ticker"] == ticker] if (not quality.empty and "ticker" in quality.columns) else pd.DataFrame()
    q_row = q_match.iloc[0].to_dict() if not q_match.empty else {}

    market = str(sub["market"].iloc[-1]) if not sub.empty else str(q_row.get("market", "US"))
    source = "İş Yatırım (IAS-21 USD)" if market == "BIST" else "SEC EDGAR XBRL (Company Facts)"
    func_ccy = BIST_FUNCTIONAL_CURRENCY.get(str(ticker), "USD")
    tms29_subj = str(ticker) in TRY_FUNCTIONAL_BIST_TICKERS
    n_q = int(q_row.get("quarters", len(sub)))
    expected_q = 43
    min_q = str(q_row.get("min_quarter", sub["quarter"].min() if not sub.empty else "2016Q1"))
    max_q = str(q_row.get("max_quarter", sub["quarter"].max() if not sub.empty else max_cutoff))
    debt_cov = float(q_row.get("debt_coverage_pct", 100.0))
    rev_miss = int(q_row.get("rev_missing_or_nonpos", 0))
    ebit_miss = int(q_row.get("ebit_missing", 0))
    neg_eb_q = int(q_row.get("neg_ebitda_ttm_q", (sub["ebitda_ttm"] <= 0).sum() if ("ebitda_ttm" in sub.columns) else 0))
    complete_cutoff = bool(q_row.get("complete_through_cutoff", max_q >= max_cutoff))
    high_cov = bool(q_row.get("high_coverage_flag", debt_cov >= 80.0 and n_q >= 40 and complete_cutoff))

    time_cov_pct = min(100.0, (n_q / expected_q) * 100.0)
    overall_cov_pct = round(0.5 * time_cov_pct + 0.5 * debt_cov, 1)

    issues = []
    if debt_cov < 80.0:
        issues.append(f"Borç etiketi seyrek (%{debt_cov:.1f}; eksik borçta ROIC/IC maskeli)" if is_tr else f"Sparse XBRL debt tag ({debt_cov:.1f}%; ROIC/IC masked when debt missing)")
    if not complete_cutoff:
        issues.append(f"Erken bitiş ({max_q} < {max_cutoff})" if is_tr else f"Ends early ({max_q} < {max_cutoff})")
    if rev_miss > 0:
        issues.append(f"{rev_miss} eksik/sıfır altı ciro çeyreği" if is_tr else f"{rev_miss} missing/non-positive revenue quarters")
    if ebit_miss > 0:
        issues.append(f"{ebit_miss} eksik EBIT çeyreği" if is_tr else f"{ebit_miss} missing EBIT quarters")
    if neg_eb_q > 0:
        issues.append(f"{neg_eb_q} negatif TTM FAVÖK çeyreği (Borç/FAVÖK=N/M)" if is_tr else f"{neg_eb_q} negative TTM EBITDA quarters (Debt/EBITDA=N/M)")

    missing_summary = "; ".join(issues) if issues else ("Yok (Tam & Temiz)" if is_tr else "None (Complete & Clean)")
    if high_cov and not issues:
        badge = "Yüksek Güvenilirlik" if is_tr else "High Reliability"
        level = "HIGH"
    elif high_cov:
        badge = "Yüksek (Notlu)" if is_tr else "High (With Notes)"
        level = "HIGH"
    else:
        badge = "Orta — Veri Şerhli" if is_tr else "Moderate — Caveated"
        level = "MODERATE"

    tms_str = (
        ("TMS 29 Tabi (TRY)" if tms29_subj else f"TMS 29 Muaf ({func_ccy})")
        if market == "BIST" else "US GAAP (USD)"
    ) if is_tr else (
        ("TMS 29 Subject (TRY)" if tms29_subj else f"TMS 29 Exempt ({func_ccy})")
        if market == "BIST" else "US GAAP (USD)"
    )

    return {
        "ticker": ticker,
        "reliability_level": level,
        "reliability_badge": badge,
        "coverage_pct": overall_cov_pct,
        "debt_coverage_pct": round(debt_cov, 1),
        "quarters_str": f"{n_q}/{expected_q}",
        "span_str": f"{min_q}–{max_q}",
        "primary_source": source,
        "functional_ccy": func_ccy,
        "tms29_subject": tms29_subj,
        "accounting_regime": tms_str,
        "last_quarter": max_q,
        "missing_data": missing_summary,
        "has_missing_data": len(issues) > 0,
    }


def build_company_scorecard(
    panel: pd.DataFrame,
    quality: pd.DataFrame,
    ticker: str,
    lang: str = "en",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    is_tr = str(lang).lower().startswith("tr")
    sub = panel[panel["ticker"] == ticker].sort_values("quarter")
    if sub.empty:
        return pd.DataFrame(), {}

    base_ent = get_entity_baseline(panel, ticker, quality)
    sector = base_ent["sector"]
    sec_df = panel[panel["sector"] == sector]

    peer_rank_df = sec_df.groupby("ticker")["resilience_index"].mean().sort_values(ascending=False)
    rank_pos = int(list(peer_rank_df.index).index(ticker)) + 1 if ticker in peer_rank_df.index else 1
    rank_tot = int(len(peer_rank_df))

    def _fmt(v: float, suffix: str = "", prec: int = 2) -> str:
        return "N/A" if (v is None or not np.isfinite(v)) else f"{v:.{prec}f}{suffix}"

    last = sub.iloc[-1]
    res_latest = float(last["resilience_index"]) if pd.notna(last.get("resilience_index")) else np.nan
    ccc_latest = float(last["ccc_days"]) if pd.notna(last.get("ccc_days")) else np.nan
    nd_avg = float(sub["net_debt_to_ebitda"].mean()) if sub["net_debt_to_ebitda"].notna().any() else np.nan
    sec_nd_med = float(sec_df["net_debt_to_ebitda"].median()) if sec_df["net_debt_to_ebitda"].notna().any() else np.nan
    roic_avg = float(sub["roic"].mean()) if sub["roic"].notna().any() else np.nan

    rows = [
        ("FAVÖK Marjı" if is_tr else "EBITDA Margin", _fmt(base_ent["base_ebitda"], "%"), _fmt(float(sub["ebitda_margin"].mean()), "%"), _fmt(float(sec_df["ebitda_margin"].median()), "%")),
        ("ROIC (4Ç TTM, Dönem Sonu IC)" if is_tr else "ROIC (4Q TTM, Period-End IC)", base_ent["roic_display"], _fmt(roic_avg, "%"), _fmt(float(sec_df["roic"].median()), "%")),
        ("ROIC (Ortalama Sermaye IC)" if is_tr else "ROIC (2-Pt Avg. Invested Cap.)", _fmt(float(last["roic_avg_ic"]) if ("roic_avg_ic" in last and pd.notna(last["roic_avg_ic"])) else np.nan, "%"), _fmt(float(sub["roic_avg_ic"].mean()) if ("roic_avg_ic" in sub.columns and sub["roic_avg_ic"].notna().any()) else np.nan, "%"), _fmt(float(sec_df["roic_avg_ic"].median()) if ("roic_avg_ic" in sec_df.columns and sec_df["roic_avg_ic"].notna().any()) else np.nan, "%")),
        ("Net Borç / FAVÖK (Gerçek)" if is_tr else "Net Debt / EBITDA (Actual)", base_ent["leverage_display"], _fmt(nd_avg, "x") if np.isfinite(nd_avg) else "N/M", _fmt(sec_nd_med, "x")),
        ("Gerçek Net Borç ($M)" if is_tr else "Actual Net Debt ($M)", f"${base_ent['net_debt_m']:,.1f}M" if pd.notna(base_ent["net_debt_m"]) else "N/A", f"${float(sub['net_debt_usd'].mean())/1e6:,.1f}M" if sub["net_debt_usd"].notna().any() else "N/A", f"${float(sec_df['net_debt_usd'].median())/1e6:,.1f}M" if sec_df["net_debt_usd"].notna().any() else "N/A"),
        ("Nakit Oranı" if is_tr else "Cash Ratio", _fmt(base_ent["cash_ratio"], "x"), _fmt(float(sub["cash_ratio"].mean()), "x"), _fmt(float(sec_df["cash_ratio"].median()), "x")),
        ("Cari Oran" if is_tr else "Current Ratio", _fmt(base_ent["current_ratio"], "x"), _fmt(float(sub["current_ratio"].mean()), "x"), _fmt(float(sec_df["current_ratio"].median()), "x")),
        ("Altman Z''-Skoru (EM)" if is_tr else "Altman Z''-Score (EM)", _fmt(base_ent["altman_z_em"], ""), _fmt(float(sub["altman_z_em"].mean()), ""), _fmt(float(sec_df["altman_z_em"].median()), "")),
        ("Nakit Döngüsü (CCC, gün)" if is_tr else "Cash Conversion Cycle (days)", _fmt(ccc_latest, " d", 1), _fmt(float(sub["ccc_days"].mean()), " d", 1), _fmt(float(sec_df["ccc_days"].median()), " d", 1)),
        ("Finansal Dayanıklılık Endeksi" if is_tr else "Financial Resilience Index", _fmt(res_latest, " / 100", 1), _fmt(float(sub["resilience_index"].mean()), " / 100", 1), _fmt(float(sec_df["resilience_index"].median()), " / 100", 1)),
    ]
    cols = (
        ["Finansal Gösterge", f"Son Çeyrek ({base_ent['latest_quarter']})", "10 Yıllık Ortalama", "Sektör Medyanı"]
        if is_tr else
        ["Financial Metric", f"Latest ({base_ent['latest_quarter']})", "10-Year Average", "Sector Median"]
    )
    return pd.DataFrame(rows, columns=cols), {"baseline_health": base_ent["baseline_health"], "sector_rank": f"#{rank_pos} / {rank_tot}", "base_ent": base_ent}


def generate_executive_summary(
    *,
    entity_label: str,
    base_ent: dict[str, Any],
    sim_result: dict[str, Any],
    actions: list[dict[str, str]],
    reliability: dict[str, Any] | None,
    bundle: dict[str, Any],
    lang: str = "en",
) -> dict[str, Any]:
    is_tr = str(lang).lower().startswith("tr")
    lk = "tr" if is_tr else "en"
    tkr = base_ent.get("ticker", "CUSTOM")
    qual = COMPANY_PROFILES.get(tkr)

    vulns = []
    if base_ent.get("is_neg_ebitda_distress"):
        vulns.append(
            f"Negatif 4Ç TTM FAVÖK (`${base_ent['ebitda_ttm_m']:.1f}M`) ile pozitif Net Borç (`+${base_ent['net_debt_m']:.1f}M`) birleşimi (Net Borç/FAVÖK = `N/M`) yüksek borç servisi riski yaratmaktadır."
            if is_tr else
            f"Negative 4Q TTM EBITDA (`${base_ent['ebitda_ttm_m']:.1f}M`) combined with positive Net Debt (`+${base_ent['net_debt_m']:.1f}M`) renders Net Debt/EBITDA `N/M` and signals elevated debt-service strain."
        )
    elif base_ent.get("is_leverage_capped"):
        vulns.append(
            f"Gerçek Net Borç/FAVÖK oranı `{base_ent['leverage_display']}` olup ihtiyatlı kaldıraç eşiklerinin oldukça üzerindedir."
            if is_tr else
            f"Actual reported Net Debt/EBITDA is `{base_ent['leverage_display']}`, well above prudent leverage thresholds."
        )
    elif base_ent.get("baseline_warning") == "missing_debt":
        vulns.append(
            f"XBRL borç etiketi seyrek (`%{base_ent['debt_coverage_pct']:.1f}`) olduğu için son Net Borç/FAVÖK ve ROIC maskelenmiştir (`N/A`)."
            if is_tr else
            f"Sparse XBRL debt tag coverage (`{base_ent['debt_coverage_pct']:.1f}%`) masks latest Net Debt/EBITDA and ROIC (`N/A`)."
        )
    if base_ent["cash_ratio"] < 0.25:
        vulns.append(
            f"Nakit Oranı (`{base_ent['cash_ratio']:.2f}x`) tedarik zinciri gecikmelerine karşı dar bir likidite yastığı sunmaktadır."
            if is_tr else
            f"Cash Ratio (`{base_ent['cash_ratio']:.2f}x`) provides a relatively tight liquidity buffer against supply-chain delays."
        )
    if not vulns:
        vulns.append(
            f"Mevcut bilanço sağlıklıdır (Baz Sağlık: `{sim_result['baseline_tier']}`, `{sim_result['baseline_score']:.1f}/100`; Net Borç/FAVÖK `{base_ent['leverage_display']}`, Nakit `{base_ent['cash_ratio']:.2f}x`)."
            if is_tr else
            f"Current balance sheet is sound (Baseline Health: `{sim_result['baseline_tier']}`, `{sim_result['baseline_score']:.1f}/100`; Net Debt/EBITDA `{base_ent['leverage_display']}`, Cash `{base_ent['cash_ratio']:.2f}x`)."
        )

    if qual:
        geo_exp = (
            f"{qual['geo_markets'][lk]}. Kur kanalı: {qual['fx_sensitivity'][lk]}. "
            f"Enerji/Tedarik: {qual['energy_raw'][lk]} *(Kaynak: {qual['source']}, {qual['as_of']})*."
            if is_tr else
            f"{qual['geo_markets'][lk]}. FX channel: {qual['fx_sensitivity'][lk]}. "
            f"Energy/Supply: {qual['energy_raw'][lk]} *(Source: {qual['source']}, {qual['as_of']})*."
        )
    else:
        geo_exp = (
            f"Özel şirket profili (Döviz/İhracat Payı: `%{base_ent['export_share']*100:.0f}`)."
            if is_tr else
            f"Custom corporate profile (Hard-Currency/Export Share: `{base_ent['export_share']*100:.0f}%`)."
        )

    impact_txt = (
        f"Aktif senaryoda (`ΔGPR_z = +{sim_result['dgpr']:.2f} SD`), **Baz Sağlık `{sim_result['baseline_tier']}` (`{sim_result['baseline_score']:.1f}/100`)** düzeyinden "
        f"**Şok Sonrası `{sim_result['verdict_code']}` (`{sim_result['resilience_score']:.1f}/100`)** düzeyine geçmektedir. "
        f"İki Yönlü FE Model 4 ROIC etkisi **`{sim_result['roic_delta']:+.2f}` puan** (Stresli ROIC: `%{sim_result['stressed_roic']:.1f}`), "
        f"FAVÖK etkisi **`{sim_result['total_ebitda_delta']:+.2f}` puan** (Stresli FAVÖK: `%{sim_result['stressed_ebitda']:.1f}`), "
        f"NWC ihtiyacı **`${sim_result['wc_need_m']:.1f}M`** ve ek faiz yükü **`${sim_result['extra_interest_m']:.1f}M`** olarak hesaplanmıştır "
        f"(Şok Sonrası Nakit: `{sim_result['post_cash_ratio']:.2f}x`, Net Borç/FAVÖK: `{sim_result['post_leverage_display']}`)."
        if is_tr else
        f"Under the active scenario (`ΔGPR_z = +{sim_result['dgpr']:.2f} SD`), standing shifts from **Baseline `{sim_result['baseline_tier']}` (`{sim_result['baseline_score']:.1f}/100`)** "
        f"to **Post-Shock `{sim_result['verdict_code']}` (`{sim_result['resilience_score']:.1f}/100`)**. "
        f"Two-Way FE Model 4 ROIC impact is **`{sim_result['roic_delta']:+.2f}` pp** (Stressed ROIC: `{sim_result['stressed_roic']:.1f}%`), "
        f"total EBITDA impact is **`{sim_result['total_ebitda_delta']:+.2f}` pp** (Stressed EBITDA: `{sim_result['stressed_ebitda']:.1f}%`), "
        f"NWC tie-up is **`${sim_result['wc_need_m']:.1f}M`** and extra interest is **`${sim_result['extra_interest_m']:.1f}M`** "
        f"(Post-Shock Cash: `{sim_result['post_cash_ratio']:.2f}x`, Net Debt/EBITDA: `{sim_result['post_leverage_display']}`)."
    )

    rec_bullets = [f"**{a['dept']}:** {a['action']}" for a in actions]

    m4_meta = bundle.get("meta", {}).get("M4_TW", bundle.get("meta", {}).get("M4", {}))
    dk_p = m4_meta.get("pvalues", {})
    fc_p = m4_meta.get("fc_pvalues", {})
    lofo = bundle.get("lofo_sensitivity", {}).get("M4_ROIC_TwoWay_FE", {})
    lofo_str = (
        f" LOFO: {lofo.get('dk_p_lt_05_count', '?')}/{lofo.get('n_firms_tested', 16)} alt-örneklemde DK p<0.05."
        if (is_tr and lofo) else
        (f" LOFO: DK p<0.05 in {lofo.get('dk_p_lt_05_count', '?')}/{lofo.get('n_firms_tested', 16)} runs." if lofo else "")
    )
    rel_note = (
        f"Güvenilirlik: `{reliability['reliability_badge']}` (`{reliability['quarters_str']}`, `{reliability['accounting_regime']}`, Eksik: `{reliability['missing_data']}`)."
        if reliability else "Özel profil manuel girdilerle çalışmıştır."
    ) if is_tr else (
        f"Reliability: `{reliability['reliability_badge']}` (`{reliability['quarters_str']}`, `{reliability['accounting_regime']}`, Missing: `{reliability['missing_data']}`)."
        if reliability else "Custom profile runs on user-supplied balance-sheet inputs."
    )
    lim_txt = (
        f"{rel_note} İki Yönlü FE Model 4 (N={m4_meta.get('n_obs', '?')}): `GPR×Kaldıraç` DK p={dk_p.get('gpr_x_lev', 0.016):.3f} / Küçük Küme t p={fc_p.get('gpr_x_lev', 0.026):.3f}.{lofo_str} "
        f"Hayatta kalma yanlılığı, 3-çeyrek TTM örtüşmesi, statik ihracat payı tahmini ve %25 standart vergi varsayımı mevcuttur. "
        f"**SPK & Yasal Uyarı:** Burada yer alan bilgi, analiz ve senaryolar yatırım danışmanlığı kapsamında değildir; kesin nedensellik kanıtı veya gelecek fiyat/kâr tahmini sunmaz."
        if is_tr else
        f"{rel_note} Two-Way FE Model 4 (N={m4_meta.get('n_obs', '?')}): `GPR×Leverage` DK p={dk_p.get('gpr_x_lev', 0.016):.3f} / Small-Cluster t p={fc_p.get('gpr_x_lev', 0.026):.3f}.{lofo_str} "
        f"Survivorship bias, 3-quarter TTM overlap, static export-share estimates, and a standardized 25% ROIC tax rate apply. "
        f"**Legal & Regulatory Notice:** Not investment advice under SEC/SPK regulations; reflects historical conditional associations and scenario sensitivities, not causal proof or financial forecasts."
    )

    sections = {
        "vulnerabilities": " ".join(vulns),
        "geopolitical_exposure": geo_exp,
        "financial_impact": impact_txt,
        "strategic_actions": rec_bullets,
        "data_limitations": lim_txt,
    }
    if is_tr:
        md = (
            f"# GeoFin Yönetici Özeti — {entity_label}\n\n"
            f"### 1. Temel Finansal Kırılganlıklar\n{sections['vulnerabilities']}\n\n"
            f"### 2. Jeopolitik Risk Maruziyeti\n{sections['geopolitical_exposure']}\n\n"
            f"### 3. Olası Finansal Etki\n{sections['financial_impact']}\n\n"
            f"### 4. Önerilen Stratejik Aksiyonlar\n" + "\n".join(f"- {b}" for b in rec_bullets) + "\n\n"
            f"### 5. Veri Sınırları & Metodoloji Notu\n{sections['data_limitations']}\n"
        )
    else:
        md = (
            f"# GeoFin Executive Summary — {entity_label}\n\n"
            f"### 1. Key Financial Vulnerabilities\n{sections['vulnerabilities']}\n\n"
            f"### 2. Geopolitical Exposure\n{sections['geopolitical_exposure']}\n\n"
            f"### 3. Potential Financial Impact\n{sections['financial_impact']}\n\n"
            f"### 4. Recommended Strategic Actions\n" + "\n".join(f"- {b}" for b in rec_bullets) + "\n\n"
            f"### 5. Data Limitations & Methodology\n{sections['data_limitations']}\n"
        )
    sections["markdown"] = md
    return sections


def build_company_profile(panel: pd.DataFrame, quality: pd.DataFrame, ev_firm: pd.DataFrame, ticker: str, lang: str = "en") -> dict[str, Any]:
    sub = panel[panel["ticker"] == ticker].sort_values("quarter").copy()
    if sub.empty:
        return {}
    last = sub.iloc[-1]
    sector = str(last["sector"])
    peer_cols = ["ebitda_margin", "roic", "net_debt_to_ebitda", "cash_ratio", "current_ratio", "altman_z_em", "ccc_days", "resilience_index"]
    peer_df = (
        panel[panel["sector"] == sector]
        .groupby(["ticker", "name", "market"], as_index=False)[peer_cols]
        .mean(numeric_only=True)
        .round(2)
        .sort_values("resilience_index", ascending=False)
    )
    scorecard_df, sc_meta = build_company_scorecard(panel, quality, ticker, lang=lang)
    reliability = build_data_reliability_indicator(panel, quality, ticker, lang=lang)
    firm_cars = ev_firm[ev_firm["ticker"] == ticker].sort_values("event_date").copy() if not ev_firm.empty else pd.DataFrame()
    q_row = quality[quality["ticker"] == ticker].iloc[0].to_dict() if (not quality.empty and (quality["ticker"] == ticker).any()) else {}

    return {
        "ticker": ticker,
        "name": str(last["name"]),
        "market": str(last["market"]),
        "sector": sector,
        "latest_quarter": str(last["quarter"]),
        "n_quarters": int(len(sub)),
        "ts": sub,
        "base_ent": sc_meta["base_ent"],
        "baseline_health": sc_meta["baseline_health"],
        "sector_rank": sc_meta["sector_rank"],
        "scorecard_df": scorecard_df,
        "reliability": reliability,
        "peers": peer_df,
        "cars": firm_cars,
        "audit": q_row,
    }


def build_turkey_risk_summary(panel: pd.DataFrame, macro: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not macro.empty:
        m = macro.sort_values("quarter").copy()
        out["macro_ts"] = m
        out["latest_q"] = str(m["quarter"].iloc[-1])
        out["latest_gprc_tur"] = float(m["gprc_tur"].dropna().iloc[-1]) if "gprc_tur" in m.columns and m["gprc_tur"].notna().any() else np.nan
        out["avg_gprc_tur"] = float(m["gprc_tur"].mean()) if "gprc_tur" in m.columns else np.nan
        out["latest_usdtry"] = float(m["usdtry"].dropna().iloc[-1]) if "usdtry" in m.columns and m["usdtry"].notna().any() else np.nan
        out["latest_brent"] = float(m["brent_usd"].dropna().iloc[-1]) if "brent_usd" in m.columns and m["brent_usd"].notna().any() else np.nan
        out["latest_vix"] = float(m["vix"].dropna().iloc[-1]) if "vix" in m.columns and m["vix"].notna().any() else np.nan

    if not panel.empty:
        bist = panel[panel["market"] == "BIST"].copy()
        us = panel[panel["market"] == "US"].copy()
        out["bist_vs_us"] = pd.DataFrame([
            {
                "Market": "BIST (8 Firms)",
                "Avg EBITDA Margin (%)": round(float(bist["ebitda_margin"].mean()), 2),
                "Avg ROIC (%)": round(float(bist["roic"].mean()), 2),
                "Avg Net Debt/EBITDA (x)": round(float(bist["net_debt_to_ebitda"].mean()), 2),
                "Avg Cash Ratio (x)": round(float(bist["cash_ratio"].mean()), 2),
                "Avg Resilience Index": round(float(bist["resilience_index"].mean()), 2),
            },
            {
                "Market": "US Peers (8 Firms)",
                "Avg EBITDA Margin (%)": round(float(us["ebitda_margin"].mean()), 2),
                "Avg ROIC (%)": round(float(us["roic"].mean()), 2),
                "Avg Net Debt/EBITDA (x)": round(float(us["net_debt_to_ebitda"].mean()), 2),
                "Avg Cash Ratio (x)": round(float(us["cash_ratio"].mean()), 2),
                "Avg Resilience Index": round(float(us["resilience_index"].mean()), 2),
            },
        ])
        try_firms = bist[bist["ticker"].isin(TRY_FUNCTIONAL_BIST_TICKERS)]
        fx_firms = bist[~bist["ticker"].isin(TRY_FUNCTIONAL_BIST_TICKERS)]
        pre_try = try_firms[try_firms["quarter"] < config.TMS29_START_PERIOD]
        post_try = try_firms[try_firms["quarter"] >= config.TMS29_START_PERIOD]
        post_fx = fx_firms[fx_firms["quarter"] >= config.TMS29_START_PERIOD]
        out["tms29_split"] = pd.DataFrame([
            {
                "Regime": "TRY-Func. Pre-TMS 29 (5 Firms, <=2023Q3)",
                "Obs": int(len(pre_try)),
                "EBITDA Margin (%)": round(float(pre_try["ebitda_margin"].mean()), 2),
                "ROIC (%)": round(float(pre_try["roic"].mean()), 2),
                "Net Debt/EBITDA (x)": round(float(pre_try["net_debt_to_ebitda"].mean()), 2),
                "Cash Ratio (x)": round(float(pre_try["cash_ratio"].mean()), 2),
            },
            {
                "Regime": "TRY-Func. TMS 29 Active (5 Firms, >=2023Q4)",
                "Obs": int(len(post_try)),
                "EBITDA Margin (%)": round(float(post_try["ebitda_margin"].mean()), 2),
                "ROIC (%)": round(float(post_try["roic"].mean()), 2),
                "Net Debt/EBITDA (x)": round(float(post_try["net_debt_to_ebitda"].mean()), 2),
                "Cash Ratio (x)": round(float(post_try["cash_ratio"].mean()), 2),
            },
            {
                "Regime": "FX-Func. TMS 29 Exempt (THYAO/PGSUS/EREGL, >=2023Q4)",
                "Obs": int(len(post_fx)),
                "EBITDA Margin (%)": round(float(post_fx["ebitda_margin"].mean()), 2),
                "ROIC (%)": round(float(post_fx["roic"].mean()), 2),
                "Net Debt/EBITDA (x)": round(float(post_fx["net_debt_to_ebitda"].mean()), 2),
                "Cash Ratio (x)": round(float(post_fx["cash_ratio"].mean()), 2),
            },
        ])
        bist_f = (
            bist.groupby(["ticker", "name", "sector"], as_index=False)[
                ["ebitda_margin", "roic", "net_debt_to_ebitda", "cash_ratio", "export_share_est", "resilience_index"]
            ]
            .mean(numeric_only=True)
            .round(2)
            .sort_values("resilience_index", ascending=False)
        )
        bist_f["func_ccy"] = bist_f["ticker"].map(lambda tk: BIST_FUNCTIONAL_CURRENCY.get(str(tk), "TRY"))
        out["bist_firms"] = bist_f
    return out
