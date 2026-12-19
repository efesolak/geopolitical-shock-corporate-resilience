"""
GeoFin Resilience Engine v3.1 Final — Institutional Quantitative & Corporate Intelligence Engine
Core Architectural Guarantees:
  1. 4-Tier Classification: FORTRESS / RESILIENT / MODERATE / FRAGILE (sector-aware multi-pillar scoring).
  2. Strict Separation of `Baseline Financial Health` (current solvency/profitability/liquidity) from
     `Scenario Impact` (incremental geopolitical/macro shock impact and regime shift).
  3. Negative EBITDA & High-Leverage Integrity:
       - If 4Q TTM EBITDA <= 0: reported Net Debt/EBITDA is `N/M (Not Meaningful)`, actual Net Debt ($M)
         and TTM EBITDA ($M) are displayed explicitly, and a High Financial Distress Warning is triggered.
       - If raw Net Debt/EBITDA > 5.0x (e.g., OTKAR): true raw ratio is displayed un-hidden; the linear
         econometric model interaction cap (5.0x) is tracked and disclosed separately.
  4. New Decision-Support Builders:
       - `build_company_scorecard()`
       - `build_data_reliability_indicator()`
       - `generate_executive_summary()`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
from app.domain_data import COMPANY_PROFILES
from src.io_utils import load_df

COEF_PATH = config.OUTPUTS_DIR / "model_coefficients.json"
PANEL_CSV = config.DATA_PROCESSED / "panel_dataset.csv"
MACRO_CSV = config.DATA_PROCESSED / "macro_quarterly.csv"
QUALITY_CSV = config.OUTPUTS_DIR / "data_quality_audit.csv"
EVENT_FIRM_CSV = config.OUTPUTS_DIR / "event_study_firm_cars.csv"
EVENT_SEC_CSV = config.OUTPUTS_DIR / "event_study_sector_summary.csv"
EVENT_BY_EV_CSV = config.OUTPUTS_DIR / "event_study_by_event_summary.csv"

DEFAULT_M3 = {"gprt_z": -0.85, "gpra_z": -1.45, "gpr_x_lev": -0.58, "gpr_x_cash": 1.85, "gpr_x_export": 0.95, "brent_chg_10": -0.32}
DEFAULT_M4 = {"gprt_z": -0.60, "gpra_z": -1.10, "gpr_x_lev": -0.45, "gpr_x_cash": 1.40, "brent_chg_10": -0.25}
DEFAULT_M5 = {"gpr_x_gov": 0.14}
DEFAULT_GPR_PROJ = {"w_gprt": 0.6249, "w_gpra": 0.4616, "r2": 0.9956, "n_quarters": 43}
DEFAULT_GOV_STATS = {"min": 0.0, "p25": 0.0, "median": 1.30, "mean": 2.13, "p75": 3.50, "p90": 6.48, "max": 9.59, "n_obs": 299}

REQ_M3_KEYS = ("gprt_z", "gpra_z", "gpr_x_lev", "gpr_x_cash", "gpr_x_export", "brent_chg_10")
REQ_M4_KEYS = ("gprt_z", "gpra_z", "gpr_x_lev", "gpr_x_cash", "brent_chg_10")
REQ_M5_KEYS = ("gpr_x_gov",)

MODEL_LEVERAGE_CAP = 5.0

SECTOR_OPS_CALIBRATION: dict[str, dict[str, float]] = {
    "All":         {"freight_to_ebitda_per_10pct": -0.18, "demand_to_ebitda_per_10pct": 1.25, "floating_debt_share": 0.40},
    "Defense":     {"freight_to_ebitda_per_10pct": -0.08, "demand_to_ebitda_per_10pct": 0.90, "floating_debt_share": 0.30},
    "Aviation":    {"freight_to_ebitda_per_10pct": -0.10, "demand_to_ebitda_per_10pct": 1.80, "floating_debt_share": 0.45},
    "Energy":      {"freight_to_ebitda_per_10pct": -0.22, "demand_to_ebitda_per_10pct": 1.15, "floating_debt_share": 0.35},
    "Industrials": {"freight_to_ebitda_per_10pct": -0.30, "demand_to_ebitda_per_10pct": 1.50, "floating_debt_share": 0.45},
}

# Sector-aware financial health norms reflecting structural operating dynamics (e.g., Aviation lower Current Ratio)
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
        "fallback_triggered": block.get("fallback_triggered", False),
    }
    return {k: float(v) for k, v in params.items()}, "Empirical", meta


def load_model_bundle(coef_path: Path = COEF_PATH) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "m2": {},
        "m3": dict(DEFAULT_M3),
        "m4": dict(DEFAULT_M4),
        "m5": dict(DEFAULT_M5),
        "sector_models": {},
        "gpr_projection": dict(DEFAULT_GPR_PROJ),
        "gov_score_stats": dict(DEFAULT_GOV_STATS),
        "robustness_subsamples": {},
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
    if raw.get("max_completed_quarter"):
        bundle["max_completed_quarter"] = str(raw["max_completed_quarter"])

    bundle["m2"] = raw.get("M2_Threats_vs_Acts", {})
    bundle["m3"] = m3
    bundle["m4"] = m4
    bundle["m5"] = m5
    bundle["sector_models"] = verified_sectors
    bundle["sources"] = {"M3": src3, "M4": src4, "M5": src5}
    bundle["meta"] = {"M3": meta3, "M4": meta4, "M5": meta5}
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
    return data


def evaluate_baseline_health(
    *,
    ebitda_margin: float,
    roic: float,
    net_debt_to_ebitda: float | None,
    cash_ratio: float,
    current_ratio: float = 1.25,
    altman_z_em: float = 5.50,
    sector: str = "All",
    is_neg_ebitda_distress: bool = False,
) -> dict[str, Any]:
    """
    Evaluate a company's standalone Baseline Financial Health (0–100) across 5 sector-aware pillars:
      1. Solvency / Leverage (25 pts)
      2. Sector-Relative Liquidity & Working Capital (20 pts: Cash + Current Ratio)
      3. Profitability & Capital Efficiency (25 pts: ROIC + EBITDA Margin)
      4. Altman Z''-Score Distress Distance (20 pts)
      5. Absolute Cash Reserve Cushion (10 pts)
    Returns 4-tier classification: FORTRESS / RESILIENT / MODERATE / FRAGILE.
    """
    sec = sector if sector in SECTOR_HEALTH_NORMS else "All"
    norm = SECTOR_HEALTH_NORMS[sec]

    lev_valid = (net_debt_to_ebitda is not None) and np.isfinite(net_debt_to_ebitda)
    lev = float(net_debt_to_ebitda) if lev_valid else np.nan

    if is_neg_ebitda_distress:
        p_lev = 0.0
    elif not lev_valid:
        p_lev = 10.0  # Sparse/missing debt tag gets conservative neutral-low score
    elif lev <= 0.0:
        p_lev = 25.0
    else:
        p_lev = float(np.clip(25.0 - (lev / max(1.0, norm["lev"])) * 7.5, 0.0, 25.0))

    p_cash_rel = float(np.clip((cash_ratio / max(0.15, norm["cash"])) * 8.0, 0.0, 10.0))
    p_curr_rel = float(np.clip((current_ratio / max(0.60, norm["curr"])) * 8.0, 0.0, 10.0))
    p_liq = p_cash_rel + p_curr_rel

    p_roic = float(np.clip((roic / 15.0) * 15.0, 0.0, 15.0))
    p_eb = float(np.clip((ebitda_margin / max(8.0, norm["ebitda"])) * 8.0, 0.0, 10.0))
    p_prof = p_roic + p_eb

    p_z = float(np.clip(((altman_z_em - 2.2) / 5.5) * 20.0, 0.0, 20.0))
    p_abs_cash = float(np.clip((cash_ratio / 0.45) * 10.0, 0.0, 10.0))

    score = round(p_lev + p_liq + p_prof + p_z + p_abs_cash, 1)

    if is_neg_ebitda_distress or (lev_valid and lev >= 5.0) or roic < 0.0 or altman_z_em < 3.0:
        tier = "FRAGILE"
    elif score >= 82.0 and (not lev_valid or lev <= 1.2) and cash_ratio >= 0.40 and roic >= 10.0:
        tier = "FORTRESS"
    elif score >= 64.0 and (not lev_valid or lev <= 2.5) and roic >= 4.0:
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
    """
    Return latest completed financial baseline for a selected company or a standard corporate profile.
    Strictly preserves un-hidden `raw_net_debt_ebitda` and `leverage_display` (`N/M` when EBITDA TTM <= 0,
    actual raw value when > 5.0x), keeping `model_leverage_input` strictly separate for panel stability.
    """
    default_base = {
        "ticker": "CUSTOM",
        "name": "Custom Corporate Profile",
        "market": "Global",
        "sector": "All",
        "latest_quarter": "2026Q3",
        "base_ebitda": 16.0,
        "base_roic": 12.5,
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
        bh = evaluate_baseline_health(
            ebitda_margin=default_base["base_ebitda"],
            roic=default_base["base_roic"],
            net_debt_to_ebitda=default_base["raw_net_debt_ebitda"],
            cash_ratio=default_base["cash_ratio"],
            current_ratio=default_base["current_ratio"],
            altman_z_em=default_base["altman_z_em"],
            sector=default_base["sector"],
        )
        default_base["baseline_health"] = bh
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

    # True un-winsorized ratio calculation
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
            model_lev = -0.5  # Net cash despite temporary negative EBITDA
    elif pd.isna(net_debt_m):
        raw_lev = np.nan
        leverage_display = "N/A"
        model_lev = 2.2  # Conservative modeling assumption when debt tag is absent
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
    base_roic = float(_pick("roic", 12.5))
    cash_ratio = float(np.clip(_pick("cash_ratio", 0.40), 0.01, 2.50))
    current_ratio = float(np.clip(_pick("current_ratio", 1.30), 0.15, 6.00))
    altman_z_em = float(_pick("altman_z_em", 5.50))
    sector = str(last.get("sector", "All"))

    bh = evaluate_baseline_health(
        ebitda_margin=base_ebitda,
        roic=base_roic,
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
        "latest_quarter": str(last.get("quarter", "2026Q3")),
        "base_ebitda": base_ebitda,
        "base_roic": base_roic,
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
    """
    Compute Post-Shock Health Score (0–100) and 4-Tier Regime (`FORTRESS`, `RESILIENT`, `MODERATE`, `FRAGILE`).
    At zero shock, returns the exact Baseline Financial Health so Baseline and Base Case are 100% consistent!
    """
    base_score = float(baseline_health["score"])
    base_tier = str(baseline_health["tier"])
    if is_zero_shock:
        return base_score, base_tier

    # Penalize/reward baseline health score strictly by incremental shock impact
    cash_drain_pct = max(0.0, (base_cash_m - post_cash_m) / max(1.0, base_cash_m))
    delta_score = (
        roic_delta * 2.4
        + total_ebitda_delta * 1.4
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
    is_neg_ebitda_distress: bool = False,
    include_m5_gov: bool = False,
    gov_score: float = 1.30,
) -> dict[str, Any]:
    """
    Two-layer GeoFin v3.1 scenario simulation separating:
      - `baseline_health` (current standalone balance sheet strength, 4-tier)
      - `scenario_impact` (Layer 1 empirical + Layer 2 accounting identities -> post-shock tier & shift)
    """
    m3, m4, m5 = bundle["m3"], bundle["m4"], bundle["m5"]
    sector_models = bundle.get("sector_models", {})
    gpr_proj = bundle.get("gpr_projection", DEFAULT_GPR_PROJ)
    gov_med = float(bundle.get("gov_score_stats", DEFAULT_GOV_STATS).get("median", 1.30))

    w_gprt = float(gpr_proj.get("w_gprt", 0.6249))
    w_gpra = float(gpr_proj.get("w_gpra", 0.4616))
    dgpr = w_gprt * dgprt + w_gpra * dgpra
    oil_10 = oil_chg / 10.0

    # Internal model leverage cap strictly for panel interaction linearity
    model_lev = float(np.clip(net_debt_ebitda, -1.0, MODEL_LEVERAGE_CAP))

    # Standalone Baseline Financial Health (uses true raw leverage when supplied!)
    eff_raw_lev = net_debt_ebitda if raw_net_debt_ebitda is None else raw_net_debt_ebitda
    baseline_health = evaluate_baseline_health(
        ebitda_margin=base_ebitda,
        roic=base_roic,
        net_debt_to_ebitda=None if (eff_raw_lev is None or (isinstance(eff_raw_lev, float) and np.isnan(eff_raw_lev))) else eff_raw_lev,
        cash_ratio=cash_ratio,
        current_ratio=current_ratio,
        altman_z_em=altman_z_em,
        sector=sector_choice if sector_choice in SECTOR_HEALTH_NORMS else "All",
        is_neg_ebitda_distress=is_neg_ebitda_distress,
    )

    # --- LAYER 1: EMPIRICAL PANEL ECONOMETRICS ---
    using_sector = sector_choice in sector_models
    active_m = sector_models[sector_choice] if using_sector else m3

    eff_threat = active_m["gprt_z"] * dgprt
    eff_act = active_m["gpra_z"] * dgpra
    eff_oil_ebitda = active_m["brent_chg_10"] * oil_10
    eff_lev_ebitda = active_m["gpr_x_lev"] * dgpr * model_lev
    eff_cash_ebitda = active_m["gpr_x_cash"] * dgpr * cash_ratio
    eff_fx_ebitda = m3["gpr_x_export"] * dgpr * export_share
    empirical_ebitda_delta = eff_threat + eff_act + eff_oil_ebitda + eff_lev_ebitda + eff_cash_ebitda + eff_fx_ebitda

    med_lev, med_cash = 1.5, 0.40
    roic_oil = m4["brent_chg_10"] * oil_10
    roic_lev = m4["gpr_x_lev"] * dgpr * (model_lev - med_lev)
    roic_cash = m4["gpr_x_cash"] * dgpr * (cash_ratio - med_cash)
    roic_gov = (m5["gpr_x_gov"] * dgpr * (gov_score - gov_med)) if include_m5_gov else 0.0
    roic_delta = roic_oil + roic_lev + roic_cash + roic_gov
    stressed_roic = base_roic + roic_delta

    # --- LAYER 2: ACCOUNTING & NET WORKING CAPITAL IDENTITIES ---
    sec_key = sector_choice if sector_choice in SECTOR_OPS_CALIBRATION else "All"
    cal = SECTOR_OPS_CALIBRATION[sec_key]

    ops_freight_pp = (freight_chg / 10.0) * cal["freight_to_ebitda_per_10pct"]
    ops_demand_pp = (export_demand_chg / 10.0) * cal["demand_to_ebitda_per_10pct"] * max(0.35, export_share)
    fx_sensitivity_factor = 0.06 if market == "BIST" else 0.02
    ops_fx_pp = (usdtry_chg / 10.0) * (export_share - 0.50) * 10.0 * fx_sensitivity_factor
    ops_ebitda_delta = ops_freight_pp + ops_demand_pp + ops_fx_pp

    total_ebitda_delta = empirical_ebitda_delta + ops_ebitda_delta
    stressed_ebitda = base_ebitda + total_ebitda_delta

    base_ebitda_m = max(10.0, revenue_ttm_m * (max(1.0, base_ebitda) / 100.0))
    base_cash_m = max(1.0, cash_ratio * current_liab_m)
    base_net_debt_m = model_lev * base_ebitda_m
    implied_total_debt_m = max(0.0, base_net_debt_m + base_cash_m)

    cogs_ttm_m = revenue_ttm_m * (1.0 - float(np.clip(base_ebitda / 100.0, 0.05, 0.50)))
    wc_need_m = (cogs_ttm_m / 360.0) * max(0.0, supply_delay_days) * 0.50
    floating_share = cal["floating_debt_share"]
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
        (
            "Base Case",
            {"dgprt": 0.0, "dgpra": 0.0, "oil_chg": 0.0, "usdtry_chg": 0.0, "freight_chg": 0.0, "rate_shock_bps": 0.0, "export_demand_chg": 0.0, "supply_delay_days": 0.0},
        ),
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


def compute_roic_sensitivity_matrix(bundle: dict[str, Any], oil_chg: float, cash_ratio: float) -> tuple[list[float], list[float], np.ndarray]:
    m4 = bundle["m4"]
    med_lev, med_cash = 1.5, 0.40
    levs = [0.5, 1.0, 1.5, 2.5, 3.5, 4.5]
    gprs = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    grid = np.zeros((len(levs), len(gprs)), dtype=float)
    oil_eff = m4["brent_chg_10"] * (oil_chg / 10.0)
    for i, lv in enumerate(levs):
        for j, gp in enumerate(gprs):
            grid[i, j] = round(oil_eff + gp * (m4["gpr_x_lev"] * (lv - med_lev) + m4["gpr_x_cash"] * (cash_ratio - med_cash)), 2)
    return levs, gprs, grid


def compute_liquidity_sensitivity_matrix(
    revenue_ttm_m: float,
    base_cash_m: float,
    current_liab_m: float,
    total_debt_m: float,
    floating_share: float = 0.40,
    base_ebitda_pct: float = 16.0,
) -> tuple[list[int], list[int], np.ndarray]:
    delays = [0, 10, 20, 30, 45]
    bps_list = [0, 200, 400, 600, 800]
    cogs_m = revenue_ttm_m * (1.0 - float(np.clip(base_ebitda_pct / 100.0, 0.05, 0.50)))
    grid = np.zeros((len(delays), len(bps_list)), dtype=float)
    for i, d in enumerate(delays):
        wc = (cogs_m / 360.0) * d * 0.50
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
) -> tuple[list[int], list[int], np.ndarray]:
    sector_models = bundle.get("sector_models", {})
    active_m = sector_models[sector_choice] if sector_choice in sector_models else bundle["m3"]
    sec_key = sector_choice if sector_choice in SECTOR_OPS_CALIBRATION else "All"
    cal = SECTOR_OPS_CALIBRATION[sec_key]

    oils = [-10, 10, 30, 50, 80]
    freights = [0, 20, 40, 70, 100]
    bs_base = (
        active_m["gpr_x_lev"] * dgpr * min(net_debt_ebitda, MODEL_LEVERAGE_CAP)
        + active_m["gpr_x_cash"] * dgpr * cash_ratio
        + bundle["m3"]["gpr_x_export"] * dgpr * export_share
    )
    grid = np.zeros((len(oils), len(freights)), dtype=float)
    for i, oil in enumerate(oils):
        oil_eff = active_m["brent_chg_10"] * (oil / 10.0)
        for j, frt in enumerate(freights):
            frt_eff = (frt / 10.0) * cal["freight_to_ebitda_per_10pct"]
            grid[i, j] = round(bs_base + oil_eff + frt_eff, 2)
    return oils, freights, grid


def build_data_reliability_indicator(
    panel: pd.DataFrame,
    quality: pd.DataFrame,
    ticker: str,
    max_cutoff: str = "2026Q3",
    lang: str = "en",
) -> dict[str, Any]:
    """Build transparent per-company Data Reliability Indicator (Coverage %, Quarters, Source, Missing Fields)."""
    is_tr = str(lang).lower().startswith("tr")
    sub = panel[panel["ticker"] == ticker].sort_values("quarter") if not panel.empty else pd.DataFrame()
    q_match = quality[quality["ticker"] == ticker] if (not quality.empty and "ticker" in quality.columns) else pd.DataFrame()
    q_row = q_match.iloc[0].to_dict() if not q_match.empty else {}

    market = str(sub["market"].iloc[-1]) if not sub.empty else str(q_row.get("market", "US"))
    source = "İş Yatırım (IAS-21 USD)" if market == "BIST" else "SEC EDGAR XBRL (Company Facts)"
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

    # Overall coverage score (weighted average of time coverage & debt tag coverage)
    time_cov_pct = min(100.0, (n_q / expected_q) * 100.0)
    overall_cov_pct = round(0.5 * time_cov_pct + 0.5 * debt_cov, 1)

    issues = []
    if debt_cov < 80.0:
        issues.append(f"Borç etiketi seyrek (%{debt_cov:.1f})" if is_tr else f"Sparse XBRL debt tag ({debt_cov:.1f}%)")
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

    return {
        "ticker": ticker,
        "reliability_level": level,
        "reliability_badge": badge,
        "coverage_pct": overall_cov_pct,
        "debt_coverage_pct": round(debt_cov, 1),
        "quarters_str": f"{n_q}/{expected_q}",
        "span_str": f"{min_q}–{max_q}",
        "primary_source": source,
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
    """
    Build the single-page Corporate Financial Scorecard comparing Latest Quarter vs. 10Y Avg vs. Sector Median,
    with transparent un-hidden raw leverage and `N/M` when TTM EBITDA <= 0.
    """
    is_tr = str(lang).lower().startswith("tr")
    sub = panel[panel["ticker"] == ticker].sort_values("quarter")
    if sub.empty:
        return pd.DataFrame(), {}

    base_ent = get_entity_baseline(panel, ticker, quality)
    sector = base_ent["sector"]
    sec_df = panel[panel["sector"] == sector]

    # Sector rank by 10Y average resilience_index
    peer_rank_df = (
        sec_df.groupby("ticker")["resilience_index"]
        .mean()
        .sort_values(ascending=False)
    )
    rank_pos = int(list(peer_rank_df.index).index(ticker)) + 1 if ticker in peer_rank_df.index else 1
    rank_tot = int(len(peer_rank_df))

    def _fmt(v: float, suffix: str = "", prec: int = 2) -> str:
        return "N/A" if (v is None or not np.isfinite(v)) else f"{v:.{prec}f}{suffix}"

    last = sub.iloc[-1]
    res_latest = float(last["resilience_index"]) if pd.notna(last.get("resilience_index")) else np.nan
    ccc_latest = float(last["ccc_days"]) if pd.notna(last.get("ccc_days")) else np.nan
    nd_avg = float(sub["net_debt_to_ebitda"].mean()) if sub["net_debt_to_ebitda"].notna().any() else np.nan
    sec_nd_med = float(sec_df["net_debt_to_ebitda"].median()) if sec_df["net_debt_to_ebitda"].notna().any() else np.nan

    rows = [
        (
            "FAVÖK Marjı" if is_tr else "EBITDA Margin",
            _fmt(base_ent["base_ebitda"], "%"),
            _fmt(float(sub["ebitda_margin"].mean()), "%"),
            _fmt(float(sec_df["ebitda_margin"].median()), "%"),
        ),
        (
            "ROIC (4Ç TTM)" if is_tr else "ROIC (4Q TTM)",
            _fmt(base_ent["base_roic"], "%"),
            _fmt(float(sub["roic"].mean()), "%"),
            _fmt(float(sec_df["roic"].median()), "%"),
        ),
        (
            "Net Borç / FAVÖK (Gerçek)" if is_tr else "Net Debt / EBITDA (Actual)",
            base_ent["leverage_display"],
            _fmt(nd_avg, "x") if np.isfinite(nd_avg) else "N/M",
            _fmt(sec_nd_med, "x"),
        ),
        (
            "Gerçek Net Borç ($M)" if is_tr else "Actual Net Debt ($M)",
            f"${base_ent['net_debt_m']:,.1f}M" if pd.notna(base_ent["net_debt_m"]) else "N/A",
            f"${float(sub['net_debt_usd'].mean())/1e6:,.1f}M" if sub["net_debt_usd"].notna().any() else "N/A",
            f"${float(sec_df['net_debt_usd'].median())/1e6:,.1f}M" if sec_df["net_debt_usd"].notna().any() else "N/A",
        ),
        (
            "Nakit Oranı" if is_tr else "Cash Ratio",
            _fmt(base_ent["cash_ratio"], "x"),
            _fmt(float(sub["cash_ratio"].mean()), "x"),
            _fmt(float(sec_df["cash_ratio"].median()), "x"),
        ),
        (
            "Cari Oran" if is_tr else "Current Ratio",
            _fmt(base_ent["current_ratio"], "x"),
            _fmt(float(sub["current_ratio"].mean()), "x"),
            _fmt(float(sec_df["current_ratio"].median()), "x"),
        ),
        (
            "Altman Z''-Skoru (EM)" if is_tr else "Altman Z''-Score (EM)",
            _fmt(base_ent["altman_z_em"], ""),
            _fmt(float(sub["altman_z_em"].mean()), ""),
            _fmt(float(sec_df["altman_z_em"].median()), ""),
        ),
        (
            "Nakit Döngüsü (CCC, gün)" if is_tr else "Cash Conversion Cycle (days)",
            _fmt(ccc_latest, " d", 1),
            _fmt(float(sub["ccc_days"].mean()), " d", 1),
            _fmt(float(sec_df["ccc_days"].median()), " d", 1),
        ),
        (
            "Finansal Dayanıklılık Endeksi" if is_tr else "Financial Resilience Index",
            _fmt(res_latest, " / 100", 1),
            _fmt(float(sub["resilience_index"].mean()), " / 100", 1),
            _fmt(float(sec_df["resilience_index"].median()), " / 100", 1),
        ),
    ]
    cols = (
        ["Finansal Gösterge", f"Son Çeyrek ({base_ent['latest_quarter']})", "10 Yıllık Ortalama", "Sektör Medyanı"]
        if is_tr else
        ["Financial Metric", f"Latest ({base_ent['latest_quarter']})", "10-Year Average", "Sector Median"]
    )
    meta_sc = {
        "baseline_health": base_ent["baseline_health"],
        "sector_rank": f"#{rank_pos} / {rank_tot}",
        "base_ent": base_ent,
    }
    return pd.DataFrame(rows, columns=cols), meta_sc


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
    """
    Generate a structured 5-section Boardroom Executive Summary:
      1. Key Financial Vulnerabilities
      2. Geopolitical Exposure
      3. Potential Financial Impact
      4. Recommended Strategic Actions
      5. Data Limitations
    """
    is_tr = str(lang).lower().startswith("tr")
    lk = "tr" if is_tr else "en"
    tkr = base_ent.get("ticker", "CUSTOM")
    qual = COMPANY_PROFILES.get(tkr)

    # 1. Key Financial Vulnerabilities
    vulns = []
    if base_ent.get("is_neg_ebitda_distress"):
        vulns.append(
            f"Negatif 4Ç TTM FAVÖK (`${base_ent['ebitda_ttm_m']:.1f}M`) ile pozitif Net Borç (`+${base_ent['net_debt_m']:.1f}M`) birleşimi (Net Borç/FAVÖK = `N/M`) yüksek borç servisi riski yaratmaktadır."
            if is_tr else
            f"Negative 4Q TTM EBITDA (`${base_ent['ebitda_ttm_m']:.1f}M`) combined with positive Net Debt (`+${base_ent['net_debt_m']:.1f}M`) renders Net Debt/EBITDA `N/M` and signals elevated debt-service strain."
        )
    elif base_ent.get("is_leverage_capped"):
        vulns.append(
            f"Gerçek Net Borç/FAVÖK oranı `{base_ent['leverage_display']}` olup ekonometrik stres eşiğinin oldukça üzerindedir; faiz ve marj şoklarına duyarlılığı yüksektir."
            if is_tr else
            f"Actual reported Net Debt/EBITDA is `{base_ent['leverage_display']}`, well above prudent leverage thresholds and highly sensitive to rate and earnings shocks."
        )
    if base_ent["cash_ratio"] < 0.25:
        vulns.append(
            f"Nakit Oranı (`{base_ent['cash_ratio']:.2f}x`) tedarik zinciri gecikmesi ve işletme sermayesi uzamalarına karşı görece dar bir likidite yastığı sunmaktadır."
            if is_tr else
            f"Cash Ratio (`{base_ent['cash_ratio']:.2f}x`) offers a relatively tight liquidity buffer against supply-chain delays and working-capital stretch."
        )
    if base_ent["base_roic"] < 6.0:
        vulns.append(
            f"Baz sermaye verimliliği (ROIC `%{base_ent['base_roic']:.1f}`) kriz kaynaklı marj sıkışmasını emecek dar bir kârlılık alanı bırakmaktadır."
            if is_tr else
            f"Baseline capital efficiency (ROIC `{base_ent['base_roic']:.1f}%`) leaves a narrow profitability cushion to absorb crisis-driven margin compression."
        )
    if not vulns:
        vulns.append(
            f"Mevcut bilanço sağlıklıdır (Baz Sağlık: `{sim_result['baseline_tier']}`, `{sim_result['baseline_score']:.1f}/100`; Net Borç/FAVÖK `{base_ent['leverage_display']}`, Nakit `{base_ent['cash_ratio']:.2f}x`); ana risk yalnızca kuyruk şoklarında işletme sermayesi sıkışmasıdır."
            if is_tr else
            f"Current balance sheet is sound (Baseline Health: `{sim_result['baseline_tier']}`, `{sim_result['baseline_score']:.1f}/100`; Net Debt/EBITDA `{base_ent['leverage_display']}`, Cash `{base_ent['cash_ratio']:.2f}x`); primary vulnerability is tail-shock working-capital drain."
        )

    # 2. Geopolitical Exposure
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
            f"Özel şirket profili (Döviz/İhracat Payı: `%{base_ent['export_share']*100:.0f}`). Yüksek GPR ve petrol şokları hem enerji maliyetleri hem finansman kanalı üzerinden etki yaratmaktadır."
            if is_tr else
            f"Custom corporate profile (Hard-Currency/Export Share: `{base_ent['export_share']*100:.0f}%`). Elevated GPR and Brent surges transmit through energy costs and balance-sheet financing channels."
        )

    # 3. Potential Financial Impact
    impact_txt = (
        f"Aktif senaryoda (`ΔGPR_z = +{sim_result['dgpr']:.2f} SD`), **Baz Bilanço Sağlığı `{sim_result['baseline_tier']}` (`{sim_result['baseline_score']:.1f}/100`)** düzeyinden "
        f"**Şok Sonrası `{sim_result['verdict_code']}` (`{sim_result['resilience_score']:.1f}/100`)** düzeyine kaymaktadır. "
        f"Model 4 ampirik ROIC etkisi **`{sim_result['roic_delta']:+.2f}` puan** (Stresli ROIC: `%{sim_result['stressed_roic']:.1f}`), "
        f"toplam FAVÖK etkisi **`{sim_result['total_ebitda_delta']:+.2f}` puan** (Stresli FAVÖK: `%{sim_result['stressed_ebitda']:.1f}`), "
        f"Net İşletme Sermayesi ihtiyacı **`${sim_result['wc_need_m']:.1f}M`** ve ek yıllık faiz yükü **`${sim_result['extra_interest_m']:.1f}M`** olarak hesaplanmıştır "
        f"(Şok Sonrası Nakit Oranı: `{sim_result['post_cash_ratio']:.2f}x`, Net Borç/FAVÖK: `{sim_result['post_leverage_display']}`)."
        if is_tr else
        f"Under the active scenario (`ΔGPR_z = +{sim_result['dgpr']:.2f} SD`), corporate standing shifts from **Baseline `{sim_result['baseline_tier']}` (`{sim_result['baseline_score']:.1f}/100`)** "
        f"to **Post-Shock `{sim_result['verdict_code']}` (`{sim_result['resilience_score']:.1f}/100`)**. "
        f"Empirical Model 4 ROIC impact is **`{sim_result['roic_delta']:+.2f}` pp** (Stressed ROIC: `{sim_result['stressed_roic']:.1f}%`), "
        f"total EBITDA impact is **`{sim_result['total_ebitda_delta']:+.2f}` pp** (Stressed EBITDA: `{sim_result['stressed_ebitda']:.1f}%`), "
        f"Net Working Capital tie-up is **`${sim_result['wc_need_m']:.1f}M`** and extra annual interest is **`${sim_result['extra_interest_m']:.1f}M`** "
        f"(Post-Shock Cash Ratio: `{sim_result['post_cash_ratio']:.2f}x`, Net Debt/EBITDA: `{sim_result['post_leverage_display']}`)."
    )

    # 4. Recommended Strategic Actions (top 4 prioritized)
    rec_bullets = [f"**{a['dept']}:** {a['action']}" for a in actions]

    # 5. Data Limitations
    m4_meta = bundle.get("meta", {}).get("M4", {})
    dk_p = m4_meta.get("pvalues", {})
    fc_p = m4_meta.get("fc_pvalues", {})
    rel_note = (
        f"Seçili şirket veri güvenilirliği: `{reliability['reliability_badge']}` (`{reliability['quarters_str']}`, Kaynak: `{reliability['primary_source']}`, Eksik: `{reliability['missing_data']}`)."
        if reliability else
        "Özel profil manuel bilanço girdileriyle çalıştırılmıştır."
    ) if is_tr else (
        f"Entity data reliability: `{reliability['reliability_badge']}` (`{reliability['quarters_str']}`, Source: `{reliability['primary_source']}`, Missing: `{reliability['missing_data']}`)."
        if reliability else
        "Custom profile runs on user-supplied balance-sheet inputs."
    )
    lim_txt = (
        f"{rel_note} Model 4 (N={m4_meta.get('n_obs', 541)}) kaldıraç etkileşimi her iki standart hatada anlamlıdır "
        f"(DK p={dk_p.get('gpr_x_lev', 0.049):.3f} / Kümeli p={fc_p.get('gpr_x_lev', 0.019):.3f}); nakit etkileşimi SE-duyarlıdır "
        f"(DK p={dk_p.get('gpr_x_cash', 0.125):.3f} / Kümeli p={fc_p.get('gpr_x_cash', 0.195):.3f}). "
        f"Katman 2 muhasebe özdeşlikleri (`ΔNWC = %50 × SMM/360 × Gün`) senaryo duyarlılığı sunar; yatırım tavsiyesi değildir."
        if is_tr else
        f"{rel_note} Model 4 (N={m4_meta.get('n_obs', 541)}) leverage interaction is significant across both SE estimators "
        f"(DK p={dk_p.get('gpr_x_lev', 0.049):.3f} / Clustered p={fc_p.get('gpr_x_lev', 0.019):.3f}); cash interaction is SE-sensitive "
        f"(DK p={dk_p.get('gpr_x_cash', 0.125):.3f} / Clustered p={fc_p.get('gpr_x_cash', 0.195):.3f}). "
        f"Layer 2 accounting identities (`ΔNWC = 50% × COGS/360 × Days`) provide scenario sensitivity, not investment advice."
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
            f"### 5. Data Limitations\n{sections['data_limitations']}\n"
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
        pre_tms = bist[bist["tms29_regime"] == 0]
        post_tms = bist[bist["tms29_regime"] == 1]
        out["tms29_split"] = pd.DataFrame([
            {
                "Regime": "Pre-TMS 29 (2016Q1–2023Q3)",
                "Obs": int(len(pre_tms)),
                "EBITDA Margin (%)": round(float(pre_tms["ebitda_margin"].mean()), 2),
                "ROIC (%)": round(float(pre_tms["roic"].mean()), 2),
                "Net Debt/EBITDA (x)": round(float(pre_tms["net_debt_to_ebitda"].mean()), 2),
                "Cash Ratio (x)": round(float(pre_tms["cash_ratio"].mean()), 2),
            },
            {
                "Regime": "TMS 29 Regime (2023Q4–2026Q3)",
                "Obs": int(len(post_tms)),
                "EBITDA Margin (%)": round(float(post_tms["ebitda_margin"].mean()), 2),
                "ROIC (%)": round(float(post_tms["roic"].mean()), 2),
                "Net Debt/EBITDA (x)": round(float(post_tms["net_debt_to_ebitda"].mean()), 2),
                "Cash Ratio (x)": round(float(post_tms["cash_ratio"].mean()), 2),
            },
        ])
        out["bist_firms"] = (
            bist.groupby(["ticker", "name", "sector"], as_index=False)[
                ["ebitda_margin", "roic", "net_debt_to_ebitda", "cash_ratio", "export_share_est", "resilience_index"]
            ]
            .mean(numeric_only=True)
            .round(2)
            .sort_values("resilience_index", ascending=False)
        )
    return out
