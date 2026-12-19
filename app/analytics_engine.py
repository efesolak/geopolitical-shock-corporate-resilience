"""
GeoFin Resilience Engine v3.0 — Core Quantitative & Scenario Analytics Engine
Cleanly separates:
  Layer 1 — Empirical Panel Econometrics (Model 4 ROIC, Model 3/Sector EBITDA, Model 5 Experimental)
  Layer 2 — Transparent Financial Accounting & Working-Capital Identities (Supply Delay -> WC Cash Drain,
            Interest Rate Shock -> Floating-Debt Cost, Calibrated Freight/FX/Demand Operating Sensitivities)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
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

# Transparent calibrated operational sensitivities for non-panel variables (Layer 2 — explicitly labeled)
SECTOR_OPS_CALIBRATION: dict[str, dict[str, float]] = {
    "All":         {"freight_to_ebitda_per_10pct": -0.18, "demand_to_ebitda_per_10pct": 1.25, "floating_debt_share": 0.40},
    "Defense":     {"freight_to_ebitda_per_10pct": -0.08, "demand_to_ebitda_per_10pct": 0.90, "floating_debt_share": 0.30},
    "Aviation":    {"freight_to_ebitda_per_10pct": -0.10, "demand_to_ebitda_per_10pct": 1.80, "floating_debt_share": 0.45},
    "Energy":      {"freight_to_ebitda_per_10pct": -0.22, "demand_to_ebitda_per_10pct": 1.15, "floating_debt_share": 0.35},
    "Industrials": {"freight_to_ebitda_per_10pct": -0.30, "demand_to_ebitda_per_10pct": 1.50, "floating_debt_share": 0.45},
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
    """Load and independently verify M1–M5, GPR projection, governance stats & subsample robustness."""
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
    """Load all processed datasets cleanly with empty DataFrame fallbacks if absent."""
    data: dict[str, Any] = {"bundle": load_model_bundle(COEF_PATH)}
    data["panel"] = load_df(config.DATA_PROCESSED, "panel_dataset") if PANEL_CSV.exists() else pd.DataFrame()
    data["macro"] = load_df(config.DATA_PROCESSED, "macro_quarterly") if MACRO_CSV.exists() else pd.DataFrame()
    data["quality"] = pd.read_csv(QUALITY_CSV) if QUALITY_CSV.exists() else pd.DataFrame()
    data["ev_firm"] = pd.read_csv(EVENT_FIRM_CSV) if EVENT_FIRM_CSV.exists() else pd.DataFrame()
    data["ev_sector"] = pd.read_csv(EVENT_SEC_CSV) if EVENT_SEC_CSV.exists() else pd.DataFrame()
    data["ev_by_event"] = pd.read_csv(EVENT_BY_EV_CSV) if EVENT_BY_EV_CSV.exists() else pd.DataFrame()
    return data


def get_entity_baseline(panel: pd.DataFrame, ticker: str | None) -> dict[str, Any]:
    """Return latest completed financial baseline for a selected company or a standard corporate profile."""
    default_base = {
        "ticker": "CUSTOM",
        "name": "Custom Corporate Profile",
        "market": "Global",
        "sector": "All",
        "latest_quarter": "2026Q3",
        "base_ebitda": 16.0,
        "base_roic": 12.5,
        "net_debt_ebitda": 2.2,
        "cash_ratio": 0.40,
        "export_share": 0.45,
        "revenue_ttm_m": 4000.0,
        "cash_m": 600.0,
        "current_liab_m": 1500.0,
        "total_debt_m": 2000.0,
        "ebitda_ttm_m": 640.0,
    }
    if not ticker or ticker == "CUSTOM" or panel.empty:
        return default_base

    sub = panel[panel["ticker"] == ticker].sort_values("quarter")
    if sub.empty:
        return default_base

    # Prefer latest row with valid TTM/ROIC; fall back to recent 4Q means for missing fields
    last = sub.iloc[-1]
    recent = sub.tail(8)

    def _pick(col: str, fallback: float) -> float:
        v = last.get(col)
        if pd.notna(v) and np.isfinite(v):
            return float(v)
        m = recent[col].dropna() if col in recent.columns else pd.Series(dtype=float)
        return float(m.iloc[-1]) if len(m) > 0 else fallback

    rev_ttm_m = max(100.0, _pick("revenue_ttm", 4e9) / 1e6)
    ebitda_ttm_m = max(10.0, _pick("ebitda_ttm", rev_ttm_m * 0.16 * 1e6) / 1e6)
    cash_m = max(1.0, _pick("cash_usd", 6e8) / 1e6)
    cl_m = max(10.0, _pick("current_liabilities_usd", 1.5e9) / 1e6)
    debt_m = max(0.0, _pick("total_debt_usd", 2e9) / 1e6)

    return {
        "ticker": str(ticker),
        "name": str(last.get("name", ticker)),
        "market": str(last.get("market", "US")),
        "sector": str(last.get("sector", "All")),
        "latest_quarter": str(last.get("quarter", "2026Q3")),
        "base_ebitda": float(np.clip(_pick("ebitda_margin", 16.0), 5.0, 35.0)),
        "base_roic": float(np.clip(_pick("roic", 12.5), 4.0, 30.0)),
        "net_debt_ebitda": float(np.clip(_pick("net_debt_to_ebitda", 2.2), -1.0, 5.0)),
        "cash_ratio": float(np.clip(_pick("cash_ratio", 0.40), 0.05, 1.50)),
        "export_share": float(np.clip(_pick("export_share_est", 0.45), 0.0, 1.0)),
        "revenue_ttm_m": round(rev_ttm_m, 1),
        "cash_m": round(cash_m, 1),
        "current_liab_m": round(cl_m, 1),
        "total_debt_m": round(debt_m, 1),
        "ebitda_ttm_m": round(ebitda_ttm_m, 1),
    }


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
    include_m5_gov: bool = False,
    gov_score: float = 1.30,
) -> dict[str, Any]:
    """
    Run the two-layer GeoFin v3.0 scenario simulation:
      - Layer 1 (Empirical): M4 (ROIC) & M3/Sector (EBITDA) using exact empirical GPR projection
      - Layer 2 (Accounting / Calibrated): Supply-delay WC drain, floating-debt interest shock,
        freight & demand operating sensitivity, and USD/TRY FX margin cushion/drag.
    """
    m3, m4, m5 = bundle["m3"], bundle["m4"], bundle["m5"]
    sector_models = bundle.get("sector_models", {})
    gpr_proj = bundle.get("gpr_projection", DEFAULT_GPR_PROJ)
    gov_med = float(bundle.get("gov_score_stats", DEFAULT_GOV_STATS).get("median", 1.30))

    w_gprt = float(gpr_proj.get("w_gprt", 0.6249))
    w_gpra = float(gpr_proj.get("w_gpra", 0.4616))
    dgpr = w_gprt * dgprt + w_gpra * dgpra
    oil_10 = oil_chg / 10.0

    # --- LAYER 1: EMPIRICAL PANEL ECONOMETRICS ---
    using_sector = sector_choice in sector_models
    active_m = sector_models[sector_choice] if using_sector else m3

    eff_threat = active_m["gprt_z"] * dgprt
    eff_act = active_m["gpra_z"] * dgpra
    eff_oil_ebitda = active_m["brent_chg_10"] * oil_10
    eff_lev_ebitda = active_m["gpr_x_lev"] * dgpr * net_debt_ebitda
    eff_cash_ebitda = active_m["gpr_x_cash"] * dgpr * cash_ratio
    eff_fx_ebitda = m3["gpr_x_export"] * dgpr * export_share
    empirical_ebitda_delta = eff_threat + eff_act + eff_oil_ebitda + eff_lev_ebitda + eff_cash_ebitda + eff_fx_ebitda

    # Model 4 ROIC Shield (centered at panel median: 1.5x Net Debt/EBITDA, 0.40x Cash Ratio)
    med_lev, med_cash = 1.5, 0.40
    roic_oil = m4["brent_chg_10"] * oil_10
    roic_lev = m4["gpr_x_lev"] * dgpr * (net_debt_ebitda - med_lev)
    roic_cash = m4["gpr_x_cash"] * dgpr * (cash_ratio - med_cash)
    roic_gov = (m5["gpr_x_gov"] * dgpr * (gov_score - gov_med)) if include_m5_gov else 0.0
    roic_delta = roic_oil + roic_lev + roic_cash + roic_gov
    stressed_roic = base_roic + roic_delta

    # --- LAYER 2: ACCOUNTING & WORKING CAPITAL IDENTITIES ---
    sec_key = sector_choice if sector_choice in SECTOR_OPS_CALIBRATION else "All"
    cal = SECTOR_OPS_CALIBRATION[sec_key]

    # Calibrated operational EBITDA adjustments (freight, export demand, FX translation for BIST/EM)
    ops_freight_pp = (freight_chg / 10.0) * cal["freight_to_ebitda_per_10pct"]
    ops_demand_pp = (export_demand_chg / 10.0) * cal["demand_to_ebitda_per_10pct"] * max(0.35, export_share)
    # FX effect: exporters (export_share > 0.5) gain margin cushion from currency depreciation; domestic importers face drag
    fx_sensitivity_factor = 0.06 if market == "BIST" else 0.02
    ops_fx_pp = (usdtry_chg / 10.0) * (export_share - 0.50) * 10.0 * fx_sensitivity_factor
    ops_ebitda_delta = ops_freight_pp + ops_demand_pp + ops_fx_pp

    total_ebitda_delta = empirical_ebitda_delta + ops_ebitda_delta
    stressed_ebitda = base_ebitda + total_ebitda_delta

    # Exact Working-Capital Accounting Identity: ΔWC = (Annual Revenue / 360) * Supply Delay Days
    base_ebitda_m = max(10.0, revenue_ttm_m * (base_ebitda / 100.0))
    base_cash_m = max(1.0, cash_ratio * current_liab_m)
    base_net_debt_m = net_debt_ebitda * base_ebitda_m
    implied_total_debt_m = max(0.0, base_net_debt_m + base_cash_m)

    wc_need_m = (revenue_ttm_m / 360.0) * max(0.0, supply_delay_days)
    # Incremental annual interest cost on floating/refinanced share of gross debt
    floating_share = cal["floating_debt_share"]
    extra_interest_m = implied_total_debt_m * floating_share * (max(0.0, rate_shock_bps) / 10000.0)
    # Cash impact over 12-month stress horizon (working capital tie-up + extra cash interest)
    total_cash_drain_m = wc_need_m + extra_interest_m
    post_cash_m = max(0.0, base_cash_m - total_cash_drain_m)
    post_cash_ratio = post_cash_m / max(10.0, current_liab_m)

    # Post-shock Net Debt / EBITDA identity
    stressed_rev_m = revenue_ttm_m * max(0.5, 1.0 + (export_demand_chg / 100.0) * export_share)
    stressed_ebitda_m = max(5.0, stressed_rev_m * max(0.01, stressed_ebitda / 100.0))
    post_net_debt_m = base_net_debt_m + total_cash_drain_m
    post_net_debt_ebitda = float(np.clip(post_net_debt_m / stressed_ebitda_m, -3.0, 12.0))

    # Resilience regime verdict combining ROIC shield, EBITDA impact, and post-shock liquidity
    if roic_delta >= -1.5 and total_ebitda_delta >= -1.5 and post_cash_ratio >= 0.30:
        verdict_code = "FORTRESS"
    elif roic_delta >= -5.0 and total_ebitda_delta >= -4.5 and post_cash_ratio >= 0.18:
        verdict_code = "MODERATE"
    else:
        verdict_code = "FRAGILE"

    return {
        "dgpr": dgpr,
        "w_gprt": w_gprt,
        "w_gpra": w_gpra,
        "using_sector": using_sector,
        # Empirical Layer 1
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
        # Accounting & Ops Layer 2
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
        "leverage_delta": post_net_debt_ebitda - net_debt_ebitda,
        "floating_debt_share": floating_share,
        "verdict_code": verdict_code,
    }


def build_three_case_comparison(
    bundle: dict[str, Any],
    base_params: dict[str, Any],
    custom_shocks: dict[str, float],
) -> pd.DataFrame:
    """Compute Base Case, Adverse Case (Active User Scenario), and Severe Case side-by-side."""
    cases = [
        (
            "Base Case",
            {"dgprt": 0.0, "dgpra": 0.0, "oil_chg": 0.0, "usdtry_chg": 0.0, "freight_chg": 0.0, "rate_shock_bps": 0.0, "export_demand_chg": 0.0, "supply_delay_days": 0.0},
        ),
        (
            "Adverse Case (Active)",
            dict(custom_shocks),
        ),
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
            "Post Net Debt/EBITDA (x)": round(res["post_net_debt_ebitda"], 2),
            "Regime": res["verdict_code"],
        })
    return pd.DataFrame(rows)


def compute_roic_sensitivity_matrix(
    bundle: dict[str, Any],
    oil_chg: float,
    cash_ratio: float,
) -> tuple[list[float], list[float], np.ndarray]:
    """2D sensitivity grid: ROIC Δ (pp) across Leverage (0.5x–4.5x) and Projected GPR Shock (0.5–3.0 SD)."""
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
) -> tuple[list[int], list[int], np.ndarray]:
    """2D sensitivity grid: Post-shock Cash Ratio across Supply Delay (0–45d) and Rate Shock (0–800 bps)."""
    delays = [0, 10, 20, 30, 45]
    bps_list = [0, 200, 400, 600, 800]
    grid = np.zeros((len(delays), len(bps_list)), dtype=float)
    for i, d in enumerate(delays):
        wc = (revenue_ttm_m / 360.0) * d
        for j, bps in enumerate(bps_list):
            intr = total_debt_m * floating_share * (bps / 10000.0)
            post_c = max(0.0, base_cash_m - wc - intr)
            grid[i, j] = round(post_c / max(10.0, current_liab_m), 2)
    return delays, bps_list, grid


def build_company_profile(
    panel: pd.DataFrame,
    quality: pd.DataFrame,
    ev_firm: pd.DataFrame,
    ticker: str,
) -> dict[str, Any]:
    """Aggregate complete empirical financial, peer-rank, event-study & audit profile for one firm."""
    sub = panel[panel["ticker"] == ticker].sort_values("quarter").copy()
    if sub.empty:
        return {}
    last = sub.iloc[-1]
    sector = str(last["sector"])

    # Peer averages within same sector
    peer_df = (
        panel[panel["sector"] == sector]
        .groupby(["ticker", "name", "market"], as_index=False)[
            ["ebitda_margin", "roic", "net_debt_to_ebitda", "cash_ratio", "current_ratio", "ccc_days", "resilience_index"]
        ]
        .mean(numeric_only=True)
        .round(2)
        .sort_values("resilience_index", ascending=False)
    )

    # Latest valid values
    def _latest_valid(col: str) -> float:
        s = sub[col].dropna() if col in sub.columns else pd.Series(dtype=float)
        return float(s.iloc[-1]) if len(s) else np.nan

    q_row = quality[quality["ticker"] == ticker].iloc[0].to_dict() if (not quality.empty and (quality["ticker"] == ticker).any()) else {}
    firm_cars = ev_firm[ev_firm["ticker"] == ticker].sort_values("event_date").copy() if not ev_firm.empty else pd.DataFrame()

    return {
        "ticker": ticker,
        "name": str(last["name"]),
        "market": str(last["market"]),
        "sector": sector,
        "latest_quarter": str(last["quarter"]),
        "n_quarters": int(len(sub)),
        "ts": sub,
        "latest": {
            "ebitda_margin": _latest_valid("ebitda_margin"),
            "roic": _latest_valid("roic"),
            "net_debt_to_ebitda": _latest_valid("net_debt_to_ebitda"),
            "cash_ratio": _latest_valid("cash_ratio"),
            "current_ratio": _latest_valid("current_ratio"),
            "ccc_days": _latest_valid("ccc_days"),
            "altman_z_em": _latest_valid("altman_z_em"),
            "resilience_index": _latest_valid("resilience_index"),
            "export_share_est": _latest_valid("export_share_est"),
        },
        "ten_yr_avg": {
            "ebitda_margin": float(sub["ebitda_margin"].mean()),
            "roic": float(sub["roic"].mean()),
            "net_debt_to_ebitda": float(sub["net_debt_to_ebitda"].mean()),
            "cash_ratio": float(sub["cash_ratio"].mean()),
            "resilience_index": float(sub["resilience_index"].mean()),
        },
        "peers": peer_df,
        "cars": firm_cars,
        "audit": q_row,
    }


def build_turkey_risk_summary(panel: pd.DataFrame, macro: pd.DataFrame) -> dict[str, Any]:
    """Compute observed Turkey macro-geopolitical series & BIST vs. US / TMS 29 structural diagnostics."""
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
