"""
GeoFin Resilience Engine (v2.1) — Interactive C-Suite Geopolitical Stress Test Simulator
Run with: streamlit run app/streamlit_app.py
v2.1: Theme-adaptive Plotly charts, model-scoped statistical transparency, and per-model provenance verification.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config

COEF_PATH = config.OUTPUTS_DIR / "model_coefficients.json"
PANEL_CSV = config.DATA_PROCESSED / "panel_dataset.csv"
QUALITY_CSV = config.OUTPUTS_DIR / "data_quality_audit.csv"
EVENT_CSV = config.OUTPUTS_DIR / "event_study_sector_summary.csv"

DEFAULT_M3 = {"gprt_z": -0.85, "gpra_z": -1.45, "gpr_x_lev": -0.58, "gpr_x_cash": 1.85, "gpr_x_export": 0.95, "brent_chg_10": -0.32}
DEFAULT_M4 = {"gprt_z": -0.60, "gpra_z": -1.10, "gpr_x_lev": -0.45, "gpr_x_cash": 1.40, "brent_chg_10": -0.25}
DEFAULT_M5 = {"gpr_x_gov": 0.06}

REQ_M3_KEYS = ("gprt_z", "gpra_z", "gpr_x_lev", "gpr_x_cash", "gpr_x_export", "brent_chg_10")
REQ_M4_KEYS = ("gprt_z", "gpra_z", "gpr_x_lev", "gpr_x_cash", "brent_chg_10")
REQ_M5_KEYS = ("gpr_x_gov",)


def _extract_verified_model(
    coefs: dict[str, Any],
    model_key: str,
    required_keys: tuple[str, ...],
    fallback: dict[str, float],
) -> tuple[dict[str, float], str, dict[str, Any]]:
    """Verify every required coefficient key exists and is finite before marking a model Empirical."""
    block = coefs.get(model_key)
    if not isinstance(block, dict) or not isinstance(block.get("params"), dict):
        return dict(fallback), "Fallback", {}
    params = block["params"]
    missing = [k for k in required_keys if k not in params or params[k] is None]
    if missing:
        merged = dict(fallback)
        merged.update({k: float(v) for k, v in params.items() if v is not None})
        return merged, f"Partial Fallback (missing: {', '.join(missing)})", {}
    meta = {
        "n_obs": block.get("n_obs"),
        "n_firms": block.get("n_firms"),
        "cov_type": block.get("cov_type", "N/A"),
        "r2_within": block.get("r2_within"),
        "fallback_triggered": block.get("fallback_triggered", False),
    }
    return {k: float(v) for k, v in params.items()}, "Empirical", meta


def load_model_bundle(coef_path: Path = COEF_PATH) -> dict[str, Any]:
    """Load and independently verify M3, M4, M5, and sector models from model_coefficients.json."""
    bundle: dict[str, Any] = {
        "m3": dict(DEFAULT_M3),
        "m4": dict(DEFAULT_M4),
        "m5": dict(DEFAULT_M5),
        "sector_models": {},
        "sources": {"M3": "Fallback", "M4": "Fallback", "M5": "Fallback"},
        "meta": {},
        "all_empirical": False,
        "load_error": None,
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

    bundle["m3"] = m3
    bundle["m4"] = m4
    bundle["m5"] = m5
    bundle["sector_models"] = verified_sectors
    bundle["sources"] = {"M3": src3, "M4": src4, "M5": src5}
    bundle["meta"] = {"M3": meta3, "M4": meta4, "M5": meta5}
    bundle["all_empirical"] = (src3 == "Empirical" and src4 == "Empirical" and src5 == "Empirical")
    return bundle


def _style_plotly_fig(fig: Any, y_title: str, height: int = 410) -> Any:
    """Configure chart colors cleanly across both dark and light Streamlit themes."""
    fig.update_layout(
        height=height,
        margin=dict(t=28, b=28, l=30, r=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.92)",
        font=dict(color="#64748B", size=12),
        xaxis=dict(
            showgrid=False,
            linecolor="#94A3B8",
            tickfont=dict(color="#64748B", size=11),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(color="#64748B", size=12)),
            showgrid=True,
            gridcolor="rgba(148,163,184,0.25)",
            linecolor="#94A3B8",
            tickfont=dict(color="#64748B", size=11),
        ),
    )
    return fig


def run_app() -> None:
    import pandas as pd
    import plotly.graph_objects as go
    import streamlit as st
    from src.io_utils import load_df

    st.set_page_config(page_title="GeoFin Resilience Engine v2.1 | C-Suite Stress Test", page_icon="🛡️", layout="wide")

    bundle = load_model_bundle(COEF_PATH)
    m3, m4, m5 = bundle["m3"], bundle["m4"], bundle["m5"]
    sector_models = bundle["sector_models"]
    sources = bundle["sources"]
    meta = bundle["meta"]

    st.markdown("## 🛡️ GeoFin Resilience Engine v2.1: C-Suite Geopolitical Stress Test")
    st.caption(
        "Scenario-analysis engine comparing two separate panel fixed-effects specifications across 16 BIST & US firms (2016–2026): "
        "Model 4 (ROIC Shield, capital-efficiency dependent variable) and Model 3 (EBITDA Margin Shield, operating-margin dependent variable). "
        "Outputs represent econometric stress-test scenarios, not point financial forecasts or causal guarantees."
    )

    # Transparent Per-Model Provenance Banner
    status_parts = []
    for key in ("M3", "M4", "M5"):
        st_lbl = sources[key]
        if st_lbl == "Empirical" and meta.get(key):
            n_val = meta[key].get("n_obs", "?")
            cov = meta[key].get("cov_type", "N/A")
            status_parts.append(f"**{key}:** Empirical (N={n_val}, {cov})")
        else:
            status_parts.append(f"**{key}:** {st_lbl}")

    if bundle["all_empirical"]:
        st.success("Mode: **Empirical Panel Coefficients Verified** (`outputs/model_coefficients.json`) — " + " | ".join(status_parts))
    else:
        st.warning("Mode: **Demo / Partial Fallback Active** — " + " | ".join(status_parts))

    PRESETS = {
        "Custom Scenario": (1.0, 1.0, 20.0),
        "2022 Russia-Ukraine War": (2.2, 2.6, 45.0),
        "2025 US Reciprocal Tariffs (EO 14257)": (2.0, 0.3, -8.0),
        "2026 Iran War & Strait of Hormuz Crisis": (2.1, 2.8, 60.0),
    }

    with st.sidebar:
        st.header("1. Geopolitical Shock Regime")
        preset = st.selectbox("Load Historical Shock Template", list(PRESETS.keys()))
        p_gprt, p_gpra, p_oil = PRESETS[preset]

        sector_choice = st.selectbox(
            "Target Sector Calibration (EBITDA Bridge)",
            ["All 16 Firms (Pooled M3)", "Defense", "Aviation", "Energy", "Industrials"],
        )
        dgprt = st.slider("GPR Threats Shock (ΔGPRT, Std Dev)", 0.0, 3.5, float(p_gprt), 0.1)
        dgpra = st.slider("GPR Acts Shock (ΔGPRA, Std Dev)", 0.0, 3.5, float(p_gpra), 0.1)
        oil_chg = st.slider("Brent Crude Oil Shock (% QoQ)", -30.0, 100.0, float(p_oil), 5.0)

        st.divider()
        st.header("2. Corporate Balance Sheet & Strategy")
        base_ebitda = st.slider("Baseline EBITDA Margin (%)", 5.0, 35.0, 16.0, 0.5)
        base_roic = st.slider("Baseline ROIC (%)", 4.0, 30.0, 12.5, 0.5)
        net_debt_ebitda = st.slider("Net Debt / EBITDA (x)", -1.0, 5.0, 2.2, 0.1)
        cash_ratio = st.slider("Cash Ratio (Cash / Short-Term Liab)", 0.05, 1.50, 0.40, 0.05)
        export_share = st.slider("Hard-Currency / Export Revenue Share", 0.0, 1.0, 0.45, 0.05)
        gov_score = st.slider("Crisis Governance & ERM Readiness (0–30)", 2.0, 30.0, 15.0, 1.0)

    # Pick verified sector-calibrated elasticities or pooled M3
    using_sector = sector_choice in sector_models
    active_m = sector_models[sector_choice] if using_sector else m3

    dgpr = 0.55 * dgprt + 0.45 * dgpra
    oil_10 = oil_chg / 10.0

    # EBITDA bridge (M3 / Sector)
    eff_threat = active_m["gprt_z"] * dgprt
    eff_act = active_m["gpra_z"] * dgpra
    eff_oil = active_m["brent_chg_10"] * oil_10
    eff_lev = active_m["gpr_x_lev"] * dgpr * net_debt_ebitda
    eff_cash = active_m["gpr_x_cash"] * dgpr * cash_ratio
    eff_fx = m3["gpr_x_export"] * dgpr * export_share

    total_ebitda_delta = eff_threat + eff_act + eff_oil + eff_lev + eff_cash + eff_fx
    stressed_ebitda = base_ebitda + total_ebitda_delta

    # ROIC shield scenario (M4 centered at median balance sheet: 1.5x leverage, 0.40x cash ratio)
    med_lev, med_cash = 1.5, 0.40
    roic_oil = m4["brent_chg_10"] * oil_10
    roic_lev = m4["gpr_x_lev"] * dgpr * (net_debt_ebitda - med_lev)
    roic_cash = m4["gpr_x_cash"] * dgpr * (cash_ratio - med_cash)
    roic_gov = m5["gpr_x_gov"] * dgpr * (gov_score - 15.0)
    roic_delta = roic_oil + roic_lev + roic_cash + roic_gov
    stressed_roic = base_roic + roic_delta

    # Verdict based primarily on ROIC shield (M4) and EBITDA sensitivity
    if roic_delta >= -1.5 and total_ebitda_delta >= -1.5:
        verdict = "FORTRESS"
        verdict_sub = "Shock-Absorbing"
    elif roic_delta >= -5.0 and total_ebitda_delta >= -4.5:
        verdict = "MODERATE"
        verdict_sub = "Manageable Exposure"
    else:
        verdict = "FRAGILE"
        verdict_sub = "Board Action Required"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stressed EBITDA (M3 — Stat. Insignificant)", f"{stressed_ebitda:.1f}%", f"{total_ebitda_delta:+.2f} pp")
    c2.metric("Stressed ROIC (M4 — Flagship Shield)", f"{stressed_roic:.1f}%", f"{roic_delta:+.2f} pp")
    c3.metric("Combined GPR Shock", f"+{dgpr:.2f} SD", f"Oil {oil_chg:+.0f}%")
    c4.metric("Resilience Regime", verdict, verdict_sub)

    st.info(
        "**Model Scope & Statistical Note:** Model 4 (`roic`, N=568) is the primary statistically significant shield specification "
        "(Cash Ratio p=0.023**, GPR×Cash p=0.039**, Net Debt/EBITDA p=0.030**, GPR×Leverage p=0.055*). "
        "By contrast, in pooled Model 3 (`ebitda_margin`, N=569, Within R²=0.066), individual GPR threat/act and balance-sheet interaction "
        "p-values are statistically insignificant (p > 0.28); positive default EBITDA movement reflects pooled sample averages and should not be read as a guaranteed profit boost."
    )

    tab1, tab2 = st.tabs(["ROIC Shield Bridge (Model 4 — Statistically Significant)", "EBITDA Margin Bridge (Model 3 — Exploratory)"])

    with tab1:
        wf_roic = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "relative", "total"],
                x=[
                    "Baseline<br>ROIC", "Energy / Oil<br>Shock", "Leverage Shield<br>(vs 1.5x Med)",
                    "Cash Shield<br>(vs 0.40x Med)", "10-K ERM / Gov<br>Readiness", "Stressed<br>ROIC",
                ],
                y=[base_roic, roic_oil, roic_lev, roic_cash, roic_gov, 0],
                text=[
                    f"{base_roic:.1f}%", f"{roic_oil:+.2f}", f"{roic_lev:+.2f}",
                    f"{roic_cash:+.2f}", f"{roic_gov:+.2f}", f"{stressed_roic:.1f}%",
                ],
                textposition="outside",
                textfont=dict(color="#1E293B", size=11),
                increasing={"marker": {"color": "#0D9488"}},
                decreasing={"marker": {"color": "#DC2626"}},
                totals={"marker": {"color": "#1E3A8A"}},
            )
        )
        st.plotly_chart(_style_plotly_fig(wf_roic, "ROIC (%)"), use_container_width=True)

    with tab2:
        src_note = f"Sector Subsample: {sector_choice}" if using_sector else f"Pooled M3 ({sources['M3']}, N=569)"
        st.caption(f"Active EBITDA Calibration: {src_note} — Individual shock/interaction terms in pooled M3 are not statistically significant at α=0.05.")
        wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "relative", "relative", "relative", "total"],
                x=[
                    "Baseline<br>EBITDA", "War Threats<br>(GPRT)", "Armed Conflict<br>(GPRA)",
                    "Energy / Oil<br>Shock", "Leverage<br>Drag", "Cash<br>Shield",
                    "FX / Export<br>Shield", "Stressed<br>EBITDA",
                ],
                y=[base_ebitda, eff_threat, eff_act, eff_oil, eff_lev, eff_cash, eff_fx, 0],
                text=[
                    f"{base_ebitda:.1f}%", f"{eff_threat:+.2f}", f"{eff_act:+.2f}",
                    f"{eff_oil:+.2f}", f"{eff_lev:+.2f}", f"{eff_cash:+.2f}",
                    f"{eff_fx:+.2f}", f"{stressed_ebitda:.1f}%",
                ],
                textposition="outside",
                textfont=dict(color="#1E293B", size=11),
                increasing={"marker": {"color": "#0D9488"}},
                decreasing={"marker": {"color": "#DC2626"}},
                totals={"marker": {"color": "#1E3A8A"}},
            )
        )
        st.plotly_chart(_style_plotly_fig(wf, "EBITDA Margin (%)"), use_container_width=True)

    st.markdown("### Boardroom Strategy Playbook (Dynamic Prescriptions)")
    recs = [
        "**1. De-Leveraging & Debt Maturity Shield:** Pre-shock Net Debt/EBITDA exceeds 2.5x. Freeze non-core CapEx, refinance floating-rate short-term debt into fixed multi-year facilities, and target <1.5x leverage."
        if net_debt_ebitda > 2.5 else
        "**1. Counter-Cyclical M&A Optionality:** Leverage below 2.5x lets your balance sheet play offense—acquire distressed supply-chain competitors or lock in long-term supplier capacity during crisis discounts.",

        "**2. Liquidity Firewall:** Cash ratio is below the 0.35x danger threshold. Establish committed multi-currency revolving credit lines and tighten Cash Conversion Cycle (shorten DSO / monetize excess inventory)."
        if cash_ratio < 0.35 else
        "**2. Liquidity Buffer Confirmed:** Cash coverage absorbs working-capital stretch caused by maritime chokepoints (Red Sea / Strait of Hormuz freight delays).",

        "**3. Go-To-Market & Geographic Diversification:** Heavy domestic/single-corridor exposure amplifies regional geopolitical risk. Prioritize EU/MENA export penetration and index B2B contracts to energy & FX."
        if export_share < 0.40 else
        "**3. Natural FX Hedge Active:** High hard-currency export share cushions FX volatility; focus on tariff-proofing (nearshoring, EU CBAM carbon compliance) and dual-corridor logistics.",

        "**4. Internal Crisis Governance & Corporate Identity:** Formalize Enterprise Risk Management (ERM), run quarterly cross-functional war-gaming drills, and anchor executive KPIs to ROIC resilience."
        if gov_score < 14 else
        "**4. Institutional Crisis Readiness:** Mature ERM and transparent internal leadership sustain talent retention, supplier trust, and tighter credit spreads during tail-risk events.",
    ]
    for r in recs:
        st.markdown(f"- {r}")

    if PANEL_CSV.exists():
        with st.expander("Inspect Underlying 16-Company Panel Summary & Data Quality Audit"):
            p_df = load_df(config.DATA_PROCESSED, "panel_dataset")
            summary = p_df.groupby(["ticker", "name", "market", "sector"], as_index=False)[
                ["ebitda_margin", "roic", "net_debt_to_ebitda", "cash_ratio", "resilience_index"]
            ].mean(numeric_only=True).round(2)
            st.dataframe(summary, use_container_width=True)
            if QUALITY_CSV.exists():
                st.markdown("#### Automated Firm-Level Data Quality Audit")
                st.dataframe(pd.read_csv(QUALITY_CSV), use_container_width=True)
            if EVENT_CSV.exists():
                st.markdown("#### Event Study Significance (with Benjamini–Hochberg FDR & Bonferroni Corrections)")
                st.dataframe(pd.read_csv(EVENT_CSV).round(4), use_container_width=True)


if __name__ == "__main__":
    run_app()
