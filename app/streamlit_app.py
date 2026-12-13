"""
GeoFin Resilience Engine (v2.0) — Interactive C-Suite Geopolitical Stress Test Simulator
Run with: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.io_utils import load_df

st.set_page_config(page_title="GeoFin Resilience Engine | C-Suite Stress Test", page_icon="🛡️", layout="wide")

COEF_PATH = config.OUTPUTS_DIR / "model_coefficients.json"
PANEL_CSV = config.DATA_PROCESSED / "panel_dataset.csv"

DEFAULT_M3 = {"gprt_z": -0.85, "gpra_z": -1.45, "gpr_x_lev": -0.58, "gpr_x_cash": 1.85, "gpr_x_export": 0.95, "brent_chg_10": -0.32}
DEFAULT_M4 = {"gprt_z": -0.60, "gpra_z": -1.10, "gpr_x_lev": -0.45, "gpr_x_cash": 1.40, "brent_chg_10": -0.25}
DEFAULT_M5 = {"gpr_x_gov": 0.06}

loaded_live = False
sector_models = {}
if COEF_PATH.exists():
    try:
        coefs = json.loads(COEF_PATH.read_text(encoding="utf-8"))
        m3 = coefs.get("M3_BalanceSheet_Shield", {}).get("params", DEFAULT_M3)
        m4 = coefs.get("M4_ROIC_Shield", {}).get("params", DEFAULT_M4)
        m5 = coefs.get("M5_US_Governance_NLP", {}).get("params", DEFAULT_M5)
        sector_models = coefs.get("sector_elasticities", {})
        loaded_live = True
    except Exception:
        m3, m4, m5 = DEFAULT_M3, DEFAULT_M4, DEFAULT_M5
else:
    m3, m4, m5 = DEFAULT_M3, DEFAULT_M4, DEFAULT_M5

st.markdown("## 🛡️ GeoFin Resilience Engine v2.0: C-Suite Geopolitical Stress Test")
st.caption(
    "Quantifying how war threats (GPRT), armed conflict acts (GPRA), energy chokepoints, sector exposure, and "
    "balance-sheet architecture shape corporate EBITDA margins, ROIC, and strategic survival (2016–2026)."
)

if loaded_live:
    st.success("Connected to estimated panel econometric coefficients (`outputs/model_coefficients.json`).")
else:
    st.info("Running with baseline reference parameters. Execute `python run_all.py --live` to bind your live 2016–2026 econometric estimates.")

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
        "Target Sector Calibration",
        ["All Sectors (Pooled Model)", "Defense", "Aviation", "Energy", "Industrials"],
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

# Pick pooled M3 or sector-calibrated elasticities
active_m = sector_models.get(sector_choice, m3) if sector_choice in sector_models else m3

dgpr = 0.55 * dgprt + 0.45 * dgpra
oil_10 = oil_chg / 10.0

eff_threat = active_m.get("gprt_z", m3.get("gprt_z", -0.85)) * dgprt
eff_act = active_m.get("gpra_z", m3.get("gpra_z", -1.45)) * dgpra
eff_oil = active_m.get("brent_chg_10", m3.get("brent_chg_10", -0.32)) * oil_10
eff_lev = active_m.get("gpr_x_lev", m3.get("gpr_x_lev", -0.58)) * dgpr * net_debt_ebitda
eff_cash = active_m.get("gpr_x_cash", m3.get("gpr_x_cash", 1.85)) * dgpr * cash_ratio
eff_fx = m3.get("gpr_x_export", 0.95) * dgpr * export_share

total_ebitda_delta = eff_threat + eff_act + eff_oil + eff_lev + eff_cash + eff_fx
stressed_ebitda = base_ebitda + total_ebitda_delta

roic_delta = (
    m4.get("gprt_z", -0.60) * dgprt
    + m4.get("gpra_z", -1.10) * dgpra
    + m4.get("brent_chg_10", -0.25) * oil_10
    + m4.get("gpr_x_lev", -0.45) * dgpr * net_debt_ebitda
    + m4.get("gpr_x_cash", 1.40) * dgpr * cash_ratio
    + m5.get("gpr_x_gov", 0.06) * dgpr * (gov_score - 15.0)
)
stressed_roic = base_roic + roic_delta

if total_ebitda_delta >= -1.5:
    verdict = "FORTRESS (Shock-Absorbing)"
elif total_ebitda_delta >= -4.5:
    verdict = "MODERATE EXPOSURE (Manageable)"
else:
    verdict = "FRAGILE (Board Action Required)"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Stressed EBITDA Margin", f"{stressed_ebitda:.1f}%", f"{total_ebitda_delta:+.2f} pp")
c2.metric("Stressed ROIC", f"{stressed_roic:.1f}%", f"{roic_delta:+.2f} pp")
c3.metric("Combined GPR Shock", f"+{dgpr:.2f} SD", f"Oil {oil_chg:+.0f}%")
c4.metric("Resilience Verdict", verdict)

st.markdown(f"### EBITDA Margin Stress-Test Attribution Bridge — *{sector_choice}*")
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
        increasing={"marker": {"color": "#008080"}},
        decreasing={"marker": {"color": "#B81D24"}},
        totals={"marker": {"color": "#1B365D"}},
    )
)
wf.update_layout(height=420, margin=dict(t=25, b=25, l=25, r=25), plot_bgcolor="white", yaxis_title="EBITDA Margin (%)")
st.plotly_chart(wf, use_container_width=True)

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
    with st.expander("Inspect Underlying 16-Company Panel Summary"):
        p_df = load_df(config.DATA_PROCESSED, "panel_dataset")
        summary = p_df.groupby(["ticker", "name", "market", "sector"], as_index=False)[
            ["ebitda_margin", "roic", "net_debt_to_ebitda", "cash_ratio", "resilience_index"]
        ].mean(numeric_only=True).round(2)
        st.dataframe(summary, use_container_width=True)
