# 🛡️ GeoFin Resilience Engine v3.2
**An Integrated Financial Intelligence, Geopolitical Risk & Corporate Strategy Platform (2016Q1–2026Q3)**

[![Live Platform](https://img.shields.io/badge/Live_Platform-Streamlit-FF4B4B?logo=streamlit)](https://geofin-resilience.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Unit_Tests-36%2F36_Passing-0D9488)](#testing--reproducibility)

GeoFin Resilience Engine connects **10 years of verified corporate financial statements** (16 BIST & US peers across 4 strategic sectors) with **Caldara–Iacoviello Geopolitical Risk indices (`GPRT`, `GPRA`, `GPRC_TUR`)**, **6 verified geopolitical shocks (2018–2026)**, **Two-Way Fixed Effects Panel Econometrics**, and a **bilingual (English / Turkish) interactive decision-support platform**.

> **Methodological Positioning:** GeoFin is an empirical risk-analytics and corporate strategy platform—not a price-forecasting engine or investment recommendation tool. Econometric estimates (Layer 1, with significance filtering) are strictly separated from editable accounting & working-capital identities (Layer 2) and qualitative domain disclosures.

---

## Institutional Rigor & Core Capabilities (v3.2 Final)

1. **Accounting & Financial Data Integrity:**
   - **IAS 21 / TMS 29 Functional-Currency Accuracy:** `tms29_regime = 1` applies strictly to TRY-functional BIST firms (`ASELS, OTKAR, TUPRS, PETKM, FROTO >= 2023Q4`), while USD/EUR-functional peers (`THYAO, PGSUS, EREGL`) are properly exempt.
   - **Missing-Debt ROIC Protection:** Never fills missing XBRL debt tags (e.g., Ford `F`) with `$0`; Invested Capital and ROIC are masked as `N/A`.
   - **Negative-EBITDA `N/M` Rule & Un-Hidden High Leverage:** Whenever 4Q TTM EBITDA ≤ 0 (e.g., `PETKM`), Net Debt/EBITDA is flagged **`N/M` (Not Meaningful)** with explicit distress penalties; high leverage ratios (e.g., `OTKAR`) are displayed un-hidden while linear model caps (`5.0x`) are disclosed separately.
2. **Two-Way Fixed Effects & Comprehensive Robustness Suite:**
   - **Firm + Quarter Two-Way FE (`M4_ROIC_TwoWay_FE`)** paired with **Driscoll–Kraay** and **Small-Cluster `t(df = G - 1)`** inference.
   - **Zero-Overlap & Influence Checks:** Pure stock-based leverage (`Net Debt / Total Capital`), standalone annualized quarterly ROIC (`roic_q_ann`), 4-quarter lagged leverage (`t-4`), **Leave-One-Firm-Out (LOFO)** sensitivity, and **Kolari–Pynnönen event-date portfolio collapsing (`n=6` independent shocks)**.
3. **Significance-Filtered Simulator & Editable Layer 2 Assumptions:**
   - **Strict Econometric Discipline (ON by default)** zeroes out statistically insignificant (`p >= 0.10`) pooled coefficients so severe crises never produce artificial EBITDA gains.
   - Users can override Layer 2 parameters (floating-debt share, NWC COGS factor, freight & demand sensitivities) live in the sidebar.
4. **Full 7-Module Bilingual (EN / TR) Platform:**
   - 4-Tier Classification (`FORTRESS / RESILIENT / MODERATE / FRAGILE`) separating **Baseline Financial Health** from **Scenario Impact**, Company Financial Scorecard & Data Reliability Indicator, Historical Crisis Comparison, 6-Chokepoint Supply Chain Map, Turkey Risk Dashboard, 5-Section Executive Summary Generator + 8-Section PDF / 6-Sheet Excel Export, and 100% dynamic **Ask GeoFin**.

---

## Testing & Reproducibility

```bash
pip install -r requirements.txt
python run_all.py --recompute          # Refresh panel, Two-Way FE, LOFO, Zero-Overlap & charts (~6s)
python -m unittest discover -s tests -v # Run all 36 disk-isolated unit & integration tests
streamlit run app/streamlit_app.py      # Launch GeoFin v3.2 Final locally
```

---

## Author
**Efe Solak** — Corporate Finance, Strategy & Financial Data Analytics  
Live Platform: https://geofin-resilience.streamlit.app
