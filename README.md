# 🛡️ GeoFin Resilience Engine v3.1
**An Integrated Financial Intelligence, Geopolitical Risk & Corporate Strategy Platform (2016Q1–2026Q3)**

[![Live Platform](https://img.shields.io/badge/Live_Platform-Streamlit-FF4B4B?logo=streamlit)](https://geofin-resilience.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Unit_Tests-30%2F30_Passing-0D9488)](#testing--reproducibility)

GeoFin Resilience Engine connects **10 years of verified corporate financial statements** (16 BIST & US peers across 4 strategic sectors) with **Caldara–Iacoviello Geopolitical Risk indices (`GPRT`, `GPRA`, `GPRC_TUR`)**, **6 verified geopolitical shocks (2018–2026)**, **Panel Fixed Effects Econometrics**, and a **bilingual (English / Turkish) interactive decision-support platform**.

> **Methodological Positioning:** GeoFin is an empirical risk-analytics and corporate strategy platform—not an automated price-forecasting engine or investment recommendation tool. Econometric estimates (Layer 1) are strictly separated from accounting & working-capital identities (Layer 2) and qualitative domain disclosures.

---

## Core Platform Capabilities (v3.1 Final)

1. **🇬🇧 / 🇹🇷 Full Bilingual Interface:** Real-time English / Turkish localization across dashboards, dropdowns, scorecards, charts, PDF/Excel reports, and Ask GeoFin.
2. **🎯 Two-Layer Stress Test & 4-Tier Classification (`FORTRESS` / `RESILIENT` / `MODERATE` / `FRAGILE`):**
   - Strictly separates **Baseline Financial Health** (5 sector-aware pillars: Leverage, Sector-Relative Liquidity, Profitability/ROIC, Altman Z'', Absolute Cash) from **Scenario Impact** (incremental ROIC/EBITDA/NWC stress and regime shift).
   - **Negative-EBITDA & High-Leverage Integrity:** Whenever 4Q TTM EBITDA ≤ 0 (e.g., `PETKM`), Net Debt/EBITDA is flagged **`N/M` (Not Meaningful)** with explicit Net Debt ($M) and distress penalties—never treated as net cash. High leverage ratios (e.g., `OTKAR`) are displayed un-hidden while internal econometric interaction caps (`5.0x`) are disclosed separately.
   - **Layer 1 (Empirical Panel):** Firm Fixed Effects Driscoll–Kraay & Firm-Clustered SEs with exact OLS GPR projection (`ΔGPR_z = 0.6249·ΔGPRT + 0.4616·ΔGPRA`, `R²=0.9956`) and 3 subsample checks. Model 5 (US 10-K Governance) stays OFF by default as an experimental sensitivity.
   - **Layer 2 (Accounting & NWC Identities):** `ΔNWC = 50% × (COGS/360) × Supply Delay Days`, floating-debt rate shocks, freight, FX, and export demand across **Base / Adverse / Severe** cases and 3 sensitivity heatmaps.
3. **🏢 Company Financial Scorecard & Data Reliability Indicator:** Single-page financial scorecard (Latest vs. 10Y Avg vs. Sector Median + Sector Rank) paired with a per-company Data Reliability badge (Coverage %, Quarters, Source, Missing Fields).
4. **⚡ Historical Crisis Comparison:** Holiday-aligned MacKinlay (1997) Event Study across all 6 shocks with **Benjamini–Hochberg FDR** and **Bonferroni** corrections.
5. **🗺️ Supply Chain & Global Chokepoint Map:** 6 strategic chokepoints (Hormuz, Bab el-Mandeb/Red Sea, Suez, Black Sea, Taiwan Strait, US Tariff Corridor) linked directly to real GeoFin financials & crisis CARs.
6. **🇹🇷 Turkey Risk Dashboard:** Observed `GPRC_TUR`, `USD/TRY`, `Brent`, Model 2 regional risk impact, BIST vs. US peer gap, and pre/post **TMS 29** regime diagnostics.
7. **📄 Executive Summary Generator & 8-Section PDF / 6-Sheet Excel Export:** Auto-generates a 5-part boardroom Executive Brief plus downloadable bilingual PDF, Excel (`.xlsx`), and Markdown (`.md`) reports.
8. **💬 Ask GeoFin (Zero-Hallucination Assistant):** 100% dynamic, data-grounded EN/TR query engine citing exact datasets and refusing unavailable external metrics.

---

## Testing & Reproducibility

```bash
pip install -r requirements.txt
python run_all.py --recompute          # Refresh panel, N/M guard, regressions & charts (~5s)
python -m unittest discover -s tests -v # Run all 30 disk-isolated unit & integration tests
streamlit run app/streamlit_app.py      # Launch GeoFin v3.1 Final locally
```

---

## Author
**Efe Solak** — Corporate Finance, Strategy & Financial Data Analytics  
Live Platform: https://geofin-resilience.streamlit.app
