# 🛡️ GeoFin Resilience Engine v3.0
**Integrated Financial Intelligence, Geopolitical Risk & Corporate Strategy Platform (2016Q1–2026Q3)**

[![Live Streamlit Platform](https://img.shields.io/badge/Live_Platform-Streamlit-FF4B4B?logo=streamlit)](https://geofin-resilience.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Unit_Tests-20%2F20_Passing-0D9488)](#testing--reproducibility)

GeoFin Resilience Engine connects **10 years of verified corporate financial statements** (16 BIST & US peers across 4 strategic sectors) with **Caldara–Iacoviello Geopolitical Risk indices (`GPRT`, `GPRA`, `GPRC_TUR`)**, **6 verified geopolitical shocks (2018–2026)**, **Panel Fixed Effects Econometrics**, and a **bilingual (English / Turkish) interactive decision-support platform**.

> **Methodological Positioning:** GeoFin is an empirical risk-analytics and scenario-sensitivity platform—not an automated price-forecasting engine or investment recommendation tool. Econometric estimates (Layer 1) are strictly separated from deterministic accounting identities (Layer 2) and qualitative domain context.

---

## Core Platform Capabilities (v3.0)

1. **🇬🇧 / 🇹🇷 Full Bilingual Interface:** Real-time English / Turkish switching across dashboards, charts, strategy playbooks, exported PDF/Excel reports, and Ask GeoFin.
2. **🎯 Two-Layer Stress Test & Scenario Builder:**
   - **Layer 1 (Empirical Econometrics):** Firm Fixed Effects Driscoll–Kraay estimates for Model 4 (`ROIC`, `N=590`) and Model 3 (`EBITDA Margin`, `N=591`) using the exact OLS projection `ΔGPR_z = 0.6249·ΔGPRT + 0.4616·ΔGPRA` (`R²=0.9956`). Model 5 (US 10-K Governance NLP) is kept OFF by default as an opt-in experimental sensitivity (`p=0.729`).
   - **Layer 2 (Accounting & Working-Capital Identities):** Models supply-chain delays (`ΔWC = Revenue/360 × Days`), floating-debt interest shocks (`+bps`), freight, FX, and export demand across **Base / Adverse / Severe** scenarios and 2D sensitivity heatmaps.
3. **🏢 Company Risk Profiles (16 Peers):** 10-year strict 4Q TTM financial trends, sector peer rankings, 6-crisis CAR history, qualitative exposure notes with explicit **source, date, and confidence badges**, and automated data-quality audit flags.
4. **⚡ Historical Crisis Comparison:** Holiday-aligned MacKinlay (1997) Event Study across 6 shocks (2018 TR–US, 2022 Ukraine, 2023 Middle East, 2024 Red Sea, 2025 US Tariffs EO 14257, 2026 Iran War & Strait of Hormuz) with **Benjamini–Hochberg FDR** and **Bonferroni** corrections.
5. **🗺️ Supply Chain & Global Chokepoint Map:** Interactive world map covering Strait of Hormuz, Bab el-Mandeb/Red Sea, Suez Canal, Black Sea, Taiwan Strait, and US Tariff Corridor linked directly to exposed GeoFin companies' real financials & event CARs.
6. **🇹🇷 Turkey Risk Dashboard:** Observed `GPRC_TUR`, `USD/TRY`, `Brent USD`, BIST vs. US peer gap, Model 2 regional risk impact (`GPRC_TUR × BIST = -1.851**`, `p=0.012`), and pre/post **TMS 29** inflation accounting regime diagnostics.
7. **📄 One-Click Executive PDF & Excel Export:** Generates a board-ready bilingual **Executive Risk Assessment PDF** (ReportLab + DejaVu UTF-8) and a styled 5-sheet **Excel Workbook (`.xlsx`)**.
8. **💬 Ask GeoFin (Zero-Hallucination Assistant):** Deterministic, data-grounded EN/TR query engine citing exact project datasets and explicitly refusing unavailable metrics.

---

## Key Empirical Highlights (v2.2 / v3.0 Live Panel, 2016Q1–2026Q3)

- **Panel Scope:** 16 firms (8 BIST via İş Yatırım IAS-21 USD + 8 US via SEC EDGAR Company Facts XBRL with 52/53-week fiscal calendar alignment); **14/16 firms** achieve full 43-quarter high coverage (`NUE` recovered 43/43; `XOM` ends 2026Q1 and `F` 25.6% XBRL debt tag are explicitly flagged).
- **Model 4 (`ROIC`, `N=590`, Within `R²=0.127`):** `GPR × Net Debt/EBITDA = -0.698**` is significant at 5% under both **Driscoll–Kraay (`p=0.031`)** and **Firm-Clustered SE (`p=0.028`)** across all 3 subsamples (Full 16 firms, Excl. Ford 15 firms, High-Coverage 14 firms). `GPR × Cash Ratio = +5.947*` (`p=0.053` DK / `p=0.120` Clustered) is covariance-sensitive.
- **Model 2 (`EBITDA`, `N=678`):** `GPRC_TUR × BIST = -1.851**` (`p=0.012`), `VIX = -1.865***`, `TMS 29 = -7.655***`.
- **Event Study (`[-1, +5]` CAR):** US Aviation `-8.48%` (Bonferroni `p=0.017**`), US Defense `+4.35%` (BH FDR `q=0.035**`).

---

## Testing & Reproducibility

```bash
# Install dependencies
pip install -r requirements.txt

# Run all 20 disk-isolated unit & integration tests
python -m unittest discover -s tests -v

# Launch the bilingual v3.0 platform locally
streamlit run app/streamlit_app.py
```

---

## Author
**Efe Solak** — Corporate Finance, Strategy & Financial Data Analytics  
Live App: https://geofin-resilience.streamlit.app
