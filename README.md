# 🛡️ GeoFin Resilience Engine (v2.0)
### Geopolitical Shocks, Corporate Balance Sheet Resilience & C-Suite Strategy (2016–2026)

![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square)
![Econometrics](https://img.shields.io/badge/Method-Event%20Study%20%2B%20Panel%20FE-008080?style=flat-square)
![Universe](https://img.shields.io/badge/Universe-16%20Firms%20(BIST%20vs%20US)-B81D24?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-Unit%20Tested-16A34A?style=flat-square)

> **Core Research Question:** *When war threats escalate, energy chokepoints close, or sweeping trade tariffs strike, how fast do equity markets price the shock—and which balance-sheet and organizational structures allow a company to defend its EBITDA margin and ROIC?*

---

## Executive Overview

**GeoFin Resilience Engine** bridges **Geopolitical Econometrics**, **10-Year Corporate Financial Statement Analysis (BIST IFRS/TMS 29 & US GAAP SEC XBRL)**, and an **Interactive Boardroom Stress-Test Simulator**.

### Technical & Methodological Highlights (v2.0)
1. **Threats (`GPRT`) vs. Actual Conflicts (`GPRA`) Decomposition:** Uses Caldara & Iacoviello's (2022, updated 2026) Geopolitical Risk Index—including the Turkey country series (`GPRC_TUR`)—to isolate *uncertainty buildup* from *armed conflict / chokepoint shocks*.
2. **Paired BIST vs. US Competitor Universe:** Benchmarks 8 flagship Borsa İstanbul firms directly against 8 US SEC peers across **Defense**, **Civil Aviation**, **Energy & Refining**, and **Export Industrials**.
3. **Six Verified Shocks (2018–2026):** *2018 TR-US Sanctions*, *2022 Russia-Ukraine War*, *2023 Middle East Conflict*, *2024 Red Sea Strikes*, *April 2025 US Reciprocal Tariffs (EO 14257)*, and *March 2026 Iran War & Strait of Hormuz Crisis*.
4. **Zero-Proxy XBRL & Accounting Rigor:**
   - **US Financials:** Official **SEC EDGAR Company Facts JSON API** (`data.sec.gov/api/xbrl/companyfacts/`) pulling exact US-GAAP tags and cleanly deriving standalone `Q4 = FY − (Q1 + Q2 + Q3)`.
   - **BIST Financials:** `isyatirimhisse` native IAS-21 `exchange="USD"` (with TRY fallback), exact YTD-to-quarterly de-cumulation, and an explicit **TMS 29 (IAS 29) Hyperinflation Accounting** regime control (`>= 2023Q4`).
   - **Holiday-Aligned Event Study:** Each stock is aligned strictly to its local benchmark (`XU100.IS` vs `^GSPC`) before log-return calculation so cross-country holidays never distort abnormal returns.
   - **Zero-Imputation Governance NLP:** Dedicated `M5_US_Governance_NLP` regression runs strictly on US 10-K Item 1A Risk Factors disclosures without artificially imputing BIST rows.
5. **Sector-Calibrated C-Suite Simulator (Streamlit):** Allows boardroom users to test historical crisis templates across individual sectors (`Defense`, `Aviation`, `Energy`, `Industrials`) with live attribution waterfalls and strategic prescriptions.

---

## Quickstart (Zero Paid API Keys Required)

### Option A — Windows One-Click Launcher
Double-click `run_windows.bat` (creates `.venv`, installs dependencies, runs all unit tests, pulls live 2016–2026 data, generates 300-DPI charts, and opens the Streamlit simulator).

### Option B — Command Line
```bash
# 1. Setup environment
python -m venv .venv
.venv\Scripts\activate      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. (Optional) Set your own SEC Fair Access User-Agent email
set SEC_USER_AGENT="EfeSolak Research your.email@domain.com"

# 3. Verify unit tests (BIST de-cumulation, SEC Q4 derivation, holiday alignment, econometrics)
python -m unittest discover -s tests -v

# 4. Run FULL LIVE 2016–2026 empirical pipeline
python run_all.py --live

# 5. Launch Interactive C-Suite Geopolitical Stress Test Simulator
streamlit run app/streamlit_app.py
```

---

## Repository Structure

```text
geopolitical-shock-corporate-resilience/
├── config.py                        # 16 firms, 6 verified shocks (2018–2026), NLP lexicon, palette
├── run_all.py                       # Master CLI orchestrator (--live / --demo)
├── run_windows.bat                  # One-click Windows setup, test & live launcher
├── src/
│   ├── io_utils.py                  # Resilient CSV + optional Parquet I/O
│   ├── fetch_macro_gpr.py           # Caldara-Iacoviello GPR + FRED direct CSV + USD/TRY
│   ├── fetch_financials.py          # yfinance + isyatirimhisse (USD) + SEC Company Facts JSON + 10-K NLP
│   ├── financial_metrics.py         # EBITDA Margin, ROIC, CCC, Net Debt/EBITDA, Altman Z''-Score, TMS 29
│   ├── event_study.py               # Holiday-aligned MacKinlay (1997) Event Study [-5, +20]
│   ├── panel_econometrics.py        # PanelOLS (Driscoll-Kraay SE) M1–M5 + Sector Elasticities
│   ├── visualizations.py            # 5 Economist/McKinsey style 300-DPI charts
│   └── demo_data_generator.py       # Offline unit-test synthetic data generator
├── tests/
│   └── test_pipeline.py             # Automated unit & integration tests
├── app/
│   └── streamlit_app.py             # Interactive C-Suite Stress Test Simulator (Sector-Calibrated)
├── docs/
│   ├── CSUITE_STRATEGY_FRAMEWORK.md # Boardroom strategy, pricing, GTM & corporate identity playbook
│   └── LINKEDIN_CAROUSEL_PLAYBOOK.md# 8-slide LinkedIn PDF Carousel & Turkish post script
├── notebooks/
│   └── 01_interactive_walkthrough.ipynb
├── outputs/                         # Auto-generated regression tables, CAR CSVs, JSON coefficients
└── visuals/                         # Auto-generated 300-DPI charts (populated on --live run)
```

---

## Author & Disclaimer
Built by **Efe Solak** (Business Administration & Management Information Systems). All data sources are 100% public and reproducible (Caldara-Iacoviello GPR, Federal Reserve FRED, SEC EDGAR Company Facts XBRL, İş Yatırım, Yahoo Finance). For academic and corporate strategy research purposes only; not investment advice.
