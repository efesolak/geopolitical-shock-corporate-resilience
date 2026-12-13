# 🛡️ GeoFin Resilience Engine (v2.1)
### Geopolitical Shocks, Corporate Balance Sheet Resilience & C-Suite Strategy (2016–2026)

![Python](https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square)
![Econometrics](https://img.shields.io/badge/Method-Event%20Study%20%2B%20Panel%20FE-008080?style=flat-square)
![Universe](https://img.shields.io/badge/Universe-16%20Firms%20(BIST%20vs%20US)-B81D24?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-8%20Unit%20Tests%20Passing-16A34A?style=flat-square)

> **Core Research Question:** *When war threats escalate, energy chokepoints close, or sweeping trade tariffs strike, how fast do equity markets price the shock—and which balance-sheet and organizational structures allow a company to defend its EBITDA margin and ROIC?*

---

## Executive Overview

**GeoFin Resilience Engine** bridges **Geopolitical Econometrics**, **10-Year Corporate Financial Statement Analysis (BIST IFRS/TMS 29 & US GAAP SEC XBRL)**, and an **Interactive Boardroom Stress-Test Simulator** (`https://geofin-resilience.streamlit.app`).

### Technical & Methodological Highlights (v2.1)
1. **Threats (`GPRT`) vs. Actual Conflicts (`GPRA`) Decomposition:** Uses Caldara & Iacoviello's (2022, updated 2026) Geopolitical Risk Index—including the Turkey country series (`GPRC_TUR`)—to isolate *uncertainty buildup* from *armed conflict / chokepoint shocks*.
2. **Paired BIST vs. US Competitor Universe:** Benchmarks 8 flagship Borsa İstanbul firms directly against 8 US SEC peers across **Defense**, **Civil Aviation**, **Energy & Refining**, and **Export Industrials**.
3. **Six Verified Shocks (2018–2026):** *2018 TR-US Sanctions*, *2022 Russia-Ukraine War*, *2023 Middle East Conflict*, *2024 Red Sea Strikes*, *April 2025 US Reciprocal Tariffs (EO 14257)*, and *March 2026 Iran War & Strait of Hormuz Crisis*.
4. **Accounting Rigor & Transparent Modeling Conventions:**
   - **Strict 4-Quarter TTM (`min_periods=4`):** Trailing-twelve-month EBIT, EBITDA, and Revenue require four full quarters, eliminating early-sample distortion.
   - **Standardized Marginal Tax Rate (25%):** NOPAT for ROIC uses a uniform 25% corporate tax convention across BIST and US peers to neutralize quarterly deferred-tax and TMS 29 effective-tax-rate spikes (documented explicitly as a cross-country comparability assumption).
   - **US & BIST Financial Extraction:** Official SEC EDGAR Company Facts JSON API (`Q4 = FY − (Q1 + Q2 + Q3)`) and `isyatirimhisse` IAS-21 USD financials with explicit **TMS 29** hyperinflation regime control (`>= 2023Q4`) and automated firm-level data quality audit (`outputs/data_quality_audit.csv`).
5. **Econometric Transparency & Multiple-Testing Controls:**
   - **Driscoll–Kraay (Bartlett Kernel) + Firm-Clustered SE Robustness:** Every panel model explicitly records `estimator_used`, `cov_type`, `fallback_triggered`, and side-by-side Firm-Clustered SEs in `outputs/model_coefficients.json` and `outputs/regression_results.md`.
   - **Event Study Multiple-Testing Corrections:** MacKinlay (1997) holiday-aligned event study reports pre-shock anticipation (`CAR[-5,-1]`), short/medium windows (`CAR[-1,+5]`, `CAR[0,+20]`), and **Benjamini–Hochberg FDR (`qval_bh`)** plus **Bonferroni (`pval_bonf`)** adjusted p-values.
   - **Lexicon-Based 10-K Risk Analysis (US Subsample):** Zero-imputation `M5_US_Governance_NLP` runs strictly on observed US Form 10-K Item 1A Risk Factors disclosures.
6. **Transparent C-Suite Stress-Test Simulator (Streamlit):** Independently verifies required keys for each model (`M3`, `M4`, `M5`, and sector calibrations) and displays explicit **Empirical vs. Fallback** provenance badges. Designed as a scenario-analysis tool, not a point forecasting engine.

---

## Quickstart (Zero Paid API Keys Required)

### Option A — Windows One-Click Launcher
Double-click `run_windows.bat` (creates `.venv`, installs dependencies, runs all 8 unit tests, pulls live 2016–2026 data, generates 300-DPI charts, and opens the Streamlit simulator).

### Option B — Command Line
```bash
# 1. Setup environment
python -m venv .venv
.venv\Scripts\activate      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. (Optional) Set your own SEC Fair Access User-Agent email
set SEC_USER_AGENT="EfeSolak Research your.email@domain.com"

# 3. Verify all 8 disk-isolated unit & integration tests
python -m unittest discover -s tests -v

# 4a. Fast offline recompute on included 2016–2026 live data (~5 seconds)
python run_all.py --recompute

# 4b. Or fetch fresh live 2016–2026 data from SEC EDGAR, Is Yatirim, FRED & Yahoo Finance
python run_all.py --live

# 5. Launch Interactive C-Suite Geopolitical Stress Test Simulator
streamlit run app/streamlit_app.py
```

---

## Repository Structure

```text
geopolitical-shock-corporate-resilience/
├── config.py                        # 16 firms, 6 verified shocks (2018–2026), conventions, palette
├── run_all.py                       # Master CLI orchestrator (--live / --recompute / --demo)
├── repair_fast_v21.py               # Fast cached live-data refresh script
├── run_windows.bat                  # One-click Windows setup, test & live launcher
├── src/
│   ├── io_utils.py                  # Resilient CSV + optional Parquet I/O
│   ├── fetch_macro_gpr.py           # Caldara-Iacoviello GPR + FRED direct CSV + USD/TRY
│   ├── fetch_financials.py          # yfinance + isyatirimhisse (USD) + SEC Company Facts JSON + 10-K text scan
│   ├── financial_metrics.py         # Strict 4Q TTM EBITDA/ROIC, CCC, Leverage, Altman Z'', Data Quality Audit
│   ├── event_study.py               # Holiday-aligned MacKinlay (1997) Event Study + BH FDR & Bonferroni
│   ├── panel_econometrics.py        # Driscoll-Kraay FE (M1–M5 + Sector Models + Firm-Clustered Robustness)
│   ├── visualizations.py            # 5 Economist/McKinsey style 300-DPI charts (Model 4 ROIC synchronized)
│   └── demo_data_generator.py       # Offline unit-test synthetic data generator
├── tests/
│   └── test_pipeline.py             # 8 disk-isolated unit & integration tests
├── app/
│   └── streamlit_app.py             # Interactive C-Suite Stress Test Simulator (Per-Model Provenance)
├── docs/
│   ├── CSUITE_STRATEGY_FRAMEWORK.md # Boardroom strategy, pricing, GTM & corporate identity playbook
│   └── LINKEDIN_CAROUSEL_PLAYBOOK.md# 8-slide LinkedIn PDF Carousel & Turkish post script
├── notebooks/
│   └── 01_interactive_walkthrough.ipynb
├── outputs/                         # Regression tables, CAR & BH/Bonferroni CSVs, quality audit, JSON coefficients
└── visuals/                         # 5 synchronized 300-DPI charts
```

---

## Author & Disclaimer
Built by **Efe Solak** (Business Administration & Management Information Systems). All data sources are 100% public and reproducible (Caldara-Iacoviello GPR, Federal Reserve FRED, SEC EDGAR Company Facts XBRL, İş Yatırım, Yahoo Finance). For academic and corporate strategy scenario-analysis purposes only; not investment advice.
