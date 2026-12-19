# 🛡️ GeoFin Resilience Engine v4.0
**An Integrated Financial Intelligence, Geopolitical Risk & Corporate Strategy Platform (2016Q1–2026Q3)**

[![Live Platform](https://img.shields.io/badge/Live_Platform-Streamlit-FF4B4B?logo=streamlit)](https://geofin-resilience.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Unit_Tests-52%2F52_Passing-0D9488)](#testing--reproducibility)

GeoFin Resilience Engine connects **10 years of corporate financial statements** (16 BIST & US peers across Defense, Aviation, Energy, and Industrials) with **Caldara–Iacoviello Geopolitical Risk indices (`GPRT`, `GPRA`, `GPRC_TUR`)**, **6 geopolitical shocks (2018–2026)**, **Two-Way Fixed Effects Panel Econometrics**, and a **bilingual (English / Turkish) interactive decision-support platform**.

> **Methodological Positioning:** GeoFin is an empirical risk-analytics and corporate strategy platform—not a price-forecasting engine or investment recommendation tool. Observational regressions establish conditional associations, not causal proof.

---

## Core Architecture & Pipeline Flow

```text
External Sources (Caldara-Iacoviello GPR, SEC EDGAR XBRL, İş Yatırım USD, Yahoo Finance, FRED)
  -> Data Acquisition & Throttled Caching (src/fetch_macro_gpr.py, src/fetch_financials.py)
  -> Cleaning, Accounting Rules & Provenance (src/financial_metrics.py, src/provenance.py)
  -> Event Study & Panel Econometrics (src/event_study.py, src/panel_econometrics.py)
  -> Two-Layer Stress Simulator, Scorecards & Reporting (app/*)
```

## Key Capabilities & Audit Hardening (v4.0)

- **Accounting & Extraction Integrity:**
  - **US Debt Double-Count Prevention:** Strictly separates non-current LT debt from combined total debt tags.
  - **BIST Consecutive-Quarter Guard:** Decumulates YTD statements strictly when `prev_q_num == q_num - 1` (never leaks cumulative 6M/9M flows).
  - **Same-Tag SEC Q4 Derivation & 52/53-Week Alignment:** Prevents ASC 606 concept-mismatch Q4 corruption and aligns fiscal calendars (`NUE` 43/43).
  - **IAS 21 / TMS 29 Accuracy:** Applies `tms29_regime = 1` strictly to TRY-functional BIST firms (`ASELS, OTKAR, TUPRS, PETKM, FROTO >= 2023Q4`); USD/EUR-functional `THYAO`, `PGSUS`, `EREGL` are exempt.
  - **Missing-Debt ROIC Protection, `N/M` Rule & Explicit Imputation Flags:** Never fills missing debt with `$0`; marks `Net Debt/EBITDA = N/M` when `EBITDA_TTM <= 0`; tracks `da_imputed_flag` & `re_imputed_flag`; computes `roic_avg_ic` (Average Invested Capital sensitivity); dynamically re-weights `resilience_index` without zero-imputation.
  - **Word-Boundary NLP Regex:** Prevents false-positive substring matches (e.g., `"war"` inside `"forward"` / `"software"`).
- **Econometric & Event Study Rigor:**
  - **Two-Way Fixed Effects (`M4_ROIC_TwoWay_FE`, Firm + Quarter FE)** with **Driscoll–Kraay** and **Small-Cluster `t(df = G - 1)`** SEs, 3 coverage subsamples, **Leave-One-Firm-Out (LOFO)**, **Zero-Overlap checks** (Stock Leverage, Quarterly ROIC, Average-IC ROIC, Lag-4), and **Kolari–Pynnönen event-date portfolio collapsing (`n = 6`)**.
- **7-Module Bilingual (EN/TR) Decision-Support Platform:**
  - 4-Tier Health Classification (`FORTRESS / RESILIENT / MODERATE / FRAGILE`) separating Baseline Health from Scenario Impact, significance-filtered Layer 1 + editable Layer 2 assumptions, Company Scorecard & Data Reliability Indicator, 6-Chokepoint Map, Turkey Risk Panel, 8-Section PDF / 6-Sheet Excel Export, and zero-hallucination **Ask GeoFin**.

## Methodology & Audit Documentation
- [`docs/FINANCIAL_METHODOLOGY.md`](docs/FINANCIAL_METHODOLOGY.md) — IFRS/TMS 29 vs. US GAAP, ROIC, Altman Z'', N/M & imputation conventions.
- [`docs/ECONOMETRIC_METHODOLOGY.md`](docs/ECONOMETRIC_METHODOLOGY.md) — Event study, M1–M5, Two-Way FE, small-cluster inference & references.
- [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) — Complete column-level schema and units.
- [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) — Official public endpoints, SEC Fair Access policy & SHA-256 manifest.
- [`docs/COMPANY_UNIVERSE_AND_COMPARABILITY.md`](docs/COMPANY_UNIVERSE_AND_COMPARABILITY.md) — 16-firm pairings, accounting comparability & `export_share_est` provenance.
- [`docs/RESEARCH_LIMITATIONS.md`](docs/RESEARCH_LIMITATIONS.md) — Survivorship bias, TTM overlap, LOFO sensitivity & explicit boundaries.

## Installation, Testing & Reproducibility

```bash
# Configure your genuine contact header per SEC Fair Access Policy before --live runs
set SEC_USER_AGENT="YourName your.email@domain.com"   # Windows
# export SEC_USER_AGENT="YourName your.email@domain.com"  # Linux / macOS

pip install -r requirements.txt
python run_all.py --recompute          # Refresh panel, Two-Way FE, LOFO, charts & SHA-256 manifest (~6s)
python -m unittest discover -s tests -v # Run all 52 disk-isolated unit & audit tests
streamlit run app/streamlit_app.py      # Launch GeoFin v4.0 locally
```

## Key References
- Altman, E. I. (2005). An Emerging Market Credit Scoring System for Corporate Bonds. *Emerging Markets Review*, 6(4), 311–323.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate. *JRSS-B*, 57(1), 289–300.
- Caldara, D., & Iacoviello, M. (2022). Measuring Geopolitical Risk. *American Economic Review*, 112(4), 1194–1225.
- Driscoll, J. C., & Kraay, A. C. (1998). Consistent Covariance Matrix Estimation with Spatially Dependent Panel Data. *REStat*, 80(4), 549–560.
- Kolari, J. W., & Pynnönen, S. (2010). Event Study Testing with Cross-Sectional Correlation of Abnormal Returns. *RFS*, 23(11), 3996–4025.
- MacKinlay, A. C. (1997). Event Studies in Economics and Finance. *Journal of Economic Literature*, 35(1), 13–39.


## Legal & Regulatory Disclaimer (SPK / SEC / Research Notice)
- **Not Investment Advice:** All data, analytics, econometric estimates, and stress-test scenarios in this repository and live application are provided strictly for academic research, educational, and corporate risk-analytics decision-support purposes. Nothing herein constitutes investment advice, portfolio management, or a solicitation to buy, sell, or hold any security under US SEC regulations, Turkish Capital Markets Board (SPK) rules (*"Burada yer alan yatırım bilgi, yorum ve tavsiyeleri yatırım danışmanlığı kapsamında değildir"*), or any other jurisdiction.
- **No Causality or Forecast Guarantee:** Empirical results represent historical conditional associations across 16 surviving large-cap peers—not causal proof or guaranteed financial forecasts.
- **Public Data "AS IS" & No Liability:** Data sourced from public endpoints (SEC EDGAR, İş Yatırım, Caldara–Iacoviello GPR, FRED, Yahoo Finance) are provided *AS IS* without warranty; users are solely responsible for verifying official KAP/SEC filings.

## Author & Links
**Efe Solak** — Corporate Finance, Strategy & Financial Data Analytics  
Live App: https://geofin-resilience.streamlit.app  
GitHub: https://github.com/efesolak/geopolitical-shock-corporate-resilience
