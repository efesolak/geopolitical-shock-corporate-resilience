# Data Sources & Provenance Policy (GeoFin Resilience Engine v4.0)

All datasets are sourced from zero-paid-key institutional public endpoints and tracked via SHA-256 checksums in `outputs/data_manifest.json` (`src/provenance.py`).

| Domain | Official Source | Frequency | Notes & Fair-Access Controls |
|---|---|---|---|
| **Geopolitical Risk** | Caldara & Iacoviello GPR Index (`https://www.matteoiacoviello.com/gpr.htm`) | Monthly -> Quarterly Avg | Decomposed into `GPR` (aggregate), `GPRT` (Threats: military buildups, sanctions, trade/war rhetoric), `GPRA` (Acts: realized conflict outbreaks), and `GPRC_TUR` (Turkey country share). Measures newspaper-based risk intensity, not directly observed economic loss. |
| **US Corporate Financials** | SEC EDGAR Company Facts XBRL API (`https://data.sec.gov/api/xbrl/companyfacts/`) | Quarterly / Annual | Requires valid `SEC_USER_AGENT` environment variable (`YourName YourEmail@domain.com`) per SEC Fair Access Policy; throttled via `time.sleep(0.2)`. Same-tag Q4 derivation prevents ASC 606 concept mismatches. |
| **US 10-K Risk Disclosures** | SEC EDGAR Form 10-K Item 1A via `edgartools` | Annual | Word-boundary regex lexicon count per 10,000 words. Measures management disclosure intensity, not realized corporate exposure. Missing filings stay `NaN` (never zero-imputed). |
| **BIST Corporate Financials** | İş Yatırım (`isyatirimhisse`, native IAS-21 USD statements preferred) | Quarterly (YTD -> Decumulated) | 25s timeout + retry wrapper; consecutive-quarter guard prevents cumulative YTD leaks. Subject to IAS-21/TMS 29 functional currency separation. |
| **Daily Market Prices** | Yahoo Finance (`yfinance`) | Daily Adjusted Close | Used for MacKinlay (1997) Event Study against `XU100` (BIST) and `^GSPC` (US) benchmarks with market-holiday alignment. |
| **Macroeconomic Controls** | Federal Reserve Economic Data — FRED (`https://fred.stlouisfed.org/`) | Daily/Monthly -> Quarterly | Brent Crude (`DCOILBRENTEU`), CBOE VIX (`VIXCLS`), US 10Y Treasury, Broad Dollar Index, and `USD/TRY`. Missing `brent_qoq_pct` is never zero-filled. |

## Reproducibility & Vintage Preservation
- Raw source files are stored separately under `data/raw/` and never overwritten by transformations in `data/processed/`.
- Synthetic test datasets (`src/demo_data_generator.py`) are strictly isolated (`save=False` in unit tests; watermarked `visuals_demo_preview/` in `--demo` mode) and never mixed with empirical outputs.
- Running `python run_all.py --recompute` or `--live` automatically regenerates `outputs/data_manifest.json` with SHA-256 hashes, row/column counts, quarter spans, and UTC timestamps.

## SEC Filing Vintage & Look-Ahead Restatement Trade-Off
Within each XBRL tag, `src/fetch_financials.py` prefers the latest `filed` date (capturing 10-Q/A and 10-K/A restatements) to ensure historical financial consistency. Reviewers should note that using restated figures rather than initial as-reported point-in-time filings introduces a standard **restatement look-ahead convention**: it is appropriate for corporate finance structural analysis, but must not be misinterpreted as a point-in-time live trading backtest.
