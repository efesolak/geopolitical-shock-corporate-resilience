# Data Dictionary (`panel_dataset.csv` & Outputs — GeoFin v4.0)

| Column / Field | Type | Unit / Scale | Definition & Provenance |
|---|---|---|---|
| `ticker` | string | — | Exchange ticker (8 BIST: `ASELS, OTKAR, THYAO, PGSUS, TUPRS, PETKM, FROTO, EREGL`; 8 US: `LMT, RTX, DAL, UAL, VLO, XOM, F, NUE`) |
| `market` | string | — | `BIST` or `US` |
| `sector` | string | — | `Defense`, `Aviation`, `Energy`, or `Industrials` |
| `functional_ccy` | string | ISO 4217 | Functional accounting currency (`TRY`, `USD`, or `EUR`) under IAS 21 / US GAAP |
| `quarter` | string | `YYYYQ#` | Completed calendar quarter (`2016Q1`–`2026Q3`; 52/53-week US fiscal ends aligned) |
| `revenue_usd`, `operating_income_usd`, `depreciation_usd`, `net_income_usd` | float | USD | Standalone quarterly income statement flows (BIST YTD decumulated; US same-tag Q4 derived) |
| `da_imputed_flag` | int | `0 / 1` | `1` when `depreciation_usd` was missing and imputed as `4.5% × revenue_usd`; `0` otherwise |
| `re_imputed_flag` | int | `0 / 1` | `1` when `retained_earnings_usd` was missing and imputed as `50% × equity_usd` in Altman Z'' |
| `total_debt_usd`, `cash_usd`, `equity_usd`, `total_assets_usd` | float | USD | End-of-quarter balance sheet stocks (non-current LT + ST debt, or combined total debt without double-counting) |
| `ebitda_ttm`, `ebit_ttm`, `revenue_ttm` | float | USD | Strict 4-quarter rolling sum (`min_periods=4`) |
| `ebitda_ttm_nonpos` | int | `0 / 1` | `1` when `ebitda_ttm <= 0` (triggers `N/M` leverage rule) |
| `net_debt_to_ebitda_raw` | float | ratio (x) | Un-winsorized `(total_debt - cash) / ebitda_ttm`; `NaN` (`N/M`) whenever `ebitda_ttm <= 0` |
| `net_debt_to_ebitda` | float | ratio (x) | 1%–99% winsorized `net_debt_to_ebitda_raw` for panel estimation |
| `net_debt_to_cap`, `debt_to_assets` | float | ratio | Pure stock-based leverage ratios (zero earnings/EBITDA denominator overlap) |
| `cash_ratio`, `current_ratio` | float | ratio (x) | `cash / current_liabilities` and `current_assets / current_liabilities` |
| `invested_capital_usd` | float | USD | `total_debt + equity - cash` (requires non-null debt, equity, and cash; `NaN` if `<= 0`) |
| `roic` | float | % | `ebit_ttm × 0.75 / invested_capital_usd × 100` (1%–99% winsorized) |
| `roic_avg_ic` | float | % | `ebit_ttm × 0.75 / ((IC_t + IC_{t-4}) / 2) × 100` (Average Invested Capital sensitivity) |
| `roic_q_ann` | float | % | Annualized single-quarter ROIC (`operating_income × 4 × 0.75 / IC_t × 100`, zero TTM overlap) |
| `ccc_days` | float | days | `DSO + DIO - DPO` (90-day quarterly convention; requires both receivables & payables observed) |
| `altman_z_em` | float | score | Altman (2005) Emerging Markets & Non-Manufacturing Z''-score |
| `tms29_regime` | int | `0 / 1` | `1` strictly for TRY-functional BIST firms (`ASELS, OTKAR, TUPRS, PETKM, FROTO`) from `2023Q4` onward |
| `resilience_index` | float | 0–100 | Ex-post full-sample standardized composite index dynamically re-weighted across non-missing pillars |
| `gpr_z`, `gprt_z`, `gpra_z`, `gprc_tur_z` | float | Z-score | Standardized Caldara–Iacoviello Global GPR, Threats, Acts, and Turkey Country GPR |
| `brent_qoq_pct`, `vix`, `usdtry` | float | %, idx, FX | FRED / Yahoo quarterly macroeconomic controls |
| `geo_risk_disclosure`, `resilience_gov_score` | float | /10k words | Word-boundary regex lexicon counts per 10,000 words in US 10-K Item 1A Risk Factors (`NaN` if missing) |
| `operating_income_reported_usd`, `ebit_derived_flag` | float / int | USD / `0-1` | Strictly reported GAAP/IFRS Operating Income vs. `1` when derived via `PreTax + Interest` proxy |
| `ebitda_margin_reported` | float | % | Strictly non-imputed EBITDA margin (requires observed `depreciation_usd`; `NaN` otherwise) |
| `cogs_imputed_flag`, `ccc_days_est` | int / float | `0-1` / days | Primary `ccc_days` requires observed `gross_profit_usd`; 72%-COGS proxy isolated in `ccc_days_est` |
| `altman_z_em_est` | float | score | Primary `altman_z_em` requires observed `retained_earnings_usd`; 50%-equity proxy isolated in `altman_z_em_est` |
