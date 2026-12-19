# Financial Statement Analysis Methodology (GeoFin Resilience Engine v4.0)

## 1. Accounting Standards & Cross-Country Comparability
GeoFin compares **8 BIST-listed companies** (IFRS / Turkish Accounting Standards reported via İş Yatırım in IAS-21 USD) against **8 US-listed peers** (US GAAP via SEC EDGAR XBRL Company Facts) across four strategic sectors: Defense, Aviation, Energy/Refining, and Export-Oriented Industrials (2016Q1–2026Q3).

**Important Comparability Disclosure:** Converting IFRS/TMS 29 statements and US GAAP statements into USD does **not** make them identically comparable. Key structural differences include:
- **Lease Accounting (IFRS 16 vs. ASC 842):** Both capitalize operating leases on the balance sheet post-2019, but IFRS 16 splits lease expense into depreciation and interest (boosting EBITDA), whereas ASC 842 retains a single straight-line operating lease expense in EBIT for operating leases. This structurally elevates IFRS airline EBITDA margins (`THYAO`, `PGSUS`) relative to US peers (`DAL`, `UAL`).
- **Inventory Costing:** US GAAP permits LIFO (historically used by some US refiners/industrials), whereas IFRS prohibits LIFO.
- **Inflation Accounting (IAS 29 / TMS 29):** Mandatory in Turkey starting 2023Q4 **exclusively for entities whose functional currency is the Turkish Lira (TRY)**.

## 2. IAS 21 / TMS 29 Functional Currency Convention
Under IAS 21 and KGK / TMS 29 rules:
- **Subject to TMS 29 (`tms29_regime = 1` for `quarter >= 2023Q4`):** `ASELS`, `OTKAR`, `TUPRS`, `PETKM`, `FROTO` (TRY-functional). Non-monetary assets and equity are restated for cumulative inflation, sharply expanding book equity and invested capital denominators.
- **Exempt from TMS 29 (`tms29_regime = 0`):** `THYAO` (USD functional), `PGSUS` (EUR functional), `EREGL` (USD functional), plus all 8 US peers (USD functional).

## 3. Standalone Quarterly Flows & Strict 4Q TTM
- **BIST Decumulation:** İş Yatırım income statements report cumulative year-to-date (YTD) flows (3M, 6M, 9M, 12M). Standalone quarters are derived strictly when consecutive quarters exist (`q_t - q_{t-1}` where `prev_q_num == q_num - 1`). If the preceding quarter is missing or `NaN`, the standalone quarter is set to `NaN` rather than leaking a cumulative YTD figure.
- **US SEC Q4 Reconstruction:** Standalone 10-Q flows (70–110 days) and 10-K annual flows (335–395 days) are extracted **per XBRL concept tag** before deriving `Q4 = FY - (Q1 + Q2 + Q3)`. This prevents concept-mismatch Q4 distortion (e.g., ASC 606 revenue tag transitions). Within each tag, later filing dates supersede earlier filings to capture 10-Q/A and 10-K/A restatements.
- **52/53-Week Fiscal Calendar Alignment:** Quarter-end dates falling on days 1–7 of January, April, July, or October (e.g., Nucor `NUE`) are snapped to the preceding calendar quarter.
- **Strict 4Q TTM (`min_periods=4`):** Trailing-twelve-month `revenue_ttm`, `ebit_ttm`, and `ebitda_ttm` require 4 complete quarters; early partial periods remain `NaN`.

## 4. Metric Formulas & Edge-Case Rules
- **EBITDA:** `operating_income_usd + abs(depreciation_usd)`. Where `depreciation_usd` is missing in a filing, a 4.5% revenue fallback is applied **only with an explicit boolean audit flag (`da_imputed_flag = 1`)**.
- **Total Debt (US GAAP):** Sums strictly non-current long-term debt tags (`LongTermDebtNoncurrent`, `LongTermDebtAndCapitalLeaseObligationsNoncurrent`) with short-term debt tags (`DebtCurrent`, `ShortTermBorrowings`, `LongTermDebtCurrent`, `CommercialPaper`). Combined/total debt tags (`DebtLongtermAndShorttermCombinedAmount`, `LongTermDebt`) are **never** summed on top of short-term debt (preventing double-counting).
- **Net Debt / EBITDA:** `(total_debt_usd - cash_usd) / ebitda_ttm`. Whenever `ebitda_ttm <= 0`, `net_debt_to_ebitda` is set to `NaN` and displayed as **`N/M` (Not Meaningful)** so indebted loss-making firms (e.g., `PETKM`) are never misclassified as net cash.
- **ROIC (Operating):**
  $$\text{ROIC}_t = \frac{\text{EBIT}_{\text{TTM},t} \times (1 - \tau)}{\text{Invested Capital}_t} \times 100, \quad \text{IC}_t = \text{Total Debt}_t + \text{Equity}_t - \text{Cash}_t$$
  - Standardized marginal corporate tax rate $\tau = 25\%$ (cross-country comparability convention; ignores deferred tax anomalies and loss carryforwards).
  - **Missing-Debt & Missing-Cash Integrity:** `total_debt_usd`, `equity_usd`, AND `cash_usd` must all be observed (`NaN` debt or `NaN` cash is **never** filled with `$0` in Net Debt or Invested Capital).
  - **Average Invested Capital Sensitivity (`roic_avg_ic`):** Computed alongside period-end ROIC using $(\text{IC}_t + \text{IC}_{t-4}) / 2$ to verify robustness against rapid equity expansion (e.g., TMS 29).
  - **Standalone Quarterly ROIC (`roic_q_ann`):** Annualized single-quarter $\text{EBIT}_t \times 4 \times (1-\tau) / \text{IC}_t$ used to test zero TTM overlap.
- **Cash Conversion Cycle (`ccc_days` vs. `ccc_days_est`):** Primary `ccc_days` strictly requires observed `gross_profit_usd`, `receivables_usd`, and `payables_usd` (no `72% × revenue` COGS guess). The proxy version using `72% × revenue` when `gross_profit_usd` is missing (e.g., airlines) is isolated in `ccc_days_est` with `cogs_imputed_flag = 1`.
- **Altman Z''-Score (Emerging Markets & Non-Manufacturing Standard, Altman 2005):**
  $$Z'' = 3.25 + 6.56 X_1 + 3.26 X_2 + 6.72 X_3 + 1.05 X_4$$
  Selected over the 1968 manufacturing Z-score because our universe includes airlines and service/defense integrators without market-cap-to-debt distortion. **Primary `altman_z_em` strictly requires observed `retained_earnings_usd`** (returns `NaN` if missing — never injects a `50% × equity` guess into primary distress scores). The imputed proxy is isolated separately in `altman_z_em_est` with `re_imputed_flag = 1`.
- **Composite Resilience Index (`0–100`):** Ex-post full-sample standardized descriptive benchmark dynamically re-weighted across observed pillars (Leverage 30%, Cash Ratio 25%, ROIC 25%, Altman Z'' 20%); missing pillars are never silently imputed as `0.0` (sample mean). Because standardization uses full-sample moments, it is a descriptive ranking tool, not an out-of-sample forecasting feature.

## 5. Reported vs. Derived EBIT Separation
When a US SEC filer omits `OperatingIncomeLoss` from its XBRL face (e.g., `XOM`), `fetch_financials.py` preserves `operating_income_reported_usd = NaN`, records `ebit_derived_flag = 1`, and isolates the `PreTax + Interest` proxy so downstream audits (`data_quality_audit.csv`) and econometric robustness checks (`reported_ebit_only_twoway`) quantify its exact impact.
