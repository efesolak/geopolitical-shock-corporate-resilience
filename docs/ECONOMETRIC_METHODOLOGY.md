# Econometric & Event Study Methodology (GeoFin Resilience Engine v4.0)

## 1. Research Question & Identification Positioning
**Research Question:** How do geopolitical risk shocks (threats vs. actual conflicts) transmit to corporate equity valuations and operating capital efficiency (ROIC / EBITDA), and does pre-shock balance-sheet strength mitigate crisis-period capital erosion?

**Causal Identification Honesty:** This study uses observational panel regressions and short-window market event studies across 16 large-cap peers without an exogenous instrumental variable or randomized assignment. All panel estimates must be interpreted as **conditional empirical associations**, not strict causal guarantees.

## 2. Event Study Specification (MacKinlay 1997)
- **Market Model:** $R_{i,t} = \alpha_i + \beta_i R_{m,t} + \varepsilon_{i,t}$, estimated over `[-150, -30]` trading days prior to each event date $t=0$ against market-matched benchmarks (`XU100` for BIST, `S&P 500` for US).
- **Windows:** Anticipation `CAR[-5, -1]`, Shock Reaction `CAR[-1, +5]`, and Post-Shock Adjustment `CAR[0, +20]`.
- **Multiple Hypothesis Testing:** Across the 8 sector–market cells, raw p-values are accompanied by **Benjamini–Hochberg FDR (`q-val`)** and **Bonferroni (`p-bonf`)** corrections.
- **Dual Cross-Sectional Dependence Controls:**
  1. **Jaffe (1974) / Brown & Warner (1985) Event-Portfolio Time-Series t-test:** Collapses same-day sector–market firms into equal-weighted portfolios (`n = 6` independent shock events).
  2. **Authentic Kolari & Pynnönen (2010, *RFS*) ADJ-BMP Test (`t_KP`):** Computes standardized CARs (`SCAR`) with Patell/BMP finite-sample forecast variance and applies the exact correlation adjustment $\sqrt{(1 - \bar{r}) / (1 + (n-1)\bar{r})}$ using actual pairwise estimation-window residual correlations $\bar{r}$.
- **Overlapping Window & After-Hours Caveat:** Because 2023Q4 Middle East (`2023-10-09`) and 2024Q1 Red Sea (`2024-01-12`) occur ~65 trading days apart, the `[-150, -30]` estimation window of the 2024 shock includes the 2023 shock. Additionally, US Reciprocal Tariffs (EO 14257) were announced after US market close on `2025-04-02`, so initial price discovery occurs on `t=+1` (`2025-04-03`), fully captured within `[-1, +5]` and `[0, +20]`.

## 3. Panel Econometric Specifications (M1–M5)
All panel models operate on completed quarters (`2016Q1–2026Q3`), without zero-imputation of missing regressors (including `brent_qoq_pct`, which is no longer zero-filled in v4.0).

- **M1 (Baseline EBITDA, Firm FE):** $\text{EBITDA}_{i,t} = \alpha_i + \beta_1 \text{GPR}_{z,t} + \beta_2 \Delta\text{Brent}_{t} + \beta_3 \text{VIX}_{z,t} + \gamma \text{TMS29}_{i,t} + \varepsilon_{i,t}$
- **M2 (Threats vs. Acts & Regional Risk, Firm FE):** Replaces global GPR with `GPRT_z`, `GPRA_z`, and `GPRC_TUR_z × BIST_i`.
- **M3 (Balance Sheet Shield — EBITDA, Firm FE — Exploratory):** Tests interactions `GPR_z × NetDebt/EBITDA_{i,t-1}`, `GPR_z × CashRatio_{i,t-1}`, and `GPR_z × ExportShare_i`. Pooled balance-sheet interactions are statistically insignificant (`p > 0.30`).
- **M4a (ROIC Shield — Firm FE):** Tests pre-shock leverage and cash interactions on 4Q TTM ROIC with Firm FE and IAS-21 TMS 29 control.
- **M4b (ROIC Shield — Two-Way FE, Primary Specification):**
  $$\text{ROIC}_{i,t} = \alpha_i + \lambda_t + \beta_1 \text{Lev}_{i,t-1} + \beta_2 \text{Cash}_{i,t-1} + \beta_3 (\text{GPR}_{z,t} \times \text{Lev}_{i,t-1}) + \beta_4 (\text{GPR}_{z,t} \times \text{Cash}_{i,t-1}) + \gamma \text{TMS29}_{i,t} + \varepsilon_{i,t}$$
  Adding Quarter Fixed Effects ($\lambda_t$) absorbs all common global macro waves (COVID, inflation, global rates, oil), isolating cross-sectional divergence between high-leverage and low-leverage peers within the same quarter. Pure macro main effects (`GPRT`, `GPRA`, `Brent`) are collinear with $\lambda_t$ and properly absorbed.
- **M5 (Experimental US 10-K Governance NLP, Firm FE, 8 US firms):** Evaluates `GPR_z × ResilienceGovScore_{i,t-1}`. Statistically insignificant (`p > 0.60`); disabled by default in the simulator.

## 4. Covariance Estimation & Small-Cluster Inference
- **Small-Sample Inference Triad (`G = 16`, `T ≈ 39`):**
  1. **Driscoll–Kraay (1998) SE with Stata `xtscc` small-T degrees of freedom (`df = T - 1`):** Conservative relative to asymptotic normal or `df = n - p` inference.
  2. **Firm-Clustered SE with Small-Cluster `t(df = G - 1 = 15)`** (`df = 7` for US-only M5).
  3. **Restricted Rademacher Wild Cluster Bootstrap (`B = 999`, `seed = 42`, Cameron, Gelbach & Miller 2008):** Non-parametric small-cluster p-value for primary `M4_ROIC_TwoWay_FE`.
- **Quarter-Level Macro Standardization:** Common macro controls (`vix_z`, `gpr_z`, `gprt_z`, `gpra_z`) are standardized strictly on unique calendar quarters so unbalanced firm counts never bias standardization.

## 5. Robustness Suite
1. **Sample Coverage Sensitivity:** Full 16 firms vs. Excl. Ford (15 firms) vs. High-Coverage Balanced (14 firms).
2. **Zero-Overlap Checks (Addressing 3-Quarter TTM Overlap):**
   - Pure stock-based leverage (`Net Debt / Total Capital`, no earnings in denominator) under Two-Way FE.
   - Standalone annualized quarterly ROIC (`roic_q_ann`) under Two-Way FE.
   - Average Invested Capital ROIC (`roic_avg_ic`) under Two-Way FE (verified live result: `-1.005**`, DK `p=0.017`, small-cluster `t(15)` `p=0.042`, `N=559`).
   - 4-quarter lagged leverage (`t-4`) under Two-Way FE.
3. **Leave-One-Firm-Out (LOFO):** Re-estimates M4 dropping each of the 16 companies one at a time, reporting coefficient range, sign consistency, and the single most influential firm (`RTX`).
4. **Empirical GPR Projection:** Simulator maps user `(ΔGPRT, ΔGPRA)` onto the standardized `GPR_z` scale via OLS estimated on unique macro quarters (`gpr_z = 0.6249*gprt_z + 0.4616*gpra_z`, `R² = 0.9956`).

## 6. Verified Academic References
- Altman, E. I. (2005). An Emerging Market Credit Scoring System for Corporate Bonds. *Emerging Markets Review*, 6(4), 311–323.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300.
- Caldara, D., & Iacoviello, M. (2022). Measuring Geopolitical Risk. *American Economic Review*, 112(4), 1194–1225.
- Driscoll, J. C., & Kraay, A. C. (1998). Consistent Covariance Matrix Estimation with Spatially Dependent Panel Data. *Review of Economics and Statistics*, 80(4), 549–560.
- Kolari, J. W., & Pynnönen, S. (2010). Event Study Testing with Cross-Sectional Correlation of Abnormal Returns. *Review of Financial Studies*, 23(11), 3996–4025.
- MacKinlay, A. C. (1997). Event Studies in Economics and Finance. *Journal of Economic Literature*, 35(1), 13–39.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-Based Improvements for Inference with Clustered Errors. *Review of Economics and Statistics*, 90(3), 414–427.
- Jaffe, J. F. (1974). Special Information and Insider Trading. *Journal of Business*, 47(3), 410–428.
