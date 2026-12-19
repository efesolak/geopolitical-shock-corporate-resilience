# Panel Fixed Effects Econometric Results (v4.0 Verified — Small-T DK, Wild Cluster Bootstrap, Strict Non-Imputation, <= 2026Q3)

*Primary Inference: Driscoll–Kraay (Bartlett, bw=floor(T^(1/3)), conservative Stata xtscc df=T-1) + Small-Cluster Firm-Clustered t(df=G-1) + Restricted Rademacher Wild Cluster Bootstrap (B=999, seed=42)*
*Empirical GPR Projection: `gpr_z = 0.6249*gprt_z + 0.4616*gpra_z` (R² = 0.9956)*
*TMS 29 Control: Applied strictly to TRY-functional BIST firms (ASELS, OTKAR, TUPRS, PETKM, FROTO >= 2023Q4); USD/EUR-functional THYAO, PGSUS, EREGL exempt under IAS 21.*
*Significance levels: *** p<0.01, ** p<0.05, * p<0.10*

| Variable | (1) Baseline EBITDA | (2) Threats vs Acts | (3) Balance Sheet (EBITDA) | (4a) ROIC (Firm FE) | (4b) ROIC (Two-Way FE) | (5) US 10-K Disc. NLP |
|---|---:|---:|---:|---:|---:|---:|
| **Global GPR (Z-Score)** | +0.327 (0.497) | — | — | — | — | — |
| **GPR Threats — GPRT (Z-Score)** | — | +1.517*** (0.464) | +1.828** (0.765) | +2.661* (1.344) | — | +0.459 (0.989) |
| **GPR Acts — GPRA (Z-Score)** | — | -0.887 (0.606) | +0.268 (0.645) | +0.233 (1.453) | — | -1.191 (0.960) |
| **Turkey GPR × BIST Firm** | — | -1.498* (0.768) | — | — | — | — |
| **Net Debt / EBITDA (t-1)** | — | — | -0.713*** (0.172) | -2.064*** (0.367) | -2.426*** (0.476) | -1.822*** (0.300) |
| **Cash Ratio (t-1)** | — | — | -0.776 (3.134) | +12.575** (5.326) | +14.972** (6.337) | -7.478 (5.303) |
| **GPR × Net Debt/EBITDA (t-1)** | — | — | -0.060 (0.281) | -0.566 (0.382) | -0.874** (0.361) | — |
| **GPR × Cash Ratio (t-1)** | — | — | -1.646 (1.658) | -0.367 (3.576) | -2.324 (4.339) | — |
| **GPR × FX/Export Revenue Share** | — | — | -3.852** (1.426) | — | — | — |
| **GPR × 10-K Risk-Governance Disclosure Intensity (US)** | — | — | — | — | — | +0.150 (0.323) |
| **Brent Oil QoQ Surge (+10%)** | +0.129 (0.209) | -0.052 (0.200) | +0.513 (0.378) | -0.392 (0.763) | — | +0.211 (0.441) |
| **VIX Volatility (Quarter-Standardized Z-Score)** | -1.392** (0.565) | -1.829*** (0.640) | — | — | — | — |
| **TMS 29 Control (TRY-Func. BIST)** | -8.611*** (1.551) | -8.091*** (1.665) | -3.034** (1.353) | -35.188*** (7.988) | -29.901*** (6.952) | — |
| **Firm Fixed Effects** | Yes | Yes | Yes | Yes | Yes | Yes |
| **Quarter Fixed Effects** | No | No | No | No | Yes | No |
| **Observations (Firm-Quarters)** | 664 | 664 | 565 | 560 | 560 | 231 |
| **Firms** | 16 | 16 | 16 | 16 | 16 | 8 |
| **Within R²** | 0.065 | 0.083 | 0.056 | 0.159 | 0.135 | 0.244 |

## Small-Sample Inference Triad — M4 (Two-Way FE vs. Firm FE) & M5 (Experimental)

| Model & Regressor | Coef | DK SE (p, df=T-1) | Firm-Clustered SE (p, df=G-1) | Wild Cluster Bootstrap p (B=999) |
|---|---:|---:|---:|---:|
| **M4 Two-Way FE: Net Debt / EBITDA (t-1)** | -2.426 | 0.476 (p=0.000***, df=38) | 0.957 (p=0.023**, df=15) | — |
| **M4 Two-Way FE: GPR × Net Debt/EBITDA (t-1)** | -0.874 | 0.361 (p=0.021**, df=38) | 0.354 (p=0.026**, df=15) | 0.075* |
| **M4 Two-Way FE: GPR × Cash Ratio (t-1)** | -2.324 | 4.339 (p=0.595, df=38) | 3.201 (p=0.479, df=15) | 0.592 |
| **M4 Two-Way FE: TMS 29 (TRY-Functional BIST)** | -29.901 | 6.952 (p=0.000***, df=38) | 10.922 (p=0.015**, df=15) | — |
| **M4 Firm FE: Net Debt / EBITDA (t-1)** | -2.064 | 0.367 (p=0.000***, df=38) | 0.737 (p=0.013**, df=15) | — |
| **M4 Firm FE: GPR × Net Debt/EBITDA (t-1)** | -0.566 | 0.382 (p=0.147, df=38) | 0.330 (p=0.107, df=15) | 0.142 |
| **M4 Firm FE: GPR × Cash Ratio (t-1)** | -0.367 | 3.576 (p=0.919, df=38) | 3.176 (p=0.909, df=15) | — |
| **M4 Firm FE: TMS 29 (TRY-Functional BIST)** | -35.188 | 7.988 (p=0.000***, df=38) | 11.310 (p=0.007***, df=15) | — |
| **M5 (Experimental): GPR × 10-K Disclosure Intensity** | +0.150 | 0.323 (p=0.645) | 0.584 (p=0.805, df=7) | 0.777 |

## Subsample Robustness Checks — Sample Coverage Sensitivity

| Specification | Sample | N (Firms) | GPR × Leverage (DK p / Clust t p) | GPR × Cash (DK p / Clust t p) | Within R² |
|---|---|---:|---:|---:|---:|
| **M4 (Two-Way FE)** | Full Sample | 560 (16) | -0.874 (0.021 / 0.026) | -2.324 (0.595 / 0.479) | 0.135 |
| **M4 (Two-Way FE)** | Excl. Ford (Sparse 25.6% Debt Tag) | 556 (15) | -0.884 (0.021 / 0.027) | -2.323 (0.597 / 0.482) | 0.135 |
| **M4 (Two-Way FE)** | High-Coverage Balanced (14 Firms) | 519 (14) | -0.902 (0.019 / 0.034) | -2.416 (0.587 / 0.508) | 0.132 |
| **M4 (Firm FE)** | Full Sample | 560 (16) | -0.566 (0.147 / 0.107) | -0.367 (0.919 / 0.909) | 0.159 |
| **M4 (Firm FE)** | Excl. Ford (Sparse 25.6% Debt Tag) | 556 (15) | -0.565 (0.151 / 0.112) | -0.365 (0.919 / 0.910) | 0.159 |
| **M4 (Firm FE)** | High-Coverage Balanced (14 Firms) | 519 (14) | -0.559 (0.159 / 0.125) | -0.166 (0.963 / 0.961) | 0.156 |
| **M3 (EBITDA)** | Full Sample | 565 (16) | -0.060 (0.831 / 0.678) | -1.646 (0.327 / 0.441) | 0.056 |
| **M3 (EBITDA)** | Excl. Ford (Sparse 25.6% Debt Tag) | 557 (15) | -0.053 (0.843 / 0.720) | -1.544 (0.357 / 0.470) | 0.062 |
| **M3 (EBITDA)** | High-Coverage Balanced (14 Firms) | 520 (14) | -0.030 (0.913 / 0.837) | -1.207 (0.482 / 0.593) | 0.066 |

## Structural & Zero-Overlap Robustness Checks (Addressing TTM Overlap, Denominators & Single-Firm Influence)

| Diagnostic Test | N (Firms) | Target Interaction Coef | DK p-val (df=T-1) | Small-Cluster t p-val | Within R² |
|---|---:|---:|---:|---:|---:|
| **Pure Stock Leverage (Net Debt/Cap, Two-Way FE)** | 602 (16) | -10.327 | 0.064 | 0.089 | 0.165 |
| **Standalone Quarterly ROIC (Zero TTM Overlap, Two-Way FE)** | 560 (16) | -0.887 | 0.048 | 0.192 | 0.092 |
| **Average Invested Capital ROIC (Two-Way FE)** | 559 (16) | -1.005 | 0.021 | 0.042 | 0.104 |
| **4-Quarter Lagged Leverage (t-4, Zero Overlap, Two-Way FE)** | 518 (16) | -0.307 | 0.246 | 0.280 | 0.096 |
| **Leave-One-Firm-Out (M4 Two-Way FE, 16 runs)** | Range [-1.047, -0.555] | All < 0: True | DK p<0.05: 13/16 (worst RTX=0.223) | Clust p<0.05: 11/16 | — |
| **Leave-One-Firm-Out (M4 Firm FE, 16 runs)** | Range [-0.858, -0.368] | All < 0: True | DK p<0.05: 1/16 (worst RTX=0.388) | Clust p<0.05: 2/16 | — |

*Methodological Limitations Disclosure: (1) Sample of 16 surviving large-cap BIST/US peers entails survivorship bias; (2) 4Q TTM ROIC(t) and lag-1 Net Debt/EBITDA(t-1) share 3 overlapping quarters—hence pure stock leverage, standalone quarterly ROIC, average-IC ROIC, and lag-4 diagnostics are reported side-by-side; (3) Event study estimation windows [-150, -30] for 2023Q4 Middle East and 2024Q1 Red Sea partially overlap, and firm-level CARs are paired with Jaffe (1974) n=6 event-portfolio t-tests and authentic Kolari & Pynnönen (2010) ADJ-BMP t_KP.*