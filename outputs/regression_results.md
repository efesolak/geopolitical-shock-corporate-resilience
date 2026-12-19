# Panel Fixed Effects Econometric Results (v3.1 — Strict 4Q TTM & N/M Leverage Guard, Completed Quarters <= 2026Q3)

*Estimation Method: Firm Fixed Effects | Standard Errors: Driscoll–Kraay (Bartlett kernel, bw = floor(T^(1/3)))*
*Empirical GPR Projection: `gpr_z = 0.6249*gprt_z + 0.4616*gpra_z` (R² = 0.9956)*
*Significance levels: *** p<0.01, ** p<0.05, * p<0.10*

| Variable | (1) Baseline EBITDA | (2) Threats vs Acts | (3) Balance Sheet Shield | (4) ROIC Shield | (5) US 10-K Gov NLP |
|---|---:|---:|---:|---:|---:|
| **Global GPR (Z-Score)** | +0.709 (0.441) | — | — | — | — |
| **GPR Threats — GPRT (Z-Score)** | — | +1.550*** (0.432) | +1.198 (0.856) | +1.116 (1.466) | +0.006 (1.108) |
| **GPR Acts — GPRA (Z-Score)** | — | -0.409 (0.633) | +0.567 (0.714) | +1.108 (1.683) | -0.555 (1.210) |
| **Turkey GPR × BIST Firm** | — | -1.851** (0.721) | — | — | — |
| **Net Debt / EBITDA (t-1)** | — | — | -0.714*** (0.168) | -1.982*** (0.258) | -1.296*** (0.288) |
| **Cash Ratio (t-1)** | — | — | -1.274 (3.226) | +9.762 (6.408) | -9.256 (5.874) |
| **GPR × Net Debt/EBITDA (t-1)** | — | — | -0.098 (0.264) | -0.788** (0.322) | — |
| **GPR × Cash Ratio (t-1)** | — | — | -1.003 (1.721) | +3.820 (2.746) | — |
| **GPR × FX/Export Revenue Share** | — | — | -2.773** (1.397) | — | — |
| **GPR × 10-K Risk-Governance NLP (US)** | — | — | — | — | +0.166 (0.346) |
| **Brent Oil QoQ Surge (+10%)** | +0.068 (0.193) | -0.112 (0.208) | +0.507 (0.389) | -0.296 (0.797) | +0.266 (0.593) |
| **VIX Volatility (Z-Score)** | -1.510*** (0.496) | -1.865*** (0.580) | — | — | — |
| **TMS 29 Inflation Acct. Control** | -7.811*** (1.624) | -7.655*** (1.688) | -4.352*** (1.416) | -25.659*** (5.614) | — |
| **Firm Fixed Effects** | Yes | Yes | Yes | Yes | Yes |
| **Covariance Estimator** | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) |
| **Observations (Firm-Quarters)** | 678 | 678 | 565 | 564 | 235 |
| **Firms** | 16 | 16 | 16 | 16 | 8 |
| **Within R²** | 0.072 | 0.094 | 0.065 | 0.126 | 0.133 |

## Covariance Sensitivity Check — Model 4 (ROIC Shield) & Model 5 (Experimental US Governance)

| Model & Regressor | Coefficient | Driscoll–Kraay SE (p-val) | Firm-Clustered SE (p-val) |
|---|---:|---:|---:|
| **M4: Net Debt / EBITDA (t-1)** | -1.982 | 0.258 (p=0.000***) | 0.735 (p=0.007***) |
| **M4: Cash Ratio (t-1)** | +9.762 | 6.408 (p=0.128) | 11.667 (p=0.403) |
| **M4: GPR × Net Debt/EBITDA (t-1)** | -0.788 | 0.322 (p=0.015**) | 0.272 (p=0.004***) |
| **M4: GPR × Cash Ratio (t-1)** | +3.820 | 2.746 (p=0.165) | 3.279 (p=0.244) |
| **M4: Brent Oil QoQ Surge (+10%)** | -0.296 | 0.797 (p=0.711) | 0.838 (p=0.724) |
| **M4: TMS 29 Inflation Acct. Control** | -25.659 | 5.614 (p=0.000***) | 9.507 (p=0.007***) |
| **M5 (Experimental): GPR × 10-K Governance** | +0.166 | 0.346 (p=0.632) | 0.591 (p=0.779) |

## Subsample Robustness Checks — Sample Coverage Sensitivity (M4 ROIC & M3 EBITDA)

| Specification | Sample | N (Firms) | GPR × Leverage (DK p / Clust p) | GPR × Cash (DK p / Clust p) | Within R² |
|---|---|---:|---:|---:|---:|
| **M4 (ROIC)** | Full Sample | 564 (16) | -0.788 (0.015 / 0.004) | +3.820 (0.165 / 0.244) | 0.126 |
| **M4 (ROIC)** | Excl. Ford (Sparse 25.6% Debt Tag) | 556 (15) | -0.746 (0.032 / 0.013) | +3.973 (0.146 / 0.228) | 0.133 |
| **M4 (ROIC)** | High-Coverage Balanced (14 Firms) | 519 (14) | -0.736 (0.038 / 0.018) | +4.308 (0.112 / 0.211) | 0.130 |
| **M3 (EBITDA)** | Full Sample | 565 (16) | -0.098 (0.709 / 0.409) | -1.003 (0.560 / 0.573) | 0.065 |
| **M3 (EBITDA)** | Excl. Ford (Sparse 25.6% Debt Tag) | 557 (15) | -0.090 (0.721 / 0.463) | -0.950 (0.578 / 0.595) | 0.069 |
| **M3 (EBITDA)** | High-Coverage Balanced (14 Firms) | 520 (14) | -0.066 (0.801 / 0.587) | -0.724 (0.677 / 0.708) | 0.072 |