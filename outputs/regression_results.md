# Panel Fixed Effects Econometric Results (v2.2 — Strict 4Q TTM, Completed Quarters <= 2026Q3)

*Estimation Method: Firm Fixed Effects | Standard Errors: Driscoll–Kraay (Bartlett kernel, bw = floor(T^(1/3)))*
*Empirical GPR Projection: `gpr_z = 0.6249*gprt_z + 0.4616*gpra_z` (R² = 0.9956)*
*Significance levels: *** p<0.01, ** p<0.05, * p<0.10*

| Variable | (1) Baseline EBITDA | (2) Threats vs Acts | (3) Balance Sheet Shield | (4) ROIC Shield | (5) US 10-K Gov NLP |
|---|---:|---:|---:|---:|---:|
| **Global GPR (Z-Score)** | +0.709 (0.441) | — | — | — | — |
| **GPR Threats — GPRT (Z-Score)** | — | +1.550*** (0.432) | +0.590 (0.873) | +0.787 (1.271) | +0.546 (1.330) |
| **GPR Acts — GPRA (Z-Score)** | — | -0.409 (0.633) | +0.840 (0.911) | +1.857 (1.586) | +0.701 (1.311) |
| **Turkey GPR × BIST Firm** | — | -1.851** (0.721) | — | — | — |
| **Net Debt / EBITDA (t-1)** | — | — | +0.052 (0.216) | -0.669** (0.321) | -0.251 (0.250) |
| **Cash Ratio (t-1)** | — | — | +0.548 (2.874) | +9.419** (4.435) | -22.347*** (7.311) |
| **GPR × Net Debt/EBITDA (t-1)** | — | — | -0.036 (0.266) | -0.698** (0.324) | — |
| **GPR × Cash Ratio (t-1)** | — | — | +0.162 (2.039) | +5.947* (3.067) | — |
| **GPR × FX/Export Revenue Share** | — | — | -1.761 (1.695) | — | — |
| **GPR × 10-K Risk-Governance NLP (US)** | — | — | — | — | +0.141 (0.406) |
| **Brent Oil QoQ Surge (+10%)** | +0.068 (0.193) | -0.112 (0.208) | +0.256 (0.405) | -0.769 (0.812) | -0.550 (0.790) |
| **VIX Volatility (Z-Score)** | -1.510*** (0.496) | -1.865*** (0.580) | — | — | — |
| **TMS 29 Inflation Acct. Control** | -7.811*** (1.624) | -7.655*** (1.688) | -7.862*** (1.872) | -29.793*** (4.917) | — |
| **Firm Fixed Effects** | Yes | Yes | Yes | Yes | Yes |
| **Covariance Estimator** | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) |
| **Observations (Firm-Quarters)** | 678 | 678 | 591 | 590 | 246 |
| **Firms** | 16 | 16 | 16 | 16 | 8 |
| **Within R²** | 0.072 | 0.094 | 0.066 | 0.127 | 0.151 |

## Covariance Sensitivity Check — Model 4 (ROIC Shield) & Model 5 (Experimental US Governance)

| Model & Regressor | Coefficient | Driscoll–Kraay SE (p-val) | Firm-Clustered SE (p-val) |
|---|---:|---:|---:|
| **M4: Net Debt / EBITDA (t-1)** | -0.669 | 0.321 (p=0.038**) | 0.481 (p=0.164) |
| **M4: Cash Ratio (t-1)** | +9.419 | 4.435 (p=0.034**) | 12.077 (p=0.435) |
| **M4: GPR × Net Debt/EBITDA (t-1)** | -0.698 | 0.324 (p=0.031**) | 0.318 (p=0.028**) |
| **M4: GPR × Cash Ratio (t-1)** | +5.947 | 3.067 (p=0.053*) | 3.829 (p=0.120) |
| **M4: Brent Oil QoQ Surge (+10%)** | -0.769 | 0.812 (p=0.344) | 0.811 (p=0.343) |
| **M4: TMS 29 Inflation Acct. Control** | -29.793 | 4.917 (p=0.000***) | 8.275 (p=0.000***) |
| **M5 (Experimental): GPR × 10-K Governance** | +0.141 | 0.406 (p=0.729) | 0.917 (p=0.878) |

## Subsample Robustness Checks — Sample Coverage Sensitivity (M4 ROIC & M3 EBITDA)

| Specification | Sample | N (Firms) | GPR × Leverage (DK p / Clust p) | GPR × Cash (DK p / Clust p) | Within R² |
|---|---|---:|---:|---:|---:|
| **M4 (ROIC)** | Full Sample | 590 (16) | -0.698 (0.031 / 0.028) | +5.947 (0.053 / 0.120) | 0.127 |
| **M4 (ROIC)** | Excl. Ford (Sparse 7% Debt Tag) | 582 (15) | -0.671 (0.039 / 0.035) | +6.032 (0.049 / 0.119) | 0.129 |
| **M4 (ROIC)** | High-Coverage Balanced (14 Firms) | 545 (14) | -0.663 (0.045 / 0.040) | +6.331 (0.039 / 0.114) | 0.127 |
| **M3 (EBITDA)** | Full Sample | 591 (16) | -0.036 (0.892 / 0.864) | +0.162 (0.937 / 0.930) | 0.066 |
| **M3 (EBITDA)** | Excl. Ford (Sparse 7% Debt Tag) | 583 (15) | -0.037 (0.889 / 0.864) | +0.148 (0.942 / 0.937) | 0.066 |
| **M3 (EBITDA)** | High-Coverage Balanced (14 Firms) | 546 (14) | -0.020 (0.941 / 0.928) | +0.348 (0.865 / 0.860) | 0.067 |