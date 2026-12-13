# Panel Fixed Effects Econometric Results (v2.1 — Strict 4Q TTM)

*Estimation Method: Firm Fixed Effects | Standard Errors: Driscoll–Kraay (Bartlett kernel, bw = floor(T^(1/3)))*
*Significance levels: *** p<0.01, ** p<0.05, * p<0.10*

| Variable | (1) Baseline EBITDA | (2) Threats vs Acts | (3) Balance Sheet Shield | (4) ROIC Shield | (5) US 10-K Gov NLP |
|---|---:|---:|---:|---:|---:|
| **Global GPR (Z-Score)** | +0.680 (0.443) | — | — | — | — |
| **GPR Threats — GPRT (Z-Score)** | — | +1.457*** (0.453) | +0.324 (0.836) | -0.214 (1.450) | +0.415 (1.224) |
| **GPR Acts — GPRA (Z-Score)** | — | -0.327 (0.648) | +1.053 (0.989) | +2.500 (1.744) | -0.194 (1.052) |
| **Turkey GPR × BIST Firm** | — | -1.847** (0.730) | — | — | — |
| **Net Debt / EBITDA (t-1)** | — | — | +0.047 (0.233) | -0.821** (0.378) | -0.565 (0.363) |
| **Cash Ratio (t-1)** | — | — | +1.087 (3.006) | +12.017** (5.272) | -30.269*** (7.616) |
| **GPR × Net Debt/EBITDA (t-1)** | — | — | -0.032 (0.265) | -0.665* (0.346) | — |
| **GPR × Cash Ratio (t-1)** | — | — | +0.256 (2.211) | +7.535** (3.638) | — |
| **GPR × FX/Export Revenue Share** | — | — | -1.599 (1.717) | — | — |
| **GPR × 10-K Risk-Governance NLP (US)** | — | — | — | — | +0.414 (0.341) |
| **Brent Oil QoQ Surge (+10%)** | +0.017 (0.195) | -0.154 (0.215) | +0.213 (0.410) | -0.843 (0.776) | -0.643 (0.741) |
| **VIX Volatility (Z-Score)** | -1.570*** (0.502) | -1.898*** (0.593) | — | — | — |
| **TMS 29 Inflation Acct. Control** | -7.821*** (1.659) | -7.744*** (1.755) | -8.111*** (1.931) | -30.689*** (5.130) | — |
| **Firm Fixed Effects** | Yes | Yes | Yes | Yes | Yes |
| **Covariance Estimator** | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) | Driscoll-Kraay (Bartlett) |
| **Observations (Firm-Quarters)** | 669 | 669 | 569 | 568 | 224 |
| **Firms** | 16 | 16 | 16 | 16 | 8 |
| **Within R²** | 0.073 | 0.095 | 0.066 | 0.131 | 0.213 |

## Covariance Sensitivity Check — Model 4 (ROIC Shield)

| Key Regressor | Coefficient | Driscoll–Kraay SE (p-val) | Firm-Clustered SE (p-val) |
|---|---:|---:|---:|
| **Net Debt / EBITDA (t-1)** | -0.821 | 0.378 (p=0.030**) | 0.496 (p=0.098*) |
| **Cash Ratio (t-1)** | +12.017 | 5.272 (p=0.023**) | 13.506 (p=0.374) |
| **GPR × Net Debt/EBITDA (t-1)** | -0.665 | 0.346 (p=0.055*) | 0.346 (p=0.055*) |
| **GPR × Cash Ratio (t-1)** | +7.535 | 3.638 (p=0.039**) | 4.358 (p=0.084*) |
| **Brent Oil QoQ Surge (+10%)** | -0.843 | 0.776 (p=0.278) | 0.833 (p=0.312) |
| **TMS 29 Inflation Acct. Control** | -30.689 | 5.130 (p=0.000***) | 8.523 (p=0.000***) |