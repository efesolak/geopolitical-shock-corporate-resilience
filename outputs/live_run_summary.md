# GeoFin Resilience Engine v2.1 — Run Summary (LIVE EMPIRICAL RUN (2016–2026))

- **Panel Observations:** 679 firm-quarters across 16 companies (Strict 4Q TTM)
- **Event Study Rows:** 2496 firm-event-day observations (with BH FDR & Bonferroni corrections)
- **Charts Generated:** 5 files in `visuals/`

## Panel Model Diagnostics
- **M1_Baseline_EBITDA** (`ebitda_margin`): N=669, Firms=16, Within R²=0.073, SE=Driscoll-Kraay (Bartlett), Fallback=False
- **M2_Threats_vs_Acts** (`ebitda_margin`): N=669, Firms=16, Within R²=0.095, SE=Driscoll-Kraay (Bartlett), Fallback=False
- **M3_BalanceSheet_Shield** (`ebitda_margin`): N=569, Firms=16, Within R²=0.066, SE=Driscoll-Kraay (Bartlett), Fallback=False
- **M4_ROIC_Shield** (`roic`): N=568, Firms=16, Within R²=0.131, SE=Driscoll-Kraay (Bartlett), Fallback=False
- **M5_US_Governance_NLP** (`roic`): N=224, Firms=8, Within R²=0.213, SE=Driscoll-Kraay (Bartlett), Fallback=False