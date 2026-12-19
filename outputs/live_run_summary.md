# GeoFin Resilience Engine v3.2 — Run Summary (LIVE EMPIRICAL RUN (2016–2026))

- **Panel Observations:** 686 firm-quarters across 16 companies (Strict 4Q TTM)
- **Event Study Rows:** 2496 firm-event-day observations (with BH FDR & Bonferroni corrections)
- **Charts Generated:** 5 files in `visuals/`

## Panel Model Diagnostics
- **M1_Baseline_EBITDA** (`ebitda_margin`): N=678, Firms=16, Within R²=0.063, SE=Driscoll-Kraay (Bartlett), Fallback=False
- **M2_Threats_vs_Acts** (`ebitda_margin`): N=678, Firms=16, Within R²=0.087, SE=Driscoll-Kraay (Bartlett), Fallback=False
- **M3_BalanceSheet_Shield** (`ebitda_margin`): N=565, Firms=16, Within R²=0.056, SE=Driscoll-Kraay (Bartlett), Fallback=False
- **M4_ROIC_Shield** (`roic`): N=560, Firms=16, Within R²=0.159, SE=Driscoll-Kraay (Bartlett), Fallback=False
- **M4_ROIC_TwoWay_FE** (`roic`): N=560, Firms=16, Within R²=0.135, SE=Driscoll-Kraay (Bartlett) [Two-Way FE], Fallback=False
- **M5_US_Governance_NLP** (`roic`): N=231, Firms=8, Within R²=0.244, SE=Driscoll-Kraay (Bartlett), Fallback=False