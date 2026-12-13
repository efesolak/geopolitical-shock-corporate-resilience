"""
GeoFin Resilience Engine v2.1 — Fast ~60-Second Live Data Upgrade
Reuses already-downloaded macro data, daily prices, and SEC 10-K NLP scores,
then recomputes strict 4Q TTM metrics, event study with BH/Bonferroni, M1-M5 regressions,
data quality audits, live_run_summary.md, and all 5 300-DPI charts.
"""

from __future__ import annotations

import logging

import config
from src.io_utils import load_df
from src.fetch_financials import build_financial_panel
from src.financial_metrics import compute_resilience_metrics, build_data_quality_audit
from src.event_study import run_event_study
from src.panel_econometrics import run_panel_regressions
from src.visualizations import generate_all_charts
from run_all import write_run_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("GeoFin-v2.1")


def main() -> None:
    logger.info("=== FAST v2.1 UPGRADE: REUSING MACRO, PRICES & 10-K NLP CACHE ===")
    macro_q = load_df(config.DATA_PROCESSED, "macro_quarterly")
    prices = load_df(config.DATA_PROCESSED, "prices_daily", index_col=0, parse_dates=True)

    raw_panel = build_financial_panel(macro_q, reuse_cached_nlp=True)

    logger.info("[Step 1/4] Re-computing resilience metrics (strict 4Q TTM) for all 16 firms...")
    panel = compute_resilience_metrics(raw_panel, save=True)
    coverage, _ = build_data_quality_audit(panel, save=True)
    print("\n=== 16-COMPANY DATA COVERAGE AUDIT ===")
    print(coverage.to_string(index=False))
    print("======================================\n")

    logger.info("[Step 2/4] Re-running Holiday-Aligned Event Study + Multiple-Testing Corrections...")
    event_panel, _ = run_event_study(prices, save=True)

    logger.info("[Step 3/4] Re-estimating M1–M5 Panel Fixed Effects & Robustness Diagnostics...")
    reg_results = run_panel_regressions(panel, save=True)

    logger.info("[Step 4/4] Re-generating all 5 300-DPI charts in visuals/ ...")
    saved_charts = generate_all_charts(macro_q, panel, event_panel, reg_results, out_dir=config.VISUALS_DIR, is_demo=False)
    write_run_summary(panel, event_panel, reg_results, saved_charts, config.VISUALS_DIR, is_demo=False)

    logger.info("=== v2.1 UPGRADE COMPLETED SUCCESSFULLY! ===")


if __name__ == "__main__":
    main()
