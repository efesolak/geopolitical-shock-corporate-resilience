"""
GeoFin Resilience Engine v2.1 — Fast ~60-Second Live Data Upgrade
Reuses already-downloaded macro data, daily prices, and 15-minute SEC 10-K NLP scores!
"""

from __future__ import annotations

import logging
import pandas as pd

import config
from src.io_utils import load_df
from src.fetch_financials import build_financial_panel
from src.financial_metrics import compute_resilience_metrics
from src.event_study import run_event_study
from src.panel_econometrics import run_panel_regressions
from src.visualizations import generate_all_charts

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

    logger.info("[Step 1/4] Re-computing resilience metrics for all 16 firms...")
    panel = compute_resilience_metrics(raw_panel)

    audit = panel.groupby(["market", "sector", "ticker"], as_index=False).agg(
        total_quarters=("quarter", "count"),
        valid_ebitda=("ebitda_margin", lambda s: int(s.notna().sum())),
        valid_roic=("roic", lambda s: int(s.notna().sum())),
        avg_ebitda_pct=("ebitda_margin", "mean"),
        avg_lev=("net_debt_to_ebitda", "mean"),
    ).round(2)
    audit.to_csv(config.OUTPUTS_DIR / "company_coverage_audit.csv", index=False)
    print("\n=== 16-COMPANY DATA COVERAGE AUDIT ===")
    print(audit.to_string(index=False))
    print("======================================\n")

    logger.info("[Step 2/4] Re-running Holiday-Aligned Event Study...")
    event_panel, _ = run_event_study(prices)

    logger.info("[Step 3/4] Re-estimating M1–M5 Panel Fixed Effects & Sector Models...")
    reg_results = run_panel_regressions(panel)

    logger.info("[Step 4/4] Re-generating all 5 300-DPI charts in visuals/ ...")
    generate_all_charts(macro_q, panel, event_panel, reg_results, out_dir=config.VISUALS_DIR, is_demo=False)

    logger.info("=== v2.1 UPGRADE COMPLETED SUCCESSFULLY! ===")
    logger.info("Check outputs/company_coverage_audit.csv and outputs/regression_results.md")


if __name__ == "__main__":
    main()
