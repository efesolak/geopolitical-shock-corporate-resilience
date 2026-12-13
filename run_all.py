"""
GeoFin Resilience Engine (v2.0) — Master Pipeline Orchestrator
Usage:
    python run_all.py --live   # Fetch real 2016–2026 GPR, FRED, BIST & SEC EDGAR data and run full analysis
    python run_all.py --demo   # Run offline end-to-end verification using watermarked synthetic data
"""

from __future__ import annotations

import argparse
import logging

import config
from src.financial_metrics import compute_resilience_metrics
from src.event_study import run_event_study
from src.panel_econometrics import run_panel_regressions
from src.visualizations import generate_all_charts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("GeoFin")


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoFin Resilience Engine v2.0 Pipeline")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Fetch real live 2016-2026 market, macro, BIST & SEC data")
    mode.add_argument("--demo", action="store_true", help="Run offline test pipeline with synthetic preview data")
    args = parser.parse_args()

    for d in (config.DATA_RAW, config.DATA_PROCESSED, config.VISUALS_DIR, config.OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if args.live:
        logger.info("=== STARTING LIVE PIPELINE (2016–2026 REAL DATA) ===")
        from src.fetch_macro_gpr import build_macro_quarterly
        from src.fetch_financials import fetch_daily_prices, build_financial_panel

        macro_q = build_macro_quarterly()
        prices = fetch_daily_prices()
        raw_panel = build_financial_panel(macro_q)
        chart_dir = config.VISUALS_DIR
        is_demo = False
    else:
        logger.warning("=== STARTING OFFLINE DEMO SELF-TEST (SYNTHETIC DATA) ===")
        from src.demo_data_generator import generate_demo_datasets

        macro_q, prices, raw_panel = generate_demo_datasets()
        chart_dir = config.BASE_DIR / "visuals_demo_preview"
        is_demo = True

    logger.info("[Step 1/4] Computing corporate financial resilience metrics...")
    panel = compute_resilience_metrics(raw_panel)

    logger.info("[Step 2/4] Running MacKinlay (1997) Holiday-Aligned Event Study across 6 shocks...")
    event_panel, event_summary = run_event_study(prices)

    logger.info("[Step 3/4] Estimating Fixed Effects Panel Econometric Models (M1–M5 + Sector Models)...")
    reg_results = run_panel_regressions(panel)

    logger.info("[Step 4/4] Exporting 300-DPI editorial visualizations to %s ...", chart_dir)
    saved_charts = generate_all_charts(macro_q, panel, event_panel, reg_results, out_dir=chart_dir, is_demo=is_demo)

    mode_tag = "LIVE EMPIRICAL RUN (2016–2026)" if not is_demo else "SYNTHETIC DEMO TEST RUN (DO NOT PUBLISH)"
    summary_lines = [
        f"# GeoFin Resilience Engine v2.0 — Run Summary ({mode_tag})",
        "",
        f"- **Panel Observations:** {len(panel)} firm-quarters across {panel['ticker'].nunique()} companies",
        f"- **Event Study Rows:** {len(event_panel)} firm-event-day observations",
        f"- **Charts Generated:** {len(saved_charts)} files in `{chart_dir.name}/`",
        "",
        "## Panel Model Diagnostics",
    ]
    for mk, m in reg_results.items():
        summary_lines.append(f"- **{mk}** (`{m['dep_var']}`): N={m['n_obs']}, Firms={m['n_firms']}, Within R²={m['r2_within']:.3f}, SE={m['cov_type']}")

    summary_path = config.OUTPUTS_DIR / ("live_run_summary.md" if not is_demo else "demo_test_summary.md")
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    logger.info("=== PIPELINE COMPLETED SUCCESSFULLY ===")
    logger.info("Regression table -> %s", config.OUTPUTS_DIR / "regression_results.md")
    logger.info("Model coefficients -> %s", config.OUTPUTS_DIR / "model_coefficients.json")
    logger.info("Charts -> %s", chart_dir)


if __name__ == "__main__":
    main()
