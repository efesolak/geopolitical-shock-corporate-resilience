"""
GeoFin Resilience Engine (v3.2) — Master Pipeline Orchestrator
Usage:
    python run_all.py --live       # Fetch fresh 2016–2026 GPR, FRED, BIST & SEC EDGAR data and run full analysis
    python run_all.py --recompute  # Re-run metrics, event study, econometrics & charts on cached live data (~5s)
    python run_all.py --demo       # Run offline end-to-end verification using watermarked synthetic data
"""

from __future__ import annotations

import argparse
import logging

import config
from src.io_utils import load_df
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


def write_run_summary(panel, event_panel, reg_results, saved_charts, chart_dir, is_demo: bool) -> None:
    mode_tag = "LIVE EMPIRICAL RUN (2016–2026)" if not is_demo else "SYNTHETIC DEMO TEST RUN (DO NOT PUBLISH)"
    summary_lines = [
        f"# GeoFin Resilience Engine v3.2 — Run Summary ({mode_tag})",
        "",
        f"- **Panel Observations:** {len(panel)} firm-quarters across {panel['ticker'].nunique()} companies (Strict 4Q TTM)",
        f"- **Event Study Rows:** {len(event_panel)} firm-event-day observations (with BH FDR & Bonferroni corrections)",
        f"- **Charts Generated:** {len(saved_charts)} files in `{chart_dir.name}/`",
        "",
        "## Panel Model Diagnostics",
    ]
    for mk, m in reg_results.items():
        if not isinstance(m, dict) or "dep_var" not in m:
            continue
        summary_lines.append(
            f"- **{mk}** (`{m['dep_var']}`): N={m['n_obs']}, Firms={m['n_firms']}, "
            f"Within R²={m['r2_within']:.3f}, SE={m['cov_type']}, Fallback={m['fallback_triggered']}"
        )

    summary_path = config.OUTPUTS_DIR / ("live_run_summary.md" if not is_demo else "demo_test_summary.md")
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoFin Resilience Engine v3.2 Pipeline")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Fetch real live 2016-2026 market, macro, BIST & SEC data")
    mode.add_argument("--recompute", action="store_true", help="Re-run v3.2 metrics, econometrics, event study & charts on cached live data")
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
    elif args.recompute:
        logger.info("=== STARTING v3.2 RECOMPUTE ON CACHED LIVE DATA ===")
        macro_q = load_df(config.DATA_PROCESSED, "macro_quarterly")
        prices = load_df(config.DATA_PROCESSED, "prices_daily", index_col=0, parse_dates=True)
        raw_panel = load_df(config.DATA_PROCESSED, "raw_financial_panel")
        chart_dir = config.VISUALS_DIR
        is_demo = False
    else:
        logger.warning("=== STARTING OFFLINE DEMO SELF-TEST (SYNTHETIC DATA) ===")
        from src.demo_data_generator import generate_demo_datasets

        macro_q, prices, raw_panel = generate_demo_datasets()
        chart_dir = config.BASE_DIR / "visuals_demo_preview"
        is_demo = True

    logger.info("[Step 1/4] Computing corporate financial resilience metrics (strict 4Q TTM)...")
    panel = compute_resilience_metrics(raw_panel, save=(not is_demo))

    logger.info("[Step 2/4] Running MacKinlay (1997) Holiday-Aligned Event Study + Multiple Testing...")
    event_panel, _ = run_event_study(prices, save=(not is_demo))
    if not is_demo and (config.OUTPUTS_DIR / 'event_study_firm_cars.csv').exists():
        from app.analytics_engine import compute_event_portfolio_robustness
        import pandas as _pd
        _ep_rob = compute_event_portfolio_robustness(_pd.read_csv(config.OUTPUTS_DIR / 'event_study_firm_cars.csv'))
        _ep_rob.to_csv(config.OUTPUTS_DIR / 'event_study_portfolio_robustness.csv', index=False)

    logger.info("[Step 3/4] Estimating Fixed Effects Panel Econometric Models (M1–M5 + Robustness)...")
    reg_results = run_panel_regressions(panel, save=(not is_demo))

    logger.info("[Step 4/4] Exporting 300-DPI editorial visualizations to %s ...", chart_dir)
    saved_charts = generate_all_charts(macro_q, panel, event_panel, reg_results, out_dir=chart_dir, is_demo=is_demo)

    write_run_summary(panel, event_panel, reg_results, saved_charts, chart_dir, is_demo=is_demo)

    logger.info("=== PIPELINE COMPLETED SUCCESSFULLY ===")
    logger.info("Regression table -> %s", config.OUTPUTS_DIR / "regression_results.md")
    logger.info("Model coefficients -> %s", config.OUTPUTS_DIR / "model_coefficients.json")
    logger.info("Charts -> %s", chart_dir)


if __name__ == "__main__":
    main()
