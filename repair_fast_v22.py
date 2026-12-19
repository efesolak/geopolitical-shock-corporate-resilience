"""
GeoFin Resilience Engine v2.2 — Fast ~45-Second Live Data Upgrade
Reuses already-downloaded macro data (re-capped to MAX_COMPLETED_QUARTER = 2026Q3),
daily prices, and SEC 10-K NLP scores, while re-fetching SEC & BIST financials with
the fixed 52/53-week fiscal calendar alignment (recovering Nucor's full quarterly history
and eliminating the phantom 2026Q4 shift).
"""

from __future__ import annotations

import logging
import numpy as np

import config
from src.io_utils import load_df, save_df
from src.fetch_financials import build_financial_panel
from src.financial_metrics import compute_resilience_metrics, build_data_quality_audit
from src.event_study import run_event_study
from src.panel_econometrics import run_panel_regressions
from src.visualizations import generate_all_charts
from run_all import write_run_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("GeoFin-v2.2")


def _restandardize_macro_cutoff(macro_q):
    cutoff = getattr(config, "MAX_COMPLETED_QUARTER", "2026Q3")
    out = macro_q[macro_q["quarter"].astype(str) <= cutoff].sort_values("quarter").reset_index(drop=True).copy()
    for col in ["gpr", "gprt", "gpra", "gprc_tur"]:
        if col in out.columns:
            std = out[col].std()
            out[f"{col}_z"] = (out[col] - out[col].mean()) / (std if std and std > 0 else 1.0)
            out[f"d_{col}"] = out[col].diff()
    if "brent_usd" in out.columns:
        out["brent_qoq_pct"] = out["brent_usd"].pct_change() * 100.0
        out["ln_brent"] = np.log(out["brent_usd"].clip(lower=1.0))
    save_df(out, config.DATA_PROCESSED, "macro_quarterly", index=False)
    return out


def main() -> None:
    logger.info("=== FAST v2.2 UPGRADE: FISCAL CALENDAR FIX + COMPLETED QUARTER CUTOFF (%s) ===", config.MAX_COMPLETED_QUARTER)
    macro_q = _restandardize_macro_cutoff(load_df(config.DATA_PROCESSED, "macro_quarterly"))
    prices = load_df(config.DATA_PROCESSED, "prices_daily", index_col=0, parse_dates=True)

    raw_panel = build_financial_panel(macro_q, reuse_cached_nlp=True)

    logger.info("[Step 1/4] Re-computing resilience metrics (strict 4Q TTM, <= %s)...", config.MAX_COMPLETED_QUARTER)
    panel = compute_resilience_metrics(raw_panel, save=True)
    coverage, quality = build_data_quality_audit(panel, save=True)
    print("\n=== 16-COMPANY DATA QUALITY & COVERAGE AUDIT (v2.2) ===")
    print(quality[["market", "ticker", "quarters", "min_quarter", "max_quarter", "debt_coverage_pct", "high_coverage_flag", "quality_notes"]].to_string(index=False))
    print("=======================================================\n")

    logger.info("[Step 2/4] Re-running Holiday-Aligned Event Study + Multiple-Testing Corrections...")
    event_panel, _ = run_event_study(prices, save=True)

    logger.info("[Step 3/4] Re-estimating M1–M5 Panel Fixed Effects, Covariance & Subsample Robustness...")
    reg_results = run_panel_regressions(panel, save=True)

    logger.info("[Step 4/4] Re-generating all 5 300-DPI charts in visuals/ ...")
    saved_charts = generate_all_charts(macro_q, panel, event_panel, reg_results, out_dir=config.VISUALS_DIR, is_demo=False)
    write_run_summary(panel, event_panel, reg_results, saved_charts, config.VISUALS_DIR, is_demo=False)

    logger.info("=== v2.2 UPGRADE COMPLETED SUCCESSFULLY! ===")


if __name__ == "__main__":
    main()
