"""
MacKinlay (1997) Market Model Event Study Engine (v2.0 Holiday-Aligned)
Measures short-horizon abnormal market pricing [-5, +20 trading days] across 6 verified
geopolitical & geo-economic shocks (2018–2026) for 8 BIST vs. 8 US/Global peers.

Key v2.0 Fix:
  BIST (Istanbul) and NYSE/NASDAQ (US) have different national holiday calendars.
  Each stock is paired and aligned ONLY against its own local market benchmark trading days
  BEFORE computing log returns, eliminating artificial post-holiday return drops.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from scipy import stats

import config
from src.io_utils import save_df

logger = logging.getLogger(__name__)


def run_event_study(
    prices: pd.DataFrame,
    est_window: tuple[int, int] = (-150, -30),
    event_window: tuple[int, int] = (-5, 20),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily AR and CAR for every company across all configured shock events."""
    prices = prices.sort_index()
    rows = []

    for comp in config.COMPANIES:
        tkr = comp["yf_ticker"]
        bench = comp["benchmark"]
        if tkr not in prices.columns or bench not in prices.columns:
            continue

        # Align strictly on joint valid trading days for THIS stock & its own market benchmark
        pair_prices = prices[[tkr, bench]].dropna()
        if len(pair_prices) < 80:
            continue
        pair_rets = np.log(pair_prices / pair_prices.shift(1)).dropna()
        pair_dates = pair_rets.index

        for ev in config.SHOCK_EVENTS:
            ev_date = pd.Timestamp(ev["date"])
            pos_arr = pair_dates.searchsorted(ev_date)
            if pos_arr >= len(pair_dates) - 5:
                continue
            t0_idx = int(pos_arr)

            est_start = max(0, t0_idx + est_window[0])
            est_end = max(0, t0_idx + est_window[1])
            win_start = max(0, t0_idx + event_window[0])
            win_end = min(len(pair_dates) - 1, t0_idx + event_window[1])

            est_df = pair_rets.iloc[est_start : est_end + 1]
            if len(est_df) < 35:
                continue

            # OLS Market Model: R_it = alpha_i + beta_i * R_mt + e_it
            x = est_df[bench].values
            y = est_df[tkr].values
            slope, intercept, _, _, _ = stats.linregress(x, y)
            resid_std = np.std(y - (intercept + slope * x), ddof=2)

            win_df = pair_rets.iloc[win_start : win_end + 1]
            rel_days = np.arange(win_start - t0_idx, win_end - t0_idx + 1)

            expected_r = intercept + slope * win_df[bench].values
            ar = win_df[tkr].values - expected_r
            car = np.cumsum(ar)

            for d_idx, r_day in enumerate(rel_days):
                rows.append({
                    "event_id": ev["event_id"],
                    "event_label": ev["label"],
                    "event_date": ev["date"],
                    "event_type": ev["type"],
                    "ticker": comp["ticker"],
                    "name": comp["name"],
                    "market": comp["market"],
                    "sector": comp["sector"],
                    "rel_day": int(r_day),
                    "alpha": float(intercept),
                    "beta": float(slope),
                    "est_sigma": float(resid_std),
                    "ar_pct": float(ar[d_idx] * 100.0),
                    "car_pct": float(car[d_idx] * 100.0),
                })

    event_panel = pd.DataFrame(rows)
    if event_panel.empty:
        return event_panel, pd.DataFrame()

    def _window_car(sub: pd.DataFrame, lo: int, hi: int) -> float:
        w = sub[(sub["rel_day"] >= lo) & (sub["rel_day"] <= hi)]
        return float(w["ar_pct"].sum()) if not w.empty else np.nan

    firm_ev = []
    for (ev_id, tkr), grp in event_panel.groupby(["event_id", "ticker"]):
        meta = grp.iloc[0]
        firm_ev.append({
            "event_id": ev_id,
            "event_label": meta["event_label"],
            "event_date": meta["event_date"],
            "ticker": tkr,
            "name": meta["name"],
            "market": meta["market"],
            "sector": meta["sector"],
            "car_m1_p5": _window_car(grp, -1, 5),
            "car_0_p10": _window_car(grp, 0, 10),
            "car_0_p20": _window_car(grp, 0, 20),
        })
    firm_ev_df = pd.DataFrame(firm_ev)

    summary_rows = []
    for (sector, market), grp in firm_ev_df.groupby(["sector", "market"]):
        vals_5 = grp["car_m1_p5"].dropna()
        vals_20 = grp["car_0_p20"].dropna()
        t5, p5 = stats.ttest_1samp(vals_5, 0.0) if len(vals_5) > 2 else (np.nan, np.nan)
        t20, p20 = stats.ttest_1samp(vals_20, 0.0) if len(vals_20) > 2 else (np.nan, np.nan)
        summary_rows.append({
            "sector": sector,
            "market": market,
            "n_firm_events": len(grp),
            "mean_car_m1_p5": float(vals_5.mean()),
            "tstat_m1_p5": float(t5) if np.isfinite(t5) else np.nan,
            "pval_m1_p5": float(p5) if np.isfinite(p5) else np.nan,
            "mean_car_0_p20": float(vals_20.mean()),
            "tstat_0_p20": float(t20) if np.isfinite(t20) else np.nan,
            "pval_0_p20": float(p20) if np.isfinite(p20) else np.nan,
        })
    event_summary = pd.DataFrame(summary_rows)

    save_df(event_panel, config.DATA_PROCESSED, "event_study_panel", index=False)
    firm_ev_df.to_csv(config.OUTPUTS_DIR / "event_study_firm_cars.csv", index=False)
    event_summary.to_csv(config.OUTPUTS_DIR / "event_study_sector_summary.csv", index=False)
    logger.info("Saved event study results (%d firm-event-day rows)", len(event_panel))
    return event_panel, event_summary
