"""
MacKinlay (1997) Market Model Event Study Engine (v3.3 — Holiday-Aligned, Multiple Testing & n=6 Portfolio Clustering)
Measures short-horizon abnormal market pricing [-5, +20 trading days] across 6 verified
geopolitical & geo-economic shocks (2018–2026) for 8 BIST vs. 8 US/Global peers.

v2.1 Upgrades:
  - Pre-shock anticipation window CAR[-5, -1] to test market front-running / leakage.
  - Multiple-testing corrections across sector-market and event-level tests:
    Benjamini–Hochberg False Discovery Rate (FDR q-values) and Bonferroni-adjusted p-values.
  - Per-event summary export (`outputs/event_study_by_event_summary.csv`).
  - Optional `save=False` mode so unit tests never mutate live empirical outputs.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from scipy import stats

import config
from src.io_utils import save_df

logger = logging.getLogger(__name__)


def benjamini_hochberg(pvals: pd.Series) -> pd.Series:
    """Compute Benjamini–Hochberg FDR-adjusted q-values, preserving NaNs."""
    arr = pvals.to_numpy(dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    valid_mask = np.isfinite(arr)
    m = int(valid_mask.sum())
    if m == 0:
        return pd.Series(out, index=pvals.index)

    valid_p = arr[valid_mask]
    order = np.argsort(valid_p)
    ranked_p = valid_p[order]
    ranks = np.arange(1, m + 1, dtype=float)
    raw_q = ranked_p * (m / ranks)
    # Enforce monotonicity from largest to smallest rank
    adj_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_q = np.clip(adj_q, 0.0, 1.0)

    restored = np.empty(m, dtype=float)
    restored[order] = adj_q
    out[valid_mask] = restored
    return pd.Series(out, index=pvals.index)


def bonferroni_adjust(pvals: pd.Series) -> pd.Series:
    """Compute Bonferroni family-wise error adjusted p-values, preserving NaNs."""
    arr = pvals.to_numpy(dtype=float)
    valid_mask = np.isfinite(arr)
    m = int(valid_mask.sum())
    if m == 0:
        return pd.Series(np.full_like(arr, np.nan), index=pvals.index)
    out = np.where(valid_mask, np.clip(arr * m, 0.0, 1.0), np.nan)
    return pd.Series(out, index=pvals.index)




def compute_event_portfolio_robustness(firm_ev_df: pd.DataFrame) -> pd.DataFrame:
    """
    Kolari & Pynnönen (2010) event-date cross-sectional clustering check:
    Collapses same-day sector-market firms into equal-weighted portfolios (n=6 independent events)
    and tests H0: Mean Portfolio CAR = 0 across all three windows.
    """
    if firm_ev_df is None or firm_ev_df.empty:
        return pd.DataFrame()
    port = firm_ev_df.groupby(["event_id", "sector", "market"], as_index=False)[["car_m5_m1", "car_m1_p5", "car_0_p20"]].mean()
    rows = []
    for (sec, mkt), grp in port.groupby(["sector", "market"]):
        row: dict = {"sector": sec, "market": mkt, "n_events": int(len(grp))}
        for col, tag in (("car_m5_m1", "m5_m1"), ("car_m1_p5", "m1_p5"), ("car_0_p20", "0_p20")):
            vals = grp[col].dropna()
            if len(vals) >= 2:
                t_s, p_v = stats.ttest_1samp(vals, 0.0)
                row[f"port_car_{tag}"] = round(float(vals.mean()), 2)
                row[f"port_t_{tag}"] = round(float(t_s), 2)
                row[f"port_p_{tag}"] = round(float(p_v), 4)
            else:
                row[f"port_car_{tag}"] = np.nan
                row[f"port_t_{tag}"] = np.nan
                row[f"port_p_{tag}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["market", "sector"]).reset_index(drop=True)


def run_event_study(
    prices: pd.DataFrame,
    est_window: tuple[int, int] = (-150, -30),
    event_window: tuple[int, int] = (-5, 20),
    save: bool = True,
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
            "car_m5_m1": _window_car(grp, -5, -1),
            "car_m1_p5": _window_car(grp, -1, 5),
            "car_0_p10": _window_car(grp, 0, 10),
            "car_0_p20": _window_car(grp, 0, 20),
        })
    firm_ev_df = pd.DataFrame(firm_ev)

    def _summarize_group(df_in: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        out_rows = []
        for keys, grp in df_in.groupby(group_cols):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(group_cols, keys))
            row["n_firm_events"] = int(len(grp))
            for win in ("car_m5_m1", "car_m1_p5", "car_0_p20"):
                vals = grp[win].dropna()
                t_val, p_val = stats.ttest_1samp(vals, 0.0) if len(vals) > 2 else (np.nan, np.nan)
                suffix = win.replace("car_", "")
                row[f"mean_car_{suffix}"] = float(vals.mean()) if len(vals) else np.nan
                row[f"tstat_{suffix}"] = float(t_val) if np.isfinite(t_val) else np.nan
                row[f"pval_{suffix}"] = float(p_val) if np.isfinite(p_val) else np.nan
            out_rows.append(row)
        out_df = pd.DataFrame(out_rows)
        for suffix in ("m5_m1", "m1_p5", "0_p20"):
            pcol = f"pval_{suffix}"
            if pcol in out_df.columns:
                out_df[f"qval_bh_{suffix}"] = benjamini_hochberg(out_df[pcol])
                out_df[f"pval_bonf_{suffix}"] = bonferroni_adjust(out_df[pcol])
        return out_df

    event_summary = _summarize_group(firm_ev_df, ["sector", "market"])
    by_event_summary = _summarize_group(firm_ev_df, ["event_id", "event_label", "sector"])

    if save:
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        save_df(event_panel, config.DATA_PROCESSED, "event_study_panel", index=False)
        firm_ev_df.to_csv(config.OUTPUTS_DIR / "event_study_firm_cars.csv", index=False)
        event_summary.to_csv(config.OUTPUTS_DIR / "event_study_sector_summary.csv", index=False)
        by_event_summary.to_csv(config.OUTPUTS_DIR / "event_study_by_event_summary.csv", index=False)
        port_rob = compute_event_portfolio_robustness(firm_ev_df)
        port_rob.to_csv(config.OUTPUTS_DIR / "event_study_portfolio_robustness.csv", index=False)
        logger.info("Saved event study results + BH/Bonferroni + n=6 portfolio summaries (%d rows)", len(event_panel))

    return event_panel, event_summary
