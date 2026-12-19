"""
MacKinlay (1997) Market Model Event Study Engine (v4.0 — Verified Inference)
Measures short-horizon abnormal market pricing [-5, +20 trading days] across 6 verified
geopolitical & geo-economic shocks (2018–2026) for 8 BIST vs. 8 US/Global peers.

v4.0 Inference Upgrades:
  1. Properly distinguishes the Jaffe (1974) / Brown & Warner (1985) Equal-Weighted Event-Portfolio
     Time-Series t-test (`n=6` independent shock portfolios) from Kolari & Pynnönen (2010).
  2. Implements the authentic Kolari & Pynnönen (2010, Review of Financial Studies) ADJ-BMP
     cross-sectional correlation-adjusted standardized test statistic (t_KP) using actual pairwise
     estimation-window market-model residual correlations (r_bar) among firms sharing each event date.
  3. Retains Benjamini–Hochberg FDR (q-values) and Bonferroni adjustments across sector–market cells.
  4. Optional `save=False` mode so unit tests never mutate live empirical outputs.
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


def compute_kolari_pynnonen_adj_bmp(
    scars: np.ndarray,
    avg_cross_corr: float,
) -> tuple[float, float, float]:
    """
    Authentic Kolari & Pynnönen (2010, RFS) ADJ-BMP test statistic:
        t_BMP = mean(SCAR) / (std(SCAR, ddof=1) / sqrt(n))
        t_KP  = t_BMP * sqrt((1 - r_bar) / (1 + (n - 1) * r_bar))
    where r_bar is the average pairwise estimation-window residual correlation among concurrent firms.
    Returns (t_bmp, t_kp, p_kp_two_sided).
    """
    arr = np.asarray(scars, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return (np.nan, np.nan, np.nan)
    s_scar = float(np.std(arr, ddof=1))
    if s_scar <= 1e-12:
        return (np.nan, np.nan, np.nan)
    t_bmp = float(np.mean(arr) / (s_scar / np.sqrt(n)))
    r_bar = float(np.clip(avg_cross_corr if np.isfinite(avg_cross_corr) else 0.0, -0.95 / max(1, n - 1), 0.99))
    denom = 1.0 + (n - 1.0) * r_bar
    if denom <= 1e-9:
        return (t_bmp, np.nan, np.nan)
    adj_factor = float(np.sqrt(max(0.0, (1.0 - r_bar) / denom)))
    t_kp = t_bmp * adj_factor
    p_kp = float(2.0 * stats.t.sf(abs(t_kp), df=max(1, n - 1)))
    return (t_bmp, t_kp, p_kp)


def compute_event_portfolio_robustness(
    firm_ev_df: pd.DataFrame,
    cross_corr_map: dict[tuple[str, str], float] | None = None,
) -> pd.DataFrame:
    """
    Dual cross-sectional dependence robustness for Event Study:
      1. Jaffe (1974) / Brown & Warner (1985) Equal-Weighted Event-Portfolio Time-Series t-test (n=6 events).
      2. Authentic Kolari & Pynnönen (2010, RFS) ADJ-BMP correlation-adjusted standardized test (t_KP, p_KP)
         when standardized CARs (`scar_*`) and estimation-window residual correlations are available.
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

        # Authentic Kolari-Pynnönen (2010) ADJ-BMP on [-1, +5] standardized CARs
        sub_cell = firm_ev_df[(firm_ev_df["sector"] == sec) & (firm_ev_df["market"] == mkt)]
        r_bar = (cross_corr_map or {}).get((sec, mkt), np.nan)
        if "scar_m1_p5" in sub_cell.columns and sub_cell["scar_m1_p5"].notna().sum() >= 2:
            # Effective average cross-correlation across all firm-event pairs in the cell:
            # only pairs sharing the SAME event_id have contemporaneous correlation r_bar; distinct events have 0.
            n_fe = int(sub_cell["scar_m1_p5"].notna().sum())
            n_ev = int(sub_cell["event_id"].nunique())
            # Pairwise fraction of same-event pairs among total C(n_fe, 2) pairs
            if n_fe > 1 and n_ev > 0 and np.isfinite(r_bar):
                k_per_ev = n_fe / n_ev
                same_ev_pairs = n_ev * k_per_ev * max(0.0, k_per_ev - 1.0) / 2.0
                tot_pairs = n_fe * (n_fe - 1.0) / 2.0
                r_bar_eff = float(r_bar * (same_ev_pairs / tot_pairs)) if tot_pairs > 0 else 0.0
            else:
                r_bar_eff = 0.0
            t_bmp, t_kp, p_kp = compute_kolari_pynnonen_adj_bmp(sub_cell["scar_m1_p5"].to_numpy(), r_bar_eff)
            row["avg_same_day_corr"] = round(float(r_bar), 3) if np.isfinite(r_bar) else np.nan
            row["t_bmp_m1_p5"] = round(t_bmp, 3) if np.isfinite(t_bmp) else np.nan
            row["t_kp_m1_p5"] = round(t_kp, 3) if np.isfinite(t_kp) else np.nan
            row["p_kp_m1_p5"] = round(p_kp, 4) if np.isfinite(p_kp) else np.nan
        else:
            row["avg_same_day_corr"] = np.nan
            row["t_bmp_m1_p5"] = np.nan
            row["t_kp_m1_p5"] = np.nan
            row["p_kp_m1_p5"] = np.nan

        rows.append(row)
    return pd.DataFrame(rows).sort_values(["market", "sector"]).reset_index(drop=True)


def run_event_study(
    prices: pd.DataFrame,
    est_window: tuple[int, int] = (-150, -30),
    event_window: tuple[int, int] = (-5, 20),
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily AR, CAR, SCAR, BH/Bonferroni, Jaffe Event-Portfolio t-tests, and Kolari-Pynnönen t_KP."""
    prices = prices.sort_index()
    rows = []
    # Store estimation-window residuals by (event_id, sector, market, ticker) to compute genuine r_bar!
    est_resids_by_cell: dict[tuple[str, str, str], dict[str, pd.Series]] = {}
    est_meta_by_fe: dict[tuple[str, str], dict[str, float]] = {}

    for comp in config.COMPANIES:
        tkr = comp["yf_ticker"]
        bench = comp["benchmark"]
        if tkr not in prices.columns or bench not in prices.columns:
            continue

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

            x = est_df[bench].values
            y = est_df[tkr].values
            slope, intercept, _, _, _ = stats.linregress(x, y)
            est_resid = y - (intercept + slope * x)
            resid_std = float(np.std(est_resid, ddof=2))
            t_est = len(est_df)
            rm_est_mean = float(np.mean(x))
            rm_est_ss = float(np.sum((x - rm_est_mean) ** 2))

            cell_key = (ev["event_id"], comp["sector"], comp["market"])
            est_resids_by_cell.setdefault(cell_key, {})[comp["ticker"]] = pd.Series(est_resid, index=est_df.index)

            win_df = pair_rets.iloc[win_start : win_end + 1]
            rel_days = np.arange(win_start - t0_idx, win_end - t0_idx + 1)

            expected_r = intercept + slope * win_df[bench].values
            ar = win_df[tkr].values - expected_r
            car = np.cumsum(ar)

            # Store finite-sample forecast variance parameters for SCAR[-1, +5]
            w_m1_p5_mask = (rel_days >= -1) & (rel_days <= 5)
            rm_win = win_df[bench].values[w_m1_p5_mask]
            L = int(w_m1_p5_mask.sum())
            if L > 0 and resid_std > 1e-12 and rm_est_ss > 1e-12:
                # Patell / BMP finite-sample CAR forecast variance: s^2 * [L + L^2/T + (sum(Rm_w - Rm_bar))^2 / SS_m]
                sum_dev = float(np.sum(rm_win - rm_est_mean))
                var_car = (resid_std ** 2) * (L + (L ** 2) / t_est + (sum_dev ** 2) / rm_est_ss)
                se_car_pct = float(np.sqrt(max(var_car, 1e-18)) * 100.0)
            else:
                se_car_pct = np.nan
            est_meta_by_fe[(ev["event_id"], comp["ticker"])] = {"se_car_m1_p5_pct": se_car_pct}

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
                    "est_sigma": resid_std,
                    "ar_pct": float(ar[d_idx] * 100.0),
                    "car_pct": float(car[d_idx] * 100.0),
                })

    event_panel = pd.DataFrame(rows)
    if event_panel.empty:
        return event_panel, pd.DataFrame()

    # Compute average same-event pairwise residual correlation r_bar per (sector, market)
    corr_lists: dict[tuple[str, str], list[float]] = {}
    for (ev_id, sec, mkt), resid_dict in est_resids_by_cell.items():
        if len(resid_dict) >= 2:
            rdf = pd.DataFrame(resid_dict).dropna()
            if len(rdf) >= 20:
                cmat = rdf.corr().to_numpy()
                tri = cmat[np.triu_indices(len(cmat), k=1)]
                tri = tri[np.isfinite(tri)]
                if len(tri):
                    corr_lists.setdefault((sec, mkt), []).extend(tri.tolist())
    cross_corr_map = {k: float(np.mean(v)) for k, v in corr_lists.items() if len(v)}

    def _window_car(sub: pd.DataFrame, lo: int, hi: int) -> float:
        w = sub[(sub["rel_day"] >= lo) & (sub["rel_day"] <= hi)]
        return float(w["ar_pct"].sum()) if not w.empty else np.nan

    firm_ev = []
    for (ev_id, tkr), grp in event_panel.groupby(["event_id", "ticker"]):
        meta = grp.iloc[0]
        car_m1_p5 = _window_car(grp, -1, 5)
        se_pct = est_meta_by_fe.get((ev_id, tkr), {}).get("se_car_m1_p5_pct", np.nan)
        scar_m1_p5 = (car_m1_p5 / se_pct) if (pd.notna(car_m1_p5) and pd.notna(se_pct) and se_pct > 1e-12) else np.nan
        firm_ev.append({
            "event_id": ev_id,
            "event_label": meta["event_label"],
            "event_date": meta["event_date"],
            "ticker": tkr,
            "name": meta["name"],
            "market": meta["market"],
            "sector": meta["sector"],
            "car_m5_m1": _window_car(grp, -5, -1),
            "car_m1_p5": car_m1_p5,
            "scar_m1_p5": float(scar_m1_p5) if np.isfinite(scar_m1_p5) else np.nan,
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
    port_rob = compute_event_portfolio_robustness(firm_ev_df, cross_corr_map=cross_corr_map)

    if save:
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        save_df(event_panel, config.DATA_PROCESSED, "event_study_panel", index=False)
        firm_ev_df.to_csv(config.OUTPUTS_DIR / "event_study_firm_cars.csv", index=False)
        event_summary.to_csv(config.OUTPUTS_DIR / "event_study_sector_summary.csv", index=False)
        by_event_summary.to_csv(config.OUTPUTS_DIR / "event_study_by_event_summary.csv", index=False)
        port_rob.to_csv(config.OUTPUTS_DIR / "event_study_portfolio_robustness.csv", index=False)
        logger.info("Saved event study results + BH/Bonferroni + Jaffe n=6 portfolio & Kolari-Pynnönen t_KP (%d rows)", len(event_panel))

    return event_panel, event_summary
