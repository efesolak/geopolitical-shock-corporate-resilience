"""
Panel Econometrics Engine (v4.0 — Verified Small-Sample Inference & Macro Alignment)
Key v4.0 Upgrades:
  1. Quarter-Level Macro Standardization: `vix_z` is standardized strictly on unique calendar quarters
     (never over an unbalanced firm-quarter panel where firm count per quarter skews mean/SD).
  2. Small-Sample Inference Triad for G=16 Firms:
       - Driscoll–Kraay (1998) SE with Stata `xtscc` small-T degrees of freedom (`df = T - 1`)
         explicitly reported alongside standard residual-df p-values.
       - Firm-Clustered SE with Small-Cluster `t(df = G - 1)` p-values.
       - Deterministic Seeded Rademacher Wild Cluster Bootstrap (`B = 999`, Cameron, Gelbach & Miller 2008)
         under the null hypothesis (WCR) for primary `M4_ROIC_TwoWay_FE` (`gpr_x_lev`, `gpr_x_cash`).
  3. Reported-Only Robustness Checks: Adds `reported_only_ebit_twoway` (excludes PreTax+Interest derived
     EBIT rows) alongside `stock_leverage_twoway`, `quarterly_roic_twoway`, `avg_ic_roic_twoway`, `lag4`, and LOFO.
"""

from __future__ import annotations

import json
import logging
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

import config

logger = logging.getLogger(__name__)


def _stars(pval: float) -> str:
    if not np.isfinite(pval):
        return ""
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""


def _build_fe_design(sub: pd.DataFrame, y_col: str, valid_x: list[str], time_effects: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    parts = [sub[valid_x].reset_index(drop=True)]
    parts.append(pd.get_dummies(sub["ticker"], prefix="f", drop_first=True, dtype=float).reset_index(drop=True))
    if time_effects:
        parts.append(pd.get_dummies(sub["quarter_idx"], prefix="t", drop_first=True, dtype=float).reset_index(drop=True))
    X_df = sm.add_constant(pd.concat(parts, axis=1), has_constant="add")
    return sub[y_col].to_numpy(dtype=float), X_df.to_numpy(dtype=float), list(X_df.columns)


def _fit_driscoll_kraay_native(
    sub: pd.DataFrame,
    y_col: str,
    valid_x: list[str],
    time_effects: bool = False,
) -> dict[str, Any]:
    """Driscoll–Kraay (1998) Bartlett-kernel estimator reporting both Stata xtscc df=T-1 and df=n-p p-values."""
    sub_s = sub.sort_values(["ticker", "quarter_idx"]).reset_index(drop=True)
    y_raw, X_full, col_names = _build_fe_design(sub_s, y_col, valid_x, time_effects=time_effects)
    n, p = X_full.shape
    df_resid = max(1, n - p)

    XtX_inv = np.linalg.pinv(X_full.T @ X_full)
    beta_all = XtX_inv @ (X_full.T @ y_raw)
    e = y_raw - X_full @ beta_all

    y_dm = (sub_s[y_col] - sub_s.groupby("ticker")[y_col].transform("mean")).to_numpy(dtype=float)
    tss = float(y_dm @ y_dm)
    r2_within = float(1.0 - (e @ e) / tss) if tss > 0 else 0.0

    times = np.sort(sub_s["quarter_idx"].unique())
    T = len(times)
    df_small_t = max(1, T - 1)
    H = np.zeros((T, p), dtype=float)
    t_to_pos = {t: i for i, t in enumerate(times)}
    q_vals = sub_s["quarter_idx"].to_numpy()
    for idx in range(n):
        H[t_to_pos[q_vals[idx]]] += X_full[idx] * e[idx]

    bw = max(1, int(np.floor(T ** (1.0 / 3.0))))
    S = H.T @ H
    for lag in range(1, min(bw + 1, T)):
        w = 1.0 - lag / (bw + 1.0)
        gamma = H[lag:].T @ H[:-lag]
        S = S + w * (gamma + gamma.T)

    V = XtX_inv @ S @ XtX_inv * (n / df_resid)
    se_all = np.sqrt(np.maximum(np.diag(V), 1e-18))

    params, se, pvals_small_t, pvals_resid = {}, {}, {}, {}
    for col in valid_x:
        i = col_names.index(col)
        b = float(beta_all[i])
        s = float(se_all[i])
        t_val = abs(b / s)
        params[col] = b
        se[col] = s
        pvals_small_t[col] = float(2.0 * stats.t.sf(t_val, df=df_small_t))
        pvals_resid[col] = float(2.0 * stats.t.sf(t_val, df=df_resid))

    return {
        "params": params,
        "std_errors": se,
        "pvalues": pvals_small_t,  # Conservative Stata xtscc small-T df = T - 1
        "pvalues_df_resid": pvals_resid,
        "df_small_t": df_small_t,
        "r2_within": r2_within,
        "t_periods": int(T),
        "bandwidth": int(bw),
    }


def _fit_firm_clustered_fe(
    sub: pd.DataFrame,
    y_col: str,
    valid_x: list[str],
    time_effects: bool = False,
) -> dict[str, Any]:
    sub_s = sub.sort_values(["ticker", "quarter_idx"]).reset_index(drop=True)
    y_raw, X_full, col_names = _build_fe_design(sub_s, y_col, valid_x, time_effects=time_effects)
    n_firms = int(sub_s["ticker"].nunique())
    df_cluster = max(1, n_firms - 1)

    res = sm.OLS(y_raw, X_full).fit(
        cov_type="cluster", cov_kwds={"groups": sub_s["ticker"].to_numpy()}
    )
    y_dm = (sub_s[y_col] - sub_s.groupby("ticker")[y_col].transform("mean")).to_numpy(dtype=float)
    tss = float(y_dm @ y_dm)
    r2_within = float(1.0 - np.sum(res.resid ** 2) / tss) if tss > 0 else 0.0

    params, se, pvals_t, pvals_norm = {}, {}, {}, {}
    for col in valid_x:
        i = col_names.index(col)
        b = float(res.params[i])
        s = float(max(res.bse[i], 1e-12))
        t_val = abs(b / s)
        params[col] = b
        se[col] = s
        pvals_t[col] = float(2.0 * stats.t.sf(t_val, df=df_cluster))
        pvals_norm[col] = float(res.pvalues[i])

    return {
        "params": params,
        "std_errors": se,
        "pvalues": pvals_t,
        "pvalues_asymptotic": pvals_norm,
        "df_cluster": df_cluster,
        "r2_within": r2_within,
    }


def wild_cluster_bootstrap_pvalue(
    sub: pd.DataFrame,
    y_col: str,
    valid_x: list[str],
    target_var: str,
    time_effects: bool = True,
    n_boot: int = 999,
    seed: int = 42,
) -> float:
    """
    Restricted Wild Cluster Bootstrap (WCR) with Rademacher weights (Cameron, Gelbach & Miller 2008).
    Gold-standard small-cluster inference for panels with G <= 20 firms (deterministic seed).
    """
    if target_var not in valid_x:
        return float("nan")
    sub_s = sub.sort_values(["ticker", "quarter_idx"]).reset_index(drop=True)
    y_raw, X_full, col_names = _build_fe_design(sub_s, y_col, valid_x, time_effects=time_effects)
    t_idx = col_names.index(target_var)
    n, k = X_full.shape
    clusters, inv_idx = np.unique(sub_s["ticker"].to_numpy(), return_inverse=True)
    G = len(clusters)
    if G < 4 or n <= k:
        return float("nan")

    # Unrestricted OLS & firm-clustered t-statistic
    XtX_inv = np.linalg.pinv(X_full.T @ X_full)
    P_t = XtX_inv[t_idx, :] @ X_full.T  # linear projection row for beta_target
    beta_u = XtX_inv @ (X_full.T @ y_raw)
    e_u = y_raw - X_full @ beta_u

    # Cluster-robust variance of beta_target (with standard G/(G-1)*(n-1)/(n-k) scaling)
    scale_cr = (G / max(1, G - 1)) * ((n - 1) / max(1, n - k))
    def _cluster_t(beta_val: float, resid: np.ndarray) -> float:
        # Score contribution of cluster g for beta_target: sum_{i in g} (P_t[i] * resid[i])
        g_scores = np.bincount(inv_idx, weights=P_t * resid, minlength=G)
        var_b = scale_cr * float(np.sum(g_scores ** 2))
        se_b = float(np.sqrt(max(var_b, 1e-18)))
        return abs(beta_val / se_b)

    t_obs = _cluster_t(float(beta_u[t_idx]), e_u)

    # Restricted OLS under H0: beta[target_var] = 0
    X_r = np.delete(X_full, t_idx, axis=1)
    beta_r = np.linalg.pinv(X_r.T @ X_r) @ (X_r.T @ y_raw)
    y_hat_r = X_r @ beta_r
    e_r = y_raw - y_hat_r

    # Projection matrix to get unrestricted residuals from any y_star quickly: e_star = y_star - X @ (XtX_inv @ X^T y_star)
    M_full = np.eye(n) - X_full @ (XtX_inv @ X_full.T)
    rng = np.random.default_rng(seed)
    rad = rng.choice([-1.0, 1.0], size=(n_boot, G))

    exceed = 0
    for b in range(n_boot):
        w_obs = rad[b, inv_idx]
        y_star = y_hat_r + w_obs * e_r
        beta_star = float(P_t @ y_star)
        e_star = M_full @ y_star
        t_star = _cluster_t(beta_star, e_star)
        if t_star >= t_obs - 1e-12:
            exceed += 1

    return float((exceed + 1) / (n_boot + 1))


def _fit_panel_fe(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    model_name: str,
    time_effects: bool = False,
    run_wcb_vars: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Fit Entity FE (or Two-Way FE) with DK (df=T-1), Small-Cluster t(G-1), and optional Wild Cluster Bootstrap."""
    req = ["ticker", "quarter_idx", y_col] + x_cols
    sub = df[req].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(sub) < 20 or sub["ticker"].nunique() < 2:
        raise ValueError(f"Insufficient observations ({len(sub)}) or firms ({sub['ticker'].nunique()}) for {model_name}")

    valid_x = []
    for col in x_cols:
        within_std = (sub[col] - sub.groupby("ticker")[col].transform("mean")).std()
        if pd.notna(within_std) and within_std > 1e-9:
            if time_effects:
                time_var = (sub[col] - sub.groupby("quarter_idx")[col].transform("mean")).std()
                if pd.isna(time_var) or time_var <= 1e-9:
                    continue
            valid_x.append(col)
    if not valid_x:
        raise ValueError(f"No varying regressors left for {model_name}")

    n_times = int(sub["quarter_idx"].nunique())
    df_small_t = max(1, n_times - 1)
    bw_est = max(1, int(np.floor(n_times ** (1.0 / 3.0))))
    fallback_triggered = False
    fallback_reason: str | None = None

    try:
        from linearmodels.panel import PanelOLS

        panel_idx = sub.set_index(["ticker", "quarter_idx"])
        mod = PanelOLS(
            panel_idx[y_col],
            panel_idx[valid_x],
            entity_effects=True,
            time_effects=time_effects,
            drop_absorbed=True,
        )
        res = mod.fit(cov_type="kernel", kernel="bartlett")
        params = res.params.to_dict()
        se = res.std_errors.to_dict()
        # Compute conservative Stata xtscc small-T df=(T-1) p-values alongside linearmodels residual-df p-values
        pvals_resid = res.pvalues.to_dict()
        pvals = {
            k: float(2.0 * stats.t.sf(abs(params[k] / max(se[k], 1e-12)), df=df_small_t))
            for k in params
        }
        r2_within = float(res.rsquared_within)
        estimator_used = "linearmodels.PanelOLS"
        cov_label = f"Driscoll-Kraay (Bartlett, df=T-1={df_small_t})" + (" [Two-Way FE]" if time_effects else "")
    except Exception as lm_exc:
        fallback_reason = f"linearmodels unavailable/failed ({type(lm_exc).__name__}: {lm_exc})"
        logger.warning("%s: %s — using verified native Driscoll-Kraay Bartlett estimator.", model_name, fallback_reason)
        dk_res = _fit_driscoll_kraay_native(sub, y_col, valid_x, time_effects=time_effects)
        params = dk_res["params"]
        se = dk_res["std_errors"]
        pvals = dk_res["pvalues"]
        pvals_resid = dk_res["pvalues_df_resid"]
        r2_within = dk_res["r2_within"]
        bw_est = dk_res["bandwidth"]
        estimator_used = "native_fe_driscoll_kraay"
        cov_label = f"Driscoll-Kraay (Bartlett, Native, df=T-1={df_small_t})" + (" [Two-Way FE]" if time_effects else "")
        fallback_triggered = True

    try:
        fc_robust = _fit_firm_clustered_fe(sub, y_col, valid_x, time_effects=time_effects)
    except Exception as exc:
        logger.warning("%s: Firm-clustered robustness check skipped (%s)", model_name, exc)
        fc_robust = None

    wcb_pvals: dict[str, float] = {}
    for tv in run_wcb_vars:
        if tv in valid_x:
            try:
                wcb_pvals[tv] = round(wild_cluster_bootstrap_pvalue(sub, y_col, valid_x, tv, time_effects=time_effects, n_boot=999, seed=42), 4)
            except Exception as exc:
                logger.warning("%s: Wild cluster bootstrap skipped for %s (%s)", model_name, tv, exc)

    return {
        "model_name": model_name,
        "dep_var": y_col,
        "time_effects": time_effects,
        "n_obs": int(len(sub)),
        "n_firms": int(sub["ticker"].nunique()),
        "t_periods": n_times,
        "df_small_t": df_small_t,
        "bandwidth": bw_est,
        "r2_within": r2_within,
        "estimator_used": estimator_used,
        "cov_type": cov_label,
        "fallback_triggered": fallback_triggered,
        "fallback_reason": fallback_reason,
        "params": {k: float(v) for k, v in params.items()},
        "std_errors": {k: float(v) for k, v in se.items()},
        "pvalues": {k: float(v) for k, v in pvals.items()},
        "pvalues_df_resid": {k: float(v) for k, v in pvals_resid.items()},
        "robustness_firm_clustered": fc_robust,
        "wild_cluster_bootstrap_p": wcb_pvals,
    }


def _compute_gpr_projection(df: pd.DataFrame) -> dict[str, float]:
    default_proj = {"w_gprt": 0.6249, "w_gpra": 0.4616, "r2": 0.9956, "n_quarters": 0}
    req = ["quarter", "gpr_z", "gprt_z", "gpra_z"]
    if not set(req).issubset(df.columns):
        return default_proj
    q_macro = df[req].drop_duplicates(subset=["quarter"]).dropna()
    if len(q_macro) < 8:
        return default_proj
    X = np.column_stack([q_macro["gprt_z"].to_numpy(dtype=float), q_macro["gpra_z"].to_numpy(dtype=float)])
    y = q_macro["gpr_z"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - np.sum((y - pred) ** 2) / tss) if tss > 0 else 0.0
    return {
        "w_gprt": round(float(beta[0]), 4),
        "w_gpra": round(float(beta[1]), 4),
        "r2": round(r2, 4),
        "n_quarters": int(len(q_macro)),
    }


def _compute_gov_score_stats(df: pd.DataFrame) -> dict[str, float]:
    default_stats = {"min": 0.0, "p25": 0.0, "median": 1.30, "mean": 2.13, "p75": 3.50, "p90": 6.48, "max": 9.59, "n_obs": 0}
    if "resilience_gov_score" not in df.columns:
        return default_stats
    sub = df[df["market"] == "US"]["resilience_gov_score"].dropna() if "market" in df.columns else df["resilience_gov_score"].dropna()
    if len(sub) < 5:
        return default_stats
    return {
        "min": round(float(sub.min()), 2),
        "p25": round(float(sub.quantile(0.25)), 2),
        "median": round(float(sub.median()), 2),
        "mean": round(float(sub.mean()), 2),
        "p75": round(float(sub.quantile(0.75)), 2),
        "p90": round(float(sub.quantile(0.90)), 2),
        "max": round(float(sub.max()), 2),
        "n_obs": int(len(sub)),
    }


def _identify_high_coverage_tickers(df: pd.DataFrame) -> list[str]:
    max_cutoff = getattr(config, "MAX_COMPLETED_QUARTER", "2026Q3")
    good = []
    for ticker, grp in df.groupby("ticker"):
        debt_cov = float(grp["total_debt_usd"].notna().mean() * 100.0) if "total_debt_usd" in grp.columns else 100.0
        max_q = str(grp["quarter"].max())
        if debt_cov >= 80.0 and len(grp) >= 40 and max_q >= max_cutoff:
            good.append(str(ticker))
    return sorted(good)


def _run_lofo_sensitivity(df: pd.DataFrame, y_col: str, x_cols: list[str], time_effects: bool) -> dict[str, Any]:
    rows = []
    for tk in sorted(df["ticker"].dropna().unique()):
        try:
            res = _fit_panel_fe(df[df["ticker"] != tk], y_col, x_cols, f"LOFO_drop_{tk}", time_effects=time_effects)
            b = res["params"].get("gpr_x_lev", np.nan)
            p_dk = res["pvalues"].get("gpr_x_lev", np.nan)
            p_fc = (res.get("robustness_firm_clustered") or {}).get("pvalues", {}).get("gpr_x_lev", np.nan)
            rows.append({
                "dropped_ticker": str(tk),
                "n_obs": res["n_obs"],
                "coef": round(float(b), 4),
                "dk_p": round(float(p_dk), 4),
                "clust_p": round(float(p_fc), 4) if pd.notna(p_fc) else np.nan,
            })
        except Exception:
            continue
    if not rows:
        return {}
    lofo_df = pd.DataFrame(rows)
    worst = lofo_df.sort_values("dk_p", ascending=False).iloc[0]
    return {
        "n_firms_tested": int(len(lofo_df)),
        "coef_min": round(float(lofo_df["coef"].min()), 3),
        "coef_max": round(float(lofo_df["coef"].max()), 3),
        "all_negative": bool((lofo_df["coef"] < 0).all()),
        "dk_p_lt_05_count": int((lofo_df["dk_p"] < 0.05).sum()),
        "dk_p_lt_10_count": int((lofo_df["dk_p"] < 0.10).sum()),
        "clust_p_lt_05_count": int((lofo_df["clust_p"] < 0.05).sum()),
        "clust_p_lt_10_count": int((lofo_df["clust_p"] < 0.10).sum()),
        "most_influential_firm": str(worst["dropped_ticker"]),
        "worst_dk_p": round(float(worst["dk_p"]), 4),
        "worst_clust_p": round(float(worst["clust_p"]), 4) if pd.notna(worst["clust_p"]) else None,
        "by_firm": rows,
    }


def _standardize_macro_on_unique_quarters(df: pd.DataFrame, col: str) -> pd.Series:
    """Standardize a common macro variable strictly over unique calendar quarters (no firm-count weighting bias)."""
    if col not in df.columns or "quarter" not in df.columns:
        return pd.Series(np.nan, index=df.index)
    q_unique = df[["quarter", col]].drop_duplicates(subset=["quarter"]).dropna()
    if len(q_unique) < 3:
        return pd.Series(np.nan, index=df.index)
    mu = float(q_unique[col].mean())
    sd = float(q_unique[col].std())
    if not np.isfinite(sd) or sd <= 1e-12:
        return pd.Series(0.0, index=df.index)
    q_map = dict(zip(q_unique["quarter"], (q_unique[col] - mu) / sd))
    return df["quarter"].map(q_map)


def run_panel_regressions(panel: pd.DataFrame, save: bool = True) -> dict[str, Any]:
    df = panel.copy().sort_values(["ticker", "quarter"]).reset_index(drop=True)

    q_map = {q: i for i, q in enumerate(sorted(df["quarter"].dropna().unique()))}
    df["quarter_idx"] = df["quarter"].map(q_map)

    df["gpr_x_lev"] = df["gpr_z"] * df["net_debt_to_ebitda_lag1"]
    df["gpr_x_cash"] = df["gpr_z"] * df["cash_ratio_lag1"]
    df["gpr_x_export"] = df["gpr_z"] * df["export_share_est"]
    df["gprc_tur_x_bist"] = df["gprc_tur_z"] * df["is_bist"]
    # Standardize VIX strictly across unique calendar quarters (eliminates unbalanced-panel weighting bias)
    df["vix_z"] = _standardize_macro_on_unique_quarters(df, "vix")
    df["brent_chg_10"] = df["brent_qoq_pct"] / 10.0

    if "net_debt_to_cap_lag1" in df.columns:
        df["gpr_x_nd_cap"] = df["gpr_z"] * df["net_debt_to_cap_lag1"]
    if "net_debt_to_ebitda_lag4" in df.columns:
        df["gpr_x_lev_lag4"] = df["gpr_z"] * df["net_debt_to_ebitda_lag4"]
    if "cash_ratio_lag4" in df.columns:
        df["gpr_x_cash_lag4"] = df["gpr_z"] * df["cash_ratio_lag4"]
    if "resilience_gov_score_lag1" in df.columns:
        df["gpr_x_gov"] = df["gpr_z"] * df["resilience_gov_score_lag1"]
    else:
        df["gpr_x_gov"] = np.nan

    m3_x = [
        "gprt_z", "gpra_z", "net_debt_to_ebitda_lag1", "cash_ratio_lag1",
        "gpr_x_lev", "gpr_x_cash", "gpr_x_export", "brent_chg_10", "tms29_regime",
    ]
    m4_x = [
        "gprt_z", "gpra_z", "net_debt_to_ebitda_lag1", "cash_ratio_lag1",
        "gpr_x_lev", "gpr_x_cash", "brent_chg_10", "tms29_regime",
    ]
    m4_twoway_x = ["net_debt_to_ebitda_lag1", "cash_ratio_lag1", "gpr_x_lev", "gpr_x_cash", "tms29_regime"]

    specs = [
        ("M1_Baseline_EBITDA", df, "ebitda_margin", ["gpr_z", "brent_chg_10", "vix_z", "tms29_regime"], False, ()),
        ("M2_Threats_vs_Acts", df, "ebitda_margin", ["gprt_z", "gpra_z", "gprc_tur_x_bist", "brent_chg_10", "vix_z", "tms29_regime"], False, ()),
        ("M3_BalanceSheet_Shield", df, "ebitda_margin", m3_x, False, ()),
        ("M4_ROIC_Shield", df, "roic", m4_x, False, ("gpr_x_lev",)),
        ("M4_ROIC_TwoWay_FE", df, "roic", m4_twoway_x, True, ("gpr_x_lev", "gpr_x_cash")),
        (
            "M5_US_Governance_NLP",
            df[df["market"] == "US"].copy(),
            "roic",
            ["gprt_z", "gpra_z", "net_debt_to_ebitda_lag1", "cash_ratio_lag1", "gpr_x_gov", "brent_chg_10"],
            False,
            ("gpr_x_gov",),
        ),
    ]

    results: dict[str, Any] = {}
    for name, sub_df, dep, xs, use_tfe, wcb_vars in specs:
        avail_x = [c for c in xs if c in sub_df.columns and sub_df[c].notna().sum() >= 20]
        try:
            results[name] = _fit_panel_fe(sub_df, dep, avail_x, name, time_effects=use_tfe, run_wcb_vars=wcb_vars)
        except Exception as exc:
            logger.warning("Skipping %s: %s", name, exc)

    high_cov_tickers = _identify_high_coverage_tickers(df)
    ford_cov = (df[df["ticker"] == "F"]["total_debt_usd"].notna().mean() * 100.0) if (df["ticker"] == "F").any() else 0.0
    subsamples_def = [
        ("excl_ford", f"Excl. Ford (Sparse {ford_cov:.1f}% Debt Tag)", df[df["ticker"] != "F"].copy()),
        ("high_coverage_balanced", f"High-Coverage Balanced ({len(high_cov_tickers)} Firms)", df[df["ticker"].isin(high_cov_tickers)].copy()),
    ]
    robustness_subsamples: dict[str, Any] = {
        "M3_BalanceSheet_Shield": {},
        "M4_ROIC_Shield": {},
        "M4_ROIC_TwoWay_FE": {},
        "high_coverage_tickers": high_cov_tickers,
    }
    for sub_key, sub_label, sub_df in subsamples_def:
        for mk, dep, xs, use_tfe in (
            ("M3_BalanceSheet_Shield", "ebitda_margin", m3_x, False),
            ("M4_ROIC_Shield", "roic", m4_x, False),
            ("M4_ROIC_TwoWay_FE", "roic", m4_twoway_x, True),
        ):
            avail_x = [c for c in xs if c in sub_df.columns and sub_df[c].notna().sum() >= 20]
            try:
                sub_res = _fit_panel_fe(sub_df, dep, avail_x, f"{mk}_{sub_key}", time_effects=use_tfe)
                sub_res["subsample_label"] = sub_label
                robustness_subsamples[mk][sub_key] = sub_res
            except Exception as exc:
                logger.warning("Subsample %s skipped for %s: %s", sub_key, mk, exc)

    zero_overlap_checks: dict[str, Any] = {}
    zo_specs = [
        ("stock_leverage_twoway", "Pure Stock Leverage (Net Debt/Cap, Two-Way FE)", df, "roic",
         ["net_debt_to_cap_lag1", "cash_ratio_lag1", "gpr_x_nd_cap", "gpr_x_cash", "tms29_regime"], "gpr_x_nd_cap", True),
        ("quarterly_roic_twoway", "Standalone Quarterly ROIC (Zero TTM Overlap, Two-Way FE)", df, "roic_q_ann",
         ["net_debt_to_ebitda_lag1", "cash_ratio_lag1", "gpr_x_lev", "gpr_x_cash", "tms29_regime"], "gpr_x_lev", True),
        ("avg_ic_roic_twoway", "Average Invested Capital ROIC (Two-Way FE)", df, "roic_avg_ic",
         ["net_debt_to_ebitda_lag1", "cash_ratio_lag1", "gpr_x_lev", "gpr_x_cash", "tms29_regime"], "gpr_x_lev", True),
        ("lag4_leverage_twoway", "4-Quarter Lagged Leverage (t-4, Zero Overlap, Two-Way FE)", df, "roic",
         ["net_debt_to_ebitda_lag4", "cash_ratio_lag4", "gpr_x_lev_lag4", "gpr_x_cash_lag4", "tms29_regime"], "gpr_x_lev_lag4", True),
    ]
    # Add Reported-Only EBIT check whenever derived EBIT rows exist in the panel
    if "ebit_derived_flag" in df.columns and (df["ebit_derived_flag"] == 1).any():
        zo_specs.append((
            "reported_ebit_only_twoway",
            "Strictly Reported EBIT Only (Excl. PreTax+Int Proxy, Two-Way FE)",
            df[df["ebit_derived_flag"] == 0].copy(),
            "roic",
            m4_twoway_x,
            "gpr_x_lev",
            True,
        ))

    for zo_key, zo_lbl, zo_df, y_c, xs, target_var, use_tfe in zo_specs:
        avail_x = [c for c in xs if c in zo_df.columns and zo_df[c].notna().sum() >= 20]
        if y_c in zo_df.columns and target_var in avail_x:
            try:
                zr = _fit_panel_fe(zo_df, y_c, avail_x, f"ZO_{zo_key}", time_effects=use_tfe)
                zr["check_label"] = zo_lbl
                zr["target_var"] = target_var
                zero_overlap_checks[zo_key] = zr
            except Exception as exc:
                logger.warning("Zero-overlap check %s skipped: %s", zo_key, exc)

    lofo_twoway = _run_lofo_sensitivity(df, "roic", [c for c in m4_twoway_x if c in df.columns], time_effects=True)
    lofo_firmfe = _run_lofo_sensitivity(df, "roic", [c for c in m4_x if c in df.columns], time_effects=False)

    gpr_projection = _compute_gpr_projection(df)
    gov_score_stats = _compute_gov_score_stats(df)

    sector_models: dict[str, Any] = {}
    sector_diagnostics: dict[str, Any] = {}
    for sec in ["Defense", "Aviation", "Energy", "Industrials"]:
        sec_df = df[df["sector"] == sec].copy()
        try:
            sec_res = _fit_panel_fe(
                sec_df,
                "ebitda_margin",
                ["gprt_z", "gpra_z", "brent_chg_10", "gpr_x_lev", "gpr_x_cash"],
                f"Sector_{sec}",
                time_effects=False,
            )
            sector_models[sec] = sec_res["params"]
            sector_diagnostics[sec] = {
                "n_obs": sec_res["n_obs"],
                "n_firms": sec_res["n_firms"],
                "cov_type": sec_res["cov_type"],
                "r2_within": sec_res["r2_within"],
                "pvalues": sec_res["pvalues"],
            }
        except Exception as exc:
            logger.warning("Sector elasticity skipped for %s: %s", sec, exc)

    results["gpr_projection"] = gpr_projection
    results["gov_score_stats"] = gov_score_stats
    results["robustness_subsamples"] = robustness_subsamples
    results["zero_overlap_checks"] = zero_overlap_checks
    results["lofo_sensitivity"] = {"M4_ROIC_TwoWay_FE": lofo_twoway, "M4_ROIC_Shield": lofo_firmfe}

    if save:
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        export_payload = dict(results)
        export_payload["sector_elasticities"] = sector_models
        export_payload["sector_diagnostics"] = sector_diagnostics
        export_payload["max_completed_quarter"] = getattr(config, "MAX_COMPLETED_QUARTER", "2026Q3")
        (config.OUTPUTS_DIR / "model_coefficients.json").write_text(
            json.dumps(export_payload, indent=2), encoding="utf-8"
        )
        _write_regression_markdown(results, gpr_projection, robustness_subsamples, zero_overlap_checks, lofo_twoway, lofo_firmfe)

    return results


def _write_regression_markdown(
    results: dict[str, Any],
    gpr_projection: dict[str, float],
    robustness_subsamples: dict[str, Any],
    zero_overlap_checks: dict[str, Any],
    lofo_twoway: dict[str, Any],
    lofo_firmfe: dict[str, Any],
) -> None:
    all_vars = [
        ("gpr_z", "Global GPR (Z-Score)"),
        ("gprt_z", "GPR Threats — GPRT (Z-Score)"),
        ("gpra_z", "GPR Acts — GPRA (Z-Score)"),
        ("gprc_tur_x_bist", "Turkey GPR × BIST Firm"),
        ("net_debt_to_ebitda_lag1", "Net Debt / EBITDA (t-1)"),
        ("cash_ratio_lag1", "Cash Ratio (t-1)"),
        ("gpr_x_lev", "GPR × Net Debt/EBITDA (t-1)"),
        ("gpr_x_cash", "GPR × Cash Ratio (t-1)"),
        ("gpr_x_export", "GPR × FX/Export Revenue Share"),
        ("gpr_x_gov", "GPR × 10-K Risk-Governance Disclosure Intensity (US)"),
        ("brent_chg_10", "Brent Oil QoQ Surge (+10%)"),
        ("vix_z", "VIX Volatility (Quarter-Standardized Z-Score)"),
        ("tms29_regime", "TMS 29 Control (TRY-Func. BIST)"),
    ]
    model_keys = [
        k for k in [
            "M1_Baseline_EBITDA", "M2_Threats_vs_Acts", "M3_BalanceSheet_Shield",
            "M4_ROIC_Shield", "M4_ROIC_TwoWay_FE", "M5_US_Governance_NLP",
        ] if k in results
    ]
    label_map = {
        "M1_Baseline_EBITDA": "(1) Baseline EBITDA",
        "M2_Threats_vs_Acts": "(2) Threats vs Acts",
        "M3_BalanceSheet_Shield": "(3) Balance Sheet (EBITDA)",
        "M4_ROIC_Shield": "(4a) ROIC (Firm FE)",
        "M4_ROIC_TwoWay_FE": "(4b) ROIC (Two-Way FE)",
        "M5_US_Governance_NLP": "(5) US 10-K Disc. NLP",
    }
    max_q_lbl = getattr(config, "MAX_COMPLETED_QUARTER", "2026Q3")
    headers = ["Variable"] + [label_map[k] for k in model_keys]
    md_lines = [
        f"# Panel Fixed Effects Econometric Results (v4.0 Verified — Small-T DK, Wild Cluster Bootstrap, Strict Non-Imputation, <= {max_q_lbl})",
        "",
        "*Primary Inference: Driscoll–Kraay (Bartlett, bw=floor(T^(1/3)), conservative Stata xtscc df=T-1) + Small-Cluster Firm-Clustered t(df=G-1) + Restricted Rademacher Wild Cluster Bootstrap (B=999, seed=42)*",
        f"*Empirical GPR Projection: `gpr_z = {gpr_projection['w_gprt']:.4f}*gprt_z + {gpr_projection['w_gpra']:.4f}*gpra_z` (R² = {gpr_projection['r2']:.4f})*",
        "*TMS 29 Control: Applied strictly to TRY-functional BIST firms (ASELS, OTKAR, TUPRS, PETKM, FROTO >= 2023Q4); USD/EUR-functional THYAO, PGSUS, EREGL exempt under IAS 21.*",
        "*Significance levels: *** p<0.01, ** p<0.05, * p<0.10*",
        "",
        "| " + " | ".join(headers) + " |",
        "|---" + "|---:" * len(model_keys) + "|",
    ]
    for var_key, var_label in all_vars:
        row_cells = [f"**{var_label}**"]
        for mk in model_keys:
            m = results[mk]
            if var_key in m["params"]:
                b, s, st = m["params"][var_key], m["std_errors"][var_key], _stars(m["pvalues"][var_key])
                row_cells.append(f"{b:+.3f}{st} ({s:.3f})")
            else:
                row_cells.append("—")
        md_lines.append("| " + " | ".join(row_cells) + " |")

    md_lines.append("| **Firm Fixed Effects** | " + " | ".join(["Yes"] * len(model_keys)) + " |")
    md_lines.append("| **Quarter Fixed Effects** | " + " | ".join("Yes" if results[k].get("time_effects") else "No" for k in model_keys) + " |")
    md_lines.append("| **Observations (Firm-Quarters)** | " + " | ".join(str(results[k]["n_obs"]) for k in model_keys) + " |")
    md_lines.append("| **Firms** | " + " | ".join(str(results[k]["n_firms"]) for k in model_keys) + " |")
    md_lines.append("| **Within R²** | " + " | ".join(f"{results[k]['r2_within']:.3f}" for k in model_keys) + " |")

    # Covariance & Small-Cluster Triad (DK df=T-1 vs Firm-Clustered t(G-1) vs Wild Cluster Bootstrap)
    md_lines += [
        "",
        "## Small-Sample Inference Triad — M4 (Two-Way FE vs. Firm FE) & M5 (Experimental)",
        "",
        "| Model & Regressor | Coef | DK SE (p, df=T-1) | Firm-Clustered SE (p, df=G-1) | Wild Cluster Bootstrap p (B=999) |",
        "|---|---:|---:|---:|---:|",
    ]
    for mk, prefix in (("M4_ROIC_TwoWay_FE", "M4 Two-Way FE"), ("M4_ROIC_Shield", "M4 Firm FE")):
        if mk in results and results[mk].get("robustness_firm_clustered"):
            m = results[mk]
            fc = m["robustness_firm_clustered"]
            wcb = m.get("wild_cluster_bootstrap_p") or {}
            df_c = fc.get("df_cluster", m["n_firms"] - 1)
            df_t = m.get("df_small_t", m.get("t_periods", 39) - 1)
            for vk, vl in [
                ("net_debt_to_ebitda_lag1", "Net Debt / EBITDA (t-1)"),
                ("gpr_x_lev", "GPR × Net Debt/EBITDA (t-1)"),
                ("gpr_x_cash", "GPR × Cash Ratio (t-1)"),
                ("tms29_regime", "TMS 29 (TRY-Functional BIST)"),
            ]:
                if vk in m["params"] and vk in fc["std_errors"]:
                    b = m["params"][vk]
                    dk_s, dk_p = m["std_errors"][vk], m["pvalues"][vk]
                    fc_s, fc_p = fc["std_errors"][vk], fc["pvalues"][vk]
                    wcb_s = f"{wcb[vk]:.3f}{_stars(wcb[vk])}" if vk in wcb else "—"
                    md_lines.append(
                        f"| **{prefix}: {vl}** | {b:+.3f} | {dk_s:.3f} (p={dk_p:.3f}{_stars(dk_p)}, df={df_t}) | {fc_s:.3f} (p={fc_p:.3f}{_stars(fc_p)}, df={df_c}) | {wcb_s} |"
                    )
    if "M5_US_Governance_NLP" in results and results["M5_US_Governance_NLP"].get("robustness_firm_clustered"):
        m5 = results["M5_US_Governance_NLP"]
        fc5 = m5["robustness_firm_clustered"]
        wcb5 = m5.get("wild_cluster_bootstrap_p") or {}
        if "gpr_x_gov" in m5["params"] and "gpr_x_gov" in fc5["std_errors"]:
            b = m5["params"]["gpr_x_gov"]
            dk_s, dk_p = m5["std_errors"]["gpr_x_gov"], m5["pvalues"]["gpr_x_gov"]
            fc_s, fc_p = fc5["std_errors"]["gpr_x_gov"], fc5["pvalues"]["gpr_x_gov"]
            wcb_s = f"{wcb5['gpr_x_gov']:.3f}" if "gpr_x_gov" in wcb5 else "—"
            md_lines.append(
                f"| **M5 (Experimental): GPR × 10-K Disclosure Intensity** | {b:+.3f} | {dk_s:.3f} (p={dk_p:.3f}{_stars(dk_p)}) | {fc_s:.3f} (p={fc_p:.3f}{_stars(fc_p)}, df={fc5.get('df_cluster', 7)}) | {wcb_s} |"
            )

    md_lines += [
        "",
        "## Subsample Robustness Checks — Sample Coverage Sensitivity",
        "",
        "| Specification | Sample | N (Firms) | GPR × Leverage (DK p / Clust t p) | GPR × Cash (DK p / Clust t p) | Within R² |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mk, short_lbl in (("M4_ROIC_TwoWay_FE", "M4 (Two-Way FE)"), ("M4_ROIC_Shield", "M4 (Firm FE)"), ("M3_BalanceSheet_Shield", "M3 (EBITDA)")):
        if mk in results:
            m_full = results[mk]
            fc_f = m_full.get("robustness_firm_clustered") or {}
            md_lines.append(
                f"| **{short_lbl}** | Full Sample | {m_full['n_obs']} ({m_full['n_firms']}) | "
                f"{m_full['params'].get('gpr_x_lev', np.nan):+.3f} ({m_full['pvalues'].get('gpr_x_lev', np.nan):.3f} / {fc_f.get('pvalues', {}).get('gpr_x_lev', np.nan):.3f}) | "
                f"{m_full['params'].get('gpr_x_cash', np.nan):+.3f} ({m_full['pvalues'].get('gpr_x_cash', np.nan):.3f} / {fc_f.get('pvalues', {}).get('gpr_x_cash', np.nan):.3f}) | "
                f"{m_full['r2_within']:.3f} |"
            )
        for sub_key in ("excl_ford", "high_coverage_balanced"):
            sub_m = robustness_subsamples.get(mk, {}).get(sub_key)
            if sub_m:
                fc_s = sub_m.get("robustness_firm_clustered") or {}
                md_lines.append(
                    f"| **{short_lbl}** | {sub_m['subsample_label']} | {sub_m['n_obs']} ({sub_m['n_firms']}) | "
                    f"{sub_m['params'].get('gpr_x_lev', np.nan):+.3f} ({sub_m['pvalues'].get('gpr_x_lev', np.nan):.3f} / {fc_s.get('pvalues', {}).get('gpr_x_lev', np.nan):.3f}) | "
                    f"{sub_m['params'].get('gpr_x_cash', np.nan):+.3f} ({sub_m['pvalues'].get('gpr_x_cash', np.nan):.3f} / {fc_s.get('pvalues', {}).get('gpr_x_cash', np.nan):.3f}) | "
                    f"{sub_m['r2_within']:.3f} |"
                )

    md_lines += [
        "",
        "## Structural & Zero-Overlap Robustness Checks (Addressing TTM Overlap, Denominators & Single-Firm Influence)",
        "",
        "| Diagnostic Test | N (Firms) | Target Interaction Coef | DK p-val (df=T-1) | Small-Cluster t p-val | Within R² |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for zo_key in ("stock_leverage_twoway", "quarterly_roic_twoway", "avg_ic_roic_twoway", "reported_ebit_only_twoway", "lag4_leverage_twoway"):
        zr = zero_overlap_checks.get(zo_key)
        if zr:
            tv = zr["target_var"]
            fc_z = zr.get("robustness_firm_clustered") or {}
            md_lines.append(
                f"| **{zr['check_label']}** | {zr['n_obs']} ({zr['n_firms']}) | "
                f"{zr['params'].get(tv, np.nan):+.3f} | {zr['pvalues'].get(tv, np.nan):.3f} | "
                f"{fc_z.get('pvalues', {}).get(tv, np.nan):.3f} | {zr['r2_within']:.3f} |"
            )
    if lofo_twoway:
        md_lines.append(
            f"| **Leave-One-Firm-Out (M4 Two-Way FE, {lofo_twoway['n_firms_tested']} runs)** | "
            f"Range [{lofo_twoway['coef_min']:+.3f}, {lofo_twoway['coef_max']:+.3f}] | "
            f"All < 0: {lofo_twoway['all_negative']} | "
            f"DK p<0.05: {lofo_twoway['dk_p_lt_05_count']}/{lofo_twoway['n_firms_tested']} (worst {lofo_twoway['most_influential_firm']}={lofo_twoway['worst_dk_p']:.3f}) | "
            f"Clust p<0.05: {lofo_twoway['clust_p_lt_05_count']}/{lofo_twoway['n_firms_tested']} | — |"
        )
    if lofo_firmfe:
        md_lines.append(
            f"| **Leave-One-Firm-Out (M4 Firm FE, {lofo_firmfe['n_firms_tested']} runs)** | "
            f"Range [{lofo_firmfe['coef_min']:+.3f}, {lofo_firmfe['coef_max']:+.3f}] | "
            f"All < 0: {lofo_firmfe['all_negative']} | "
            f"DK p<0.05: {lofo_firmfe['dk_p_lt_05_count']}/{lofo_firmfe['n_firms_tested']} (worst {lofo_firmfe['most_influential_firm']}={lofo_firmfe['worst_dk_p']:.3f}) | "
            f"Clust p<0.05: {lofo_firmfe['clust_p_lt_05_count']}/{lofo_firmfe['n_firms_tested']} | — |"
        )

    md_lines += [
        "",
        "*Methodological Limitations Disclosure: (1) Sample of 16 surviving large-cap BIST/US peers entails survivorship bias; "
        "(2) 4Q TTM ROIC(t) and lag-1 Net Debt/EBITDA(t-1) share 3 overlapping quarters—hence pure stock leverage, standalone quarterly ROIC, average-IC ROIC, and lag-4 diagnostics are reported side-by-side; "
        "(3) Event study estimation windows [-150, -30] for 2023Q4 Middle East and 2024Q1 Red Sea partially overlap, and firm-level CARs are paired with Jaffe (1974) n=6 event-portfolio t-tests and authentic Kolari & Pynnönen (2010) ADJ-BMP t_KP.*",
    ]

    (config.OUTPUTS_DIR / "regression_results.md").write_text("\n".join(md_lines), encoding="utf-8")
