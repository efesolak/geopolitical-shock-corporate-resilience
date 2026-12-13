"""
Synthetic Test Data Generator (STRICTLY FOR OFFLINE UNIT TESTING / --demo MODE)
Never publish --demo outputs. Run `python run_all.py --live` for real 2016–2026 empirical data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def generate_demo_datasets(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate realistic synthetic macro, daily price, and quarterly financial panels for testing."""
    rng = np.random.default_rng(seed)

    quarters = pd.period_range("2016Q1", "2026Q3", freq="Q")
    n_q = len(quarters)
    q_strs = [str(q) for q in quarters]

    gprt = rng.normal(100, 18, n_q).clip(55, 220)
    gpra = rng.normal(92, 16, n_q).clip(50, 220)
    gprc_tur = rng.normal(0.45, 0.14, n_q).clip(0.15, 1.5)
    brent = rng.normal(72, 11, n_q).clip(35, 130)
    vix = rng.normal(18, 4.5, n_q).clip(11, 50)
    usdtry = np.geomspace(2.95, 42.5, n_q) * rng.normal(1.0, 0.04, n_q)

    spike_map = {
        "2018Q3": (25, 10, 0.55, 5, 4),
        "2020Q1": (15, 5, 0.10, -28, 24),
        "2022Q1": (85, 105, 0.35, 38, 12),
        "2023Q4": (45, 72, 0.40, 12, 5),
        "2024Q1": (35, 48, 0.25, 8, 3),
        "2025Q2": (68, 22, 0.18, -6, 14),
        "2026Q1": (75, 115, 0.48, 44, 16),
        "2026Q2": (55, 85, 0.35, 32, 11),
    }
    for idx, q in enumerate(q_strs):
        if q in spike_map:
            dt, da, dtr, db, dv = spike_map[q]
            gprt[idx] += dt
            gpra[idx] += da
            gprc_tur[idx] += dtr
            brent[idx] += db
            vix[idx] += dv

    gpr = 0.55 * gprt + 0.45 * gpra
    macro_q = pd.DataFrame({
        "quarter": q_strs,
        "gpr": gpr,
        "gprt": gprt,
        "gpra": gpra,
        "gprc_tur": gprc_tur,
        "brent_usd": brent,
        "vix": vix,
        "us10y": rng.normal(3.1, 1.1, n_q).clip(0.7, 5.2),
        "usdtry": usdtry,
    })
    for col in ["gpr", "gprt", "gpra", "gprc_tur"]:
        macro_q[f"{col}_z"] = (macro_q[col] - macro_q[col].mean()) / macro_q[col].std()
        macro_q[f"d_{col}"] = macro_q[col].diff()
    macro_q["brent_qoq_pct"] = macro_q["brent_usd"].pct_change() * 100.0
    macro_q["ln_brent"] = np.log(macro_q["brent_usd"])

    bdays = pd.bdate_range("2016-01-04", "2026-10-30")
    n_d = len(bdays)
    prices_dict = {}
    bench_rets = {
        "XU100.IS": rng.normal(0.0008, 0.016, n_d),
        "^GSPC": rng.normal(0.00045, 0.011, n_d),
    }
    for b_tkr, r_arr in bench_rets.items():
        prices_dict[b_tkr] = 100.0 * np.exp(np.cumsum(r_arr))

    sector_shock_bias = {"Defense": 0.0045, "Energy": 0.0028, "Industrials": -0.0022, "Aviation": -0.0055}
    for comp in config.COMPANIES:
        b_r = bench_rets[comp["benchmark"]]
        beta = rng.uniform(0.85, 1.35)
        r = 0.0002 + beta * b_r + rng.normal(0, 0.014, n_d)
        for ev in config.SHOCK_EVENTS:
            pos = bdays.searchsorted(pd.Timestamp(ev["date"]))
            if pos < n_d - 20:
                bias = sector_shock_bias[comp["sector"]]
                if ev["event_id"] == "US_TARIFFS_2025" and comp["sector"] == "Industrials":
                    bias -= 0.004
                if ev["event_id"] == "HORMUZ_2026" and comp["sector"] == "Aviation":
                    bias -= 0.005
                if ev["event_id"] == "HORMUZ_2026" and comp["sector"] == "Energy":
                    bias += 0.004
                r[pos : pos + 12] += bias + rng.normal(0, 0.004, 12)
        prices_dict[comp["yf_ticker"]] = 50.0 * np.exp(np.cumsum(r))
    prices = pd.DataFrame(prices_dict, index=bdays)

    sector_profiles = {
        "Defense":     {"rev": 2200, "ebit_m": 0.16, "lev": 1.1, "cash": 0.65, "gov": 18.0},
        "Aviation":    {"rev": 4500, "ebit_m": 0.11, "lev": 3.2, "cash": 0.45, "gov": 13.0},
        "Energy":      {"rev": 8200, "ebit_m": 0.13, "lev": 1.6, "cash": 0.55, "gov": 16.0},
        "Industrials": {"rev": 5100, "ebit_m": 0.10, "lev": 2.1, "cash": 0.42, "gov": 14.5},
    }
    fin_rows = []
    for comp in config.COMPANIES:
        prof = sector_profiles[comp["sector"]]
        firm_scale = rng.uniform(0.35, 1.8) * (0.30 if comp["market"] == "BIST" else 1.2)
        base_lev = prof["lev"] * rng.uniform(0.6, 1.4)
        base_cash_r = prof["cash"] * rng.uniform(0.6, 1.5)
        base_gov = prof["gov"] * rng.uniform(0.7, 1.3)

        for _, mrow in macro_q.iterrows():
            rev = prof["rev"] * firm_scale * rng.normal(1.0, 0.07)
            shock_eff = (
                -0.008 * mrow["gprt_z"]
                - 0.015 * mrow["gpra_z"]
                - 0.006 * mrow["gpr_z"] * base_lev
                + 0.018 * mrow["gpr_z"] * base_cash_r
                + 0.010 * mrow["gpr_z"] * comp["export_share_est"]
                - (0.008 * mrow["gprc_tur_z"] if comp["market"] == "BIST" else 0.0)
            )
            if comp["sector"] == "Defense":
                shock_eff += 0.018 * mrow["gprt_z"]
            if comp["sector"] == "Energy":
                shock_eff += 0.004 * (mrow["brent_qoq_pct"] if pd.notna(mrow["brent_qoq_pct"]) else 0) / 10.0

            ebit_m = np.clip(prof["ebit_m"] + shock_eff + rng.normal(0, 0.018), -0.10, 0.42)
            opinc = rev * ebit_m
            da = rev * 0.045
            gross_p = rev * np.clip(ebit_m + 0.14, 0.05, 0.65)
            ni = opinc * 0.72
            ebitda_ann = max((opinc + da) * 4.0, rev * 0.3)

            cl = rev * rng.uniform(0.7, 1.1)
            cash = cl * np.clip(base_cash_r + rng.normal(0, 0.08), 0.08, 1.8)
            debt = max(base_lev * ebitda_ann + cash, cash * 0.4)
            eq = rev * rng.uniform(1.6, 2.8)
            tl = debt + cl * 0.7
            ta = eq + tl
            ca = cash + rev * 0.55

            fin_rows.append({
                "ticker": comp["ticker"],
                "name": comp["name"],
                "market": comp["market"],
                "sector": comp["sector"],
                "quarter": mrow["quarter"],
                "year": int(mrow["quarter"][:4]),
                "currency_orig": "TRY" if comp["market"] == "BIST" else "USD",
                "fx_to_usd": mrow["usdtry"] if comp["market"] == "BIST" else 1.0,
                "revenue_usd": rev,
                "gross_profit_usd": gross_p,
                "operating_income_usd": opinc,
                "depreciation_usd": da,
                "net_income_usd": ni,
                "cash_usd": cash,
                "receivables_usd": rev * rng.uniform(0.35, 0.65),
                "inventories_usd": rev * rng.uniform(0.25, 0.55),
                "payables_usd": rev * rng.uniform(0.30, 0.60),
                "current_assets_usd": ca,
                "current_liabilities_usd": cl,
                "total_assets_usd": ta,
                "total_liabilities_usd": tl,
                "total_debt_usd": debt,
                "equity_usd": eq,
                "retained_earnings_usd": eq * 0.58,
                "export_share_est": comp["export_share_est"],
                "geo_risk_disclosure": rng.normal(22, 6) if comp["market"] == "US" else np.nan,
                "resilience_gov_score": np.clip(base_gov + rng.normal(0, 2.0), 4, 35) if comp["market"] == "US" else np.nan,
            })

    fin_df = pd.DataFrame(fin_rows).merge(macro_q, on="quarter", how="left")
    return macro_q, prices, fin_df
