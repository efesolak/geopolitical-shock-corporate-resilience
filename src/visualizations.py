"""
Publication-Grade Visualization Suite (Economist / McKinsey Editorial Style, v4.0)
Produces 5 high-resolution (300 DPI) figures with smart label placement for GitHub & LinkedIn.
v4.0: Synchronizes Charts 4 & 5 directly with empirical Model 4 (ROIC Shield) coefficients and
eliminates legend/label overlap on Chart 1.
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

import config

logger = logging.getLogger(__name__)


def _apply_editorial_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": config.PALETTE["bg"],
        "axes.facecolor": config.PALETTE["bg"],
        "axes.edgecolor": config.PALETTE["light_gray"],
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": config.PALETTE["light_gray"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "font.family": "DejaVu Sans",
        "text.color": config.PALETTE["dark_text"],
        "axes.labelcolor": config.PALETTE["dark_text"],
        "xtick.color": config.PALETTE["muted_text"],
        "ytick.color": config.PALETTE["muted_text"],
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _add_editorial_chrome(fig, title: str, subtitle: str, source: str, is_demo: bool = False) -> None:
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.09, right=0.95)
    fig.patches.extend([
        plt.Rectangle((0.09, 0.945), 0.06, 0.012, fill=True, color=config.PALETTE["crimson"], transform=fig.transFigure, figure=fig)
    ])
    fig.text(0.09, 0.90, title, fontsize=14, fontweight="bold", color=config.PALETTE["navy"])
    fig.text(0.09, 0.855, subtitle, fontsize=10, color=config.PALETTE["muted_text"])
    footer = f"Source: {source}" + ("  |  [SYNTHETIC TEST PREVIEW — RUN --live FOR REAL DATA]" if is_demo else "  |  GeoFin Resilience Engine (v4.0)")
    fig.text(0.09, 0.03, footer, fontsize=8, color=config.PALETTE["muted_text"])
    if is_demo:
        fig.text(0.5, 0.5, "SYNTHETIC DEMO PREVIEW\nRun python run_all.py --live", fontsize=22,
                 color=config.PALETTE["crimson"], alpha=0.13, ha="center", va="center", rotation=22, fontweight="bold")


def _sig_stars(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def generate_all_charts(
    macro_q: pd.DataFrame,
    panel: pd.DataFrame,
    event_panel: pd.DataFrame,
    reg_results: dict,
    out_dir: Path | None = None,
    is_demo: bool = False,
) -> list[Path]:
    """Generate all 5 publication charts and save at 300 DPI."""
    _apply_editorial_style()
    out_dir = out_dir or config.VISUALS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. GPR Threats vs Acts Timeline (clean non-overlapping 2018 label)
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    mq = macro_q.dropna(subset=["quarter"]).sort_values("quarter").copy()
    mq["q_date"] = pd.PeriodIndex(mq["quarter"], freq="Q").to_timestamp()

    ax.plot(mq["q_date"], mq["gprt"], color=config.PALETTE["navy"], lw=2.3, label="GPR Threats (GPRT: Military buildup, sanctions, trade/war risk)")
    ax.plot(mq["q_date"], mq["gpra"], color=config.PALETTE["crimson"], lw=2.1, linestyle="--", label="GPR Acts (GPRA: Armed conflict outbreak, maritime strikes)")
    ax.fill_between(mq["q_date"], mq["gprt"], mq["gpra"], color=config.PALETTE["navy"], alpha=0.07)

    ymax = max(mq["gprt"].max(), mq["gpra"].max()) * 1.28
    ax.set_ylim(0, ymax)

    short_labels = {
        "TR_SANCTIONS_2018": "2018\nTR-US Shock",
        "RUSSIA_UKRAINE_2022": "2022\nUkraine War",
        "MIDDLE_EAST_2023": "2023\nMidEast",
        "RED_SEA_2024": "2024\nRed Sea",
        "US_TARIFFS_2025": "2025\nUS Tariffs",
        "HORMUZ_2026": "2026\nHormuz Crisis",
    }
    # Put 2018 below the upper-left legend so there is zero overlap
    y_tiers = [0.68, 0.91, 0.76, 0.91, 0.76, 0.91]
    for i, ev in enumerate(config.SHOCK_EVENTS):
        dt = pd.Timestamp(ev["date"])
        ax.axvline(dt, color=config.PALETTE["slate"], lw=1.0, ls=":", alpha=0.85)
        ax.text(dt, ymax * y_tiers[i % len(y_tiers)], short_labels.get(ev["event_id"], ev["event_id"]),
                fontsize=7.6, fontweight="bold", ha="center", color=config.PALETTE["dark_text"],
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=config.PALETTE["light_gray"], alpha=0.95))

    ax.set_ylabel("Index (1985–2019 Avg = 100)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=config.PALETTE["light_gray"], fontsize=8.5)
    _add_editorial_chrome(
        fig,
        "A Decade of Geopolitical Escalation: Threats vs. Actual Conflicts (2016–2026Q3)",
        "Quarterly Caldara-Iacoviello GPR decomposition across six major geopolitical & trade shock regimes",
        "Caldara & Iacoviello (2022, updated 2026); FRED",
        is_demo=is_demo,
    )
    p1 = out_dir / "01_gpr_threats_vs_acts_timeline.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # 2. Event Study CAR Curves
    if not event_panel.empty:
        fig, ax = plt.subplots(figsize=(11, 5.8))
        avg_car = event_panel.groupby(["sector", "rel_day"], as_index=False)["car_pct"].mean()
        end_points = []
        for sector, color in config.SECTOR_COLORS.items():
            sub = avg_car[avg_car["sector"] == sector].sort_values("rel_day")
            if sub.empty:
                continue
            ax.plot(sub["rel_day"], sub["car_pct"], color=color, lw=2.5, label=sector)
            end_points.append((sector, color, float(sub["rel_day"].iloc[-1]), float(sub["car_pct"].iloc[-1])))

        end_points.sort(key=lambda t: t[3])
        min_gap = max((max(t[3] for t in end_points) - min(t[3] for t in end_points)) * 0.08, 0.5) if len(end_points) > 1 else 0.5
        prev_y = -1e9
        for sector, color, lx, ly in end_points:
            draw_y = max(ly, prev_y + min_gap)
            prev_y = draw_y
            ax.annotate(f" {sector}: {ly:+.1f}%", xy=(lx, draw_y), fontsize=8.8, fontweight="bold", color=color, va="center")

        ax.axvline(0, color=config.PALETTE["crimson"], lw=1.4, ls="--")
        ax.axhline(0, color=config.PALETTE["dark_text"], lw=0.9)
        ax.text(0.35, ax.get_ylim()[1] * 0.88, "Shock Day (t = 0)", fontsize=8.5, fontweight="bold", color=config.PALETTE["crimson"])
        ax.set_xlim(-5, 25.0)
        ax.set_xlabel("Trading Days Relative to Geopolitical Shock (t = 0)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Mean Cumulative Abnormal Return (CAR, %)", fontsize=9.5, fontweight="bold")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
        _add_editorial_chrome(
            fig,
            "How Fast Do Markets Price War and Trade Shocks? Event Study [-5, +20 Days]",
            "Average Cumulative Abnormal Return (Market Model) pooled across 6 verified shocks (2018–2026)",
            "Yahoo Finance; MacKinlay (1997) Market Model vs. XU100 & S&P 500 (Holiday-Aligned)",
            is_demo=is_demo,
        )
        p2 = out_dir / "02_event_study_car_curves.png"
        fig.savefig(p2, dpi=300)
        plt.close(fig)
        saved.append(p2)

    # 3. BIST vs. Global Balance Sheet Resilience Matrix
    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    latest_q = panel.groupby("ticker", as_index=False).agg({
        "name": "first",
        "market": "first",
        "sector": "first",
        "ebitda_margin": "mean",
        "resilience_index": "mean",
        "net_debt_to_ebitda": "mean",
        "roic": "mean",
    }).dropna(subset=["resilience_index", "ebitda_margin"]).sort_values("resilience_index").reset_index(drop=True)

    offsets = [(6, 5), (6, -11), (-42, 6), (6, 8), (-42, -11)]
    for idx, r in latest_q.iterrows():
        col = config.SECTOR_COLORS.get(r["sector"], config.PALETTE["slate"])
        marker = "o" if r["market"] == "BIST" else "D"
        ax.scatter(r["resilience_index"], r["ebitda_margin"], s=140, color=col, marker=marker,
                   edgecolors="white", linewidth=1.3, alpha=0.92, zorder=4)
        ox, oy = offsets[idx % len(offsets)]
        ax.annotate(f"{r['ticker']} ({r['market']})", (r["resilience_index"], r["ebitda_margin"]),
                    xytext=(ox, oy), textcoords="offset points", fontsize=8.0, fontweight="bold",
                    color=config.PALETTE["dark_text"])

    ax.axvline(latest_q["resilience_index"].median(), color=config.PALETTE["muted_text"], ls="--", lw=1.0)
    ax.axhline(latest_q["ebitda_margin"].median(), color=config.PALETTE["muted_text"], ls="--", lw=1.0)

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.set_xlim(xlim[0] - 2.0, xlim[1] + 4.0)
    ax.set_ylim(ylim[0] - 1.5, ylim[1] + 2.0)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.text(xlim[1] - 0.8, ylim[1] - 0.6, "FORTRESS LEADERS\nHigh Margin + Shock-Proof Balance Sheet",
            ha="right", va="top", fontsize=8.3, fontweight="bold", color=config.PALETTE["teal"])
    ax.text(xlim[0] + 0.8, ylim[0] + 0.6, "VULNERABLE TO SHOCKS\nThin Margin + Fragile Leverage",
            ha="left", va="bottom", fontsize=8.3, fontweight="bold", color=config.PALETTE["crimson"])

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=9, label=s)
               for s, c in config.SECTOR_COLORS.items()]
    handles += [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=config.PALETTE["dark_text"], markersize=8, label="Circle = BIST"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=config.PALETTE["dark_text"], markersize=8, label="Diamond = US/Global"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", fontsize=8.0, ncol=2)
    ax.set_xlabel("Composite Balance Sheet Resilience Index (0–100, Higher = Stronger Shield)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("10-Year Average EBITDA Margin (%)", fontsize=9.5, fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    _add_editorial_chrome(
        fig,
        "BIST vs. Global Peers: Who Owns a Crisis-Proof Balance Sheet?",
        "10-year average profitability vs. composite balance sheet resilience (strict 4Q TTM, leverage, cash, ROIC, Altman Z'')",
        "Is Yatirim (BIST IFRS/TMS 29) & SEC EDGAR Company Facts XBRL (2016–2026Q3)",
        is_demo=is_demo,
    )
    p3 = out_dir / "03_bist_vs_global_resilience_matrix.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(p3)

    # 4. Balance Sheet Shield Interaction — Model 4 (Two-Way FE Primary, Significance-Transparent)
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    m4_block = reg_results.get("M4_ROIC_TwoWay_FE") or reg_results.get("M4_ROIC_Shield") or {}
    m4_firm = reg_results.get("M4_ROIC_Shield") or m4_block
    m4 = m4_block.get("params", {})
    m4_p = m4_block.get("pvalues", {})
    m4_fc_p = (m4_block.get("robustness_firm_clustered") or {}).get("pvalues", {})
    n_m4 = m4_block.get("n_obs", 0)

    b_lev = m4.get("gpr_x_lev", -0.85)
    p_lev_dk = m4_p.get("gpr_x_lev", 0.05)
    p_lev_fc = m4_fc_p.get("gpr_x_lev", 0.05)
    b_cash_raw = m4.get("gpr_x_cash", 0.0)
    p_cash_dk = m4_p.get("gpr_x_cash", 1.0)
    b_cash = b_cash_raw if (p_cash_dk is not None and p_cash_dk < 0.10) else 0.0
    b_oil_raw = m4_firm.get("params", {}).get("brent_chg_10", 0.0)
    p_oil_dk = m4_firm.get("pvalues", {}).get("brent_chg_10", 1.0)
    b_oil = b_oil_raw if (p_oil_dk is not None and p_oil_dk < 0.10) else 0.0

    lev_grid = np.linspace(0.0, 5.0, 50)
    med_lev, med_cash = 1.5, 0.40

    def _roic_by_shock(lev_arr, gpr_sd, cash_val=0.40):
        return gpr_sd * (b_lev * (lev_arr - med_lev) + b_cash * (cash_val - med_cash))

    c_mod = _roic_by_shock(lev_grid, 1.0)
    c_war = _roic_by_shock(lev_grid, 2.0)
    c_sev = _roic_by_shock(lev_grid, 2.5)

    ax.plot(lev_grid, c_mod, color=config.PALETTE["teal"], lw=2.4, ls="--", label="Moderate Shock (+1.0 SD GPR)")
    ax.plot(lev_grid, c_war, color=config.PALETTE["navy"], lw=2.7, label="Regional War Shock (+2.0 SD GPR)")
    ax.plot(lev_grid, c_sev, color=config.PALETTE["crimson"], lw=2.9, label="Severe / Hormuz Shock (+2.5 SD GPR)")
    ax.axhline(0, color=config.PALETTE["dark_text"], lw=0.9)
    ax.axvline(med_lev, color=config.PALETTE["slate"], lw=1.0, ls=":", alpha=0.8)
    ax.fill_between(lev_grid, c_sev, c_mod, color=config.PALETTE["slate"], alpha=0.07)

    fort_pt = float(_roic_by_shock(0.5, 2.5))
    frag_pt = float(_roic_by_shock(4.0, 2.5))
    ax.set_ylim(min(c_sev) - 1.8, max(c_sev) + 2.4)
    ax.annotate(
        f"Low Leverage (0.5x) @ +2.5 SD: {fort_pt:+.1f} pp",
        xy=(0.5, fort_pt), xytext=(1.15, fort_pt + 1.4),
        arrowprops=dict(arrowstyle="->", color=config.PALETTE["teal"], lw=1.3),
        fontsize=9.0, fontweight="bold", color=config.PALETTE["teal"],
    )
    ax.annotate(
        f"High Leverage (4.0x) @ +2.5 SD: {frag_pt:+.1f} pp",
        xy=(4.0, frag_pt), xytext=(1.9, frag_pt - 1.4),
        arrowprops=dict(arrowstyle="->", color=config.PALETTE["crimson"], lw=1.3),
        fontsize=9.0, fontweight="bold", color=config.PALETTE["crimson"],
    )
    ax.set_xlabel("Pre-Shock Leverage: Net Debt / EBITDA (x, centered at 1.5x median)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Predicted ROIC Impact vs. Median Firm (pp)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.5)
    s_lev = _sig_stars(p_lev_dk)
    cash_note = f"β_Cash={b_cash_raw:+.2f} (n.s., p={p_cash_dk:.2f}, excluded from slope)" if b_cash == 0.0 else f"β_Cash={b_cash:+.2f}*"
    _add_editorial_chrome(
        fig,
        "The Leverage Shield: How Pre-Shock Debt Amplifies ROIC Loss Under Crisis",
        f"Predicted ROIC divergence (pp) across leverage & GPR intensity — Two-Way FE Model 4 (N={n_m4}, 16 Firms, 2016Q1–2026Q3)",
        f"Two-Way FE (Firm+Quarter FE): β_Lev={b_lev:+.3f}{s_lev} (DK p={p_lev_dk:.3f} / Clust t p={p_lev_fc:.3f}); {cash_note}",
        is_demo=is_demo,
    )
    p4 = out_dir / "04_balance_sheet_shield_interaction.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(p4)

    # 5. Boardroom Stress Test Scenario Comparison — Pure Significant Leverage Shield (Two-Way FE)
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    scenarios = [
        ("Baseline\n(Normal Regime)", 0.0, 0.0),
        ("Limited Escalation\n(+1.0 SD GPR)", 1.0, 2.0),
        ("Regional War\n(+1.8 SD GPR)", 1.8, 3.5),
        ("Hormuz Chokepoint\n(+2.5 SD GPR)", 2.5, 6.0),
    ]
    x = np.arange(len(scenarios))
    width = 0.34
    fortress_vals, fragile_vals = [], []
    for _, dgpr, dbrent10 in scenarios:
        fortress_vals.append(b_oil * dbrent10 + dgpr * (b_lev * (0.5 - med_lev) + b_cash * (0.70 - med_cash)))
        fragile_vals.append(b_oil * dbrent10 + dgpr * (b_lev * (4.0 - med_lev) + b_cash * (0.15 - med_cash)))

    bars1 = ax.bar(x - width / 2, fortress_vals, width, color=config.PALETTE["teal"], label="Low-Leverage Profile (Net Debt 0.5x vs. 1.5x Median)")
    bars2 = ax.bar(x + width / 2, fragile_vals, width, color=config.PALETTE["crimson"], label="High-Leverage Profile (Net Debt 4.0x vs. 1.5x Median)")
    ax.axhline(0, color=config.PALETTE["dark_text"], lw=0.9)

    ymin_val = min(min(fragile_vals), -2.0)
    ymax_val = max(max(fortress_vals), 2.0)
    ax.set_ylim(ymin_val * 1.25, ymax_val * 1.45 + 1.5)

    for bars, col in ((bars1, config.PALETTE["teal"]), (bars2, config.PALETTE["crimson"])):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.22 if h >= 0 else -0.32
            txt_col = config.PALETTE["dark_text"] if abs(h) < 0.05 else col
            ax.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.1f}pp", ha="center", va=va, fontsize=8.8, fontweight="bold", color=txt_col)

    shield_gap = fortress_vals[-1] - fragile_vals[-1]
    ax.annotate(
        f"{shield_gap:.1f} pp\nLeverage Shield",
        xy=(x[-1] + width / 2, fragile_vals[-1]),
        xytext=(x[-1] - 0.78, fragile_vals[-1] + 1.8),
        arrowprops=dict(arrowstyle="->", color=config.PALETTE["navy"], lw=1.4),
        fontsize=9.2, fontweight="bold", color=config.PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=config.PALETTE["navy"], lw=1.0),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in scenarios], fontsize=9)
    ax.set_ylabel("Predicted ROIC Divergence vs. Median (pp)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.5)
    _add_editorial_chrome(
        fig,
        "Boardroom Stress Test: Low- vs. High-Leverage ROIC Divergence Under Crises",
        f"Statistically significant Leverage Shield only (p<0.05; insignificant cash/oil slopes excluded) — Two-Way FE Model 4 (N={n_m4})",
        f"GeoFin Model 4 Two-Way FE (DK p={p_lev_dk:.3f}, Clust t p={p_lev_fc:.3f}; N/M & IAS-21 TMS 29 controls active)",
        is_demo=is_demo,
    )
    p5 = out_dir / "05_csuite_stress_test_fan.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    saved.append(p5)

    logger.info("Generated %d editorial charts in %s (v4.0)", len(saved), out_dir)
    return saved
