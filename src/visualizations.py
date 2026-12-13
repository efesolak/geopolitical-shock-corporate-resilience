"""
Publication-Grade Visualization Suite (Economist / McKinsey Editorial Style, v2.0)
Produces 5 high-resolution (300 DPI) figures with smart label placement for GitHub & LinkedIn.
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
    footer = f"Source: {source}" + ("  |  [SYNTHETIC TEST PREVIEW — RUN --live FOR REAL DATA]" if is_demo else "  |  GeoFin Resilience Engine (2026)")
    fig.text(0.09, 0.03, footer, fontsize=8, color=config.PALETTE["muted_text"])
    if is_demo:
        fig.text(0.5, 0.5, "SYNTHETIC DEMO PREVIEW\nRun python run_all.py --live", fontsize=22,
                 color=config.PALETTE["crimson"], alpha=0.13, ha="center", va="center", rotation=22, fontweight="bold")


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

    # 1. GPR Threats vs Acts Timeline
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    mq = macro_q.dropna(subset=["quarter"]).sort_values("quarter").copy()
    mq["q_date"] = pd.PeriodIndex(mq["quarter"], freq="Q").to_timestamp()

    ax.plot(mq["q_date"], mq["gprt"], color=config.PALETTE["navy"], lw=2.3, label="GPR Threats (GPRT: Military buildup, sanctions, trade/war risk)")
    ax.plot(mq["q_date"], mq["gpra"], color=config.PALETTE["crimson"], lw=2.1, linestyle="--", label="GPR Acts (GPRA: Armed conflict outbreak, maritime strikes)")
    ax.fill_between(mq["q_date"], mq["gprt"], mq["gpra"], color=config.PALETTE["navy"], alpha=0.07)

    ymax = max(mq["gprt"].max(), mq["gpra"].max()) * 1.24
    ax.set_ylim(0, ymax)

    short_labels = {
        "TR_SANCTIONS_2018": "2018\nTR-US Shock",
        "RUSSIA_UKRAINE_2022": "2022\nUkraine War",
        "MIDDLE_EAST_2023": "2023\nMidEast",
        "RED_SEA_2024": "2024\nRed Sea",
        "US_TARIFFS_2025": "2025\nUS Tariffs",
        "HORMUZ_2026": "2026\nHormuz Crisis",
    }
    y_tiers = [0.91, 0.91, 0.77, 0.91, 0.77, 0.91]
    for i, ev in enumerate(config.SHOCK_EVENTS):
        dt = pd.Timestamp(ev["date"])
        ax.axvline(dt, color=config.PALETTE["slate"], lw=1.0, ls=":", alpha=0.85)
        ax.text(dt, ymax * y_tiers[i % len(y_tiers)], short_labels.get(ev["event_id"], ev["event_id"]),
                fontsize=7.6, fontweight="bold", ha="center", color=config.PALETTE["dark_text"],
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=config.PALETTE["light_gray"], alpha=0.94))

    ax.set_ylabel("Index (1985–2019 Avg = 100)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=config.PALETTE["light_gray"], fontsize=8.5)
    _add_editorial_chrome(
        fig,
        "A Decade of Geopolitical Escalation: Threats vs. Actual Conflicts (2016–2026)",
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

        # De-overlap right-edge labels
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

    # 3. BIST vs. Global Balance Sheet Resilience Matrix (with smart offset alternation)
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
        "10-year average profitability vs. composite balance sheet resilience (leverage, cash, ROIC, Altman Z'')",
        "Is Yatirim (BIST IFRS/TMS 29) & SEC EDGAR Company Facts XBRL (2016–2026)",
        is_demo=is_demo,
    )
    p3 = out_dir / "03_bist_vs_global_resilience_matrix.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(p3)

    # 4. Balance Sheet Shield Interaction
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    m3 = reg_results.get("M3_BalanceSheet_Shield", {}).get("params", {})
    b_gprt = m3.get("gprt_z", -0.8)
    b_gpra = m3.get("gpra_z", -1.4)
    b_lev = m3.get("gpr_x_lev", -0.55)
    b_cash = m3.get("gpr_x_cash", 1.8)

    lev_grid = np.linspace(0.0, 5.0, 50)
    shock_sd = 2.0
    base_shock = (0.5 * b_gprt + 0.5 * b_gpra) * shock_sd

    low_cash = base_shock + shock_sd * (b_lev * lev_grid + b_cash * 0.15)
    med_cash = base_shock + shock_sd * (b_lev * lev_grid + b_cash * 0.45)
    high_cash = base_shock + shock_sd * (b_lev * lev_grid + b_cash * 0.85)

    ax.plot(lev_grid, high_cash, color=config.PALETTE["teal"], lw=2.6, label="High Cash Shield (Cash Ratio = 0.85x)")
    ax.plot(lev_grid, med_cash, color=config.PALETTE["navy"], lw=2.3, ls="--", label="Median Cash Shield (Cash Ratio = 0.45x)")
    ax.plot(lev_grid, low_cash, color=config.PALETTE["crimson"], lw=2.6, label="Fragile Liquidity (Cash Ratio = 0.15x)")
    ax.axhline(0, color=config.PALETTE["dark_text"], lw=0.9)
    ax.fill_between(lev_grid, low_cash, high_cash, color=config.PALETTE["slate"], alpha=0.09)

    ax.set_xlabel("Pre-Shock Leverage: Net Debt / EBITDA (x)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Predicted EBITDA Margin Change (percentage points)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.8)
    _add_editorial_chrome(
        fig,
        "The Balance Sheet Shield: How Leverage & Cash Amplify or Absorb a +2 SD War Shock",
        "Estimated EBITDA margin impact from Firm Fixed Effects interaction model (Model 3)",
        "Panel Fixed Effects Estimates (2016–2026); 16-Company BIST & US Panel",
        is_demo=is_demo,
    )
    p4 = out_dir / "04_balance_sheet_shield_interaction.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(p4)

    # 5. Boardroom Stress Test Scenario Comparison
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    b_brent = m3.get("brent_chg_10", -0.35)
    scenarios = [
        ("Baseline\n(Normal Regime)", 0.0, 0.0, 0.0),
        ("Trade War / Tariffs\n(+1.5 SD GPRT, Oil +5%)", 1.5, 0.2, 0.5),
        ("Regional War\n(+1.8 SD GPRA, Oil +30%)", 1.0, 1.8, 3.0),
        ("Hormuz Chokepoint\n(+2.5 SD GPRA, Oil +60%)", 2.0, 2.5, 6.0),
    ]
    x = np.arange(len(scenarios))
    width = 0.34
    fortress_vals, fragile_vals = [], []
    for _, dgprt, dgpra, dbrent10 in scenarios:
        dgpr = 0.5 * (dgprt + dgpra)
        fortress_vals.append(b_gprt * dgprt + b_gpra * dgpra + b_brent * dbrent10 + dgpr * (b_lev * 0.8 + b_cash * 0.80))
        fragile_vals.append(b_gprt * dgprt + b_gpra * dgpra + b_brent * dbrent10 + dgpr * (b_lev * 3.8 + b_cash * 0.15))

    bars1 = ax.bar(x - width / 2, fortress_vals, width, color=config.PALETTE["teal"], label="Fortress Strategy (Net Debt 0.8x, Cash 0.80x)")
    bars2 = ax.bar(x + width / 2, fragile_vals, width, color=config.PALETTE["crimson"], label="Fragile Strategy (Net Debt 3.8x, Cash 0.15x)")
    ax.axhline(0, color=config.PALETTE["dark_text"], lw=0.9)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.15 if h >= 0 else -0.18
            ax.text(bar.get_x() + bar.get_width() / 2, h + offset, f"{h:+.1f}pp", ha="center", va=va, fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in scenarios], fontsize=9)
    ax.set_ylabel("Projected EBITDA Margin Delta (pp)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.8)
    _add_editorial_chrome(
        fig,
        "Boardroom Stress Test: Fortress vs. Fragile Balance Sheet Under Escalating Crises",
        "Simulated quarterly EBITDA margin impact (percentage points) using empirical panel coefficients",
        "GeoFin Resilience Engine C-Suite Stress Test Simulator",
        is_demo=is_demo,
    )
    p5 = out_dir / "05_csuite_stress_test_fan.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    saved.append(p5)

    logger.info("Generated %d editorial charts in %s", len(saved), out_dir)
    return saved
