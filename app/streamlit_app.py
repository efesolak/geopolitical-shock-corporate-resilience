"""
GeoFin Resilience Engine v3.0 — Integrated Financial Intelligence, Geopolitical Risk & Corporate Strategy Platform
Run with: streamlit run app/streamlit_app.py

Modules:
  1. Stress Test & Advanced Scenario Builder (Empirical Layer 1 + Accounting Layer 2 + Base/Adverse/Severe + 2D Sensitivity + Boardroom Playbook)
  2. Company Risk Profile (16 BIST & US peers: 10Y trajectory, sector peers, 6-crisis CARs, qualitative exposure w/ source/confidence, audit)
  3. Historical Crisis Comparison (MacKinlay 1997 Event Study across 6 shocks w/ BH FDR & Bonferroni corrections)
  4. Supply Chain & Global Chokepoint Exposure Map (6 global chokepoints mapped to real GeoFin companies)
  5. Turkey Risk Dashboard (GPRC_TUR, USD/TRY, Brent, BIST vs. US resilience gap & TMS 29 regime split)
  6. Executive Reports & Export (One-click Bilingual PDF Report + Styled Multi-Sheet Excel Workbook)
  7. Ask GeoFin (Zero-hallucination data-grounded bilingual analytical Q&A)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Re-export load_model_bundle for full backward compatibility with v2.1/v2.2 unit tests
from app.analytics_engine import (
    COEF_PATH,
    build_company_profile,
    build_three_case_comparison,
    build_turkey_risk_summary,
    compute_liquidity_sensitivity_matrix,
    compute_roic_sensitivity_matrix,
    get_entity_baseline,
    load_model_bundle,
    load_workspace_data,
    run_scenario_simulation,
)
from app.ask_geofin import answer_geofin_query
from app.domain_data import CHOKEPOINTS, COMPANY_PROFILES, build_departmental_actions
from app.i18n import t
from app.report_exporter import generate_excel_workbook, generate_executive_pdf


def _style_plotly(fig: Any, y_title: str = "", x_title: str = "", height: int = 390) -> Any:
    """Theme-safe Plotly styling readable across both dark and light Streamlit themes."""
    fig.update_layout(
        height=height,
        margin=dict(t=32, b=32, l=35, r=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.92)",
        font=dict(color="#64748B", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        xaxis=dict(
            title=dict(text=x_title, font=dict(color="#64748B", size=11)) if x_title else None,
            showgrid=False,
            linecolor="#94A3B8",
            tickfont=dict(color="#64748B", size=11),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(color="#64748B", size=11)) if y_title else None,
            showgrid=True,
            gridcolor="rgba(148,163,184,0.25)",
            linecolor="#94A3B8",
            tickfont=dict(color="#64748B", size=11),
        ),
    )
    return fig


def _fmt_p(d: dict[str, Any], key: str) -> str:
    val = d.get(key)
    return "n/a" if val is None else f"{float(val):.3f}"


def run_app() -> None:
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(
        page_title="GeoFin Resilience Engine v3.0 | Financial Intelligence & Risk Platform",
        page_icon="🛡️",
        layout="wide",
    )

    @st.cache_data(ttl=300)
    def _cached_workspace() -> dict[str, Any]:
        return load_workspace_data()

    ws = _cached_workspace()
    bundle = ws["bundle"]
    panel = ws["panel"]
    macro = ws["macro"]
    quality = ws["quality"]
    ev_firm = ws["ev_firm"]
    ev_sector = ws["ev_sector"]
    ev_by_event = ws["ev_by_event"]
    max_q = bundle.get("max_completed_quarter", "2026Q3")

    # Top Header + Right-Aligned Language Switcher
    hdr_col, lang_col = st.columns([4.2, 1.3])
    with lang_col:
        lang_choice = st.radio(
            "Language / Dil",
            ["🇬🇧 English", "🇹🇷 Türkçe"],
            horizontal=True,
            label_visibility="collapsed",
        )
    lang = "tr" if "Türkçe" in lang_choice else "en"
    is_tr = lang == "tr"

    with hdr_col:
        st.markdown(f"## 🛡️ {t('app_title', lang)}")
        st.caption(t("app_subtitle", lang, max_q=max_q))

    # Provenance Status Strip
    meta = bundle.get("meta", {})
    sources = bundle.get("sources", {})
    parts = []
    for k in ("M3", "M4", "M5"):
        if sources.get(k) == "Empirical" and meta.get(k):
            parts.append(f"**{k}:** N={meta[k].get('n_obs', '?')} ({meta[k].get('cov_type', 'N/A')})")
        else:
            parts.append(f"**{k}:** {sources.get(k, 'Fallback')}")
    if bundle.get("all_empirical"):
        st.success(f"{t('mode_empirical', lang, max_q=max_q)} — " + " | ".join(parts))
    else:
        st.warning(f"{t('mode_fallback', lang)} — " + " | ".join(parts))

    # Shock Presets: (dgprt, dgpra, oil_chg, usdtry_chg, freight_chg, rate_bps, demand_chg, delay_days)
    PRESETS = {
        "Custom Scenario" if not is_tr else "Özel Senaryo": (1.0, 1.0, 20.0, 10.0, 25.0, 250.0, -5.0, 12.0),
        "2022 Russia-Ukraine War" if not is_tr else "2022 Rusya–Ukrayna Savaşı": (2.2, 2.6, 45.0, 25.0, 40.0, 350.0, -10.0, 20.0),
        "2025 US Reciprocal Tariffs (EO 14257)" if not is_tr else "2025 ABD Tarifeleri (EO 14257)": (2.0, 0.3, -8.0, 12.0, 20.0, 150.0, -15.0, 14.0),
        "2026 Iran War & Strait of Hormuz Crisis" if not is_tr else "2026 İran Savaşı & Hürmüz Krizi": (2.1, 2.8, 60.0, 25.0, 55.0, 450.0, -12.0, 25.0),
    }

    tickers_list = sorted(panel["ticker"].unique().tolist()) if not panel.empty else []
    entity_options = [t("sb_custom_firm", lang)] + [
        f"{tk} — {panel[panel['ticker'] == tk]['name'].iloc[0]}" for tk in tickers_list
    ]

    gov_stats = bundle.get("gov_score_stats", {})
    gov_med = float(gov_stats.get("median", 1.30))
    gov_max_obs = float(gov_stats.get("max", 9.59))
    gov_slider_max = max(10.0, round(gov_max_obs + 0.4, 1))

    # --- SIDEBAR CONTROLS ---
    with st.sidebar:
        st.header(t("sb_profile_hdr", lang))
        entity_sel = st.selectbox(t("sb_entity_mode", lang), entity_options)
        sel_ticker = None if entity_sel == entity_options[0] else entity_sel.split(" — ")[0]
        base_ent = get_entity_baseline(panel, sel_ticker)

        preset_lbl = st.selectbox(t("sb_preset", lang), list(PRESETS.keys()))
        p_gprt, p_gpra, p_oil, p_fx, p_frt, p_bps, p_dem, p_del = PRESETS[preset_lbl]

        sec_opts = ["All 16 Firms (Pooled M3)", "Defense", "Aviation", "Energy", "Industrials"]
        default_sec_idx = sec_opts.index(base_ent["sector"]) if base_ent["sector"] in sec_opts else 0
        sector_choice = st.selectbox(t("sb_sector_cal", lang), sec_opts, index=default_sec_idx)

        st.divider()
        st.header(t("sb_macro_hdr", lang))
        dgprt = st.slider(t("sb_gprt", lang), 0.0, 3.5, float(p_gprt), 0.1)
        dgpra = st.slider(t("sb_gpra", lang), 0.0, 3.5, float(p_gpra), 0.1)
        oil_chg = st.slider(t("sb_oil", lang), -30.0, 100.0, float(p_oil), 5.0)
        usdtry_chg = st.slider(t("sb_usdtry", lang), -15.0, 80.0, float(p_fx), 5.0)
        freight_chg = st.slider(t("sb_freight", lang), -20.0, 120.0, float(p_frt), 5.0)
        rate_shock_bps = st.slider(t("sb_rates", lang), 0.0, 1000.0, float(p_bps), 50.0)
        export_demand_chg = st.slider(t("sb_demand", lang), -35.0, 20.0, float(p_dem), 1.0)
        supply_delay_days = st.slider(t("sb_delay", lang), 0.0, 60.0, float(p_del), 1.0)

        st.divider()
        st.header(t("sb_bs_hdr", lang))
        base_ebitda = st.slider(t("sb_base_ebitda", lang), 5.0, 35.0, round(float(base_ent["base_ebitda"]), 1), 0.5)
        base_roic = st.slider(t("sb_base_roic", lang), 4.0, 30.0, round(float(base_ent["base_roic"]), 1), 0.5)
        net_debt_ebitda = st.slider(t("sb_lev", lang), -1.0, 5.0, round(float(base_ent["net_debt_ebitda"]), 1), 0.1)
        cash_ratio = st.slider(t("sb_cash", lang), 0.05, 1.50, round(float(base_ent["cash_ratio"]), 2), 0.05)
        export_share = st.slider(t("sb_export", lang), 0.0, 1.0, round(float(base_ent["export_share"]), 2), 0.05)

        st.divider()
        st.header(t("sb_exp_hdr", lang))
        include_m5_gov = st.checkbox(t("sb_m5_toggle", lang), value=False)
        gov_score = st.slider(
            t("sb_gov_slider", lang, max_g=gov_max_obs),
            0.0, float(gov_slider_max), float(gov_med), 0.1,
            disabled=(not include_m5_gov),
        )

    # Run Active Scenario & 3-Case Comparison
    sim = run_scenario_simulation(
        bundle,
        dgprt=dgprt,
        dgpra=dgpra,
        oil_chg=oil_chg,
        usdtry_chg=usdtry_chg,
        freight_chg=freight_chg,
        rate_shock_bps=rate_shock_bps,
        export_demand_chg=export_demand_chg,
        supply_delay_days=supply_delay_days,
        base_ebitda=base_ebitda,
        base_roic=base_roic,
        net_debt_ebitda=net_debt_ebitda,
        cash_ratio=cash_ratio,
        export_share=export_share,
        sector_choice=sector_choice,
        market=base_ent["market"],
        revenue_ttm_m=base_ent["revenue_ttm_m"],
        current_liab_m=base_ent["current_liab_m"],
        include_m5_gov=include_m5_gov,
        gov_score=gov_score,
    )

    base_params_for_3case = dict(
        base_ebitda=base_ebitda,
        base_roic=base_roic,
        net_debt_ebitda=net_debt_ebitda,
        cash_ratio=cash_ratio,
        export_share=export_share,
        sector_choice=sector_choice,
        market=base_ent["market"],
        revenue_ttm_m=base_ent["revenue_ttm_m"],
        current_liab_m=base_ent["current_liab_m"],
        include_m5_gov=include_m5_gov,
        gov_score=gov_score,
    )
    custom_shocks = dict(
        dgprt=dgprt, dgpra=dgpra, oil_chg=oil_chg, usdtry_chg=usdtry_chg,
        freight_chg=freight_chg, rate_shock_bps=rate_shock_bps,
        export_demand_chg=export_demand_chg, supply_delay_days=supply_delay_days,
    )
    three_case_df = build_three_case_comparison(bundle, base_params_for_3case, custom_shocks)
    dept_actions = build_departmental_actions(
        oil_chg=oil_chg,
        net_debt_ebitda=net_debt_ebitda,
        cash_ratio=cash_ratio,
        export_share=export_share,
        supply_delay_days=supply_delay_days,
        rate_shock_bps=rate_shock_bps,
        usdtry_chg=usdtry_chg,
        lang=lang,
    )
    entity_label = entity_sel

    # --- MAIN 7-MODULE PLATFORM NAVIGATION ---
    tab_stress, tab_company, tab_crises, tab_map, tab_turkey, tab_reports, tab_ask = st.tabs([
        t("tab_stress", lang),
        t("tab_company", lang),
        t("tab_crises", lang),
        t("tab_map", lang),
        t("tab_turkey", lang),
        t("tab_reports", lang),
        t("tab_ask", lang),
    ])

    # ==========================================================================
    # TAB 1: STRESS TEST & ADVANCED SCENARIO BUILDER
    # ==========================================================================
    with tab_stress:
        v_code = sim["verdict_code"]
        v_key = f"verdict_{v_code.lower()}"
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(t("kpi_roic", lang), f"{sim['stressed_roic']:.1f}%", f"{sim['roic_delta']:+.2f} pp")
        c2.metric(t("kpi_ebitda", lang), f"{sim['stressed_ebitda']:.1f}%", f"{sim['total_ebitda_delta']:+.2f} pp")
        c3.metric(t("kpi_wc", lang), f"${sim['wc_need_m']:.1f}M", f"Int +${sim['extra_interest_m']:.1f}M")
        c4.metric(t("kpi_cash_post", lang), f"{sim['post_cash_ratio']:.2f}x", f"{sim['cash_ratio_delta']:+.2f}x")
        c5.metric(t("kpi_regime", lang), t(v_key, lang), t(f"{v_key}_sub", lang))

        m4_dk = meta.get("M4", {}).get("pvalues", {})
        m4_fc = meta.get("M4", {}).get("fc_pvalues", {})
        gpr_p = bundle.get("gpr_projection", {})
        st.info(
            t(
                "layer_notice_body",
                lang,
                n_m4=meta.get("M4", {}).get("n_obs", 590),
                n_m3=meta.get("M3", {}).get("n_obs", 591),
                w_gprt=float(gpr_p.get("w_gprt", 0.6249)),
                w_gpra=float(gpr_p.get("w_gpra", 0.4616)),
                r2=float(gpr_p.get("r2", 0.9956)),
                p_lev_dk=_fmt_p(m4_dk, "gpr_x_lev"),
                p_lev_fc=_fmt_p(m4_fc, "gpr_x_lev"),
                p_cash_dk=_fmt_p(m4_dk, "gpr_x_cash"),
                p_cash_fc=_fmt_p(m4_fc, "gpr_x_cash"),
            )
        )

        # Base / Adverse / Severe Table
        st.markdown(f"### {t('sec_3case', lang)}")
        st.dataframe(three_case_df, use_container_width=True, hide_index=True)

        # Financial Impact Bridges
        st.markdown(f"### {t('sec_bridges', lang)}")
        b_tab1, b_tab2, b_tab3 = st.tabs([
            t("bridge_roic", lang),
            t("bridge_ebitda", lang),
            t("bridge_liquidity", lang),
        ])

        with b_tab1:
            x_r = ["Baz ROIC" if is_tr else "Baseline ROIC", "Petrol Şoku" if is_tr else "Oil Shock", "Kaldıraç Kalkanı" if is_tr else "Leverage Shield", "Nakit Kalkanı" if is_tr else "Cash Shield"]
            y_r = [base_roic, sim["roic_oil"], sim["roic_lev"], sim["roic_cash"]]
            t_r = [f"{base_roic:.1f}%", f"{sim['roic_oil']:+.2f}", f"{sim['roic_lev']:+.2f}", f"{sim['roic_cash']:+.2f}"]
            m_r = ["absolute", "relative", "relative", "relative"]
            if include_m5_gov:
                x_r.append("Deneysel M5 Gov" if is_tr else "Exp. M5 Gov")
                y_r.append(sim["roic_gov"])
                t_r.append(f"{sim['roic_gov']:+.2f}")
                m_r.append("relative")
            x_r.append("Stresli ROIC" if is_tr else "Stressed ROIC")
            y_r.append(0)
            t_r.append(f"{sim['stressed_roic']:.1f}%")
            m_r.append("total")

            fig_r = go.Figure(go.Waterfall(
                orientation="v", measure=m_r, x=x_r, y=y_r, text=t_r,
                textposition="outside", textfont=dict(color="#1E293B", size=11),
                increasing={"marker": {"color": "#0D9488"}}, decreasing={"marker": {"color": "#DC2626"}}, totals={"marker": {"color": "#1E3A8A"}},
            ))
            st.plotly_chart(_style_plotly(fig_r, y_title="ROIC (%)"), use_container_width=True)

        with b_tab2:
            x_e = [
                "Baz FAVÖK" if is_tr else "Base EBITDA",
                "Ampirik GPRT/GPRA" if is_tr else "Empirical GPR",
                "Ampirik Petrol/Bilanço" if is_tr else "Empirical Oil/BS",
                "Navlun (Kalibre)" if is_tr else "Freight (Calib.)",
                "Talep (Kalibre)" if is_tr else "Demand (Calib.)",
                "Kur/FX (Kalibre)" if is_tr else "FX (Calib.)",
                "Stresli FAVÖK" if is_tr else "Stressed EBITDA",
            ]
            emp_gpr = sim["eff_threat"] + sim["eff_act"]
            emp_bs = sim["eff_oil_ebitda"] + sim["eff_lev_ebitda"] + sim["eff_cash_ebitda"] + sim["eff_fx_ebitda"]
            y_e = [base_ebitda, emp_gpr, emp_bs, sim["ops_freight_pp"], sim["ops_demand_pp"], sim["ops_fx_pp"], 0]
            t_e = [f"{base_ebitda:.1f}%", f"{emp_gpr:+.2f}", f"{emp_bs:+.2f}", f"{sim['ops_freight_pp']:+.2f}", f"{sim['ops_demand_pp']:+.2f}", f"{sim['ops_fx_pp']:+.2f}", f"{sim['stressed_ebitda']:.1f}%"]
            fig_e = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "relative", "relative", "total"],
                x=x_e, y=y_e, text=t_e,
                textposition="outside", textfont=dict(color="#1E293B", size=11),
                increasing={"marker": {"color": "#0D9488"}}, decreasing={"marker": {"color": "#DC2626"}}, totals={"marker": {"color": "#1E3A8A"}},
            ))
            st.plotly_chart(_style_plotly(fig_e, y_title="EBITDA (%)"), use_container_width=True)

        with b_tab3:
            x_l = [
                "Başlangıç Nakit ($M)" if is_tr else "Starting Cash ($M)",
                f"İşletme Sermayesi (+{int(supply_delay_days)}g)" if is_tr else f"WC Drain (+{int(supply_delay_days)}d)",
                f"Ek Faiz (+{int(rate_shock_bps)}bp)" if is_tr else f"Extra Interest (+{int(rate_shock_bps)}bp)",
                "Şok Sonrası Nakit ($M)" if is_tr else "Post-Shock Cash ($M)",
            ]
            y_l = [sim["base_cash_m"], -sim["wc_need_m"], -sim["extra_interest_m"], 0]
            t_l = [f"${sim['base_cash_m']:.0f}M", f"-${sim['wc_need_m']:.1f}M", f"-${sim['extra_interest_m']:.1f}M", f"${sim['post_cash_m']:.0f}M"]
            fig_l = go.Figure(go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "total"],
                x=x_l, y=y_l, text=t_l,
                textposition="outside", textfont=dict(color="#1E293B", size=11),
                increasing={"marker": {"color": "#0D9488"}}, decreasing={"marker": {"color": "#DC2626"}}, totals={"marker": {"color": "#1E3A8A"}},
            ))
            st.plotly_chart(_style_plotly(fig_l, y_title="USD Millions ($M)"), use_container_width=True)

        # 2D Financial Sensitivity Heatmaps
        st.markdown(f"### {t('sec_sensitivity', lang)}")
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            levs, gprs, r_grid = compute_roic_sensitivity_matrix(bundle, oil_chg=oil_chg, cash_ratio=cash_ratio)
            fig_h1 = px.imshow(
                r_grid,
                x=[f"+{g:.1f} SD" for g in gprs],
                y=[f"{lv:.1f}x" for lv in levs],
                text_auto=".1f",
                color_continuous_scale="RdYlGn",
                aspect="auto",
            )
            fig_h1.update_layout(
                title="ROIC Δ (puan): Kaldıraç vs. GPR" if is_tr else "ROIC Δ (pp): Leverage vs. GPR Shock",
                height=340, margin=dict(t=42, b=30, l=40, r=20),
                paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#64748B", size=11),
            )
            st.plotly_chart(fig_h1, use_container_width=True)

        with s_col2:
            dels, bps_l, l_grid = compute_liquidity_sensitivity_matrix(
                revenue_ttm_m=base_ent["revenue_ttm_m"],
                base_cash_m=sim["base_cash_m"],
                current_liab_m=base_ent["current_liab_m"],
                total_debt_m=max(0.0, net_debt_ebitda * (base_ent["revenue_ttm_m"] * base_ebitda / 100.0) + sim["base_cash_m"]),
                floating_share=sim["floating_debt_share"],
            )
            fig_h2 = px.imshow(
                l_grid,
                x=[f"+{b} bp" for b in bps_l],
                y=[f"+{d} d" for d in dels],
                text_auto=".2f",
                color_continuous_scale="RdYlGn",
                aspect="auto",
            )
            fig_h2.update_layout(
                title="Şok Sonrası Nakit Oranı (x): Gecikme vs. Faiz" if is_tr else "Post-Shock Cash Ratio (x): Delay vs. Rate Shock",
                height=340, margin=dict(t=42, b=30, l=40, r=20),
                paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#64748B", size=11),
            )
            st.plotly_chart(fig_h2, use_container_width=True)

        # Departmental Boardroom Strategy Matrix
        st.markdown(f"### {t('sec_playbook', lang)}")
        act_df = pd.DataFrame(dept_actions)
        act_df.columns = ["Departman", "Önerilen Stratejik Aksiyon", "Tetikleyici Veri", "Analitik Dayanak"] if is_tr else ["Department", "Recommended Strategic Action", "Data Trigger", "Analytical Basis"]
        st.dataframe(act_df, use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 2: COMPANY RISK PROFILE
    # ==========================================================================
    with tab_company:
        st.markdown(f"### {t('comp_hdr', lang)}")
        if panel.empty:
            st.warning("Panel dataset not found.")
        else:
            default_tk_idx = tickers_list.index(sel_ticker) if sel_ticker in tickers_list else 0
            pick_tk = st.selectbox(
                t("comp_select", lang),
                tickers_list,
                index=default_tk_idx,
                format_func=lambda x: f"{x} — {panel[panel['ticker'] == x]['name'].iloc[0]} ({panel[panel['ticker'] == x]['market'].iloc[0]} | {panel[panel['ticker'] == x]['sector'].iloc[0]})",
            )
            prof = build_company_profile(panel, quality, ev_firm, pick_tk)
            lat = prof["latest"]
            avg10 = prof["ten_yr_avg"]
            qual = COMPANY_PROFILES.get(pick_tk, {})

            st.markdown(f"#### {prof['name']} (`{pick_tk}`) — {prof['market']} | {prof['sector']} | {'Son Çeyrek' if is_tr else 'Latest Quarter'}: `{prof['latest_quarter']}` ({prof['n_quarters']}q)")
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("EBITDA Margin", f"{lat['ebitda_margin']:.1f}%" if pd.notna(lat["ebitda_margin"]) else "n/a", f"10Y Avg {avg10['ebitda_margin']:.1f}%")
            k2.metric("ROIC (TTM)", f"{lat['roic']:.1f}%" if pd.notna(lat["roic"]) else "n/a", f"10Y Avg {avg10['roic']:.1f}%")
            k3.metric("Net Debt / EBITDA", f"{lat['net_debt_to_ebitda']:.2f}x" if pd.notna(lat["net_debt_to_ebitda"]) else "n/a", f"10Y Avg {avg10['net_debt_to_ebitda']:.2f}x")
            k4.metric("Cash Ratio", f"{lat['cash_ratio']:.2f}x" if pd.notna(lat["cash_ratio"]) else "n/a", f"10Y Avg {avg10['cash_ratio']:.2f}x")
            k5.metric("Current Ratio", f"{lat['current_ratio']:.2f}x" if pd.notna(lat["current_ratio"]) else "n/a")
            k6.metric("Resilience Index", f"{lat['resilience_index']:.1f}/100" if pd.notna(lat["resilience_index"]) else "n/a", f"10Y Avg {avg10['resilience_index']:.1f}")

            # 10Y Financial Trajectory
            st.markdown(f"#### {t('comp_fin_hdr', lang)}")
            ts = prof["ts"]
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(x=ts["quarter"], y=ts["ebitda_margin"], name="EBITDA Margin (%)", line=dict(color="#1E3A8A", width=2.4)))
            fig_ts.add_trace(go.Scatter(x=ts["quarter"], y=ts["roic"], name="ROIC (%)", line=dict(color="#0D9488", width=2.4)))
            fig_ts.add_trace(go.Scatter(x=ts["quarter"], y=ts["net_debt_to_ebitda"], name="Net Debt/EBITDA (x)", yaxis="y2", line=dict(color="#DC2626", width=1.8, dash="dot")))
            fig_ts.update_layout(
                yaxis2=dict(title="Net Debt / EBITDA (x)", overlaying="y", side="right", showgrid=False, tickfont=dict(color="#DC2626")),
            )
            st.plotly_chart(_style_plotly(fig_ts, y_title="Margin / ROIC (%)", height=360), use_container_width=True)

            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.markdown(f"#### {t('comp_peer_hdr', lang)}")
                st.dataframe(prof["peers"], use_container_width=True, hide_index=True)

            with col_p2:
                st.markdown(f"#### {t('comp_crisis_hdr', lang)}")
                if not prof["cars"].empty:
                    fig_c = px.bar(
                        prof["cars"],
                        x="event_label",
                        y="car_m1_p5",
                        color="car_m1_p5",
                        color_continuous_scale=["#DC2626", "#94A3B8", "#0D9488"],
                        text_auto=".1f",
                    )
                    fig_c.update_coloraxes(showscale=False)
                    st.plotly_chart(_style_plotly(fig_c, y_title="CAR [-1, +5] (%)", height=300), use_container_width=True)

            # Qualitative Exposure Card with Explicit Source, Date & Confidence
            if qual:
                st.markdown(f"#### {t('comp_qual_hdr', lang)}")
                l_key = "tr" if is_tr else "en"
                q_rows = [
                    ("İhracat & Coğrafi Pazarlar" if is_tr else "Geographic & Export Markets", qual["geo_markets"][l_key]),
                    ("Döviz Kuru Duyarlılığı" if is_tr else "FX Sensitivity", qual["fx_sensitivity"][l_key]),
                    ("Ticari Kısıtlama & Tarife Riski" if is_tr else "Trade Restrictions & Tariffs", qual["trade_restrictions"][l_key]),
                    ("Kritik Tedarik Zinciri" if is_tr else "Critical Supply Chain", qual["supply_chain"][l_key]),
                    ("Enerji & Hammadde Maliyetleri" if is_tr else "Energy & Raw Materials", qual["energy_raw"][l_key]),
                    ("Kurumsal Dayanıklılık Kaldıraçları" if is_tr else "Corporate Resilience Levers", qual["resilience_levers"][l_key]),
                ]
                st.dataframe(
                    pd.DataFrame(q_rows, columns=["Boyut" if is_tr else "Dimension", "Değerlendirme" if is_tr else "Assessment"]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    f"**{'Kaynak' if is_tr else 'Source'}:** {qual['source']}  |  **{'Tarih' if is_tr else 'As of'}:** `{qual['as_of']}`  |  **{'Güven Düzeyi' if is_tr else 'Confidence'}:** `{qual['confidence'][l_key]}`"
                )

            if prof["audit"]:
                st.markdown(f"#### {t('comp_audit_hdr', lang)}")
                st.dataframe(pd.DataFrame([prof["audit"]]), use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 3: HISTORICAL CRISIS COMPARISON
    # ==========================================================================
    with tab_crises:
        st.markdown(f"### {t('crisis_hdr', lang)}")
        st.info(t("crisis_mt_note", lang))
        if ev_firm.empty:
            st.warning("Event study outputs not found.")
        else:
            win_map = {
                "Shock Window [-1, +5 days]" if not is_tr else "Şok Penceresi [-1, +5 gün]": ("car_m1_p5", "mean_car_m1_p5"),
                "Pre-Event Anticipation [-5, -1 days]" if not is_tr else "Şok Öncesi [-5, -1 gün]": ("car_m5_m1", "mean_car_m5_m1"),
                "Post-Shock Adjustment [0, +20 days]" if not is_tr else "Şok Sonrası [0, +20 gün]": ("car_0_p20", "mean_car_0_p20"),
            }
            c_sel1, c_sel2 = st.columns(2)
            win_lbl = c_sel1.selectbox(t("crisis_window", lang), list(win_map.keys()))
            firm_col, sum_col = win_map[win_lbl]
            sec_focus = c_sel2.selectbox(t("crisis_sector_select", lang), ["Aviation", "Defense", "Energy", "Industrials"])

            # Heatmap: Event x Sector average CAR
            piv = ev_firm.pivot_table(index="event_label", columns="sector", values=firm_col, aggfunc="mean").round(2)
            fig_ev_hm = px.imshow(piv, text_auto=".2f", color_continuous_scale="RdYlGn", aspect="auto")
            fig_ev_hm.update_layout(
                title=f"{'6 Kriz × 4 Sektör Ortalama CAR (%)' if is_tr else '6 Verified Crises × 4 Sectors Mean CAR (%)'} — {win_lbl}",
                height=360, margin=dict(t=42, b=30, l=40, r=20),
                paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#64748B", size=11),
            )
            st.plotly_chart(fig_ev_hm, use_container_width=True)

            # Highlighted sector across all 6 shocks (BIST vs US)
            sub_sec = ev_firm[ev_firm["sector"] == sec_focus].groupby(["event_label", "market"], as_index=False)[firm_col].mean()
            fig_sb = px.bar(
                sub_sec,
                x="event_label",
                y=firm_col,
                color="market",
                barmode="group",
                color_discrete_map={"BIST": "#B81D24", "US": "#1B365D"},
                text_auto=".1f",
            )
            st.plotly_chart(_style_plotly(fig_sb, y_title=f"{sec_focus} CAR (%)", height=350), use_container_width=True)

            with st.expander("Sektör & Piyasa Çoklu Test Tablosu (BH FDR & Bonferroni)" if is_tr else "Sector × Market Multiple-Testing Summary (BH FDR & Bonferroni)"):
                st.dataframe(ev_sector.round(4), use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 4: SUPPLY CHAIN & GLOBAL CHOKEPOINT EXPOSURE MAP
    # ==========================================================================
    with tab_map:
        st.markdown(f"### {t('map_hdr', lang)}")
        l_key = "tr" if is_tr else "en"
        cp_df = pd.DataFrame([
            {
                "id": cp["id"],
                "name": cp["name"][l_key],
                "lat": cp["lat"],
                "lon": cp["lon"],
                "severity": cp["severity"],
                "share": cp["share_stat"][l_key],
                "sectors": ", ".join(cp["affected_sectors"]),
            }
            for cp in CHOKEPOINTS
        ])

        fig_geo = go.Figure(go.Scattergeo(
            lon=cp_df["lon"],
            lat=cp_df["lat"],
            text=cp_df["name"] + "<br>" + cp_df["share"],
            hoverinfo="text",
            mode="markers+text",
            textposition="top center",
            marker=dict(
                size=cp_df["severity"] * 0.28,
                color=cp_df["severity"],
                colorscale=[[0, "#D97706"], [1, "#B81D24"]],
                line=dict(width=1.5, color="#FFFFFF"),
                opacity=0.9,
            ),
        ))
        fig_geo.update_geos(
            projection_type="natural earth",
            showcountries=True, countrycolor="#CBD5E1",
            showcoastlines=True, coastlinecolor="#94A3B8",
            showland=True, landcolor="#F1F5F9",
            showocean=True, oceancolor="#E0F2FE",
            lataxis_range=[-15, 65], lonaxis_range=[-105, 145],
        )
        fig_geo.update_layout(height=420, margin=dict(t=10, b=10, l=0, r=0), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_geo, use_container_width=True)

        cp_names = [cp["name"][l_key] for cp in CHOKEPOINTS]
        sel_cp_idx = st.selectbox(t("map_select", lang), range(len(CHOKEPOINTS)), format_func=lambda i: cp_names[i])
        cp = CHOKEPOINTS[sel_cp_idx]

        mc1, mc2 = st.columns([1.15, 1.0])
        with mc1:
            st.markdown(f"#### 📍 {cp['name'][l_key]}")
            st.markdown(f"- **{'Stratejik Önem' if is_tr else 'Strategic Importance'}:** {cp['importance'][l_key]}")
            st.markdown(f"- **{'Küresel Ticaret Payı' if is_tr else 'Global Trade Share'}:** {cp['share_stat'][l_key]}")
            st.markdown(f"- **{'Aktif Jeopolitik Riskler' if is_tr else 'Active Geopolitical Risks'}:** {cp['risks'][l_key]}")
            st.markdown(f"- **{'Petrol, Gaz & Navlun Kanalları' if is_tr else 'Oil, Gas & Freight Channels'}:** {cp['channels'][l_key]}")
            st.markdown(f"- **{'Öncelikli Etkilenen Sektörler' if is_tr else 'Primary Exposed Sectors'}:** `{', '.join(cp['affected_sectors'])}`")

        with mc2:
            st.markdown(f"#### {t('map_exposed_firms', lang)}")
            if not panel.empty:
                exp_p = (
                    panel[panel["ticker"].isin(cp["exposed_tickers"])]
                    .groupby(["ticker", "market", "sector"], as_index=False)[
                        ["roic", "net_debt_to_ebitda", "cash_ratio", "resilience_index"]
                    ]
                    .mean(numeric_only=True)
                    .round(2)
                )
                if not ev_firm.empty and cp.get("event_id"):
                    ev_m = ev_firm[ev_firm["event_id"] == cp["event_id"]][["ticker", "car_m1_p5"]].rename(columns={"car_m1_p5": "Event CAR [-1,+5]%"})
                    exp_p = exp_p.merge(ev_m, on="ticker", how="left").round(2)
                st.dataframe(exp_p.sort_values("resilience_index"), use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 5: TURKEY RISK DASHBOARD
    # ==========================================================================
    with tab_turkey:
        st.markdown(f"### {t('tr_hdr', lang)}")
        st.info(t("tr_note", lang))
        tr_sum = build_turkey_risk_summary(panel, macro)

        if "macro_ts" in tr_sum:
            tc1, tc2, tc3, tc4 = st.columns(4)
            tc1.metric("GPRC_TUR (Latest)" if not is_tr else "GPRC_TUR (Son)", f"{tr_sum['latest_gprc_tur']:.2f}", f"Avg {tr_sum['avg_gprc_tur']:.2f}")
            tc2.metric("USD/TRY (Latest Q)" if not is_tr else "USD/TRY (Son Çeyrek)", f"{tr_sum['latest_usdtry']:.2f}")
            tc3.metric("Brent Crude ($/bbl)", f"${tr_sum['latest_brent']:.1f}")
            m2_b = bundle.get("m2", {}).get("params", {}).get("gprc_tur_x_bist", -1.851)
            tc4.metric("M2: GPRC_TUR × BIST", f"{m2_b:+.3f}** pp", "Driscoll-Kraay p=0.012")

            mts = tr_sum["macro_ts"]
            fig_tr = go.Figure()
            fig_tr.add_trace(go.Scatter(x=mts["quarter"], y=mts["gprc_tur"], name="Turkey GPR (GPRC_TUR)", line=dict(color="#B81D24", width=2.4)))
            if "usdtry" in mts.columns:
                fig_tr.add_trace(go.Scatter(x=mts["quarter"], y=mts["usdtry"], name="USD/TRY", yaxis="y2", line=dict(color="#1B365D", width=2.2, dash="dash")))
            fig_tr.update_layout(yaxis2=dict(title="USD/TRY", overlaying="y", side="right", showgrid=False, tickfont=dict(color="#1B365D")))
            st.plotly_chart(_style_plotly(fig_tr, y_title="GPRC_TUR Index", height=350), use_container_width=True)

        if "bist_vs_us" in tr_sum:
            rc1, rc2 = st.columns(2)
            with rc1:
                st.markdown("#### BIST vs. ABD 10 Yıllık Ortalamalar" if is_tr else "#### BIST vs. US 10-Year Averages")
                st.dataframe(tr_sum["bist_vs_us"], use_container_width=True, hide_index=True)
            with rc2:
                st.markdown("#### TMS 29 Enflasyon Muhasebesi Öncesi / Sonrası (BIST)" if is_tr else "#### Pre vs. Post TMS 29 Inflation Accounting (BIST)")
                st.dataframe(tr_sum["tms29_split"], use_container_width=True, hide_index=True)

            st.markdown("#### BIST 8 Şirket Dayanıklılık Sıralaması" if is_tr else "#### BIST 8 Companies Resilience Ranking")
            st.dataframe(tr_sum["bist_firms"], use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 6: EXECUTIVE REPORTS & EXPORT (PDF + EXCEL)
    # ==========================================================================
    with tab_reports:
        st.markdown(f"### {t('rep_hdr', lang)}")
        st.markdown(t("rep_sub", lang))

        pdf_bytes = generate_executive_pdf(
            entity_label=entity_label,
            sim_result=sim,
            three_case_df=three_case_df,
            actions=dept_actions,
            bundle=bundle,
            quality_df=quality,
            lang=lang,
        )
        xlsx_bytes = generate_excel_workbook(
            entity_label=entity_label,
            sim_result=sim,
            three_case_df=three_case_df,
            actions=dept_actions,
            panel_df=panel,
            ev_firm_df=ev_firm,
            quality_df=quality,
            lang=lang,
        )

        safe_tag = (sel_ticker or "Custom").replace(" ", "_")
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label=t("rep_btn_pdf", lang),
                data=pdf_bytes,
                file_name=f"GeoFin_Executive_Risk_Report_{safe_tag}_{lang.upper()}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                label=t("rep_btn_xlsx", lang),
                data=xlsx_bytes,
                file_name=f"GeoFin_Analytics_Workbook_{safe_tag}_{lang.upper()}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        st.markdown("#### " + ("Rapor İçerik Özeti & Veri Kalitesi Denetimi" if is_tr else "Report Scope Preview & Underlying Data Audit"))
        st.dataframe(three_case_df, use_container_width=True, hide_index=True)
        if not quality.empty:
            with st.expander("16 Şirket Otomatik Veri Kalitesi Denetimi (v2.2/v3.0)" if is_tr else "16-Company Automated Data Quality Audit (v2.2/v3.0)"):
                st.dataframe(quality, use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 7: ASK GEOFIN (DATA-GROUNDED ZERO-HALLUCINATION ASSISTANT)
    # ==========================================================================
    with tab_ask:
        st.markdown(f"### {t('ask_hdr', lang)}")
        st.caption(t("ask_sub", lang))

        sample_qs = (
            [
                "Petrol şokuna en kırılgan şirketler hangileri?",
                "Havacılık sektörü petrol ve savaş şokundan nasıl etkileniyor?",
                "ASELSAN neden farklı bir dayanıklılık profiline sahip?",
                "BIST ve ABD sanayi şirketlerini karşılaştır.",
                "Mevcut senaryodaki ana finansal kırılganlıklar neler?",
                "Model 4 sağlamlık ve veri kalitesi denetimi ne diyor?",
            ]
            if is_tr else
            [
                "Which companies are most vulnerable to an oil shock?",
                "How do oil and war shocks affect aviation companies?",
                "Why does ASELSAN have a different resilience profile?",
                "Compare BIST and US industrial companies.",
                "What are the main financial vulnerabilities in the current scenario?",
                "What do Model 4 robustness and the data quality audit show?",
            ]
        )

        if "ask_geofin_q" not in st.session_state:
            st.session_state["ask_geofin_q"] = ""

        chip_cols = st.columns(3)
        for idx, sq in enumerate(sample_qs):
            if chip_cols[idx % 3].button(sq, key=f"chip_{idx}", use_container_width=True):
                st.session_state["ask_geofin_q"] = sq

        user_q = st.text_input(
            "Query" if not is_tr else "Sorunuz",
            value=st.session_state["ask_geofin_q"],
            placeholder=t("ask_placeholder", lang),
        )
        if st.button(t("ask_btn", lang), type="primary") or user_q:
            if user_q.strip():
                res_q = answer_geofin_query(
                    user_q,
                    panel=panel,
                    ev_firm=ev_firm,
                    ev_sector=ev_sector,
                    quality=quality,
                    bundle=bundle,
                    sim_result=sim,
                    lang=lang,
                )
                st.markdown(res_q["answer"])
                if res_q.get("table") is not None and not res_q["table"].empty:
                    st.dataframe(res_q["table"], use_container_width=True, hide_index=True)
                if res_q.get("sources"):
                    st.caption(f"**{'Doğrulanan Kaynaklar' if is_tr else 'Verified Data Sources'}:** " + ", ".join(f"`{s}`" for s in res_q["sources"]))


if __name__ == "__main__":
    run_app()
