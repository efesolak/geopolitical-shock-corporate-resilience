"""
GeoFin Resilience Engine v3.1 Final — Integrated Financial Intelligence, Geopolitical Risk & Corporate Strategy Platform
Run with: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Re-export load_model_bundle for full backward compatibility
from app.analytics_engine import (
    COEF_PATH,
    MODEL_LEVERAGE_CAP,
    build_company_profile,
    build_data_reliability_indicator,
    build_three_case_comparison,
    build_turkey_risk_summary,
    compute_ebitda_oil_freight_sensitivity,
    compute_liquidity_sensitivity_matrix,
    compute_roic_sensitivity_matrix,
    generate_executive_summary,
    get_entity_baseline,
    load_model_bundle,
    load_workspace_data,
    run_scenario_simulation,
)
from app.ask_geofin import answer_geofin_query
from app.domain_data import CHOKEPOINTS, COMPANY_PROFILES, build_departmental_actions
from app.i18n import sec_label, t, tier_label
from app.report_exporter import generate_excel_workbook, generate_executive_pdf


def _style_plotly(fig: Any, y_title: str = "", x_title: str = "", height: int = 390) -> Any:
    fig.update_layout(
        height=height,
        margin=dict(t=34, b=32, l=35, r=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.92)",
        font=dict(color="#64748B", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        xaxis=dict(
            title=dict(text=x_title, font=dict(color="#64748B", size=11)) if x_title else None,
            showgrid=False, linecolor="#94A3B8", tickfont=dict(color="#64748B", size=11),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(color="#64748B", size=11)) if y_title else None,
            showgrid=True, gridcolor="rgba(148,163,184,0.25)", linecolor="#94A3B8",
            tickfont=dict(color="#64748B", size=11),
        ),
    )
    return fig


def _fmt_p(d: dict[str, Any], key: str) -> str:
    val = d.get(key)
    return "n/a" if val is None else f"{float(val):.3f}"


def _localize_3case_df(df: Any, is_tr: bool) -> Any:
    disp = df.copy()
    if not is_tr:
        return disp
    disp["Scenario"] = disp["Scenario"].replace({
        "Base Case": "Baz Senaryo",
        "Adverse Case (Active)": "Olumsuz Senaryo (Aktif)",
        "Severe Case (Tail Shock)": "Ağır Kriz Senaryosu",
    })
    disp["Regime"] = disp["Regime"].replace({
        "FORTRESS": "ZIRHLI",
        "RESILIENT": "DAYANIKLI",
        "MODERATE": "ORTA",
        "FRAGILE": "KIRILGAN",
    })
    return disp.rename(columns={
        "Scenario": "Senaryo",
        "Projected GPR (SD)": "GPR Şoku (SD)",
        "Oil Shock (%)": "Petrol Şoku (%)",
        "Supply Delay (d)": "Tedarik Gecikmesi (g)",
        "Stressed ROIC (%)": "Stresli ROIC (%)",
        "ROIC Δ (pp)": "ROIC Δ (puan)",
        "Stressed EBITDA (%)": "Stresli FAVÖK (%)",
        "EBITDA Δ (pp)": "FAVÖK Δ (puan)",
        "WC Cash Need ($M)": "Net İşl. Sermayesi ($M)",
        "Post Cash Ratio (x)": "Şok Sonrası Nakit (x)",
        "Post Net Debt/EBITDA": "Şok Sonrası Borç/FAVÖK",
        "Score (/100)": "Skor (/100)",
        "Regime": "Rejim",
    })


def _localize_peer_df(df: Any, is_tr: bool) -> Any:
    if not is_tr:
        return df.rename(columns={
            "ticker": "Ticker", "name": "Company", "market": "Market",
            "ebitda_margin": "EBITDA %", "roic": "ROIC %",
            "net_debt_to_ebitda": "Net Debt/EBITDA", "cash_ratio": "Cash Ratio",
            "current_ratio": "Current Ratio", "altman_z_em": "Altman Z''",
            "ccc_days": "CCC (d)", "resilience_index": "Resilience Index",
        })
    return df.rename(columns={
        "ticker": "Kod", "name": "Şirket", "market": "Piyasa",
        "ebitda_margin": "FAVÖK %", "roic": "ROIC %",
        "net_debt_to_ebitda": "Net Borç/FAVÖK", "cash_ratio": "Nakit Oranı",
        "current_ratio": "Cari Oran", "altman_z_em": "Altman Z''",
        "ccc_days": "Nakit Döngüsü (g)", "resilience_index": "Dayanıklılık Endeksi",
    })


def run_app() -> None:
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(
        page_title="GeoFin Resilience Engine v3.1 | Financial Intelligence & Risk Platform",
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
    max_q = bundle.get("max_completed_quarter", "2026Q3")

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

    # All 6 Verified Historical Shocks + Custom Scenario
    PRESETS = {
        "Custom Scenario" if not is_tr else "Özel Senaryo": (1.0, 1.0, 20.0, 10.0, 25.0, 250.0, -5.0, 12.0),
        "2018 TR-US Sanctions & Tariff Shock" if not is_tr else "2018 TR–ABD Kur & Tarife Gerilimi": (0.8, 0.2, 5.0, 30.0, 10.0, 600.0, -5.0, 8.0),
        "2022 Russia-Ukraine War" if not is_tr else "2022 Rusya–Ukrayna Savaşı": (2.2, 2.6, 45.0, 25.0, 40.0, 350.0, -10.0, 20.0),
        "2023 Middle East Conflict Escalation" if not is_tr else "2023 Orta Doğu Çatışması": (0.8, 1.9, 15.0, 10.0, 30.0, 150.0, -6.0, 14.0),
        "2024 Red Sea Chokepoint Strikes" if not is_tr else "2024 Kızıldeniz / Babülmendep Krizi": (0.8, 1.6, 10.0, 10.0, 85.0, 100.0, -5.0, 18.0),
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
        base_ent = get_entity_baseline(panel, sel_ticker, quality)

        preset_lbl = st.selectbox(t("sb_preset", lang), list(PRESETS.keys()))
        p_gprt, p_gpra, p_oil, p_fx, p_frt, p_bps, p_dem, p_del = PRESETS[preset_lbl]

        sec_keys = ["All 16 Firms (Pooled M3)", "Defense", "Aviation", "Energy", "Industrials"]
        default_sec_idx = sec_keys.index(base_ent["sector"]) if base_ent["sector"] in sec_keys else 0
        sector_choice = st.selectbox(
            t("sb_sector_cal", lang),
            sec_keys,
            index=default_sec_idx,
            format_func=lambda k: sec_label(k, lang),
        )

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
        base_ebitda = st.slider(t("sb_base_ebitda", lang), -10.0, 40.0, round(float(base_ent["base_ebitda"]), 1), 0.5)
        base_roic = st.slider(t("sb_base_roic", lang), -40.0, 50.0, round(float(base_ent["base_roic"]), 1), 0.5)
        net_debt_ebitda = st.slider(t("sb_lev", lang), -1.0, float(MODEL_LEVERAGE_CAP), round(float(base_ent["net_debt_ebitda"]), 1), 0.1)
        if sel_ticker and base_ent["leverage_display"] != f"{net_debt_ebitda:.2f}x":
            st.caption(
                f"{'Gerçek Raporlanan Borç/FAVÖK' if is_tr else 'Actual Reported Net Debt/EBITDA'}: **`{base_ent['leverage_display']}`** "
                f"| {'Model Sınırı' if is_tr else 'Model Cap'}: `{net_debt_ebitda:.1f}x`"
            )
        cash_ratio = st.slider(t("sb_cash", lang), 0.05, 1.50, round(float(min(1.50, max(0.05, base_ent["cash_ratio"]))), 2), 0.05)
        export_share = st.slider(t("sb_export", lang), 0.0, 1.0, round(float(base_ent["export_share"]), 2), 0.05)

        st.divider()
        st.header(t("sb_exp_hdr", lang))
        include_m5_gov = st.checkbox(t("sb_m5_toggle", lang), value=False)
        gov_score = st.slider(
            t("sb_gov_slider", lang, max_g=gov_max_obs),
            0.0, float(gov_slider_max), float(gov_med), 0.1,
            disabled=(not include_m5_gov),
        )

    # Preserve raw leverage for Baseline Health evaluation unless user edits custom profile
    raw_lev_for_sim = base_ent["raw_net_debt_ebitda"] if sel_ticker else net_debt_ebitda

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
        current_ratio=base_ent.get("current_ratio", 1.30),
        altman_z_em=base_ent.get("altman_z_em", 5.50),
        raw_net_debt_ebitda=raw_lev_for_sim,
        is_neg_ebitda_distress=base_ent.get("is_neg_ebitda_distress", False),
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
        current_ratio=base_ent.get("current_ratio", 1.30),
        altman_z_em=base_ent.get("altman_z_em", 5.50),
        raw_net_debt_ebitda=raw_lev_for_sim,
        is_neg_ebitda_distress=base_ent.get("is_neg_ebitda_distress", False),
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
    sel_reliability = build_data_reliability_indicator(panel, quality, sel_ticker, max_cutoff=max_q, lang=lang) if sel_ticker else None
    exec_summary = generate_executive_summary(
        entity_label=entity_sel,
        base_ent=base_ent,
        sim_result=sim,
        actions=dept_actions,
        reliability=sel_reliability,
        bundle=bundle,
        lang=lang,
    )

    roic_sens = compute_roic_sensitivity_matrix(bundle, oil_chg=oil_chg, cash_ratio=cash_ratio)
    liq_sens = compute_liquidity_sensitivity_matrix(
        revenue_ttm_m=base_ent["revenue_ttm_m"],
        base_cash_m=sim["base_cash_m"],
        current_liab_m=base_ent["current_liab_m"],
        total_debt_m=max(0.0, net_debt_ebitda * (base_ent["revenue_ttm_m"] * max(1.0, base_ebitda) / 100.0) + sim["base_cash_m"]),
        floating_share=sim["floating_debt_share"],
        base_ebitda_pct=base_ebitda,
    )
    ebitda_sens = compute_ebitda_oil_freight_sensitivity(
        bundle,
        sector_choice=sector_choice,
        dgpr=sim["dgpr"],
        net_debt_ebitda=net_debt_ebitda,
        cash_ratio=cash_ratio,
        export_share=export_share,
    )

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
        # Transparent Financial Integrity Alerts (PETKM N/M, OTKAR 41.2x, Ford missing debt)
        bw = base_ent.get("baseline_warning")
        if bw == "negative_ebitda_distress":
            st.error(t(
                "warn_neg_ebitda", lang,
                ticker=base_ent["ticker"],
                ebitda_m=base_ent["ebitda_ttm_m"],
                nd_m=base_ent["net_debt_m"],
                cap=MODEL_LEVERAGE_CAP,
            ))
        elif bw == "leverage_capped":
            st.warning(t(
                "warn_lev_capped", lang,
                ticker=base_ent["ticker"],
                raw_lev=base_ent["raw_net_debt_ebitda"],
                nd_m=base_ent["net_debt_m"],
                ebitda_m=base_ent["ebitda_ttm_m"],
                cap=MODEL_LEVERAGE_CAP,
            ))
        elif bw == "missing_debt":
            st.warning(t(
                "warn_missing_debt", lang,
                ticker=base_ent["ticker"],
                cov=base_ent["debt_coverage_pct"],
            ))

        # STRICT SEPARATION: Baseline Financial Health vs. Scenario Impact
        st.markdown(f"#### {t('hdr_baseline_vs_impact', lang)}")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric(
            t("kpi_base_health", lang),
            tier_label(sim["baseline_tier"], lang),
            f"{sim['baseline_score']:.1f}/100 ({'Sıfır Şok' if is_tr else 'Zero Shock'})",
        )
        c2.metric(
            t("kpi_post_health", lang),
            tier_label(sim["verdict_code"], lang),
            f"{sim['resilience_score']:.1f}/100 ({sim['score_delta']:+.1f})",
        )
        c3.metric(t("kpi_roic", lang), f"{sim['stressed_roic']:.1f}%", f"{sim['roic_delta']:+.2f} pp")
        c4.metric(t("kpi_ebitda", lang), f"{sim['stressed_ebitda']:.1f}%", f"{sim['total_ebitda_delta']:+.2f} pp")
        c5.metric(t("kpi_wc", lang), f"${sim['wc_need_m']:.1f}M", f"{'Faiz' if is_tr else 'Int'} +${sim['extra_interest_m']:.1f}M")
        c6.metric(t("kpi_cash_post", lang), f"{sim['post_cash_ratio']:.2f}x", f"{'Borç/FAVÖK' if is_tr else 'ND/EB'}: {sim['post_leverage_display']}")

        m4_dk = meta.get("M4", {}).get("pvalues", {})
        m4_fc = meta.get("M4", {}).get("fc_pvalues", {})
        gpr_p = bundle.get("gpr_projection", {})
        st.info(
            t(
                "layer_notice_body",
                lang,
                n_m4=meta.get("M4", {}).get("n_obs", 541),
                n_m3=meta.get("M3", {}).get("n_obs", 542),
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
        st.dataframe(_localize_3case_df(three_case_df, is_tr), use_container_width=True, hide_index=True)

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
            st.plotly_chart(_style_plotly(fig_e, y_title="FAVÖK Marjı (%)" if is_tr else "EBITDA Margin (%)"), use_container_width=True)

        with b_tab3:
            x_l = [
                "Başlangıç Nakit ($M)" if is_tr else "Starting Cash ($M)",
                f"Net İşl. Sermayesi (+{int(supply_delay_days)}g)" if is_tr else f"NWC Drain (+{int(supply_delay_days)}d)",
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
            st.plotly_chart(_style_plotly(fig_l, y_title="Milyon USD ($M)" if is_tr else "USD Millions ($M)"), use_container_width=True)

        # 3 Sensitivity Heatmaps
        st.markdown(f"### {t('sec_sensitivity', lang)}")
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            levs, gprs, r_grid = roic_sens
            fig_h1 = px.imshow(
                r_grid, x=[f"+{g:.1f} SD" for g in gprs], y=[f"{lv:.1f}x" for lv in levs],
                text_auto=".1f", color_continuous_scale="RdYlGn", aspect="auto",
                labels=dict(x="GPR Şoku" if is_tr else "GPR Shock", y="Kaldıraç" if is_tr else "Leverage"),
            )
            fig_h1.update_layout(title="ROIC Δ: Kaldıraç × GPR" if is_tr else "ROIC Δ: Leverage × GPR", height=320, margin=dict(t=42, b=30, l=35, r=15), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#64748B", size=10.5))
            st.plotly_chart(fig_h1, use_container_width=True)

        with s_col2:
            dels, bps_l, l_grid = liq_sens
            fig_h2 = px.imshow(
                l_grid, x=[f"+{b}" for b in bps_l], y=[f"+{d}{'g' if is_tr else 'd'}" for d in dels],
                text_auto=".2f", color_continuous_scale="RdYlGn", aspect="auto",
                labels=dict(x="Faiz (+bp)" if is_tr else "Rates (+bps)", y="Gecikme" if is_tr else "Delay"),
            )
            fig_h2.update_layout(title="Nakit Oranı: Gecikme × Faiz" if is_tr else "Cash Ratio: Delay × Rates", height=320, margin=dict(t=42, b=30, l=35, r=15), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#64748B", size=10.5))
            st.plotly_chart(fig_h2, use_container_width=True)

        with s_col3:
            oils, frts, e_grid = ebitda_sens
            fig_h3 = px.imshow(
                e_grid, x=[f"+{f}%" for f in frts], y=[f"{o:+d}%" for o in oils],
                text_auto=".1f", color_continuous_scale="RdYlGn", aspect="auto",
                labels=dict(x="Navlun" if is_tr else "Freight", y="Brent Petrol" if is_tr else "Brent Oil"),
            )
            fig_h3.update_layout(title="FAVÖK Δ: Petrol × Navlun" if is_tr else "EBITDA Δ: Oil × Freight", height=320, margin=dict(t=42, b=30, l=35, r=15), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#64748B", size=10.5))
            st.plotly_chart(fig_h3, use_container_width=True)

        # Full-Text Boardroom Strategy Cards
        st.markdown(f"### {t('sec_playbook', lang)}")
        for a in dept_actions:
            with st.container(border=True):
                st.markdown(f"**{a['dept']}** &nbsp;|&nbsp; `{a['trigger']}`")
                st.markdown(a["action"])
                st.caption(f"{'Analitik Dayanak' if is_tr else 'Analytical Basis'}: {a['basis']}")

    # ==========================================================================
    # TAB 2: COMPANY FINANCIAL SCORECARD, DATA RELIABILITY & RISK PROFILE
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
                format_func=lambda x: f"{x} — {panel[panel['ticker'] == x]['name'].iloc[0]} ({panel[panel['ticker'] == x]['market'].iloc[0]} | {sec_label(panel[panel['ticker'] == x]['sector'].iloc[0], lang)})",
            )
            prof = build_company_profile(panel, quality, ev_firm, pick_tk, lang=lang)
            be = prof["base_ent"]
            bh = prof["baseline_health"]
            rel = prof["reliability"]
            qual = COMPANY_PROFILES.get(pick_tk, {})

            st.markdown(
                f"#### {prof['name']} (`{pick_tk}`) — {prof['market']} | {sec_label(prof['sector'], lang)} | "
                f"{'Sektör Sırası' if is_tr else 'Sector Rank'}: **{prof['sector_rank']}** | "
                f"{'Mevcut Sağlık' if is_tr else 'Baseline Health'}: **{tier_label(bh['tier'], lang)} ({bh['score']:.1f}/100)**"
            )

            # Data Reliability Indicator Strip
            st.markdown(f"##### 🛡️ {t('comp_reliability_hdr', lang)}")
            r1, r2, r3, r4, r5 = st.columns(5)
            r1.metric("Güvenilirlik" if is_tr else "Reliability", rel["reliability_badge"])
            r2.metric("Veri Kapsamı" if is_tr else "Data Coverage", f"{rel['coverage_pct']:.1f}%", f"{'Borç' if is_tr else 'Debt'}: {rel['debt_coverage_pct']:.1f}%")
            r3.metric("Dönem Sayısı" if is_tr else "Quarters", rel["quarters_str"], rel["span_str"])
            r4.metric("Birincil Kaynak" if is_tr else "Primary Source", "İş Yatırım USD" if prof["market"] == "BIST" else "SEC EDGAR XBRL")
            r5.metric("Eksik / Not" if is_tr else "Missing / Flags", "Yok" if (is_tr and not rel["has_missing_data"]) else ("None" if not rel["has_missing_data"] else ("Notlu" if is_tr else "Flagged")))
            if rel["has_missing_data"]:
                st.caption(f"⚠️ **{'Veri Notu' if is_tr else 'Data Notes'}:** {rel['missing_data']}")

            # Company Financial Scorecard Table
            st.markdown(f"#### 📋 {t('comp_scorecard_hdr', lang)}")
            if be["is_neg_ebitda_distress"]:
                st.error(t("warn_neg_ebitda", lang, ticker=pick_tk, ebitda_m=be["ebitda_ttm_m"], nd_m=be["net_debt_m"], cap=MODEL_LEVERAGE_CAP))
            elif be["is_leverage_capped"]:
                st.warning(t("warn_lev_capped", lang, ticker=pick_tk, raw_lev=be["raw_net_debt_ebitda"], nd_m=be["net_debt_m"], ebitda_m=be["ebitda_ttm_m"], cap=MODEL_LEVERAGE_CAP))

            st.dataframe(prof["scorecard_df"], use_container_width=True, hide_index=True)

            # 10-Year Historical Financial Trajectory
            st.markdown(f"#### {t('comp_fin_hdr', lang)}")
            ts = prof["ts"]
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(x=ts["quarter"], y=ts["ebitda_margin"], name="FAVÖK Marjı (%)" if is_tr else "EBITDA Margin (%)", line=dict(color="#1E3A8A", width=2.4)))
            fig_ts.add_trace(go.Scatter(x=ts["quarter"], y=ts["roic"], name="ROIC (%)", line=dict(color="#0D9488", width=2.4)))
            fig_ts.add_trace(go.Scatter(x=ts["quarter"], y=ts["net_debt_to_ebitda"], name="Net Borç/FAVÖK (x)" if is_tr else "Net Debt/EBITDA (x)", yaxis="y2", line=dict(color="#DC2626", width=1.8, dash="dot")))
            fig_ts.update_layout(yaxis2=dict(title="Net Borç / FAVÖK (x)" if is_tr else "Net Debt / EBITDA (x)", overlaying="y", side="right", showgrid=False, tickfont=dict(color="#DC2626")))
            st.plotly_chart(_style_plotly(fig_ts, y_title="Marj / ROIC (%)" if is_tr else "Margin / ROIC (%)", height=350), use_container_width=True)

            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.markdown(f"#### {t('comp_peer_hdr', lang)}")
                st.dataframe(_localize_peer_df(prof["peers"], is_tr), use_container_width=True, hide_index=True)

            with col_p2:
                st.markdown(f"#### {t('comp_crisis_hdr', lang)}")
                if not prof["cars"].empty:
                    fig_c = px.bar(
                        prof["cars"], x="event_label", y="car_m1_p5", color="car_m1_p5",
                        color_continuous_scale=["#DC2626", "#94A3B8", "#0D9488"], text_auto=".1f",
                    )
                    fig_c.update_coloraxes(showscale=False)
                    fig_c.update_traces(textposition="outside", cliponaxis=False)
                    max_car = float(prof["cars"]["car_m1_p5"].max()) if len(prof["cars"]) else 10.0
                    min_car = float(prof["cars"]["car_m1_p5"].min()) if len(prof["cars"]) else -5.0
                    fig_c.update_yaxes(range=[min(min_car * 1.28, -2.0), max(max_car * 1.28, 3.0)])
                    st.plotly_chart(_style_plotly(fig_c, y_title="CAR [-1, +5] (%)", height=315), use_container_width=True)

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
                st.dataframe(pd.DataFrame(q_rows, columns=["Boyut" if is_tr else "Dimension", "Değerlendirme" if is_tr else "Assessment"]), use_container_width=True, hide_index=True)
                st.caption(f"**{'Kaynak' if is_tr else 'Source'}:** {qual['source']}  |  **{'Tarih' if is_tr else 'As of'}:** `{qual['as_of']}`  |  **{'Güven Düzeyi' if is_tr else 'Confidence'}:** `{qual['confidence'][l_key]}`")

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
                "Shock Window [-1, +5 days]" if not is_tr else "Şok Penceresi [-1, +5 gün]": "car_m1_p5",
                "Pre-Event Anticipation [-5, -1 days]" if not is_tr else "Şok Öncesi [-5, -1 gün]": "car_m5_m1",
                "Post-Shock Adjustment [0, +20 days]" if not is_tr else "Şok Sonrası [0, +20 gün]": "car_0_p20",
            }
            c_sel1, c_sel2 = st.columns(2)
            win_lbl = c_sel1.selectbox(t("crisis_window", lang), list(win_map.keys()))
            firm_col = win_map[win_lbl]
            sec_focus = c_sel2.selectbox(t("crisis_sector_select", lang), ["Aviation", "Defense", "Energy", "Industrials"], format_func=lambda k: sec_label(k, lang))

            piv = ev_firm.pivot_table(index="event_label", columns="sector", values=firm_col, aggfunc="mean").round(2)
            if is_tr:
                piv = piv.rename(columns={k: sec_label(k, "tr") for k in piv.columns})
            fig_ev_hm = px.imshow(
                piv, text_auto=".2f", color_continuous_scale="RdYlGn", aspect="auto",
                labels=dict(x="Sektör" if is_tr else "Sector", y="Jeopolitik Kriz" if is_tr else "Geopolitical Crisis"),
            )
            fig_ev_hm.update_layout(
                title=f"{'6 Kriz × 4 Sektör Ortalama CAR (%)' if is_tr else '6 Verified Crises × 4 Sectors Mean CAR (%)'} — {win_lbl}",
                height=360, margin=dict(t=42, b=30, l=40, r=20), paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#64748B", size=11),
            )
            st.plotly_chart(fig_ev_hm, use_container_width=True)

            sub_sec = ev_firm[ev_firm["sector"] == sec_focus].groupby(["event_label", "market"], as_index=False)[firm_col].mean()
            fig_sb = px.bar(
                sub_sec, x="event_label", y=firm_col, color="market", barmode="group",
                color_discrete_map={"BIST": "#B81D24", "US": "#1B365D"}, text_auto=".1f",
                labels={"market": "Piyasa" if is_tr else "Market", "event_label": ""},
            )
            st.plotly_chart(_style_plotly(fig_sb, y_title=f"{sec_label(sec_focus, lang)} CAR (%)", height=350), use_container_width=True)

            with st.expander("Sektör & Piyasa Çoklu Test Tablosu (BH FDR & Bonferroni)" if is_tr else "Sector × Market Multiple-Testing Summary (BH FDR & Bonferroni)"):
                st.dataframe(ev_sector.round(4), use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 4: SUPPLY CHAIN & GLOBAL CHOKEPOINT EXPOSURE MAP
    # ==========================================================================
    with tab_map:
        st.markdown(f"### {t('map_hdr', lang)}")
        l_key = "tr" if is_tr else "en"
        cp_df = pd.DataFrame([
            {"id": cp["id"], "name": cp["name"][l_key], "lat": cp["lat"], "lon": cp["lon"], "severity": cp["severity"], "share": cp["share_stat"][l_key]}
            for cp in CHOKEPOINTS
        ])

        fig_geo = go.Figure(go.Scattergeo(
            lon=cp_df["lon"], lat=cp_df["lat"], text=cp_df["name"] + "<br>" + cp_df["share"],
            hoverinfo="text", mode="markers+text", textposition="top center",
            marker=dict(size=cp_df["severity"] * 0.28, color=cp_df["severity"], colorscale=[[0, "#D97706"], [1, "#B81D24"]], line=dict(width=1.5, color="#FFFFFF"), opacity=0.9),
        ))
        fig_geo.update_geos(
            projection_type="natural earth", showcountries=True, countrycolor="#CBD5E1",
            showcoastlines=True, coastlinecolor="#94A3B8", showland=True, landcolor="#F1F5F9",
            showocean=True, oceancolor="#E0F2FE", lataxis_range=[-15, 65], lonaxis_range=[-105, 145],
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
            st.markdown(f"- **{'Öncelikli Etkilenen Sektörler' if is_tr else 'Primary Exposed Sectors'}:** `{', '.join(sec_label(s, lang) for s in cp['affected_sectors'])}`")

        with mc2:
            st.markdown(f"#### {t('map_exposed_firms', lang)}")
            if not panel.empty:
                exp_p = (
                    panel[panel["ticker"].isin(cp["exposed_tickers"])]
                    .groupby(["ticker", "market", "sector"], as_index=False)[["roic", "net_debt_to_ebitda", "cash_ratio", "resilience_index"]]
                    .mean(numeric_only=True)
                    .round(2)
                )
                if not ev_firm.empty and cp.get("event_id"):
                    ev_m = ev_firm[ev_firm["event_id"] == cp["event_id"]][["ticker", "car_m1_p5"]].rename(columns={"car_m1_p5": "Kriz CAR [-1,+5]%" if is_tr else "Event CAR [-1,+5]%"})
                    exp_p = exp_p.merge(ev_m, on="ticker", how="left").round(2)
                exp_p = exp_p.sort_values("resilience_index")
                if is_tr:
                    exp_p["sector"] = exp_p["sector"].map(lambda s: sec_label(s, "tr"))
                    exp_p = exp_p.rename(columns={"ticker": "Kod", "market": "Piyasa", "sector": "Sektör", "roic": "ROIC %", "net_debt_to_ebitda": "Borç/FAVÖK", "cash_ratio": "Nakit Oranı", "resilience_index": "Dayanıklılık"})
                st.dataframe(exp_p, use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 5: TURKEY RISK DASHBOARD
    # ==========================================================================
    with tab_turkey:
        st.markdown(f"### {t('tr_hdr', lang)}")
        st.info(t("tr_note", lang))
        tr_sum = build_turkey_risk_summary(panel, macro)

        if "macro_ts" in tr_sum:
            m2_blk = bundle.get("m2", {})
            m2_b = float(m2_blk.get("params", {}).get("gprc_tur_x_bist", -1.851))
            m2_p = float(m2_blk.get("pvalues", {}).get("gprc_tur_x_bist", 0.012))

            tc1, tc2, tc3, tc4 = st.columns(4)
            tc1.metric("GPRC_TUR (Son)" if is_tr else "GPRC_TUR (Latest)", f"{tr_sum['latest_gprc_tur']:.2f}", f"{'Ort.' if is_tr else 'Avg'} {tr_sum['avg_gprc_tur']:.2f}")
            tc2.metric("USD/TRY (Son Çeyrek)" if is_tr else "USD/TRY (Latest Q)", f"{tr_sum['latest_usdtry']:.2f}")
            tc3.metric("Brent Petrol ($/varil)" if is_tr else "Brent Crude ($/bbl)", f"${tr_sum['latest_brent']:.1f}")
            tc4.metric("M2: GPRC_TUR × BIST", f"{m2_b:+.3f}** pp", f"Driscoll-Kraay p={m2_p:.3f}")

            mts = tr_sum["macro_ts"]
            fig_tr = go.Figure()
            fig_tr.add_trace(go.Scatter(x=mts["quarter"], y=mts["gprc_tur"], name="Türkiye GPR (GPRC_TUR)" if is_tr else "Turkey GPR (GPRC_TUR)", line=dict(color="#B81D24", width=2.4)))
            if "usdtry" in mts.columns:
                fig_tr.add_trace(go.Scatter(x=mts["quarter"], y=mts["usdtry"], name="USD/TRY", yaxis="y2", line=dict(color="#1B365D", width=2.2, dash="dash")))
            fig_tr.update_layout(yaxis2=dict(title="USD/TRY", overlaying="y", side="right", showgrid=False, tickfont=dict(color="#1B365D")))
            st.plotly_chart(_style_plotly(fig_tr, y_title="GPRC_TUR Endeksi" if is_tr else "GPRC_TUR Index", height=350), use_container_width=True)

        if "bist_vs_us" in tr_sum:
            rc1, rc2 = st.columns(2)
            with rc1:
                st.markdown("#### BIST vs. ABD 10 Yıllık Ortalamalar" if is_tr else "#### BIST vs. US 10-Year Averages")
                bvu = tr_sum["bist_vs_us"].copy()
                if is_tr:
                    bvu["Market"] = bvu["Market"].replace({"BIST (8 Firms)": "BIST (8 Şirket)", "US Peers (8 Firms)": "ABD Rakipleri (8 Şirket)"})
                    bvu = bvu.rename(columns={"Market": "Piyasa", "Avg EBITDA Margin (%)": "Ort. FAVÖK (%)", "Avg ROIC (%)": "Ort. ROIC (%)", "Avg Net Debt/EBITDA (x)": "Ort. Borç/FAVÖK", "Avg Cash Ratio (x)": "Ort. Nakit Oranı", "Avg Resilience Index": "Ort. Dayanıklılık"})
                st.dataframe(bvu, use_container_width=True, hide_index=True)
            with rc2:
                st.markdown("#### TMS 29 Enflasyon Muhasebesi Öncesi / Sonrası (BIST)" if is_tr else "#### Pre vs. Post TMS 29 Inflation Accounting (BIST)")
                t29 = tr_sum["tms29_split"].copy()
                if is_tr:
                    t29["Regime"] = t29["Regime"].replace({"Pre-TMS 29 (2016Q1–2023Q3)": "TMS 29 Öncesi (2016Q1–2023Q3)", "TMS 29 Regime (2023Q4–2026Q3)": "TMS 29 Dönemi (2023Q4–2026Q3)"})
                    t29 = t29.rename(columns={"Regime": "Muhasebe Rejimi", "Obs": "Gözlem", "EBITDA Margin (%)": "FAVÖK (%)", "ROIC (%)": "ROIC (%)", "Net Debt/EBITDA (x)": "Borç/FAVÖK", "Cash Ratio (x)": "Nakit Oranı"})
                st.dataframe(t29, use_container_width=True, hide_index=True)

            st.markdown("#### BIST 8 Şirket Dayanıklılık Sıralaması" if is_tr else "#### BIST 8 Companies Resilience Ranking")
            bf = tr_sum["bist_firms"].copy()
            if is_tr:
                bf["sector"] = bf["sector"].map(lambda s: sec_label(s, "tr"))
                bf = bf.rename(columns={"ticker": "Kod", "name": "Şirket", "sector": "Sektör", "ebitda_margin": "FAVÖK %", "roic": "ROIC %", "net_debt_to_ebitda": "Borç/FAVÖK", "cash_ratio": "Nakit Oranı", "export_share_est": "İhracat Payı", "resilience_index": "Dayanıklılık Endeksi"})
            st.dataframe(bf, use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 6: EXECUTIVE SUMMARY GENERATOR & BOARDROOM REPORT EXPORT
    # ==========================================================================
    with tab_reports:
        st.markdown(f"### {t('rep_hdr', lang)}")
        st.markdown(t("rep_sub", lang))

        # Auto-Generated 5-Section Executive Summary Brief
        with st.container(border=True):
            st.markdown(exec_summary["markdown"])

        pdf_bytes = generate_executive_pdf(
            entity_label=entity_sel,
            sim_result=sim,
            three_case_df=three_case_df,
            actions=dept_actions,
            bundle=bundle,
            quality_df=quality,
            entity_baseline=base_ent,
            reliability=sel_reliability,
            roic_sens_grid=roic_sens,
            liq_sens_grid=liq_sens,
            lang=lang,
        )
        xlsx_bytes = generate_excel_workbook(
            entity_label=entity_sel,
            sim_result=sim,
            three_case_df=three_case_df,
            actions=dept_actions,
            panel_df=panel,
            ev_firm_df=ev_firm,
            quality_df=quality,
            roic_sens_grid=roic_sens,
            liq_sens_grid=liq_sens,
            lang=lang,
        )

        safe_tag = (sel_ticker or "Custom").replace(" ", "_")
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(label=t("rep_btn_pdf", lang), data=pdf_bytes, file_name=f"GeoFin_Executive_Report_{safe_tag}_{lang.upper()}.pdf", mime="application/pdf", use_container_width=True)
        with dl2:
            st.download_button(label=t("rep_btn_xlsx", lang), data=xlsx_bytes, file_name=f"GeoFin_Analytics_Workbook_{safe_tag}_{lang.upper()}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
        with dl3:
            st.download_button(label=t("rep_btn_md", lang), data=exec_summary["markdown"].encode("utf-8"), file_name=f"GeoFin_Executive_Brief_{safe_tag}_{lang.upper()}.md", mime="text/markdown", use_container_width=True)

        st.markdown("#### " + ("Senaryo Özeti & Veri Güvenilirlik Denetimi" if is_tr else "Scenario Preview & Data Reliability Audit"))
        st.dataframe(_localize_3case_df(three_case_df, is_tr), use_container_width=True, hide_index=True)
        if not quality.empty:
            with st.expander("16 Şirket Otomatik Veri Kalitesi Denetimi (v3.1)" if is_tr else "16-Company Automated Data Quality Audit (v3.1)"):
                st.dataframe(quality, use_container_width=True, hide_index=True)

    # ==========================================================================
    # TAB 7: ASK GEOFIN
    # ==========================================================================
    with tab_ask:
        st.markdown(f"### {t('ask_hdr', lang)}")
        st.caption(t("ask_sub", lang))

        sample_qs = (
            [
                "Hürmüz Boğazı krizi hangi şirketleri etkiler?",
                "PETKM Net Borç/FAVÖK neden N/M görünüyor?",
                "ASELSAN neden farklı bir dayanıklılık profiline sahip?",
                "BIST ve ABD sanayi şirketlerini karşılaştır.",
                "Mevcut senaryodaki ana finansal kırılganlıklar neler?",
                "Model 4 sağlamlık ve veri kalitesi denetimi ne diyor?",
            ]
            if is_tr else
            [
                "Which companies are exposed to the Strait of Hormuz?",
                "Why is PETKM Net Debt/EBITDA marked N/M?",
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

        user_q = st.text_input("Query" if not is_tr else "Sorunuz", value=st.session_state["ask_geofin_q"], placeholder=t("ask_placeholder", lang))
        if st.button(t("ask_btn", lang), type="primary") or user_q:
            if user_q.strip():
                res_q = answer_geofin_query(
                    user_q, panel=panel, ev_firm=ev_firm, ev_sector=ev_sector, quality=quality, bundle=bundle, sim_result=sim, lang=lang,
                )
                st.markdown(res_q["answer"])
                if res_q.get("table") is not None and not res_q["table"].empty:
                    st.dataframe(res_q["table"], use_container_width=True, hide_index=True)
                if res_q.get("sources"):
                    st.caption(f"**{'Doğrulanan Kaynaklar' if is_tr else 'Verified Data Sources'}:** " + ", ".join(f"`{s}`" for s in res_q["sources"]))


if __name__ == "__main__":
    run_app()
