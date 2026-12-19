"""
GeoFin Resilience Engine v4.0 Final — Complete 8-Section Executive PDF & 6-Sheet Excel Exporter
Zero native OS dependencies (ReportLab + Matplotlib bundled DejaVuSans UTF-8 fonts).
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from app.domain_data import COMPANY_PROFILES


def _register_unicode_fonts() -> tuple[str, str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    reg_path = ttf_dir / "DejaVuSans.ttf"
    bold_path = ttf_dir / "DejaVuSans-Bold.ttf"
    if reg_path.exists() and bold_path.exists():
        if "GeoFinSans" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("GeoFinSans", str(reg_path)))
        if "GeoFinSansBold" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("GeoFinSansBold", str(bold_path)))
        return "GeoFinSans", "GeoFinSansBold"
    return "Helvetica", "Helvetica-Bold"


def generate_executive_pdf(
    *,
    entity_label: str,
    sim_result: dict[str, Any],
    three_case_df: pd.DataFrame,
    actions: list[dict[str, str]],
    bundle: dict[str, Any],
    quality_df: pd.DataFrame,
    entity_baseline: dict[str, Any] | None = None,
    reliability: dict[str, Any] | None = None,
    roic_sens_grid: tuple[list[float], list[float], np.ndarray] | None = None,
    liq_sens_grid: tuple[list[int], list[int], np.ndarray] | None = None,
    lang: str = "en",
) -> bytes:
    """Build a complete 8-section Executive Risk Assessment Report PDF in EN or TR."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    is_tr = str(lang).lower().startswith("tr")
    f_reg, f_bold = _register_unicode_fonts()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=14 * mm, rightMargin=14 * mm, topMargin=13 * mm, bottomMargin=13 * mm,
        title="GeoFin Executive Risk Assessment Report",
    )

    navy = colors.HexColor("#0F172A")
    blue = colors.HexColor("#1E3A8A")
    crimson = colors.HexColor("#B81D24")
    teal = colors.HexColor("#0D9488")
    slate = colors.HexColor("#475569")
    light_bg = colors.HexColor("#F8FAFC")
    border_c = colors.HexColor("#CBD5E1")

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("GFTitle", parent=styles["Normal"], fontName=f_bold, fontSize=14.2, leading=18, textColor=colors.white)
    s_sub = ParagraphStyle("GFSub", parent=styles["Normal"], fontName=f_reg, fontSize=8.0, leading=11, textColor=colors.HexColor("#CBD5E1"))
    s_h2 = ParagraphStyle("GFH2", parent=styles["Normal"], fontName=f_bold, fontSize=9.6, leading=13, textColor=navy, spaceBefore=6.5, spaceAfter=2.5)
    s_body = ParagraphStyle("GFBody", parent=styles["Normal"], fontName=f_reg, fontSize=7.9, leading=11.2, textColor=colors.HexColor("#1E293B"))
    s_cell = ParagraphStyle("GFCell", parent=styles["Normal"], fontName=f_reg, fontSize=7.1, leading=9.5, textColor=colors.HexColor("#0F172A"))
    s_cell_b = ParagraphStyle("GFCellB", parent=styles["Normal"], fontName=f_bold, fontSize=7.2, leading=9.5, textColor=colors.white)
    s_note = ParagraphStyle("GFNote", parent=styles["Normal"], fontName=f_reg, fontSize=7.0, leading=9.8, textColor=slate)

    story = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    max_q = bundle.get("max_completed_quarter", "2026Q3")
    tier_tr = {"FORTRESS": "ZIRHLI", "RESILIENT": "DAYANIKLI", "MODERATE": "ORTA", "FRAGILE": "KIRILGAN"}
    base_tier = tier_tr.get(sim_result["baseline_tier"], sim_result["baseline_tier"]) if is_tr else sim_result["baseline_tier"]
    post_tier = tier_tr.get(sim_result["verdict_code"], sim_result["verdict_code"]) if is_tr else sim_result["verdict_code"]

    # Banner
    hdr_title = "GeoFin | Yönetici Risk Değerlendirme Raporu (v4.0)" if is_tr else "GeoFin | Executive Risk Assessment Report (v4.0)"
    hdr_sub = (
        f"Kapsam: {entity_label}  |  Veri Kesimi: 2016Q1–{max_q}  |  Oluşturma: {now_str}"
        if is_tr else
        f"Entity Scope: {entity_label}  |  Panel Cutoff: 2016Q1–{max_q}  |  Generated: {now_str}"
    )
    banner = Table([[Paragraph(hdr_title, s_title)], [Paragraph(hdr_sub, s_sub)]], colWidths=[182 * mm])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), navy),
        ("LINEBELOW", (0, 1), (-1, 1), 2.5, crimson),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (0, 0), 8), ("BOTTOMPADDING", (0, 1), (0, 1), 7),
    ]))
    story.append(banner)
    story.append(Spacer(1, 3.5 * mm))

    # 1. Executive Summary
    story.append(Paragraph("1. Yönetici Özeti: Mevcut Bilanço Sağlığı vs. Senaryo Etkisi" if is_tr else "1. Executive Summary: Baseline Financial Health vs. Scenario Impact", s_h2))
    lev_disp = (entity_baseline or {}).get("leverage_display", f"{sim_result['model_leverage_used']:.2f}x")
    summary_txt = (
        f"<b>{entity_label}</b> için mevcut (sıfır şok) bilanço sağlığı <b>{base_tier} ({sim_result['baseline_score']:.1f}/100)</b> düzeyindedir "
        f"(Raporlanan Net Borç/FAVÖK: <b>{lev_disp}</b>). Aktif şok senaryosunda (Projeksiyon GPR: <b>+{sim_result['dgpr']:.2f} SD</b>), "
        f"sermaye verimliliği (ROIC, Model 4) <b>{sim_result['stressed_roic']:.1f}%</b> ({sim_result['roic_delta']:+.2f} puan) ve FAVÖK marjı "
        f"<b>{sim_result['stressed_ebitda']:.1f}%</b> ({sim_result['total_ebitda_delta']:+.2f} puan) seviyesine hareket etmektedir. "
        f"Net işletme sermayesi ihtiyacı (<b>${sim_result['wc_need_m']:.1f}M</b>) ve ek faiz yükü (<b>${sim_result['extra_interest_m']:.1f}M</b>) sonrası "
        f"şok sonrası dayanıklılık rejimi <b>{post_tier} ({sim_result['resilience_score']:.1f}/100)</b> olarak belirlenmiştir."
        if is_tr else
        f"For <b>{entity_label}</b>, standalone Baseline Financial Health is classified as <b>{base_tier} ({sim_result['baseline_score']:.1f}/100)</b> "
        f"(Actual Reported Net Debt/EBITDA: <b>{lev_disp}</b>). Under the active stress scenario (Projected GPR: <b>+{sim_result['dgpr']:.2f} SD</b>), "
        f"ROIC (Model 4) moves to <b>{sim_result['stressed_roic']:.1f}%</b> ({sim_result['roic_delta']:+.2f} pp) and EBITDA Margin moves to "
        f"<b>{sim_result['stressed_ebitda']:.1f}%</b> ({sim_result['total_ebitda_delta']:+.2f} pp). "
        f"Following Net Working Capital tie-up (<b>${sim_result['wc_need_m']:.1f}M</b>) and extra floating-debt interest (<b>${sim_result['extra_interest_m']:.1f}M</b>), "
        f"Post-Shock Resilience shifts to <b>{post_tier} ({sim_result['resilience_score']:.1f}/100)</b>."
    )
    story.append(Paragraph(summary_txt, s_body))
    story.append(Spacer(1, 2 * mm))

    # 2. Financial Resilience Analysis
    story.append(Paragraph("2. Finansal Dayanıklılık Analizi (Baz vs. Stres Altı Göstergeler)" if is_tr else "2. Financial Resilience Analysis (Baseline vs. Stressed Indicators)", s_h2))
    kpi_headers = (
        ["Mevcut Sağlık (Baz)", "Şok Sonrası Rejim", "Stresli ROIC", "Net İşl. Sermayesi", "Şok Sonrası Nakit"]
        if is_tr else
        ["Baseline Health", "Post-Shock Regime", "Stressed ROIC", "NWC Cash Need", "Post Cash Ratio"]
    )
    kpi_vals = [
        f"{base_tier} ({sim_result['baseline_score']:.1f}/100)",
        f"{post_tier} ({sim_result['resilience_score']:.1f}/100)",
        f"{sim_result['stressed_roic']:.1f}% ({sim_result['roic_delta']:+.2f} pp)",
        f"${sim_result['wc_need_m']:.1f}M (+${sim_result['extra_interest_m']:.1f}M)",
        f"{sim_result['post_cash_ratio']:.2f}x ({sim_result['post_leverage_display']})",
    ]
    kpi_tbl = Table([[Paragraph(h, s_cell_b) for h in kpi_headers], [Paragraph(f"<b>{v}</b>", s_cell) for v in kpi_vals]], colWidths=[36.4 * mm] * 5)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), blue),
        ("BACKGROUND", (0, 1), (-1, 1), light_bg),
        ("GRID", (0, 0), (-1, -1), 0.5, border_c),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 2 * mm))

    # 3. Geopolitical Exposure & Data Reliability
    story.append(Paragraph("3. Jeopolitik Maruziyet & Veri Güvenilirlik Göstergesi" if is_tr else "3. Geopolitical Exposure & Data Reliability Indicator", s_h2))
    tkr = (entity_baseline or {}).get("ticker", "CUSTOM")
    qual = COMPANY_PROFILES.get(tkr)
    lk = "tr" if is_tr else "en"
    rel_line = ""
    if reliability:
        rel_line = (
            f"<br/><b>Veri Güvenilirliği:</b> {reliability['reliability_badge']} | Kapsam: %{reliability['coverage_pct']:.1f} | Dönem: {reliability['quarters_str']} ({reliability['span_str']}) | Kaynak: {reliability['primary_source']} | Eksik: {reliability['missing_data']}"
            if is_tr else
            f"<br/><b>Data Reliability:</b> {reliability['reliability_badge']} | Coverage: {reliability['coverage_pct']:.1f}% | Periods: {reliability['quarters_str']} ({reliability['span_str']}) | Source: {reliability['primary_source']} | Missing: {reliability['missing_data']}"
        )
    if qual:
        geo_txt = (
            f"<b>Pazarlar:</b> {qual['geo_markets'][lk]} | <b>Kur:</b> {qual['fx_sensitivity'][lk]}<br/>"
            f"<b>Tedarik & Enerji:</b> {qual['supply_chain'][lk]} — {qual['energy_raw'][lk]} "
            f"<i>({qual['source']}, {qual['as_of']} — {qual['confidence'][lk]})</i>{rel_line}"
            if is_tr else
            f"<b>Markets:</b> {qual['geo_markets'][lk]} | <b>FX:</b> {qual['fx_sensitivity'][lk]}<br/>"
            f"<b>Supply & Energy:</b> {qual['supply_chain'][lk]} — {qual['energy_raw'][lk]} "
            f"<i>({qual['source']}, {qual['as_of']} — {qual['confidence'][lk]})</i>{rel_line}"
        )
    else:
        geo_txt = (
            f"Özel şirket profili (Döviz/İhracat Payı: %{(entity_baseline or {}).get('export_share', 0.45)*100:.0f}).{rel_line}"
            if is_tr else
            f"Custom corporate profile (Hard-Currency / Export Share: {(entity_baseline or {}).get('export_share', 0.45)*100:.0f}%).{rel_line}"
        )
    story.append(Paragraph(geo_txt, s_body))
    story.append(Spacer(1, 2 * mm))

    # 4. Scenario Analysis
    story.append(Paragraph("4. Senaryo Analizi (Baz, Olumsuz ve Ağır Kriz Karşılaştırması)" if is_tr else "4. Scenario Analysis (Base vs. Adverse vs. Severe Comparison)", s_h2))
    sc_cols = ["Scenario", "Projected GPR (SD)", "Oil Shock (%)", "Stressed ROIC (%)", "Stressed EBITDA (%)", "WC Cash Need ($M)", "Post Cash Ratio (x)", "Regime"]
    sc_hdr = ["Senaryo", "GPR (SD)", "Petrol (%)", "ROIC (%)", "FAVÖK (%)", "NWC ($M)", "Nakit (x)", "Rejim"] if is_tr else ["Scenario", "GPR (SD)", "Oil (%)", "ROIC (%)", "EBITDA (%)", "NWC ($M)", "Cash (x)", "Regime"]
    sc_name_tr = {"Base Case": "Baz Senaryo", "Adverse Case (Active)": "Olumsuz (Aktif)", "Severe Case (Tail Shock)": "Ağır Kriz"}
    sc_data = [[Paragraph(h, s_cell_b) for h in sc_hdr]]
    for _, row in three_case_df.iterrows():
        cells = []
        for c in sc_cols:
            v = str(row[c])
            if is_tr and c == "Scenario":
                v = sc_name_tr.get(v, v)
            elif is_tr and c == "Regime":
                v = tier_tr.get(v, v)
            cells.append(Paragraph(v, s_cell))
        sc_data.append(cells)
    sc_tbl = Table(sc_data, colWidths=[38 * mm, 18 * mm, 18 * mm, 21 * mm, 22 * mm, 22 * mm, 21 * mm, 22 * mm])
    sc_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
        ("GRID", (0, 0), (-1, -1), 0.4, border_c),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
    ]))
    story.append(sc_tbl)
    story.append(Spacer(1, 2 * mm))

    # 5. Sensitivity Analysis Summary
    story.append(Paragraph("5. Duyarlılık Analizi Özeti (ROIC & Likidite Stres Sınırları)" if is_tr else "5. Sensitivity Analysis Summary (ROIC & Liquidity Stress Bounds)", s_h2))
    sens_rows = [
        [Paragraph("Duyarlılık Ekseni" if is_tr else "Sensitivity Dimension", s_cell_b),
         Paragraph("Düşük Stres Ucu" if is_tr else "Low-Stress Corner", s_cell_b),
         Paragraph("Orta Stres" if is_tr else "Midpoint Stress", s_cell_b),
         Paragraph("Ağır Stres Ucu" if is_tr else "Tail-Stress Corner", s_cell_b)]
    ]
    if roic_sens_grid is not None:
        levs, gprs, rgrid = roic_sens_grid
        sens_rows.append([
            Paragraph("ROIC Δ (Kaldıraç × GPR)" if is_tr else "ROIC Δ (Leverage × GPR)", s_cell),
            Paragraph(f"{rgrid[0, 0]:+.2f} pp (Lev {levs[0]}x, +{gprs[0]} SD)", s_cell),
            Paragraph(f"{rgrid[len(levs)//2, len(gprs)//2]:+.2f} pp (Lev {levs[len(levs)//2]}x, +{gprs[len(gprs)//2]} SD)", s_cell),
            Paragraph(f"{rgrid[-1, -1]:+.2f} pp (Lev {levs[-1]}x, +{gprs[-1]} SD)", s_cell),
        ])
    if liq_sens_grid is not None:
        dels, bps_l, lgrid = liq_sens_grid
        sens_rows.append([
            Paragraph("Şok Sonrası Nakit Oranı (Gecikme × Faiz)" if is_tr else "Post-Shock Cash Ratio (Delay × Rates)", s_cell),
            Paragraph(f"{lgrid[0, 0]:.2f}x (+{dels[0]}d, +{bps_l[0]}bp)", s_cell),
            Paragraph(f"{lgrid[len(dels)//2, len(bps_l)//2]:.2f}x (+{dels[len(dels)//2]}d, +{bps_l[len(bps_l)//2]}bp)", s_cell),
            Paragraph(f"{lgrid[-1, -1]:.2f}x (+{dels[-1]}d, +{bps_l[-1]}bp)", s_cell),
        ])
    if len(sens_rows) > 1:
        stbl = Table(sens_rows, colWidths=[56 * mm, 42 * mm, 42 * mm, 42 * mm])
        stbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), blue),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
            ("GRID", (0, 0), (-1, -1), 0.4, border_c),
            ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ]))
        story.append(stbl)
    story.append(Spacer(1, 2 * mm))

    # 6. Risk Assessment & Two-Layer Driver Breakdown
    story.append(Paragraph("6. Risk Değerlendirmesi & Çift Katmanlı Etki Ayrıştırması" if is_tr else "6. Risk Assessment & Two-Layer Driver Breakdown", s_h2))
    risk_txt = (
        f"<b>Katman 1 (Ampirik Panel):</b> ROIC değişimi Petrol ({sim_result['roic_oil']:+.2f} pp), Kaldıraç ({sim_result['roic_lev']:+.2f} pp) ve Nakit ({sim_result['roic_cash']:+.2f} pp) kanallarından oluşur; "
        f"ampirik M3 FAVÖK bileşeni {sim_result['empirical_ebitda_delta']:+.2f} pp'dir (havuzlanmış M3 etkileşimleri anlamsızdır).<br/>"
        f"<b>Katman 2 (Muhasebe & Operasyonel):</b> Navlun ({sim_result['ops_freight_pp']:+.2f}), Talep ({sim_result['ops_demand_pp']:+.2f}) ve Kur ({sim_result['ops_fx_pp']:+.2f}) operasyonel marjı etkiler; "
        f"tedarik gecikmesi ${sim_result['wc_need_m']:.1f}M NWC ve faiz şoku ${sim_result['extra_interest_m']:.1f}M ek faiz yükü oluşturur."
        if is_tr else
        f"<b>Layer 1 (Empirical Panel):</b> ROIC delta decomposes into Oil ({sim_result['roic_oil']:+.2f} pp), Leverage ({sim_result['roic_lev']:+.2f} pp), and Cash ({sim_result['roic_cash']:+.2f} pp); "
        f"empirical M3 EBITDA component is {sim_result['empirical_ebitda_delta']:+.2f} pp (pooled M3 interactions are statistically insignificant).<br/>"
        f"<b>Layer 2 (Accounting & Calibrated Ops):</b> Freight ({sim_result['ops_freight_pp']:+.2f}), Demand ({sim_result['ops_demand_pp']:+.2f}), and FX ({sim_result['ops_fx_pp']:+.2f}) drive operating adjustments; "
        f"supply delay absorbs ${sim_result['wc_need_m']:.1f}M in NWC and rate shock adds ${sim_result['extra_interest_m']:.1f}M in annual interest cost."
    )
    story.append(Paragraph(risk_txt, s_body))
    story.append(Spacer(1, 2 * mm))

    # 7. Strategic Recommendations
    story.append(Paragraph("7. Yönetim Kurulu Stratejik Aksiyon Önerileri (5 Departman)" if is_tr else "7. Boardroom Strategic Recommendations (5 Corporate Functions)", s_h2))
    act_hdr = ["Departman", "Önerilen Aksiyon", "Tetikleyici Veri", "Analitik Dayanak"] if is_tr else ["Department", "Recommended Action", "Data Trigger", "Analytical Basis"]
    act_data = [[Paragraph(h, s_cell_b) for h in act_hdr]]
    for a in actions:
        act_data.append([Paragraph(f"<b>{a['dept']}</b>", s_cell), Paragraph(a["action"], s_cell), Paragraph(a["trigger"], s_cell), Paragraph(a["basis"], s_cell)])
    act_tbl = Table(act_data, colWidths=[28 * mm, 78 * mm, 34 * mm, 42 * mm])
    act_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), teal),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
        ("GRID", (0, 0), (-1, -1), 0.4, border_c),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
    ]))
    story.append(act_tbl)
    story.append(Spacer(1, 2 * mm))

    # 8. Methodology & Data Quality Disclosure
    story.append(Paragraph("8. Metodoloji, Standart Hata Duyarlılığı ve Veri Sınırları" if is_tr else "8. Methodology, SE Sensitivity & Data Limitations", s_h2))
    m4_meta = bundle.get("meta", {}).get("M4_TW", bundle.get("meta", {}).get("M4", {}))
    dk_p = m4_meta.get("pvalues", {})
    fc_p = m4_meta.get("fc_pvalues", {})
    n_high = int(quality_df["high_coverage_flag"].sum()) if (not quality_df.empty and "high_coverage_flag" in quality_df.columns) else 14
    n_tot = len(quality_df) if not quality_df.empty else 16
    f_cov = float(quality_df[quality_df["ticker"] == "F"]["debt_coverage_pct"].iloc[0]) if (not quality_df.empty and (quality_df["ticker"] == "F").any()) else 25.6

    meth_txt = (
        f"<b>Veri Kaynakları:</b> SEC EDGAR XBRL (52/53-hafta takvim hizalı), İş Yatırım IAS-21 USD, Caldara–Iacoviello GPR (2026), FRED (Brent/VIX) ve Yahoo Finance (2016Q1–{max_q}). "
        f"<b>Muhasebe &amp; N/M Disiplini:</b> 4Ç TTM FAVÖK &lt;= 0 iken Net Borç/FAVÖK N/M işaretlenir; eksik borç $0 sayılmaz (ROIC maskeli); TMS 29 yalnızca TL-fonksiyonel 5 BIST şirketine uygulanır (THYAO/PGSUS/EREGL IAS-21 muaf). "
        f"<b>İki Yönlü FE &amp; Sınırlar:</b> Model 4 Two-Way FE (Firma+Çeyrek FE, N={m4_meta.get('n_obs', 560)}, Küçük Küme t(G-1)): GPR×Kaldıraç p={dk_p.get('gpr_x_lev', 0.016):.3f} (DK) / {fc_p.get('gpr_x_lev', 0.026):.3f} (Firma-Kümeli); "
        f"GPR×Nakit p={dk_p.get('gpr_x_cash', 0.593):.3f} (DK) / {fc_p.get('gpr_x_cash', 0.479):.3f} (Firma-Kümeli). "
        f"<b>Denetim:</b> {n_high}/{n_tot} şirket yüksek kapsamlı; XOM (2026Q1 kesimi) ve F (%{f_cov:.1f} borç etiketi) bayraklanmıştır. <i>Statik ihracat payı ve %25 standart ROIC vergi varsayımı uygulanmıştır; yatırım tavsiyesi değildir.</i>"
        if is_tr else
        f"<b>Data Sources:</b> SEC EDGAR XBRL (52/53-week fiscal calendar aligned), Is Yatirim IAS-21 USD, Caldara–Iacoviello GPR (2026), FRED (Brent/VIX), and Yahoo Finance (2016Q1–{max_q}). "
        f"<b>Accounting &amp; N/M Discipline:</b> Net Debt/EBITDA is marked N/M when 4Q TTM EBITDA &lt;= 0; missing debt is never treated as $0 (ROIC masked); TMS 29 applies strictly to TRY-functional BIST peers (THYAO/PGSUS/EREGL IAS-21 exempt). "
        f"<b>Two-Way FE &amp; Limitations:</b> Model 4 Two-Way FE (Firm+Quarter FE, N={m4_meta.get('n_obs', 560)}, Small-Cluster t(G-1)): GPR×Leverage p={dk_p.get('gpr_x_lev', 0.016):.3f} (DK) / {fc_p.get('gpr_x_lev', 0.026):.3f} (Firm-Clustered); "
        f"GPR×Cash p={dk_p.get('gpr_x_cash', 0.593):.3f} (DK) / {fc_p.get('gpr_x_cash', 0.479):.3f} (Firm-Clustered). "
        f"<b>Audit:</b> {n_high}/{n_tot} firms pass full high-coverage criteria; XOM (2026Q1 cutoff) and F ({f_cov:.1f}% debt tag) are flagged. <i>Static export-share estimates and a standardized 25% ROIC tax rate apply; scenario analysis only, not investment advice.</i>"
    )
    story.append(Paragraph(meth_txt, s_note))
    story.append(Spacer(1, 2 * mm))
    legal_pdf_txt = (
        "<b>SPK &amp; Yasal Uyarı:</b> Burada yer alan yatırım bilgi, analiz, senaryo ve yorumlar <b>yatırım danışmanlığı kapsamında değildir</b> "
        "(SPK mevzuatı uyarınca). Çıktılar yalnızca akademik araştırma ve kurumsal risk analizi karar desteği içindir; kesin nedensellik kanıtı, "
        "gelecek fiyat/kâr tahmini veya alım-satım tavsiyesi niteliği taşımaz. Kamuya açık kaynaklardan derlenen veriler <i>olduğu gibi</i> sunulur; "
        "resmi KAP/SEC bildirimlerinin teyidi kullanıcının sorumluluğundadır ve yazar doğabilecek zararlardan sorumlu tutulamaz."
        if is_tr else
        "<b>Legal &amp; Regulatory Disclaimer:</b> All analytics, estimates, and stress-test scenarios herein are strictly for academic research and "
        "corporate risk decision-support and do <b>not</b> constitute investment advice, portfolio management, or a solicitation to buy or sell securities "
        "under SEC, SPK, or any other regulations. Outputs represent historical conditional associations and scenario sensitivities—not causal proof or "
        "financial forecasts. Public third-party data are provided <i>AS IS</i>; users must verify official SEC/KAP filings and assume full responsibility."
    )
    legal_box = Table([[Paragraph(legal_pdf_txt, s_note)]], colWidths=[182 * mm])
    legal_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFBEB")),
        ("LINEBEFORE", (0, 0), (0, -1), 2.5, colors.HexColor("#D97706")),
        ("BOX", (0, 0), (-1, -1), 0.4, border_c),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(legal_box)
    doc.build(story)
    return buf.getvalue()


def generate_excel_workbook(
    *,
    entity_label: str,
    sim_result: dict[str, Any],
    three_case_df: pd.DataFrame,
    actions: list[dict[str, str]],
    panel_df: pd.DataFrame,
    ev_firm_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    roic_sens_grid: tuple[list[float], list[float], np.ndarray] | None = None,
    liq_sens_grid: tuple[list[int], list[int], np.ndarray] | None = None,
    lang: str = "en",
) -> bytes:
    """Export a styled 6-sheet Excel (.xlsx) workbook with live scenario, sensitivity & audit tables."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    is_tr = str(lang).lower().startswith("tr")
    wb = Workbook()

    navy_fill = PatternFill("solid", fgColor="0F172A")
    zebra_fill = PatternFill("solid", fgColor="F8FAFC")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    bold_font = Font(name="Calibri", size=10, bold=True, color="0F172A")
    reg_font = Font(name="Calibri", size=10, color="1E293B")
    thin_side = Side(border_style="thin", color="CBD5E1")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    def _write_df(ws, df: pd.DataFrame, start_row: int = 1) -> None:
        if df is None or df.empty:
            ws.cell(row=start_row, column=1, value="No data available")
            return
        for c_idx, col_name in enumerate(df.columns, 1):
            cell = ws.cell(row=start_row, column=c_idx, value=str(col_name))
            cell.fill = navy_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border
        for r_idx, (_, row) in enumerate(df.iterrows(), start_row + 1):
            for c_idx, col_name in enumerate(df.columns, 1):
                val = row[col_name]
                if pd.isna(val):
                    val = ""
                cell = ws.cell(row=r_idx, column=c_idx, value=val)
                cell.font = reg_font
                cell.border = cell_border
                if (r_idx - start_row) % 2 == 0:
                    cell.fill = zebra_fill
        ws.freeze_panes = ws.cell(row=start_row + 1, column=1)
        for c_idx in range(1, len(df.columns) + 1):
            col_letter = get_column_letter(c_idx)
            max_len = max(len(str(ws.cell(row=r, column=c_idx).value or "")) for r in range(start_row, min(start_row + 60, ws.max_row + 1)))
            ws.column_dimensions[col_letter].width = min(44, max(12, max_len + 3))

    ws1 = wb.active
    ws1.title = "Executive_Summary"
    ws1["A1"] = f"GeoFin Resilience Engine v4.0 — {'Yönetici Özeti' if is_tr else 'Executive Summary'}"
    ws1["A1"].font = Font(name="Calibri", size=14, bold=True, color="0F172A")
    ws1["A2"] = f"{'Kapsam' if is_tr else 'Scope'}: {entity_label}"
    ws1["A2"].font = bold_font

    kpi_df = pd.DataFrame([
        {"Metric": "Baseline Financial Health" if not is_tr else "Mevcut Bilanço Sağlığı (Baz)", "Value": f"{sim_result['baseline_tier']} ({sim_result['baseline_score']:.1f}/100)"},
        {"Metric": "Post-Shock Health Regime" if not is_tr else "Şok Sonrası Dayanıklılık", "Value": f"{sim_result['verdict_code']} ({sim_result['resilience_score']:.1f}/100)"},
        {"Metric": "Projected GPR Shock (SD)" if not is_tr else "Projeksiyon GPR Şoku (SD)", "Value": round(sim_result["dgpr"], 2)},
        {"Metric": "Stressed ROIC (%)" if not is_tr else "Stresli ROIC (%)", "Value": round(sim_result["stressed_roic"], 2)},
        {"Metric": "ROIC Delta (pp)" if not is_tr else "ROIC Değişimi (puan)", "Value": round(sim_result["roic_delta"], 2)},
        {"Metric": "Stressed EBITDA Margin (%)" if not is_tr else "Stresli FAVÖK Marjı (%)", "Value": round(sim_result["stressed_ebitda"], 2)},
        {"Metric": "Net Working Capital Need ($M)" if not is_tr else "Net İşletme Sermayesi İhtiyacı ($M)", "Value": round(sim_result["wc_need_m"], 1)},
        {"Metric": "Extra Annual Interest ($M)" if not is_tr else "Ek Yıllık Faiz Maliyeti ($M)", "Value": round(sim_result["extra_interest_m"], 1)},
        {"Metric": "Post-Shock Cash Ratio (x)" if not is_tr else "Şok Sonrası Nakit Oranı (x)", "Value": round(sim_result["post_cash_ratio"], 2)},
        {"Metric": "Post-Shock Net Debt / EBITDA" if not is_tr else "Şok Sonrası Net Borç / FAVÖK", "Value": sim_result["post_leverage_display"]},
    ])
    _write_df(ws1, kpi_df, start_row=4)

    act_df = pd.DataFrame(actions)
    ws1.cell(row=17, column=1, value="Boardroom Strategy Actions" if not is_tr else "Yönetim Kurulu Stratejik Aksiyonları").font = bold_font
    _write_df(ws1, act_df, start_row=18)
    disc_row = 18 + len(act_df) + 2
    ws1.cell(row=disc_row, column=1, value="Yasal Uyarı (SPK)" if is_tr else "Legal & Regulatory Disclaimer").font = bold_font
    ws1.cell(
        row=disc_row, column=2,
        value=(
            "Burada yer alan bilgi, analiz ve senaryolar yatırım danışmanlığı kapsamında değildir (SPK). Kesin nedensellik kanıtı veya fiyat/kâr tahmini sunmaz; kamuya açık veriler olduğu gibi sunulur."
            if is_tr else
            "Not investment advice under SEC/SPK regulations. Represents historical conditional associations and scenario sensitivities—not causal proof or financial forecasts. Public data provided AS IS."
        ),
    ).font = reg_font

    ws2 = wb.create_sheet("Scenario_Comparison")
    _write_df(ws2, three_case_df, start_row=1)

    ws3 = wb.create_sheet("Sensitivity_Analysis")
    ws3["A1"] = "ROIC Delta (pp): Leverage x GPR Shock" if not is_tr else "ROIC Değişimi (puan): Kaldıraç x GPR Şoku"
    ws3["A1"].font = bold_font
    if roic_sens_grid is not None:
        levs, gprs, rgrid = roic_sens_grid
        r_df = pd.DataFrame(rgrid, columns=[f"+{g:.1f} SD" for g in gprs])
        r_df.insert(0, "Net Debt/EBITDA", [f"{lv:.1f}x" for lv in levs])
        _write_df(ws3, r_df, start_row=2)
    ws3["A11"] = "Post-Shock Cash Ratio (x): Supply Delay x Rate Shock" if not is_tr else "Şok Sonrası Nakit Oranı (x): Tedarik Gecikmesi x Faiz Şoku"
    ws3["A11"].font = bold_font
    if liq_sens_grid is not None:
        dels, bps_l, lgrid = liq_sens_grid
        l_df = pd.DataFrame(lgrid, columns=[f"+{b} bp" for b in bps_l])
        l_df.insert(0, "Supply Delay", [f"+{d} d" for d in dels])
        _write_df(ws3, l_df, start_row=12)

    ws4 = wb.create_sheet("Company_Panel_Summary")
    if not panel_df.empty:
        comp_sum = (
            panel_df.groupby(["ticker", "name", "market", "sector"], as_index=False)[
                ["ebitda_margin", "roic", "net_debt_to_ebitda", "cash_ratio", "current_ratio", "altman_z_em", "ccc_days", "resilience_index"]
            ]
            .mean(numeric_only=True)
            .round(2)
        )
        _write_df(ws4, comp_sum, start_row=1)

    ws5 = wb.create_sheet("Historical_Event_CARs")
    _write_df(ws5, ev_firm_df.round(3) if not ev_firm_df.empty else ev_firm_df, start_row=1)

    ws6 = wb.create_sheet("Data_Quality_Audit")
    _write_df(ws6, quality_df, start_row=1)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
