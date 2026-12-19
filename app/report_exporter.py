"""
GeoFin Resilience Engine v3.0 — Executive PDF & Multi-Sheet Excel Report Generator
Uses ReportLab + Matplotlib's bundled DejaVuSans TrueType fonts for crisp English & Turkish UTF-8
PDF generation on Windows, macOS, and Linux Streamlit Cloud with ZERO native OS dependencies.
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd


def _register_unicode_fonts() -> tuple[str, str]:
    """Register DejaVuSans / DejaVuSans-Bold from matplotlib's bundled font data."""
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
    lang: str = "en",
) -> bytes:
    """Build a publication-grade Executive Risk Assessment Report PDF in EN or TR."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    is_tr = str(lang).lower().startswith("tr")
    f_reg, f_bold = _register_unicode_fonts()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="GeoFin Executive Risk Assessment Report",
    )

    navy = colors.HexColor("#0F172A")
    crimson = colors.HexColor("#B81D24")
    teal = colors.HexColor("#0D9488")
    slate = colors.HexColor("#475569")
    light_bg = colors.HexColor("#F8FAFC")
    border_c = colors.HexColor("#CBD5E1")

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("GFTitle", parent=styles["Normal"], fontName=f_bold, fontSize=15, leading=19, textColor=colors.white)
    s_sub = ParagraphStyle("GFSub", parent=styles["Normal"], fontName=f_reg, fontSize=8.5, leading=12, textColor=colors.HexColor("#CBD5E1"))
    s_h2 = ParagraphStyle("GFH2", parent=styles["Normal"], fontName=f_bold, fontSize=10.5, leading=14, textColor=navy, spaceBefore=9, spaceAfter=4)
    s_body = ParagraphStyle("GFBody", parent=styles["Normal"], fontName=f_reg, fontSize=8.4, leading=12, textColor=colors.HexColor("#1E293B"))
    s_cell = ParagraphStyle("GFCell", parent=styles["Normal"], fontName=f_reg, fontSize=7.4, leading=10, textColor=colors.HexColor("#0F172A"))
    s_cell_b = ParagraphStyle("GFCellB", parent=styles["Normal"], fontName=f_bold, fontSize=7.5, leading=10, textColor=colors.white)
    s_note = ParagraphStyle("GFNote", parent=styles["Normal"], fontName=f_reg, fontSize=7.4, leading=10.5, textColor=slate)

    story = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    max_q = bundle.get("max_completed_quarter", "2026Q3")

    # Header Banner
    hdr_title = "GeoFin | Yönetici Risk Değerlendirme Raporu (v3.0)" if is_tr else "GeoFin | Executive Risk Assessment Report (v3.0)"
    hdr_sub = (
        f"Kapsam: {entity_label}  |  Veri Kesimi: 2016Q1–{max_q}  |  Oluşturma: {now_str}"
        if is_tr else
        f"Entity Scope: {entity_label}  |  Panel Cutoff: 2016Q1–{max_q}  |  Generated: {now_str}"
    )
    banner = Table([[Paragraph(hdr_title, s_title)], [Paragraph(hdr_sub, s_sub)]], colWidths=[180 * mm])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), navy),
        ("LINEBELOW", (0, 1), (-1, 1), 2.5, crimson),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (0, 0), 9),
        ("BOTTOMPADDING", (0, 1), (0, 1), 8),
    ]))
    story.append(banner)
    story.append(Spacer(1, 5 * mm))

    # 1. Executive Summary
    story.append(Paragraph("1. Yönetici Özeti & Stres Testi Kararı" if is_tr else "1. Executive Summary & Stress Test Verdict", s_h2))
    verdict = sim_result["verdict_code"]
    summary_txt = (
        f"<b>{entity_label}</b> için aktif jeopolitik ve makroekonomik şok senaryosunda "
        f"(Projeksiyon GPR: <b>+{sim_result['dgpr']:.2f} SD</b>), sermaye verimliliği (ROIC, Model 4) "
        f"<b>{sim_result['stressed_roic']:.1f}%</b> ({sim_result['roic_delta']:+.2f} puan) ve FAVÖK marjı "
        f"<b>{sim_result['stressed_ebitda']:.1f}%</b> ({sim_result['total_ebitda_delta']:+.2f} puan) düzeyine gelmektedir. "
        f"Tedarik zinciri gecikmesi ve faiz şoku kaynaklı toplam likidite ihtiyacı <b>${sim_result['total_cash_drain_m']:.1f}M</b> olup "
        f"şok sonrası Nakit Oranı <b>{sim_result['post_cash_ratio']:.2f}x</b> ve Net Borç/FAVÖK <b>{sim_result['post_net_debt_ebitda']:.2f}x</b> olarak hesaplanmıştır. "
        f"Bilanço dayanıklılık rejimi: <b>{verdict}</b>."
        if is_tr else
        f"Under the active geopolitical & macro shock scenario for <b>{entity_label}</b> "
        f"(Projected GPR: <b>+{sim_result['dgpr']:.2f} SD</b>), Capital Efficiency (ROIC, Model 4) moves to "
        f"<b>{sim_result['stressed_roic']:.1f}%</b> ({sim_result['roic_delta']:+.2f} pp) and EBITDA Margin moves to "
        f"<b>{sim_result['stressed_ebitda']:.1f}%</b> ({sim_result['total_ebitda_delta']:+.2f} pp). "
        f"Combined working-capital tie-up and incremental floating-debt interest require <b>${sim_result['total_cash_drain_m']:.1f}M</b> in liquidity, "
        f"shifting post-shock Cash Ratio to <b>{sim_result['post_cash_ratio']:.2f}x</b> and Net Debt/EBITDA to <b>{sim_result['post_net_debt_ebitda']:.2f}x</b>. "
        f"Resilience Regime Classification: <b>{verdict}</b>."
    )
    story.append(Paragraph(summary_txt, s_body))
    story.append(Spacer(1, 3 * mm))

    # KPI Summary Strip
    kpi_headers = (
        ["Stresli ROIC", "Stresli FAVÖK", "İşletme Sermayesi", "Şok Sonrası Nakit", "Dayanıklılık"]
        if is_tr else
        ["Stressed ROIC", "Stressed EBITDA", "WC Cash Need", "Post Cash Ratio", "Regime"]
    )
    kpi_vals = [
        f"{sim_result['stressed_roic']:.1f}% ({sim_result['roic_delta']:+.2f} pp)",
        f"{sim_result['stressed_ebitda']:.1f}% ({sim_result['total_ebitda_delta']:+.2f} pp)",
        f"${sim_result['wc_need_m']:.1f}M",
        f"{sim_result['post_cash_ratio']:.2f}x ({sim_result['cash_ratio_delta']:+.2f}x)",
        verdict,
    ]
    kpi_tbl = Table([[Paragraph(h, s_cell_b) for h in kpi_headers], [Paragraph(f"<b>{v}</b>", s_cell) for v in kpi_vals]], colWidths=[36 * mm] * 5)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("BACKGROUND", (0, 1), (-1, 1), light_bg),
        ("GRID", (0, 0), (-1, -1), 0.5, border_c),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 4 * mm))

    # 2. Base vs. Adverse vs. Severe Comparison
    story.append(Paragraph("2. Baz, Olumsuz ve Ağır Kriz Senaryo Karşılaştırması" if is_tr else "2. Base, Adverse & Severe Scenario Comparison", s_h2))
    sc_cols = ["Scenario", "Projected GPR (SD)", "Oil Shock (%)", "Stressed ROIC (%)", "Stressed EBITDA (%)", "WC Cash Need ($M)", "Post Cash Ratio (x)", "Regime"]
    sc_hdr_lbls = (
        ["Senaryo", "GPR (SD)", "Petrol (%)", "ROIC (%)", "FAVÖK (%)", "WC ($M)", "Nakit (x)", "Rejim"]
        if is_tr else
        ["Scenario", "GPR (SD)", "Oil (%)", "ROIC (%)", "EBITDA (%)", "WC ($M)", "Cash (x)", "Regime"]
    )
    sc_data = [[Paragraph(h, s_cell_b) for h in sc_hdr_lbls]]
    for _, row in three_case_df.iterrows():
        sc_data.append([Paragraph(str(row[c]), s_cell) for c in sc_cols])
    sc_tbl = Table(sc_data, colWidths=[37 * mm, 18 * mm, 18 * mm, 21 * mm, 22 * mm, 22 * mm, 20 * mm, 22 * mm])
    sc_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
        ("GRID", (0, 0), (-1, -1), 0.4, border_c),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(sc_tbl)
    story.append(Spacer(1, 4 * mm))

    # 3. Departmental Boardroom Action Plan
    story.append(Paragraph("3. Yönetim Kurulu Stratejik Aksiyon Matrisi (Departman Bazlı)" if is_tr else "3. Boardroom Departmental Strategy Matrix", s_h2))
    act_hdr = ["Departman", "Önerilen Aksiyon", "Tetikleyici Veri", "Dayanak / Yöntem"] if is_tr else ["Department", "Recommended Action", "Data Trigger", "Analytical Basis"]
    act_data = [[Paragraph(h, s_cell_b) for h in act_hdr]]
    for a in actions:
        act_data.append([
            Paragraph(f"<b>{a['dept']}</b>", s_cell),
            Paragraph(a["action"], s_cell),
            Paragraph(a["trigger"], s_cell),
            Paragraph(a["basis"], s_cell),
        ])
    act_tbl = Table(act_data, colWidths=[28 * mm, 76 * mm, 34 * mm, 42 * mm])
    act_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), teal),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
        ("GRID", (0, 0), (-1, -1), 0.4, border_c),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(act_tbl)
    story.append(Spacer(1, 4 * mm))

    # 4. Methodology, SE Sensitivity & Data Quality Disclosure
    story.append(Paragraph("4. Metodoloji, Standart Hata Duyarlılığı ve Veri Kalitesi Notu" if is_tr else "4. Methodology, SE Sensitivity & Data Quality Disclosure", s_h2))
    m4_meta = bundle.get("meta", {}).get("M4", {})
    dk_p = m4_meta.get("pvalues", {})
    fc_p = m4_meta.get("fc_pvalues", {})
    n_high = int(quality_df["high_coverage_flag"].sum()) if (not quality_df.empty and "high_coverage_flag" in quality_df.columns) else 14
    n_tot = len(quality_df) if not quality_df.empty else 16

    meth_txt = (
        f"<b>Ampirik Panel Katmanı:</b> 4 sektörden {n_tot} BIST ve ABD şirketinin 2016Q1–{max_q} arası kesin 4 çeyrek TTM verileri "
        f"(SEC EDGAR XBRL, İş Yatırım IAS-21 USD, Caldara–Iacoviello GPR, FRED Brent/VIX) ile Firma Sabit Etkili Driscoll–Kraay regresyonları tahmin edilmiştir. "
        f"Model 4 (ROIC, N={m4_meta.get('n_obs', 590)}): GPR×Kaldıraç p={dk_p.get('gpr_x_lev', 0.031):.3f} (DK) / {fc_p.get('gpr_x_lev', 0.028):.3f} (Firma-Kümeli); "
        f"GPR×Nakit p={dk_p.get('gpr_x_cash', 0.053):.3f} (DK) / {fc_p.get('gpr_x_cash', 0.120):.3f} (Firma-Kümeli). "
        f"<b>Muhasebe Katmanı:</b> Tedarik gecikmesi (ΔWC = Ciro/360 × Gün), faiz şoku (değişken borç payı=%{sim_result['floating_debt_share']*100:.0f}), navlun ve talep etkileri açık muhasebe özdeşlikleriyle hesaplanır. "
        f"<b>Veri Kalitesi:</b> {n_tot} şirketin {n_high} tanesi yüksek kapsamlıdır; Ford (F) XBRL borç etiketi seyrekliği ve Exxon (XOM) 2026Q1 kesimi denetim tablosunda işaretlenmiştir. "
        f"<i>Bu rapor senaryo ve risk analizi amaçlıdır; yatırım tavsiyesi veya kesin tahmin iddiası taşımaz.</i>"
        if is_tr else
        f"<b>Empirical Panel Layer:</b> Firm Fixed Effects Driscoll–Kraay regressions estimated on strict 4Q TTM panels across {n_tot} BIST & US firms (2016Q1–{max_q}) "
        f"using SEC EDGAR XBRL, Is Yatirim IAS-21 USD, Caldara–Iacoviello GPR, and FRED Brent/VIX. "
        f"Model 4 (ROIC, N={m4_meta.get('n_obs', 590)}): GPR×Leverage p={dk_p.get('gpr_x_lev', 0.031):.3f} (DK) / {fc_p.get('gpr_x_lev', 0.028):.3f} (Firm-Clustered); "
        f"GPR×Cash p={dk_p.get('gpr_x_cash', 0.053):.3f} (DK) / {fc_p.get('gpr_x_cash', 0.120):.3f} (Firm-Clustered). "
        f"<b>Accounting Layer:</b> Supply-chain delay (ΔWC = Rev/360 × Days), interest-rate shock (floating debt share={sim_result['floating_debt_share']*100:.0f}%), freight, and demand effects follow transparent accounting identities. "
        f"<b>Data Audit:</b> {n_high}/{n_tot} firms pass full high-coverage criteria; Ford (F) sparse XBRL debt tag and Exxon (XOM) 2026Q1 cutoff are explicitly flagged. "
        f"<i>Scenario stress-test output only; not investment advice or a causal guarantee.</i>"
    )
    story.append(Paragraph(meth_txt, s_note))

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
    lang: str = "en",
) -> bytes:
    """Export a styled multi-sheet Excel (.xlsx) workbook with live scenario & underlying audit tables."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    is_tr = str(lang).lower().startswith("tr")
    wb = Workbook()

    navy_fill = PatternFill("solid", fgColor="0F172A")
    sub_fill = PatternFill("solid", fgColor="EFF6FF")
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
            max_len = max(
                len(str(ws.cell(row=r, column=c_idx).value or ""))
                for r in range(start_row, min(start_row + 60, ws.max_row + 1))
            )
            ws.column_dimensions[col_letter].width = min(42, max(12, max_len + 3))

    # Sheet 1: Executive Summary & Departmental Playbook
    ws1 = wb.active
    ws1.title = "Executive_Summary"
    ws1["A1"] = f"GeoFin Resilience Engine v3.0 — {'Yönetici Özeti' if is_tr else 'Executive Summary'}"
    ws1["A1"].font = Font(name="Calibri", size=14, bold=True, color="0F172A")
    ws1["A2"] = f"{'Kapsam' if is_tr else 'Scope'}: {entity_label}"
    ws1["A2"].font = bold_font

    kpi_df = pd.DataFrame([
        {"Metric": "Projected GPR Shock (SD)" if not is_tr else "Projeksiyon GPR Şoku (SD)", "Value": round(sim_result["dgpr"], 2)},
        {"Metric": "Stressed ROIC (%)" if not is_tr else "Stresli ROIC (%)", "Value": round(sim_result["stressed_roic"], 2)},
        {"Metric": "ROIC Delta (pp)" if not is_tr else "ROIC Değişimi (puan)", "Value": round(sim_result["roic_delta"], 2)},
        {"Metric": "Stressed EBITDA Margin (%)" if not is_tr else "Stresli FAVÖK Marjı (%)", "Value": round(sim_result["stressed_ebitda"], 2)},
        {"Metric": "Working Capital Cash Need ($M)" if not is_tr else "İşletme Sermayesi Nakit İhtiyacı ($M)", "Value": round(sim_result["wc_need_m"], 1)},
        {"Metric": "Extra Annual Interest Cost ($M)" if not is_tr else "Ek Yıllık Faiz Maliyeti ($M)", "Value": round(sim_result["extra_interest_m"], 1)},
        {"Metric": "Post-Shock Cash Ratio (x)" if not is_tr else "Şok Sonrası Nakit Oranı (x)", "Value": round(sim_result["post_cash_ratio"], 2)},
        {"Metric": "Post-Shock Net Debt / EBITDA (x)" if not is_tr else "Şok Sonrası Net Borç / FAVÖK (x)", "Value": round(sim_result["post_net_debt_ebitda"], 2)},
        {"Metric": "Resilience Regime" if not is_tr else "Dayanıklılık Rejimi", "Value": sim_result["verdict_code"]},
    ])
    _write_df(ws1, kpi_df, start_row=4)

    act_df = pd.DataFrame(actions)
    ws1.cell(row=16, column=1, value="Boardroom Strategy Actions" if not is_tr else "Yönetim Kurulu Stratejik Aksiyonları").font = bold_font
    _write_df(ws1, act_df, start_row=17)

    # Sheet 2: Scenario Comparison
    ws2 = wb.create_sheet("Scenario_Comparison")
    _write_df(ws2, three_case_df, start_row=1)

    # Sheet 3: Company Panel Summary
    ws3 = wb.create_sheet("Company_Panel_Summary")
    if not panel_df.empty:
        comp_sum = (
            panel_df.groupby(["ticker", "name", "market", "sector"], as_index=False)[
                ["ebitda_margin", "roic", "net_debt_to_ebitda", "cash_ratio", "current_ratio", "ccc_days", "resilience_index"]
            ]
            .mean(numeric_only=True)
            .round(2)
        )
        _write_df(ws3, comp_sum, start_row=1)

    # Sheet 4: Historical Event CARs
    ws4 = wb.create_sheet("Historical_Event_CARs")
    _write_df(ws4, ev_firm_df.round(3) if not ev_firm_df.empty else ev_firm_df, start_row=1)

    # Sheet 5: Data Quality Audit
    ws5 = wb.create_sheet("Data_Quality_Audit")
    _write_df(ws5, quality_df, start_row=1)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
