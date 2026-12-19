"""
GeoFin Resilience Engine v3.0 — Bilingual Localization Layer (English / Turkish)
Covers navigation, KPIs, charts, tooltips, strategy playbooks, PDF/Excel reports, and Ask GeoFin.
"""

from __future__ import annotations

TRANSLATIONS: dict[str, dict[str, str]] = {
    "app_title": {
        "en": "GeoFin Resilience Engine v3.0",
        "tr": "GeoFin Dayanıklılık Motoru v3.0",
    },
    "app_subtitle": {
        "en": "Integrated Financial Intelligence, Geopolitical Risk & Corporate Strategy Platform (16 BIST & US Firms | 2016Q1–{max_q})",
        "tr": "Bütünleşik Finansal İstihbarat, Jeopolitik Risk ve Kurumsal Strateji Platformu (16 BIST & ABD Şirketi | 2016Q1–{max_q})",
    },
    "mode_empirical": {
        "en": "Verified Empirical Panel Active (`outputs/model_coefficients.json`, cutoff `{max_q}`)",
        "tr": "Doğrulanmış Ampirik Panel Aktif (`outputs/model_coefficients.json`, kesim `{max_q}`)",
    },
    "mode_fallback": {
        "en": "Partial / Demo Fallback Active — Run `python run_all.py --live` for full empirical estimates",
        "tr": "Kısmi / Demo Yedek Modu Aktif — Tam ampirik tahminler için `python run_all.py --live` çalıştırın",
    },
    # Navigation Tabs
    "tab_stress": {"en": "🎯 Stress Test & Scenario Builder", "tr": "🎯 Stres Testi & Senaryo Oluşturucu"},
    "tab_company": {"en": "🏢 Company Risk Profile", "tr": "🏢 Şirket Risk Profili"},
    "tab_crises": {"en": "⚡ Historical Crisis Comparison", "tr": "⚡ Tarihsel Kriz Karşılaştırması"},
    "tab_map": {"en": "🗺️ Supply Chain & Chokepoint Map", "tr": "🗺️ Tedarik Zinciri & Darboğaz Haritası"},
    "tab_turkey": {"en": "🇹🇷 Turkey Risk Dashboard", "tr": "🇹🇷 Türkiye Risk Paneli"},
    "tab_reports": {"en": "📄 Executive Reports & Export", "tr": "📄 Yönetici Raporları & Dışa Aktarma"},
    "tab_ask": {"en": "💬 Ask GeoFin", "tr": "💬 GeoFin'e Sor"},

    # Sidebar
    "sb_profile_hdr": {"en": "1. Entity & Scenario Setup", "tr": "1. Şirket & Senaryo Kurulumu"},
    "sb_entity_mode": {"en": "Calibration Baseline", "tr": "Kalibrasyon Bazı"},
    "sb_custom_firm": {"en": "Custom Corporate Profile", "tr": "Özel Şirket Profili"},
    "sb_preset": {"en": "Historical Shock Template", "tr": "Tarihsel Şok Şablonu"},
    "sb_sector_cal": {"en": "EBITDA Calibration Scope", "tr": "FAVÖK Kalibrasyon Kapsamı"},
    "sb_macro_hdr": {"en": "2. Geopolitical & Macro Shock Inputs", "tr": "2. Jeopolitik & Makro Şok Girdileri"},
    "sb_gprt": {"en": "GPR Threats Shock (ΔGPRT, SD)", "tr": "GPR Tehdit Şoku (ΔGPRT, Std Sapma)"},
    "sb_gpra": {"en": "GPR Acts Shock (ΔGPRA, SD)", "tr": "GPR Fiili Çatışma Şoku (ΔGPRA, Std Sapma)"},
    "sb_oil": {"en": "Brent Crude Oil Shock (% QoQ)", "tr": "Brent Petrol Şoku (% Çeyreklik)"},
    "sb_usdtry": {"en": "USD/TRY FX Shock (%)", "tr": "USD/TRY Kur Şoku (%)"},
    "sb_freight": {"en": "Maritime Freight Cost Shock (%)", "tr": "Deniz Navlun Maliyet Şoku (%)"},
    "sb_rates": {"en": "Interest Rate Shock (+bps)", "tr": "Faiz Oranı Şoku (+baz puan)"},
    "sb_demand": {"en": "Export Demand Shock (%)", "tr": "İhracat Talebi Şoku (%)"},
    "sb_delay": {"en": "Supply Chain Delay (+Days)", "tr": "Tedarik Zinciri Gecikmesi (+Gün)"},
    "sb_bs_hdr": {"en": "3. Balance Sheet Baseline", "tr": "3. Bilanço Başlangıç Değerleri"},
    "sb_base_ebitda": {"en": "Baseline EBITDA Margin (%)", "tr": "Baz FAVÖK Marjı (%)"},
    "sb_base_roic": {"en": "Baseline ROIC (%)", "tr": "Baz ROIC (%)"},
    "sb_lev": {"en": "Net Debt / EBITDA (x)", "tr": "Net Borç / FAVÖK (x)"},
    "sb_cash": {"en": "Cash Ratio (Cash / ST Liab)", "tr": "Nakit Oranı (Nakit / KV Yük.)"},
    "sb_export": {"en": "Hard-Currency / Export Share", "tr": "Döviz / İhracat Gelir Payı"},
    "sb_exp_hdr": {"en": "4. Experimental Overlay (M5)", "tr": "4. Deneysel Katman (M5)"},
    "sb_m5_toggle": {"en": "Enable Experimental US 10-K Governance (M5)", "tr": "Deneysel ABD 10-K Yönetişim Katmanını Aç (M5)"},
    "sb_gov_slider": {"en": "10-K Governance Score (Observed 0–{max_g:.1f})", "tr": "10-K Yönetişim Skoru (Gözlenen 0–{max_g:.1f})"},

    # KPIs & Verdicts
    "kpi_roic": {"en": "Stressed ROIC (M4 — Primary)", "tr": "Stresli ROIC (M4 — Ana Model)"},
    "kpi_ebitda": {"en": "Stressed EBITDA (M3 + Ops)", "tr": "Stresli FAVÖK (M3 + Operasyonel)"},
    "kpi_gpr": {"en": "Projected GPR Shock (ΔGPR_z)", "tr": "Projeksiyon GPR Şoku (ΔGPR_z)"},
    "kpi_wc": {"en": "Working Capital Cash Need", "tr": "İşletme Sermayesi Nakit İhtiyacı"},
    "kpi_cash_post": {"en": "Post-Shock Cash Ratio", "tr": "Şok Sonrası Nakit Oranı"},
    "kpi_lev_post": {"en": "Post-Shock Net Debt / EBITDA", "tr": "Şok Sonrası Net Borç / FAVÖK"},
    "kpi_regime": {"en": "Resilience Regime", "tr": "Dayanıklılık Rejimi"},
    "verdict_fortress": {"en": "FORTRESS", "tr": "ZIRHLI"},
    "verdict_fortress_sub": {"en": "Shock-Absorbing Balance Sheet", "tr": "Şok Emici Bilanço Yapısı"},
    "verdict_moderate": {"en": "MODERATE", "tr": "ORTA"},
    "verdict_moderate_sub": {"en": "Manageable Exposure", "tr": "Yönetilebilir Risk Maruziyeti"},
    "verdict_fragile": {"en": "FRAGILE", "tr": "KIRILGAN"},
    "verdict_fragile_sub": {"en": "Board Action Required", "tr": "Yönetim Kurulu Aksiyonu Gerekli"},

    # Stress Test & Scenario Builder
    "layer_notice_title": {"en": "Transparent Two-Layer Modeling Architecture", "tr": "Şeffaf Çift Katmanlı Modelleme Mimarisi"},
    "layer_notice_body": {
        "en": (
            "**Layer 1 (Empirical Panel Econometrics):** ROIC (`M4`, N={n_m4}) and EBITDA (`M3`, N={n_m3}) respond to `ΔGPR_z = {w_gprt:.4f}·ΔGPRT + {w_gpra:.4f}·ΔGPRA` (R²={r2:.4f}) and Brent Oil. "
            "Model 4 inference is SE-sensitive (`GPR×Lev`: DK p={p_lev_dk} / Clust p={p_lev_fc}; `GPR×Cash`: DK p={p_cash_dk} / Clust p={p_cash_fc}); pooled M3 interactions are statistically insignificant (p > 0.25). "
            "**Layer 2 (Accounting & Working-Capital Identities):** Supply delays (+days), interest rate shocks (+bps on floating debt), freight, FX, and export demand are modeled via explicit accounting identities & calibrated sensitivities—never confused with panel regression coefficients."
        ),
        "tr": (
            "**Katman 1 (Ampirik Panel Ekonometrisi):** ROIC (`M4`, N={n_m4}) ve FAVÖK (`M3`, N={n_m3}) doğrudan `ΔGPR_z = {w_gprt:.4f}·ΔGPRT + {w_gpra:.4f}·ΔGPRA` (R²={r2:.4f}) ve Brent petrolüne tepki verir. "
            "Model 4 standart hata seçimine duyarlıdır (`GPR×Kaldıraç`: DK p={p_lev_dk} / Kümeli p={p_lev_fc}; `GPR×Nakit`: DK p={p_cash_dk} / Kümeli p={p_cash_fc}); havuzlanmış M3 etkileşimleri anlamsızdır (p > 0.25). "
            "**Katman 2 (Muhasebe & İşletme Sermayesi Özdeşlikleri):** Tedarik gecikmesi (+gün), faiz artışı (+baz puan), navlun, kur ve ihracat talebi açık muhasebe özdeşlikleri ve kalibre duyarlılıklarla hesaplanır; panel katsayılarıyla karıştırılmaz."
        ),
    },
    "sec_3case": {"en": "Base vs. Adverse vs. Severe Scenario Comparison", "tr": "Baz, Olumsuz ve Ağır Kriz Senaryo Karşılaştırması"},
    "sec_bridges": {"en": "Interactive Financial Impact Bridges", "tr": "İnteraktif Finansal Etki Köprüleri"},
    "bridge_roic": {"en": "ROIC Shield Bridge (Model 4 — Empirical)", "tr": "ROIC Kalkan Köprüsü (Model 4 — Ampirik)"},
    "bridge_ebitda": {"en": "EBITDA Bridge (Empirical M3 + Calibrated Ops)", "tr": "FAVÖK Köprüsü (Ampirik M3 + Kalibre Operasyonel)"},
    "bridge_liquidity": {"en": "Liquidity & Working Capital Stress (Accounting Layer)", "tr": "Likidite & İşletme Sermayesi Stresi (Muhasebe Katmanı)"},
    "sec_sensitivity": {"en": "2D Financial Sensitivity Analysis", "tr": "2 Boyutlu Finansal Duyarlılık Analizi"},
    "sec_playbook": {"en": "Boardroom Decision Support — Departmental Strategy Matrix", "tr": "Yönetim Kurulu Karar Destek — Departman Bazlı Strateji Matrisi"},

    # Company Profile
    "comp_hdr": {"en": "Corporate Risk & Resilience Profile", "tr": "Kurumsal Risk & Dayanıklılık Profili"},
    "comp_select": {"en": "Select Company (16 BIST & US Peers)", "tr": "Şirket Seçin (16 BIST & ABD Şirketi)"},
    "comp_fin_hdr": {"en": "10-Year Historical Financial Trajectory (Strict 4Q TTM)", "tr": "10 Yıllık Finansal Trend (Kesin 4Q TTM)"},
    "comp_peer_hdr": {"en": "Sector Peer Benchmark Comparison", "tr": "Sektör Rakipleriyle Kıyaslama"},
    "comp_crisis_hdr": {"en": "Company Reaction Across 6 Verified Geopolitical Shocks (CAR %)", "tr": "Şirketin 6 Doğrulanmış Jeopolitik Şoka Tepkisi (CAR %)"},
    "comp_qual_hdr": {"en": "Structural Geopolitical & Operational Exposure (Source & Confidence Disclosed)", "tr": "Yapısal Jeopolitik & Operasyonel Risk Maruziyeti (Kaynak & Güven Düzeyi Açık)"},
    "comp_audit_hdr": {"en": "Automated Data Quality & Coverage Audit", "tr": "Otomatik Veri Kalitesi & Kapsam Denetimi"},

    # Historical Crisis Comparison
    "crisis_hdr": {"en": "Historical Crisis Comparison (MacKinlay 1997 Event Study)", "tr": "Tarihsel Kriz Karşılaştırması (MacKinlay 1997 Olay Çalışması)"},
    "crisis_window": {"en": "Event Window (Cumulative Abnormal Return)", "tr": "Olay Penceresi (Kümülatif Anormal Getiri)"},
    "crisis_select": {"en": "Filter Shock Events", "tr": "Şok Olaylarını Filtrele"},
    "crisis_sector_select": {"en": "Highlight Sector Across All 6 Crises", "tr": "Tüm 6 Krizde Öne Çıkarılacak Sektör"},
    "crisis_mt_note": {
        "en": "Multiple-testing discipline: Benjamini–Hochberg FDR (`q-val`) and Bonferroni (`p-bonf`) adjustments are reported alongside raw p-values across all 8 sector–market cells.",
        "tr": "Çoklu test disiplini: 8 sektör–piyasa hücresinin tamamında ham p-değerlerinin yanında Benjamini–Hochberg FDR (`q-val`) ve Bonferroni (`p-bonf`) düzeltmeleri raporlanır.",
    },

    # Supply Chain Map
    "map_hdr": {"en": "Supply Chain & Global Geopolitical Chokepoint Exposure Map", "tr": "Tedarik Zinciri & Küresel Jeopolitik Darboğaz Haritası"},
    "map_select": {"en": "Select Strategic Chokepoint / Corridor", "tr": "Stratejik Darboğaz / Koridor Seçin"},
    "map_exposed_firms": {"en": "Directly Mapped GeoFin Companies (Real Financial & Crisis Data)", "tr": "Doğrudan Etkilenen GeoFin Şirketleri (Gerçek Finansal & Kriz Verisi)"},

    # Turkey Risk Dashboard
    "tr_hdr": {"en": "Turkey Macro-Geopolitical Risk & BIST Resilience Dashboard", "tr": "Türkiye Makro-Jeopolitik Risk & BIST Dayanıklılık Paneli"},
    "tr_note": {
        "en": "Combines observed quarterly `GPRC_TUR`, `USD/TRY`, `Brent USD`, and `VIX` with BIST vs. US peer panel comparisons and TMS 29 (IAS 29) inflation accounting regime diagnostics. Macro series not in the repository (e.g., daily sovereign CDS or CBRT policy rate) are intentionally not fabricated.",
        "tr": "Gözlenen çeyreklik `GPRC_TUR`, `USD/TRY`, `Brent USD` ve `VIX` serilerini BIST vs. ABD şirket karşılaştırmaları ve TMS 29 (IAS 29) enflasyon muhasebesi rejim analiziyle birleştirir. Repoda yer almayan makro seriler (ör. günlük CDS veya TCMB politika faizi) kasıtlı olarak uydurulmaz.",
    },

    # Executive Reports
    "rep_hdr": {"en": "Executive Risk Assessment Report & Raw Data Export", "tr": "Yönetici Risk Değerlendirme Raporu & Ham Veri Dışa Aktarımı"},
    "rep_sub": {
        "en": "Generate a board-ready **PDF Executive Report** or a multi-sheet **Excel Workbook (.xlsx)** in your active language, synchronized with your current scenario and selected company.",
        "tr": "Aktif dilinizde, mevcut senaryonuza ve seçili şirketinize senkronize, yönetim kurulu düzeyinde **PDF Yönetici Raporu** veya çok sekmeli **Excel Çalışma Kitabı (.xlsx)** indirin.",
    },
    "rep_btn_pdf": {"en": "⬇️ Download Executive Risk Report (PDF)", "tr": "⬇️ Yönetici Risk Raporunu İndir (PDF)"},
    "rep_btn_xlsx": {"en": "⬇️ Download Full Analytics Workbook (Excel .xlsx)", "tr": "⬇️ Tam Analiz Çalışma Kitabını İndir (Excel .xlsx)"},

    # Ask GeoFin
    "ask_hdr": {"en": "Ask GeoFin — Zero-Hallucination Data-Grounded Assistant", "tr": "GeoFin'e Sor — Halüsinasyonsuz Veri Tabanlı Analist Asistanı"},
    "ask_sub": {
        "en": "Ask questions in English or Turkish. Every answer is computed deterministically from verified GeoFin datasets (`panel_dataset.csv`, `event_study_firm_cars.csv`, `model_coefficients.json`, `data_quality_audit.csv`) with explicit data citations. If a metric does not exist in the repository, GeoFin states it explicitly.",
        "tr": "Türkçe veya İngilizce soru sorun. Her yanıt doğrulanmış GeoFin veri setlerinden (`panel_dataset.csv`, `event_study_firm_cars.csv`, `model_coefficients.json`, `data_quality_audit.csv`) deterministik olarak hesaplanır ve kaynakları gösterilir. Repoda bulunmayan bir veri sorulursa açıkça belirtilir.",
    },
    "ask_placeholder": {
        "en": "e.g., Which companies are most vulnerable to an oil shock? / Why is ASELSAN resilient?",
        "tr": "ör. Petrol şokuna en kırılgan şirketler hangileri? / ASELSAN neden dayanıklı?",
    },
    "ask_btn": {"en": "Run Data Query", "tr": "Veri Sorgusunu Çalıştır"},
}


def t(key: str, lang: str = "en", **kwargs) -> str:
    """Translate a key into the active language (`en` or `tr`) with optional format placeholders."""
    lang_norm = "tr" if str(lang).lower().startswith("tr") else "en"
    entry = TRANSLATIONS.get(key)
    if not entry:
        return key
    text = entry.get(lang_norm, entry.get("en", key))
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text
