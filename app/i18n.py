"""
GeoFin Resilience Engine v3.1 Final — Full Bilingual Localization Layer (English / Turkish)
Supports 4-tier resilience classification (FORTRESS / RESILIENT / MODERATE / FRAGILE),
Baseline Health vs. Scenario Impact separation, Financial Scorecard, Data Reliability Indicator,
and Executive Summary Generator across UI, charts, PDF/Excel reports, and Ask GeoFin.
"""

from __future__ import annotations

TRANSLATIONS: dict[str, dict[str, str]] = {
    "app_title": {
        "en": "GeoFin Resilience Engine v3.1",
        "tr": "GeoFin Dayanıklılık Motoru v3.1",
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
    "tab_company": {"en": "🏢 Company Scorecard & Risk Profile", "tr": "🏢 Şirket Karnesi & Risk Profili"},
    "tab_crises": {"en": "⚡ Historical Crisis Comparison", "tr": "⚡ Tarihsel Kriz Karşılaştırması"},
    "tab_map": {"en": "🗺️ Supply Chain & Chokepoint Map", "tr": "🗺️ Tedarik Zinciri & Darboğaz Haritası"},
    "tab_turkey": {"en": "🇹🇷 Turkey Risk Dashboard", "tr": "🇹🇷 Türkiye Risk Paneli"},
    "tab_reports": {"en": "📄 Executive Summary & Export", "tr": "📄 Yönetici Özeti & Dışa Aktarma"},
    "tab_ask": {"en": "💬 Ask GeoFin", "tr": "💬 GeoFin'e Sor"},

    # Sectors
    "sec_all": {"en": "All 16 Firms (Pooled M3)", "tr": "Tüm 16 Şirket (Havuzlanmış M3)"},
    "sec_Defense": {"en": "Defense", "tr": "Savunma"},
    "sec_Aviation": {"en": "Aviation", "tr": "Havacılık"},
    "sec_Energy": {"en": "Energy", "tr": "Enerji"},
    "sec_Industrials": {"en": "Industrials", "tr": "Sanayi"},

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
    "sb_lev": {"en": "Model Leverage Input (Net Debt / EBITDA, x)", "tr": "Model Kaldıraç Girdisi (Net Borç / FAVÖK, x)"},
    "sb_cash": {"en": "Cash Ratio (Cash / ST Liab)", "tr": "Nakit Oranı (Nakit / KV Yük.)"},
    "sb_export": {"en": "Hard-Currency / Export Revenue Share", "tr": "Döviz / İhracat Gelir Payı"},
    "sb_exp_hdr": {"en": "4. Experimental Overlay (M5)", "tr": "4. Deneysel Katman (M5)"},
    "sb_m5_toggle": {"en": "Enable Experimental US 10-K Governance (M5)", "tr": "Deneysel ABD 10-K Yönetişim Katmanını Aç (M5)"},
    "sb_gov_slider": {"en": "10-K Governance Score (Observed 0–{max_g:.1f})", "tr": "10-K Yönetişim Skoru (Gözlenen 0–{max_g:.1f})"},

    # 4-Tier Verdicts
    "tier_FORTRESS": {"en": "FORTRESS", "tr": "ZIRHLI"},
    "tier_FORTRESS_sub": {"en": "Very Strong Financial Resilience", "tr": "Çok Güçlü Finansal Dayanıklılık"},
    "tier_RESILIENT": {"en": "RESILIENT", "tr": "DAYANIKLI"},
    "tier_RESILIENT_sub": {"en": "Strong Balance-Sheet Buffer", "tr": "Güçlü Bilanço Dayanıklılığı"},
    "tier_MODERATE": {"en": "MODERATE", "tr": "ORTA"},
    "tier_MODERATE_sub": {"en": "Manageable Exposure", "tr": "Orta Düzey Dayanıklılık"},
    "tier_FRAGILE": {"en": "FRAGILE", "tr": "KIRILGAN"},
    "tier_FRAGILE_sub": {"en": "High Financial Vulnerability", "tr": "Yüksek Finansal Kırılganlık"},

    # KPIs (Baseline Health vs Scenario Impact)
    "hdr_baseline_vs_impact": {
        "en": "Baseline Financial Health vs. Scenario Impact",
        "tr": "Mevcut Bilanço Sağlığı (Baz) vs. Senaryo Etkisi",
    },
    "kpi_base_health": {"en": "Baseline Financial Health", "tr": "Mevcut Bilanço Sağlığı"},
    "kpi_post_health": {"en": "Post-Shock Health Regime", "tr": "Şok Sonrası Dayanıklılık"},
    "kpi_roic": {"en": "Stressed ROIC (M4 — Primary)", "tr": "Stresli ROIC (M4 — Ana Model)"},
    "kpi_ebitda": {"en": "Stressed EBITDA (M3 + Ops)", "tr": "Stresli FAVÖK (M3 + Operasyonel)"},
    "kpi_wc": {"en": "Net Working Capital Need", "tr": "Net İşletme Sermayesi İhtiyacı"},
    "kpi_cash_post": {"en": "Post-Shock Cash Ratio", "tr": "Şok Sonrası Nakit Oranı"},

    # Financial Integrity Warnings (Unhidden N/M and High Leverage!)
    "warn_neg_ebitda": {
        "en": (
            "**High Financial Distress Warning (`{ticker}`):** Latest 4Q TTM EBITDA is negative (`${ebitda_m:.1f}M`) while actual Net Debt is positive (`+${nd_m:.1f}M`). "
            "**Reported Net Debt / EBITDA = `N/M` (Not Meaningful)** — never treated as net cash. "
            "For econometric interaction stability only, the model uses an internal high-stress leverage cap (`{cap:.1f}x`) separately from reported financials."
        ),
        "tr": (
            "**Yüksek Finansal Risk Uyarısı (`{ticker}`):** Son 4 çeyrek TTM FAVÖK negatif (`${ebitda_m:.1f}M`), gerçek Net Borç ise pozitiftir (`+${nd_m:.1f}M`). "
            "**Raporlanan Net Borç / FAVÖK = `N/M` (Anlamlı Değil)** — kesinlikle net nakit gibi değerlendirilmez. "
            "Yalnızca ekonometrik etkileşim kararlılığı için model içi yüksek stres sınırı (`{cap:.1f}x`) gerçek finansal veriden ayrı uygulanır."
        ),
    },
    "warn_lev_capped": {
        "en": (
            "**High Leverage Transparency Notice (`{ticker}`):** Actual reported Net Debt / EBITDA is **`{raw_lev:.2f}x`** (Net Debt: `${nd_m:.1f}M`, TTM EBITDA: `${ebitda_m:.1f}M`). "
            "The true ratio is displayed un-hidden across scorecards; for linear panel interaction stability only, an internal model cap of **`{cap:.1f}x`** is applied separately."
        ),
        "tr": (
            "**Yüksek Kaldıraç Şeffaflık Bildirimi (`{ticker}`):** Gerçek raporlanan Net Borç / FAVÖK oranı **`{raw_lev:.2f}x`** düzeyindedir (Net Borç: `${nd_m:.1f}M`, TTM FAVÖK: `${ebitda_m:.1f}M`). "
            "Gerçek oran tüm karnelerde gizlenmeden gösterilir; yalnızca doğrusal panel etkileşim kararlılığı için model içinde ayrı **`{cap:.1f}x`** sınırı uygulanır."
        ),
    },
    "warn_missing_debt": {
        "en": (
            "**Data Caveat (`{ticker}`):** Standard XBRL debt tags have sparse coverage (`{cov:.1f}%`) in `data_quality_audit.csv`, so latest Net Debt / EBITDA is reported as `N/A`. "
            "Stress-test leverage slider defaults to a conservative `2.2x` assumption."
        ),
        "tr": (
            "**Veri Kalitesi Şerhi (`{ticker}`):** Standart XBRL borç etiketleri `data_quality_audit.csv` denetiminde seyrek kapsama (`%{cov:.1f}`) sahip olduğundan son Net Borç / FAVÖK `N/A` raporlanır. "
            "Stres testi kaldıraç girdisi ihtiyatlı `2.2x` varsayımıyla başlatılır."
        ),
    },

    # Stress Test Sections
    "layer_notice_body": {
        "en": (
            "**Layer 1 (Empirical Panel Econometrics):** ROIC (`M4`, N={n_m4}) and EBITDA (`M3`, N={n_m3}) respond to `ΔGPR_z = {w_gprt:.4f}·ΔGPRT + {w_gpra:.4f}·ΔGPRA` (R²={r2:.4f}) and Brent Oil. "
            "Model 4 leverage channel is robust across both SEs (`GPR×Lev`: DK p={p_lev_dk} / Clust p={p_lev_fc}), while cash interaction is SE-sensitive (`GPR×Cash`: DK p={p_cash_dk} / Clust p={p_cash_fc}); pooled M3 interactions are statistically insignificant (p > 0.25). "
            "**Layer 2 (Accounting & NWC Identities):** Supply delays (`ΔNWC = 50% × COGS/360 × Days`), floating-debt interest shocks (+bps), freight, FX, and demand are modeled via explicit accounting identities separately from panel regressions."
        ),
        "tr": (
            "**Katman 1 (Ampirik Panel Ekonometrisi):** ROIC (`M4`, N={n_m4}) ve FAVÖK (`M3`, N={n_m3}) doğrudan `ΔGPR_z = {w_gprt:.4f}·ΔGPRT + {w_gpra:.4f}·ΔGPRA` (R²={r2:.4f}) ve Brent petrolüne tepki verir. "
            "Model 4 kaldıraç kanalı her iki standart hatada da sağlamdır (`GPR×Kaldıraç`: DK p={p_lev_dk} / Kümeli p={p_lev_fc}), nakit etkileşimi ise SE-duyarlıdır (`GPR×Nakit`: DK p={p_cash_dk} / Kümeli p={p_cash_fc}); havuzlanmış M3 etkileşimleri anlamsızdır (p > 0.25). "
            "**Katman 2 (Muhasebe & NWC Özdeşlikleri):** Tedarik gecikmesi (`ΔNWC = %50 × SMM/360 × Gün`), faiz şoku (+bp), navlun, kur ve talep panel katsayılarından ayrı açık muhasebe özdeşlikleriyle hesaplanır."
        ),
    },
    "sec_3case": {"en": "Base vs. Adverse vs. Severe Scenario Comparison", "tr": "Baz, Olumsuz ve Ağır Kriz Senaryo Karşılaştırması"},
    "sec_bridges": {"en": "Interactive Financial Impact Bridges", "tr": "İnteraktif Finansal Etki Köprüleri"},
    "bridge_roic": {"en": "ROIC Shield Bridge (Model 4 — Empirical)", "tr": "ROIC Kalkan Köprüsü (Model 4 — Ampirik)"},
    "bridge_ebitda": {"en": "EBITDA Bridge (Empirical M3 + Calibrated Ops)", "tr": "FAVÖK Köprüsü (Ampirik M3 + Kalibre Operasyonel)"},
    "bridge_liquidity": {"en": "Liquidity & Net Working Capital Stress (Accounting Layer)", "tr": "Likidite & Net İşletme Sermayesi Stresi (Muhasebe Katmanı)"},
    "sec_sensitivity": {"en": "2D Financial Sensitivity Analysis", "tr": "2 Boyutlu Finansal Duyarlılık Analizi"},
    "sec_playbook": {"en": "Boardroom Decision Support — Departmental Strategy Matrix", "tr": "Yönetim Kurulu Karar Destek — Departman Bazlı Strateji Matrisi"},

    # Company Scorecard & Data Reliability Indicator
    "comp_hdr": {"en": "Company Financial Scorecard & Risk Profile", "tr": "Şirket Finansal Karnesi & Risk Profili"},
    "comp_select": {"en": "Select Company (16 BIST & US Peers)", "tr": "Şirket Seçin (16 BIST & ABD Şirketi)"},
    "comp_scorecard_hdr": {"en": "Corporate Financial Scorecard (Latest vs. 10Y Avg vs. Sector Median)", "tr": "Kurumsal Finansal Karne (Son Çeyrek vs. 10Y Ortalama vs. Sektör Medyanı)"},
    "comp_reliability_hdr": {"en": "Data Reliability Indicator", "tr": "Veri Güvenilirlik Göstergesi"},
    "comp_fin_hdr": {"en": "10-Year Historical Financial Trajectory (Strict 4Q TTM)", "tr": "10 Yıllık Finansal Trend (Kesin 4Q TTM)"},
    "comp_peer_hdr": {"en": "Sector Peer Benchmark Comparison", "tr": "Sektör Rakipleriyle Kıyaslama"},
    "comp_crisis_hdr": {"en": "Company Reaction Across 6 Verified Geopolitical Shocks (CAR %)", "tr": "Şirketin 6 Doğrulanmış Jeopolitik Şoka Tepkisi (CAR %)"},
    "comp_qual_hdr": {"en": "Structural Geopolitical & Operational Exposure (Source & Confidence Disclosed)", "tr": "Yapısal Jeopolitik & Operasyonel Risk Maruziyeti (Kaynak & Güven Düzeyi Açık)"},

    # Historical Crisis Comparison
    "crisis_hdr": {"en": "Historical Crisis Comparison (MacKinlay 1997 Event Study)", "tr": "Tarihsel Kriz Karşılaştırması (MacKinlay 1997 Olay Çalışması)"},
    "crisis_window": {"en": "Event Window (Cumulative Abnormal Return)", "tr": "Olay Penceresi (Kümülatif Anormal Getiri)"},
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

    # Executive Summary Generator & Export
    "rep_hdr": {"en": "Executive Summary Generator & Boardroom Report Export", "tr": "Otomatik Yönetici Özeti & Yönetim Kurulu Rapor Dışa Aktarımı"},
    "rep_sub": {
        "en": "Auto-generate a structured 5-part **Executive Summary Brief** and download an 8-section **PDF Executive Report** or 6-sheet **Excel Workbook (.xlsx)** in your active language.",
        "tr": "Aktif dilinizde otomatik 5 bölümlü **Yönetici Özeti** oluşturun ve 8 bölümlü **PDF Yönetici Raporu** veya 6 sekmeli **Excel Çalışma Kitabı (.xlsx)** indirin.",
    },
    "rep_btn_pdf": {"en": "⬇️ Download 8-Section Executive Report (PDF)", "tr": "⬇️ 8 Bölümlü Yönetici Raporunu İndir (PDF)"},
    "rep_btn_xlsx": {"en": "⬇️ Download 6-Sheet Analytics Workbook (Excel)", "tr": "⬇️ 6 Sekmeli Analiz Kitabını İndir (Excel)"},
    "rep_btn_md": {"en": "⬇️ Download Executive Brief (Markdown .md)", "tr": "⬇️ Yönetici Özetini İndir (Markdown .md)"},

    # Ask GeoFin
    "ask_hdr": {"en": "Ask GeoFin — Zero-Hallucination Data-Grounded Assistant", "tr": "GeoFin'e Sor — Halüsinasyonsuz Veri Tabanlı Analist Asistanı"},
    "ask_sub": {
        "en": "Ask questions in English or Turkish. Every answer is computed dynamically from verified GeoFin datasets with explicit source citations. Missing metrics are never fabricated.",
        "tr": "Türkçe veya İngilizce soru sorun. Her yanıt doğrulanmış GeoFin veri setlerinden dinamik olarak hesaplanır ve kaynakları gösterilir. Repoda bulunmayan veriler asla uydurulmaz.",
    },
    "ask_placeholder": {
        "en": "e.g., Which companies are exposed to Strait of Hormuz? / Why is PETKM leverage N/M?",
        "tr": "ör. Hürmüz Boğazı krizi kimi etkiler? / PETKM borç/FAVÖK neden N/M?",
    },
    "ask_btn": {"en": "Run Data Query", "tr": "Veri Sorgusunu Çalıştır"},
}


def t(key: str, lang: str = "en", **kwargs) -> str:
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


def sec_label(sector_key: str, lang: str = "en") -> str:
    if sector_key in ("All", "All 16 Firms (Pooled M3)"):
        return t("sec_all", lang)
    return t(f"sec_{sector_key}", lang)


def tier_label(tier_code: str, lang: str = "en") -> str:
    return t(f"tier_{tier_code}", lang)
