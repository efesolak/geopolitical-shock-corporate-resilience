"""
GeoFin Resilience Engine v4.0 Final — Full Bilingual Localization Layer (English / Turkish)
Covers 4-tier classification, Baseline vs. Impact separation, Two-Way FE / LOFO / Zero-Overlap
robustness panels, significance-filtered simulation, editable Layer 2 assumptions, and IAS-21 TMS 29.
"""

from __future__ import annotations

TRANSLATIONS: dict[str, dict[str, str]] = {
    "app_title": {"en": "GeoFin Resilience Engine v4.0", "tr": "GeoFin Dayanıklılık Motoru v4.0"},
    "app_subtitle": {
        "en": "Integrated Financial Intelligence, Geopolitical Risk & Corporate Strategy Platform (16 BIST & US Firms | 2016Q1–{max_q})",
        "tr": "Bütünleşik Finansal İstihbarat, Jeopolitik Risk ve Kurumsal Strateji Platformu (16 BIST & ABD Şirketi | 2016Q1–{max_q})",
    },
    "mode_empirical": {
        "en": "Verified Empirical Panel Active (`outputs/model_coefficients.json`, cutoff `{max_q}`)",
        "tr": "Doğrulanmış Ampirik Panel Aktif (`outputs/model_coefficients.json`, kesim `{max_q}`)",
    },
    "mode_fallback": {
        "en": "Partial / Demo Fallback Active — Run `python run_all.py --recompute` for full empirical estimates",
        "tr": "Kısmi / Demo Yedek Modu Aktif — Tam ampirik tahminler için `python run_all.py --recompute` çalıştırın",
    },

    "tab_stress": {"en": "🎯 Stress Test", "tr": "🎯 Stres Testi"},
    "tab_company": {"en": "🏢 Company Scorecard", "tr": "🏢 Şirket Karnesi"},
    "tab_crises": {"en": "⚡ Historical Crises", "tr": "⚡ Tarihsel Krizler"},
    "tab_map": {"en": "🗺️ Chokepoint Map", "tr": "🗺️ Darboğaz Haritası"},
    "tab_turkey": {"en": "🇹🇷 Turkey Risk", "tr": "🇹🇷 Türkiye Riski"},
    "tab_reports": {"en": "📄 Reports & Export", "tr": "📄 Rapor & Dışa Aktar"},
    "tab_ask": {"en": "💬 Ask GeoFin", "tr": "💬 GeoFin'e Sor"},

    "sec_all": {"en": "All 16 Firms (Pooled M3)", "tr": "Tüm 16 Şirket (Havuzlanmış M3)"},
    "sec_Defense": {"en": "Defense", "tr": "Savunma"},
    "sec_Aviation": {"en": "Aviation", "tr": "Havacılık"},
    "sec_Energy": {"en": "Energy", "tr": "Enerji"},
    "sec_Industrials": {"en": "Industrials", "tr": "Sanayi"},

    "sb_profile_hdr": {"en": "1. Entity & Scenario Setup", "tr": "1. Şirket & Senaryo Kurulumu"},
    "sb_entity_mode": {"en": "Calibration Baseline", "tr": "Kalibrasyon Bazı"},
    "sb_custom_firm": {"en": "Custom Corporate Profile", "tr": "Özel Şirket Profili"},
    "sb_preset": {"en": "Historical Shock Template", "tr": "Tarihsel Şok Şablonu"},
    "sb_sector_cal": {"en": "EBITDA Calibration Scope", "tr": "FAVÖK Kalibrasyon Kapsamı"},
    "sb_sig_filter": {
        "en": "Strict Econometric Discipline (Filter p >= 0.10 Noise)",
        "tr": "Sıkı Ekonometrik Disiplin (p >= 0.10 Gürültüsünü Filtrele)",
    },
    "sb_sig_help": {
        "en": "Prevents statistically insignificant pooled coefficients (p >= 0.10) from injecting artificial gains into severe stress tests. Uncheck to view raw unrestricted point estimates.",
        "tr": "İstatistiksel olarak anlamsız (p >= 0.10) havuz katsayılarının ağır krizde yapay kâr üretmesini engeller. Tüm ham nokta tahminlerini görmek için işareti kaldırabilirsiniz.",
    },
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
    "sb_l2_hdr": {"en": "⚙️ Layer 3 Analyst Ops & Accounting Assumptions", "tr": "⚙️ Katman 3 Analist Operasyonel & Muhasebe Varsayımları"},
    "sb_l2_float": {"en": "Floating-Rate Debt Share (%)", "tr": "Değişken Faizli Borç Payı (%)"},
    "sb_l2_nwc": {"en": "NWC Conversion Factor (% of Daily COGS)", "tr": "NWC Dönüşüm Katsayısı (Günlük SMM %)"},
    "sb_l2_oil": {"en": "Generic Oil Cost Drag (EBITDA pp per +10% Brent)", "tr": "Genel Petrol Maliyet Etkisi (+%10 Brent'te FAVÖK puan)"},
    "sb_l2_freight": {"en": "Freight Sensitivity (EBITDA pp per +10%)", "tr": "Navlun Duyarlılığı (+%10'da FAVÖK puan)"},
    "sb_l2_demand": {"en": "Demand Elasticity (EBITDA pp per +10%)", "tr": "Talep Esnekliği (+%10'da FAVÖK puan)"},
    "sb_exp_hdr": {"en": "4. Experimental Overlay (M5)", "tr": "4. Deneysel Katman (M5)"},
    "sb_m5_toggle": {"en": "Enable Experimental 10-K Disclosure Intensity (M5)", "tr": "Deneysel 10-K Risk-Açıklama Yoğunluğunu Aç (M5)"},
    "sb_gov_slider": {"en": "10-K Disclosure Intensity / 10k words (0–{max_g:.1f})", "tr": "10-K Açıklama Yoğunluğu / 10bin kelime (0–{max_g:.1f})"},

    "tier_FORTRESS": {"en": "FORTRESS", "tr": "ZIRHLI"},
    "tier_FORTRESS_sub": {"en": "Very Strong Financial Resilience", "tr": "Çok Güçlü Finansal Dayanıklılık"},
    "tier_RESILIENT": {"en": "RESILIENT", "tr": "DAYANIKLI"},
    "tier_RESILIENT_sub": {"en": "Strong Balance-Sheet Buffer", "tr": "Güçlü Bilanço Dayanıklılığı"},
    "tier_MODERATE": {"en": "MODERATE", "tr": "ORTA"},
    "tier_MODERATE_sub": {"en": "Manageable Exposure", "tr": "Orta Düzey Dayanıklılık"},
    "tier_FRAGILE": {"en": "FRAGILE", "tr": "KIRILGAN"},
    "tier_FRAGILE_sub": {"en": "High Financial Vulnerability", "tr": "Yüksek Finansal Kırılganlık"},

    "hdr_baseline_vs_impact": {"en": "Baseline Financial Health vs. Scenario Impact", "tr": "Mevcut Bilanço Sağlığı (Baz) vs. Senaryo Etkisi"},
    "kpi_base_health": {"en": "Baseline Financial Health", "tr": "Mevcut Bilanço Sağlığı"},
    "kpi_post_health": {"en": "Post-Shock Health Regime", "tr": "Şok Sonrası Dayanıklılık"},
    "kpi_roic": {"en": "Stressed ROIC (M4 Two-Way FE)", "tr": "Stresli ROIC (M4 İki Yönlü FE)"},
    "kpi_ebitda": {"en": "Stressed EBITDA (M3 + Ops)", "tr": "Stresli FAVÖK (M3 + Operasyonel)"},
    "kpi_wc": {"en": "Net Working Capital Need", "tr": "Net İşletme Sermayesi İhtiyacı"},
    "kpi_cash_post": {"en": "Post-Shock Cash Ratio", "tr": "Şok Sonrası Nakit Oranı"},

    "warn_neg_ebitda": {
        "en": (
            "**High Financial Distress Warning (`{ticker}`):** Latest 4Q TTM EBITDA is negative (`${ebitda_m:.1f}M`) while actual Net Debt is positive (`+${nd_m:.1f}M`). "
            "**Reported Net Debt / EBITDA = `N/M` (Not Meaningful)** — never treated as net cash. "
            "For linear panel interaction stability only, an internal high-stress cap (`{cap:.1f}x`) is applied separately from reported financials."
        ),
        "tr": (
            "**Yüksek Finansal Risk Uyarısı (`{ticker}`):** Son 4 çeyrek TTM FAVÖK negatif (`${ebitda_m:.1f}M`), gerçek Net Borç ise pozitiftir (`+${nd_m:.1f}M`). "
            "**Raporlanan Net Borç / FAVÖK = `N/M` (Anlamlı Değil)** — kesinlikle net nakit gibi değerlendirilmez. "
            "Yalnızca doğrusal panel etkileşim kararlılığı için model içi yüksek stres sınırı (`{cap:.1f}x`) gerçek finansal veriden ayrı uygulanır."
        ),
    },
    "warn_lev_capped": {
        "en": (
            "**High Leverage Transparency Notice (`{ticker}`):** Actual reported Net Debt / EBITDA is **`{raw_lev:.2f}x`** (Net Debt: `${nd_m:.1f}M`, TTM EBITDA: `${ebitda_m:.1f}M`). "
            "The true ratio is displayed un-hidden across scorecards; for linear panel interaction stability only, an internal cap of **`{cap:.1f}x`** is applied separately."
        ),
        "tr": (
            "**Yüksek Kaldıraç Şeffaflık Bildirimi (`{ticker}`):** Gerçek raporlanan Net Borç / FAVÖK oranı **`{raw_lev:.2f}x`** düzeyindedir (Net Borç: `${nd_m:.1f}M`, TTM FAVÖK: `${ebitda_m:.1f}M`). "
            "Gerçek oran tüm karnelerde gizlenmeden gösterilir; yalnızca doğrusal panel etkileşim kararlılığı için model içinde ayrı **`{cap:.1f}x`** sınırı uygulanır."
        ),
    },
    "warn_missing_debt": {
        "en": (
            "**XBRL Debt & ROIC Integrity Notice (`{ticker}`):** Standard XBRL debt tags have sparse coverage (`{cov:.1f}%`). "
            "Rather than treating missing debt as `$0` (which artificially shrinks Invested Capital), latest Net Debt/EBITDA and ROIC are masked as `N/A` in scorecards; "
            "stress-test sliders initialize at conservative fallback values (`2.2x` leverage / `8.0%` ROIC)."
        ),
        "tr": (
            "**XBRL Borç & ROIC Bütünlük Bildirimi (`{ticker}`):** Standart XBRL borç etiketleri seyrek kapsama (`%{cov:.1f}`) sahiptir. "
            "Eksik borç `$0` kabul edilip Yatırılan Sermaye yapay olarak küçültülmez; son Net Borç/FAVÖK ve ROIC karnede `N/A` bırakılır, "
            "stres testi sürgüleri ihtiyatlı baz değerlerle (`2.2x` kaldıraç / `%8.0` ROIC) başlatılır."
        ),
    },

    "layer_notice_body": {
        "en": (
            "**3-Layer Transparency:** **Layer 1 (Historical Reported Financials):** Verified SEC/BIST statements (strict non-imputation; missing values flagged). "
            "**Layer 2 (Empirical Panel Econometrics):** Primary Two-Way FE Model 4 (`N={n_m4}`, IAS-21 TMS 29) isolates `GPR×Lev={b_lev:+.3f}` (DK df=T-1 p={p_lev_dk} / Clust t p={p_lev_fc} / WCB p={p_lev_wcb}; `ΔGPR_z = {w_gprt:.4f}·ΔGPRT + {w_gpra:.4f}·ΔGPRA`, R²={r2:.4f}); insignificant `GPR×Cash` (p={p_cash_dk}) & pooled M3 noise are suppressed when Strict Discipline is ON. "
            "**Layer 3 (Editable Analyst Assumptions & Accounting Identities):** Fixed-cost operating deleverage (volume drop hits revenue & compresses margin via fixed overhead), `ΔNWC = {nwc_pct:.0f}% × COGS/360 × Days`, and `{flt_pct:.0f}%` floating-debt rate cost are customizable in the sidebar."
        ),
        "tr": (
            "**3 Katmanlı Şeffaf Mimari:** **Katman 1 (Tarihsel Raporlanan Finansallar):** Doğrulanmış SEC/BIST tabloları (eksik nakit/borç/geçmiş yıl kârı sıfırla doldurulmaz). "
            "**Katman 2 (Ampirik Panel Ekonometrisi):** İki Yönlü FE Model 4 (`N={n_m4}`, IAS-21 TMS 29) `GPR×Kaldıraç={b_lev:+.3f}` etkisini ayrıştırır (DK df=T-1 p={p_lev_dk} / Küçük Küme t p={p_lev_fc} / Wild Bootstrap p={p_lev_wcb}; `ΔGPR_z = {w_gprt:.4f}·ΔGPRT + {w_gpra:.4f}·ΔGPRA`, R²={r2:.4f}); Sıkı Disiplin açıkken anlamsız nakit (p={p_cash_dk}) ve havuz M3 gürültüsü bastırılır. "
            "**Katman 3 (Düzenlenebilir Analist & Muhasebe Özdeşlikleri):** Sabit maliyet operasyonel kaldıracı (talep düşüşü hacimle ciroyu azaltırken sabit gider yüküyle marjı sıkıştırır), `ΔNWC = %{nwc_pct:.0f} × SMM/360 × Gün` ve `%{flt_pct:.0f}` değişken faizli borç maliyeti sol menüden özelleştirilebilir."
        ),
    },
    "tier_heuristic_note": {
        "en": "ℹ️ *`FORTRESS / RESILIENT / MODERATE / FRAGILE` are internal heuristic balance-sheet tiers derived from weighted financial ratios—not external credit ratings (e.g., S&P, Moody's, Fitch).*",
        "tr": "ℹ️ *`ZIRHLI / DAYANIKLI / ORTA / KIRILGAN` etiketleri finansal oran ağırlıklarıyla üretilen dahili analitik dayanıklılık kademeleridir; bağımsız kredi derecelendirme notu (S&P/Moody's/Fitch) değildir.*",
    },
    "sec_3case": {"en": "Base vs. Adverse vs. Severe Scenario Comparison", "tr": "Baz, Olumsuz ve Ağır Kriz Senaryo Karşılaştırması"},
    "sec_bridges": {"en": "Interactive Financial Impact Bridges", "tr": "İnteraktif Finansal Etki Köprüleri"},
    "bridge_roic": {"en": "ROIC Shield Bridge (Model 4 — Two-Way FE)", "tr": "ROIC Kalkan Köprüsü (Model 4 — İki Yönlü FE)"},
    "bridge_ebitda": {"en": "EBITDA Bridge (Filtered M3 + Calibrated Ops)", "tr": "FAVÖK Köprüsü (Filtreli M3 + Kalibre Operasyonel)"},
    "bridge_liquidity": {"en": "Liquidity & Net Working Capital Stress (Accounting Layer)", "tr": "Likidite & Net İşletme Sermayesi Stresi (Muhasebe Katmanı)"},
    "sec_sensitivity": {"en": "2D Financial Sensitivity Analysis", "tr": "2 Boyutlu Finansal Duyarlılık Analizi"},
    "sec_robustness": {"en": "Econometric Robustness & Limitations (Two-Way FE, LOFO & Zero-Overlap)", "tr": "Ekonometrik Sağlamlık & Sınırlar (İki Yönlü FE, LOFO & Sıfır-Örtüşme)"},
    "sec_playbook": {"en": "Boardroom Decision Support — Departmental Strategy Matrix", "tr": "Yönetim Kurulu Karar Destek — Departman Bazlı Strateji Matrisi"},

    "comp_hdr": {"en": "Company Financial Scorecard & Risk Profile", "tr": "Şirket Finansal Karnesi & Risk Profili"},
    "comp_select": {"en": "Select Company (16 BIST & US Peers)", "tr": "Şirket Seçin (16 BIST & ABD Şirketi)"},
    "comp_scorecard_hdr": {"en": "Corporate Financial Scorecard (Latest vs. 10Y Avg vs. Sector Median)", "tr": "Kurumsal Finansal Karne (Son Çeyrek vs. 10Y Ortalama vs. Sektör Medyanı)"},
    "comp_reliability_hdr": {"en": "Data Reliability & Accounting Regime Indicator", "tr": "Veri Güvenilirlik & Muhasebe Rejimi Göstergesi"},
    "comp_fin_hdr": {"en": "10-Year Historical Financial Trajectory (Strict 4Q TTM)", "tr": "10 Yıllık Finansal Trend (Kesin 4Q TTM)"},
    "comp_peer_hdr": {"en": "Sector Peer Benchmark Comparison", "tr": "Sektör Rakipleriyle Kıyaslama"},
    "comp_crisis_hdr": {"en": "Company Reaction Across 6 Verified Geopolitical Shocks (CAR %)", "tr": "Şirketin 6 Doğrulanmış Jeopolitik Şoka Tepkisi (CAR %)"},
    "comp_qual_hdr": {"en": "Structural Geopolitical & Operational Exposure (Source & Confidence Disclosed)", "tr": "Yapısal Jeopolitik & Operasyonel Risk Maruziyeti (Kaynak & Güven Düzeyi Açık)"},

    "crisis_hdr": {"en": "Historical Crisis Comparison (MacKinlay 1997 Event Study)", "tr": "Tarihsel Kriz Karşılaştırması (MacKinlay 1997 Olay Çalışması)"},
    "crisis_window": {"en": "Event Window (Cumulative Abnormal Return)", "tr": "Olay Penceresi (Kümülatif Anormal Getiri)"},
    "crisis_sector_select": {"en": "Highlight Sector Across All 6 Crises", "tr": "Tüm 6 Krizde Öne Çıkarılacak Sektör"},
    "crisis_mt_note": {
        "en": "Multiple-testing & cross-sectional dependence discipline: Firm-level BH FDR (`q-val`) & Bonferroni (`p-bonf`) are paired with **both** the Jaffe (1974) Equal-Weighted Event-Portfolio t-test (`n=6` independent events) and the authentic **Kolari & Pynnönen (2010) ADJ-BMP** correlation-adjusted test (`t_KP`, using actual estimation-window residual correlations). Note: 2023Q4 & 2024Q1 `[-150, -30]` estimation windows partially overlap.",
        "tr": "Çoklu test ve yatay-kesit bağımlılık disiplini: Firma bazlı BH FDR (`q-val`) ve Bonferroni (`p-bonf`) yanında **hem** Jaffe (1974) Eşit Ağırlıklı Olay-Portföy t-testi (`n=6` bağımsız kriz) **hem** de gerçek tahmin penceresi kalıntı korelasyonlarıyla hesaplanan **Kolari & Pynnönen (2010) ADJ-BMP (`t_KP`)** testi raporlanır. Not: 2023Q4–2024Q1 `[-150, -30]` tahmin pencereleri kısmen örtüşmektedir.",
    },

    "map_hdr": {"en": "Supply Chain & Global Geopolitical Chokepoint Exposure Map", "tr": "Tedarik Zinciri & Küresel Jeopolitik Darboğaz Haritası"},
    "map_select": {"en": "Select Strategic Chokepoint / Corridor", "tr": "Stratejik Darboğaz / Koridor Seçin"},
    "map_exposed_firms": {"en": "Directly Mapped GeoFin Companies (Real Financial & Crisis Data)", "tr": "Doğrudan Etkilenen GeoFin Şirketleri (Gerçek Finansal & Kriz Verisi)"},

    "tr_hdr": {"en": "Turkey Macro-Geopolitical Risk & BIST Resilience Dashboard", "tr": "Türkiye Makro-Jeopolitik Risk & BIST Dayanıklılık Paneli"},
    "tr_note": {
        "en": "Combines observed `GPRC_TUR`, `USD/TRY`, `Brent USD`, and BIST vs. US peer diagnostics with **IAS-21 accurate TMS 29** separation: only TRY-functional BIST firms (`ASELS, OTKAR, TUPRS, PETKM, FROTO`) transitioned to TMS 29 in 2023Q4; USD/EUR-functional peers (`THYAO, PGSUS, EREGL`) are exempt. Unavailable external series (daily CDS, CBRT rate) are never fabricated.",
        "tr": "Gözlenen `GPRC_TUR`, `USD/TRY`, `Brent USD` ve BIST vs. ABD karşılaştırmalarını **IAS-21 uyumlu TMS 29** ayrımıyla sunar: 2023Q4'te yalnızca TL-fonksiyonel 5 BIST şirketi (`ASELS, OTKAR, TUPRS, PETKM, FROTO`) TMS 29'a geçmiştir; USD/EUR-fonksiyonel `THYAO, PGSUS, EREGL` muaftır. Repoda olmayan dış seriler (günlük CDS, TCMB faizi) asla uydurulmaz.",
    },

    "rep_hdr": {"en": "Executive Summary Generator & Boardroom Report Export", "tr": "Otomatik Yönetici Özeti & Yönetim Kurulu Rapor Dışa Aktarımı"},
    "rep_sub": {
        "en": "Auto-generate a structured 5-part **Executive Summary Brief** and download an 8-section **PDF Executive Report** or 6-sheet **Excel Workbook (.xlsx)** in your active language.",
        "tr": "Aktif dilinizde otomatik 5 bölümlü **Yönetici Özeti** oluşturun ve 8 bölümlü **PDF Yönetici Raporu** veya 6 sekmeli **Excel Çalışma Kitabı (.xlsx)** indirin.",
    },
    "rep_btn_pdf": {"en": "⬇️ Download 8-Section Executive Report (PDF)", "tr": "⬇️ 8 Bölümlü Yönetici Raporunu İndir (PDF)"},
    "rep_btn_xlsx": {"en": "⬇️ Download 6-Sheet Analytics Workbook (Excel)", "tr": "⬇️ 6 Sekmeli Analiz Kitabını İndir (Excel)"},
    "rep_btn_md": {"en": "⬇️ Download Executive Brief (Markdown .md)", "tr": "⬇️ Yönetici Özetini İndir (Markdown .md)"},

    "ask_hdr": {"en": "Ask GeoFin — Zero-Hallucination Data-Grounded Assistant", "tr": "GeoFin'e Sor — Halüsinasyonsuz Veri Tabanlı Analist Asistanı"},
    "ask_sub": {
        "en": "Ask questions in English or Turkish. Every answer is computed dynamically from verified GeoFin datasets with explicit source citations. Missing metrics are never fabricated.",
        "tr": "Türkçe veya İngilizce soru sorun. Her yanıt doğrulanmış GeoFin veri setlerinden dinamik olarak hesaplanır ve kaynakları gösterilir. Repoda bulunmayan veriler asla uydurulmaz.",
    },
    "ask_placeholder": {
        "en": "e.g., How does Two-Way FE / LOFO robustness look? / Which BIST firms are exempt from TMS 29?",
        "tr": "ör. İki Yönlü FE ve LOFO sağlamlık testi ne diyor? / Hangi BIST şirketleri TMS 29'dan muaf?",
    },
    "ask_btn": {"en": "Run Data Query", "tr": "Veri Sorgusunu Çalıştır"},
    # v4.0 UX Simplification Helpers
    "ux_quickstart": {
        "en": "💡 **Quick Start:** Pick a company and a crisis preset from the left sidebar to see instant ROIC, EBITDA & liquidity stress. Open the expandable panels on the left for custom shocks.",
        "tr": "💡 **Hızlı Başlangıç:** Sol menüden bir şirket ve kriz şablonu seçerek ROIC, FAVÖK ve nakit etkisini anında görün. Özel şok ve bilanço ayarları için soldaki açılır kutuları kullanabilirsiniz.",
    },
    "ux_model_status_exp": {
        "en": "ℹ️ Empirical Model Status & 3-Layer Architecture Details",
        "tr": "ℹ️ Ampirik Model Durumu & 3 Katmanlı Mimari Detayları",
    },
    "ux_sb_shocks_exp": {
        "en": "🎛️ Customize Macro & Geopolitical Shocks (8)",
        "tr": "🎛️ Makro & Jeopolitik Şokları Özelleştir (8)",
    },
    "ux_sb_bs_exp": {
        "en": "📊 Customize Balance Sheet Baseline (5)",
        "tr": "📊 Bilanço Başlangıç Değerlerini Özelleştir (5)",
    },
    "ux_sb_adv_exp": {
        "en": "⚙️ Advanced Model & Layer 3 Controls",
        "tr": "⚙️ Gelişmiş Model & Katman 3 Ayarları",
    },

    # Legal, Regulatory (SPK / SEC) & Methodological Disclaimers
    "legal_sidebar_note": {
        "en": "⚖️ **Research & Decision-Support Only:** Not investment advice, price/earnings forecasting, or causal proof. Provided *AS IS* for educational & corporate risk analysis.",
        "tr": "⚖️ **Yalnızca Araştırma & Karar Destek:** Yatırım danışmanlığı, fiyat/kâr tahmini veya nedensellik garantisi değildir (SPK uyumlu bilgilendirme).",
    },
    "legal_footer_hdr": {
        "en": "⚖️ Legal Notice, Regulatory Disclaimer & Methodological Boundaries",
        "tr": "⚖️ Yasal Uyarı, SPK Bilgilendirmesi & Metodolojik Sınırlar",
    },
    "legal_footer_body": {
        "en": (
            "**1. Non-Advisory / No Investment Recommendation:** All data, analytics, econometric estimates, and stress-test scenarios on this platform are provided solely for academic research, educational, and corporate risk-management decision-support purposes. Nothing herein constitutes investment advice, portfolio management, brokerage, or a solicitation to buy, sell, or hold any security under US SEC regulations, Turkish Capital Markets Board (SPK) rules, or any other jurisdiction.\n\n"
            "**2. No Causality or Forecast Guarantee:** Panel regressions and event studies reflect historical conditional associations across 16 surviving large-cap firms—not proven causal effects or guaranteed predictions of future earnings, stock prices, or market behavior. Layer 2 scenario outputs depend on user-editable accounting assumptions.\n\n"
            "**3. Public Data & No Liability (AS IS):** Financial and macroeconomic series are sourced from public endpoints (SEC EDGAR, İş Yatırım, Caldara–Iacoviello GPR, FRED, Yahoo Finance) and provided *AS IS* without warranty of completeness, accuracy, or timeliness. Users are solely responsible for verifying official company filings (KAP / SEC) before making any financial or strategic decision; the author assumes zero liability for any direct or indirect loss."
        ),
        "tr": (
            "**1. SPK Yasal Uyarısı (Yatırım Danışmanlığı Kapsamında Değildir):** Bu platformda yer alan tüm veri, analiz, ekonometrik tahmin, senaryo ve yorumlar yalnızca akademik araştırma, eğitim ve kurumsal risk analitiği karar desteği amacıyla sunulmaktadır. **Burada yer alan yatırım bilgi, yorum ve tavsiyeleri yatırım danışmanlığı kapsamında değildir.** Yatırım danışmanlığı hizmeti; aracı kurumlar, portföy yönetim şirketleri ve mevduat kabul etmeyen bankalar ile müşteri arasında imzalanacak yatırım danışmanlığı sözleşmesi çerçevesinde sunulmaktadır. Hiçbir çıktı herhangi bir sermaye piyasası aracının alım, satım veya elde tutulması yönünde tavsiye niteliği taşımaz.\n\n"
            "**2. Nedensellik ve Tahmin Garantisi Yoktur:** Panel sabit etki regresyonları ve olay çalışması bulguları, 16 büyük ölçekli şirket üzerindeki tarihsel koşullu ilişkileri yansıtır; kesin nedensellik kanıtı veya gelecek dönem hisse fiyatı/kâr tahmini değildir. Katman 2 stres testi çıktıları açık muhasebe özdeşliklerine ve kullanıcı varsayımlarına dayalı senaryo duyarlılığıdır.\n\n"
            "**3. Kamuya Açık Veri & Sorumluluk Reddi ('Olduğu Gibi'):** Finansal ve makro veriler kamuya açık kaynaklardan (SEC EDGAR, İş Yatırım, Caldara–Iacoviello GPR, FRED, Yahoo Finance) derlenmiş olup eksiksizlik, güncellik veya ticari kullanım garantisi olmaksızın *olduğu gibi* sunulmaktadır. Resmi KAP ve SEC bildirimlerinin teyidi kullanıcının sorumluluğundadır; bu platformdaki çıktılara dayanılarak alınacak kararlar sonucu doğabilecek doğrudan veya dolaylı zararlardan yazar sorumlu tutulamaz."
        ),
    },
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
