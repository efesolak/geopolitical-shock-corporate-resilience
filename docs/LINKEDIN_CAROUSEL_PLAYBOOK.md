# LinkedIn Lansman & 8 Slaytlık PDF Carousel Rehberi

> **ÖNEMLİ:** Önce kendi bilgisayarında `python run_all.py --live` komutunu çalıştır.
> Ardından `outputs/regression_results.md` ve `outputs/event_study_sector_summary.csv` dosyalarındaki **gerçek canlı rakamları** aşağıdaki `[CANLI SONUÇ]` alanlarına yerleştir ve `visuals/` klasöründeki 300 DPI grafikleri Canva/PowerPoint'te 8 slaytlık PDF'e koy.

---

## 8 Slaytlık LinkedIn PDF Carousel Kurgusu

### Slayt 1 — Kanca (Kapak)
**Başlık:** Savaş, Tarife ve Hürmüz Krizi Bilançoları Nasıl Vuruyor?
**Alt Başlık:** 16 Şirket (BIST vs. ABD), 10 Yıl (2016–2026) ve 6 Büyük Jeopolitik Şok Üzerinde Ekonometrik Bilanço Röntgeni
**Görsel:** Koyu lacivert arka plan, kırmızı ince üst çizgi (The Economist stili), alt köşede adın ve *"GitHub + Canlı Simülatör Linki Yorumda"*.

### Slayt 2 — Problem ve Araştırma Evreni
- 4 Stratejik Sektör × 4 Rakip = **16 Şirket** (8 BIST vs. 8 ABD SEC devi: ASELS-LMT, THYAO-DAL, TUPRS-VLO, FROTO-F...).
- 2018–2026 arası **6 doğrulanmış şok:** 2018 TR-ABD Krizi, 2022 Ukrayna, 2023 Orta Doğu, 2024 Kızıldeniz, Nisan 2025 ABD Tarifeleri (EO 14257), Mart 2026 İran Savaşı & Hürmüz Krizi.
- **Veri & Metodoloji:** Caldara-Iacoviello GPR (`GPRT` vs. `GPRA` + `GPRC_TUR`), resmi SEC EDGAR Company Facts XBRL, İş Yatırım IAS-21 USD, tatil-uyumlu Event Study ve TMS 29 kontrollü Panel Sabit Etkiler Regresyonu.

### Slayt 3 — Tehdit (`GPRT`) vs. Fiili Savaş (`GPRA`)
**Görsel:** `visuals/01_gpr_threats_vs_acts_timeline.png`
**Mesaj:** `[CANLI SONUÇ: M2 regresyonundaki GPRT, GPRA ve GPRC_TUR katsayılarını tek cümlede özetle]`

### Slayt 4 — Piyasa İlk 5 Günde Ne Yapıyor? (Event Study)
**Görsel:** `visuals/02_event_study_car_curves.png`
**Mesaj:** Şok günü (`t = 0`) sonrası `[-5, +20]` işlem gününde ortalama kümülatif anormal getiriler (`CAR`):
- Savunma: `[CANLI SONUÇ %]` | Enerji: `[CANLI SONUÇ %]` | Havacılık: `[CANLI SONUÇ %]` | Sanayi: `[CANLI SONUÇ %]`

### Slayt 5 — BIST vs. Küresel Rakipler: Kimin Bilançosu Zırhlı?
**Görsel:** `visuals/03_bist_vs_global_resilience_matrix.png`
**Mesaj:** 10 yıllık ortalama FAVÖK marjı ile Bileşik Bilanço Dayanıklılık Endeksi (Kaldıraç, Nakit Oranı, ROIC, Altman Z''-Score) matrisinde öne çıkan Türk ve küresel liderler.

### Slayt 6 — Bilançoyu Kurtaran İki Kalkan (Etkileşim Bulgusu)
**Görsel:** `visuals/04_balance_sheet_shield_interaction.png`
**Mesaj:** Şirketleri savaşın kendisi değil, **krize yüksek kaldıraçla yakalanmak** vuruyor. `+2 SD` jeopolitik şokta 3.5x vs. 1.0x borçlu şirket farkı: `[CANLI SONUÇ puan]`.

### Slayt 7 — Yönetim Kurulu Stres Testi & 4 Strateji Kuralı
**Görsel:** `visuals/05_csuite_stress_test_fan.png`
1. **Finansman Kalkanı:** Net Borç/FAVÖK < 1.5x, Nakit Oranı > 0.40x.
2. **Ürün & Fiyatlama:** Enerji/navlun endeksli sözleşmeler ve çift kaynaklı modüler tedarik.
3. **Pazara Giriş:** Tek darboğaz koridoruna bağımlılığı kır, 2026 AB SKDM (CBAM) uyumuyla yakın tedarik avantajı yakala.
4. **Kurum İçi Dayanıklılık:** Hızlı karar alan ERM kültürü ve krizde güven veren kurum kimliği.

### Slayt 8 — Açık Kaynak Repo & Canlı Simülatör
Tüm Python veri boru hattı, birim testler, ekonometrik tablolar ve sektöre göre kalibre edilmiş **Streamlit C-Suite Simülatörü** GitHub'da açık kaynak. Linkler ilk yorumda!

---

## Hazır LinkedIn Gönderi Metni (Türkçe)

Savaş, ticaret tarifesi veya Hürmüz Boğazı gibi bir enerji darboğazı vurduğunda hangi şirketler ayakta kalıyor, hangilerinin marjı eriyor?

Bunu sezgilerle değil, 10 yıllık gerçek bilanço ve piyasa verileriyle test etmek için **GeoFin Resilience Engine** adını verdiğim açık kaynaklı bir ekonometri ve kurumsal strateji projesi geliştirdim.

📊 **Araştırma Kapsamı (2016–2026):**
• **16 Şirket (BIST vs. ABD Birebir Kıyas):** Savunma (ASELS, OTKAR vs. LMT, RTX), Havacılık (THYAO, PGSUS vs. DAL, UAL), Enerji (TUPRS, PETKM vs. VLO, XOM) ve İhracatçı Sanayi (FROTO, EREGL vs. F, NUE).
• **6 Büyük Kırılma:** 2018 TR-ABD gerilimi, 2022 Ukrayna Savaşı, 2023 Orta Doğu, 2024 Kızıldeniz, Nisan 2025 ABD Tarifeleri (EO 14257) ve Mart 2026 İran Savaşı & Hürmüz Krizi.
• **Metodoloji:** Caldara-Iacoviello GPR (`GPRT` Tehdit vs. `GPRA` Fiili Savaş + `GPRC_TUR`), resmi SEC EDGAR XBRL ve İş Yatırım USD tabloları, MacKinlay Event Study ve TMS 29 kontrollü Panel Sabit Etkiler Regresyonu.

🔍 **Öne Çıkan 3 Bulgu:**
1️⃣ `[CANLI SONUÇ 1 — Tehdit vs Fiili Savaş farkı]`
2️⃣ `[CANLI SONUÇ 2 — Event study sektörel ayrışma]`
3️⃣ `[CANLI SONUÇ 3 — Kaldıraç ve Nakit Oranının FAVÖK marjını koruma gücü]`

Sadece analizde bırakmadım: modelin katsayılarını sektöre göre kalibre edilmiş bir **Yönetim Kurulu (C-Suite) Stres Testi Simülatörüne** (Streamlit) bağladım. Borçluluk, nakit oranı ve petrol/savaş şoku senaryolarını oynatarak FAVÖK ve ROIC etkisini canlı test edebilirsiniz.

Tüm Python kodları, birim testleri ve strateji rehberi GitHub'da açık kaynak — linkler ilk yorumda. Kurumsal finans, strateji ve risk yönetimi perspektifinden yorumlarınızı bekliyorum. 👇

#CorporateFinance #Strategy #Geopolitics #Econometrics #DataAnalytics #BIST #FinancialAnalysis #Python
