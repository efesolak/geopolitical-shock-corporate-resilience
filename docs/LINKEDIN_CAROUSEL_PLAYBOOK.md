# LinkedIn Lansman & 8 Slaytlık PDF Carousel Rehberi (v2.1)

> Tüm sayısal bulgular, kesin 4 çeyreklik TTM (`min_periods=4`), Driscoll–Kraay (Bartlett) standart hataları ve Benjamini–Hochberg / Bonferroni çoklu test düzeltmelerinin uygulandığı **v2.1** canlı çıktılarından (`outputs/regression_results.md`, `outputs/model_coefficients.json`, `outputs/event_study_sector_summary.csv`) alınmıştır. Çalışma bir senaryo ve ampirik inceleme çalışmasıdır; yatırım tavsiyesi veya kesin tahmin iddiası taşımaz.

---

## 8 Slaytlık LinkedIn PDF Carousel Kurgusu

### Slayt 1 — Kanca (Kapak)
**Başlık:** Savaş, Tarife ve Hürmüz Krizi Bilançoları Nasıl Vuruyor?
**Alt Başlık:** 16 Şirket (BIST vs. ABD), 10 Yıl (2016–2026) ve 6 Büyük Jeopolitik Şok Üzerinde Ekonometrik Bilanço İncelemesi
**Görsel:** Koyu lacivert arka plan, kırmızı ince üst çizgi (The Economist stili), alt köşede **Efe Solak** ve *"GitHub + Canlı Simülatör Linki Yorumda"*.

### Slayt 2 — Problem ve Araştırma Evreni
- 4 Stratejik Sektör × 4 Rakip = **16 Şirket** (8 BIST vs. 8 ABD SEC devi: ASELS-LMT, THYAO-DAL, TUPRS-VLO, FROTO-F...).
- 2018–2026 arası **6 doğrulanmış şok:** 2018 TR-ABD Krizi, 2022 Ukrayna, 2023 Orta Doğu, 2024 Kızıldeniz, Nisan 2025 ABD Tarifeleri (EO 14257), Mart 2026 İran Savaşı & Hürmüz Krizi.
- **Veri & Metodoloji:** Caldara-Iacoviello GPR (`GPRT` vs. `GPRA` + `GPRC_TUR`), SEC EDGAR Company Facts XBRL, İş Yatırım IAS-21 USD, tatil-uyumlu MacKinlay Event Study (BH FDR & Bonferroni düzeltmeli) ve kesin 4Q TTM / TMS 29 kontrollü Panel Sabit Etkiler Regresyonu.

### Slayt 3 — Tehdit (`GPRT`) vs. Fiili Savaş (`GPRA`)
**Görsel:** `visuals/01_gpr_threats_vs_acts_timeline.png`
**Mesaj:** Model 2'de ($N=669$) küresel tehdit endeksi (`GPRT`) FAVÖK marjıyla pozitif ilişki gösterirken ($+1.457^{***}$, $p=0.001$), Türkiye'ye özgü jeopolitik riskin BIST şirketleriyle etkileşimi (`GPRC_TUR × BIST`) marj üzerinde negatif baskı yaratıyor ($-1.847^{**}$, $p=0.012$).

### Slayt 4 — Piyasa İlk Günlerde Ne Yapıyor? (Event Study)
**Görsel:** `visuals/02_event_study_car_curves.png`
**Mesaj:** Şok günü (`t = 0`) çevresinde ortalama kümülatif anormal getiriler (`CAR`):
- **ABD Havacılık (`[-1, +5]`):** `-8.48%` (Bonferroni düzeltmeli $p=0.017^{**}$, BH $q=0.017^{**}$)
- **ABD Savunma (`[-1, +5]`):** `+4.35%` (BH FDR $q=0.035^{**}$, Bonferroni $p=0.069^{*}$)
- **BIST Enerji (`[0, +20]`):** `+7.41%` (ham $p=0.073^{*}$, çoklu test düzeltmesi sonrası anlamlılık zayıflıyor — tek başına kesin kural sayılmamalı)

### Slayt 5 — BIST vs. Küresel Rakipler: Kimin Bilançosu Zırhlı?
**Görsel:** `visuals/03_bist_vs_global_resilience_matrix.png`
**Mesaj:** Kesin 4 çeyrek TTM (`min_periods=4`) ile hesaplanan 10 yıllık ortalama FAVÖK marjı ve Bileşik Bilanço Dayanıklılık Endeksi (Kaldıraç, Nakit Oranı, ROIC, Altman Z''-Score) karşılaştırması.

### Slayt 6 — Bilançoyu Koruyan Kalkanlar: Model 4 (ROIC Shield)
**Görsel:** `visuals/04_balance_sheet_shield_interaction.png`
**Mesaj:** Sermaye verimliliği (ROIC, $N=568$, Within $R^2=0.131$) modelinde geçmiş dönem nakit oranı (`+12.017**`, $p=0.023$) ve `GPR × Nakit` etkileşimi (`+7.535**`, $p=0.039$) pozitif; kaldıraç (`-0.821**`, $p=0.030$) ve `GPR × Kaldıraç` (`-0.665*`, $p=0.055$) ise baskı yönünde. *(Not: Ekonometrik panel bulguları nedensellik kesinliği değil, güçlü ampirik ilişki sunar.)*

### Slayt 7 — Yönetim Kurulu Stres Testi & 4 Strateji Kuralı
**Görsel:** `visuals/05_csuite_stress_test_fan.png`
Model 4 senaryolarında (Hürmüz krizi simülasyonunda $+2.5$ SD GPR ve $+60\%$ petrol şoku altında) düşük kaldıraçlı ve yüksek nakitli bilanço profili ile yüksek kaldıraçlı/düşük nakitli profil arasında **16.2 puanlık** ROIC farkı oluşuyor:
1. **Finansman Kalkanı:** Net Borç/FAVÖK < 1.5x, Nakit Oranı > 0.40x.
2. **Ürün & Fiyatlama:** Enerji/navlun endeksli sözleşmeler ve çift kaynaklı tedarik.
3. **Pazara Giriş:** Tek darboğaz koridoruna bağımlılığı azaltmak, AB SKDM (CBAM) uyumu ve yakın tedarik.
4. **Kurum İçi Dayanıklılık:** Hızlı karar alan ERM yapısı ve krizde güven veren kurum kimliği.

### Slayt 8 — Açık Kaynak Repo & Canlı Simülatör
Tüm Python veri boru hattı, 8 birim testi, ekonometrik tablolar ve **Streamlit C-Suite Simülatörü** GitHub'da açık kaynak. Linkler ilk yorumda!

---

## Hazır LinkedIn Gönderi Metni (Türkçe — v2.1)

Savaş, ticaret tarifesi veya Hürmüz Boğazı gibi bir enerji darboğazı gündeme geldiğinde bilançoların sermaye verimliliği (ROIC) ve piyasa tepkisi nasıl farklılaşıyor?

Bunu 10 yıllık gerçek bilanço ve piyasa verileriyle incelemek için **GeoFin Resilience Engine (v2.1)** adını verdiğim açık kaynaklı veri analitiği ve senaryo simülasyonu projesini geliştirdim.

📊 **Araştırma Kapsamı (2016–2026):**
• **16 Şirket (BIST vs. ABD):** Savunma (ASELS, OTKAR vs. LMT, RTX), Havacılık (THYAO, PGSUS vs. DAL, UAL), Enerji (TUPRS, PETKM vs. VLO, XOM) ve Sanayi (FROTO, EREGL vs. F, NUE).
• **6 Kırılma Dönemi:** 2018 TR-ABD gerilimi, 2022 Rusya-Ukrayna Savaşı, 2023 Orta Doğu, 2024 Kızıldeniz, Nisan 2025 ABD Tarifeleri (EO 14257) ve Mart 2026 İran Savaşı & Hürmüz Krizi.
• **Metodoloji:** Caldara-Iacoviello GPR (`GPRT` Tehdit vs. `GPRA` Fiili Savaş + `GPRC_TUR`), SEC EDGAR XBRL, İş Yatırım USD tabloları, kesin 4 çeyrek TTM (`min_periods=4`), TMS 29 kontrolü, Driscoll–Kraay standart hatalı Panel Sabit Etkiler regresyonları ve BH FDR / Bonferroni düzeltmeli MacKinlay Event Study.

🔍 **Öne Çıkan Ampirik Bulgular (v2.1):**
1️⃣ **Nakit ve Kaldıraç (Model 4 — ROIC, $N=568$):** Önceki dönem nakit oranı ($+12.017^{**}$, $p=0.023$) ve `GPR × Nakit` etkileşimi ($+7.535^{**}$, $p=0.039$) sermaye verimliliğini desteklerken; kaldıraç ($-0.821^{**}$, $p=0.030$) ve `GPR × Kaldıraç` ($-0.665^{*}$, $p=0.055$) aşağı yönlü baskı sergiliyor.
2️⃣ **Piyasa Fiyatlaması (Event Study):** Şok çevresindeki `[-1, +5]` penceresinde ABD Havacılık ortalama `-8.48%` (Bonferroni $p=0.017^{**}$) ile sert negatif, ABD Savunma ise `+4.35%` (BH $q=0.035^{**}$) ile pozitif ayrışıyor.
3️⃣ **Senaryo Simülatörü:** Elde edilen katsayıları sektörel kırılımlarla birlikte interaktif **Streamlit** simülatörüne bağladım; farklı şok ve bilanço senaryolarını canlı test edebilirsiniz. *(Çalışma bir senaryo ve ekonometrik inceleme çalışmasıdır; yatırım tavsiyesi değildir.)*

GitHub kodu, birim testleri ve canlı simülatör ilk yorumda. Kurumsal finans, risk ve veri analitiği perspektifinden yorumlarınızı merak ediyorum. 👇

#CorporateFinance #Strategy #Geopolitics #Econometrics #DataAnalytics #BIST #FinancialAnalysis #Python
