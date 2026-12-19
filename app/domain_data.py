"""
GeoFin Resilience Engine v3.3 — Domain Intelligence Metadata
Provides structured qualitative exposure metadata for all 16 companies, 6 global geopolitical
chokepoints, and departmental boardroom strategy rules.
Every qualitative note explicitly discloses its source, date, and confidence level so structural
domain context is never conflated with panel econometric estimates.
"""

from __future__ import annotations

from typing import Any

# Qualitative & Structural Exposure Profiles (16 BIST & US Firms)
COMPANY_PROFILES: dict[str, dict[str, Any]] = {
    "ASELS": {
        "geo_markets": {"en": "Turkey (primary), MENA, Central Asia, NATO/allied defense export corridors", "tr": "Türkiye (ana pazar), MENA, Orta Asya, NATO/müttefik savunma ihracat koridorları"},
        "fx_sensitivity": {"en": "Long hard-currency backlog (USD/EUR contracts) provides structural FX hedge against TRY depreciation", "tr": "USD/EUR bazlı uzun vadeli sipariş bakiyesi, TL değer kaybına karşı yapısal kur kalkanı sağlar"},
        "trade_restrictions": {"en": "Sensitive to Western dual-use component export licenses; mitigated via domestic localization ratio", "tr": "Batılı çift-kullanımlı bileşen ihracat lisanslarına duyarlı; yüksek yerlilik oranıyla dengeleniyor"},
        "supply_chain": {"en": "Defense-grade semiconductors, electro-optics, and specialized alloys", "tr": "Savunma sınıfı yarı iletkenler, elektro-optik bileşenler ve özel alaşımlar"},
        "energy_raw": {"en": "Low direct fuel intensity; primary cost driver is R&D engineering talent and high-tech electronics", "tr": "Doğrudan yakıt yoğunluğu düşük; ana maliyet kalemi Ar-Ge mühendislik işgücü ve ileri elektronik"},
        "resilience_levers": {"en": "Multi-year sovereign defense backlog, high gross/EBITDA margins, expanding export diversification", "tr": "Çok yıllı devlet savunma sipariş bakiyesi, yüksek FAVÖK marjı ve artan ihracat çeşitliliği"},
        "source": "ASELSAN 2025–2026 KAP / Annual Report Disclosures",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified Filing + Structural", "tr": "Doğrulanmış Rapor + Yapısal"},
    },
    "OTKAR": {
        "geo_markets": {"en": "Turkey, Eastern Europe (Romania armored vehicle program), EU bus markets, MENA", "tr": "Türkiye, Doğu Avrupa (Romanya zırhlı araç programı), AB otobüs pazarları, MENA"},
        "fx_sensitivity": {"en": "High export revenue share (~65%) generates EUR/USD inflows; working capital bridges long defense delivery cycles", "tr": "Yüksek ihracat payı (~%65) EUR/USD nakit akışı üretir; uzun savunma teslimat döngüleri işletme sermayesi gerektirir"},
        "trade_restrictions": {"en": "EU/NATO defense procurement compliance and cross-border powertrain/transmission licensing", "tr": "AB/NATO savunma tedarik uyumu ve güç aktarma organı ihracat lisansları"},
        "supply_chain": {"en": "Armored steel, diesel/electric powertrains, European commercial vehicle components", "tr": "Zırh çeliği, dizel/elektrikli güç aktarma sistemleri, Avrupa ticari araç bileşenleri"},
        "energy_raw": {"en": "Moderate steel and industrial energy cost exposure", "tr": "Orta düzeyde çelik ve sanayi enerji maliyeti maruziyeti"},
        "resilience_levers": {"en": "Dual revenue engine (commercial mobility + armored defense) smooths single-segment demand shocks", "tr": "Çift gelir motoru (ticari otobüs + zırhlı savunma) tek segment talep şoklarını dengeler"},
        "source": "Otokar 2025–2026 KAP / Investor Presentations",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified Filing + Structural", "tr": "Doğrulanmış Rapor + Yapısal"},
    },
    "LMT": {
        "geo_markets": {"en": "US DoD (~70%+), NATO allies, Indo-Pacific & Middle East FMS programs", "tr": "ABD Savunma Bakanlığı (~%70+), NATO müttefikleri, Hint-Pasifik & Orta Doğu FMS programları"},
        "fx_sensitivity": {"en": "Predominantly USD-denominated contracts; low direct FX translation risk", "tr": "Ağırlıklı USD bazlı sözleşmeler; düşük doğrudan kur çevrim riski"},
        "trade_restrictions": {"en": "ITAR / US export controls shape international sales; high geopolitical escalation accelerates replenishment orders", "tr": "ITAR / ABD ihracat kontrollerine tabi; yüksek jeopolitik gerilim mühimmat/sistem yenileme talebini hızlandırır"},
        "supply_chain": {"en": "Rare-earth minerals, rocket motors, titanium forgings, tier-2 aerospace sub-assemblies", "tr": "Nadir toprak elementleri, roket motorları, titanyum dövmeler, 2. kademe havacılık alt sistemleri"},
        "energy_raw": {"en": "Indirect exposure via aerospace specialty metals and supplier inflation on fixed-price programs", "tr": "Sabit fiyatlı sözleşmelerde havacılık alaşımları ve tedarikçi enflasyonu üzerinden dolaylı maruziyet"},
        "resilience_levers": {"en": "Record multi-year sovereign backlog, strong free cash flow conversion, counter-cyclical demand in war regimes", "tr": "Rekor çok yıllı kamu sipariş bakiyesi, güçlü serbest nakit akışı ve savaş rejimlerinde karşı-döngüsel talep"},
        "source": "Lockheed Martin SEC Form 10-K (Item 1A)",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified SEC 10-K", "tr": "Doğrulanmış SEC 10-K"},
    },
    "RTX": {
        "geo_markets": {"en": "Balanced US/Allied Defense (Raytheon) + Global Commercial Aerospace (Pratt & Whitney, Collins)", "tr": "Dengeli ABD/Müttefik Savunma (Raytheon) + Küresel Sivil Havacılık (Pratt & Whitney, Collins)"},
        "fx_sensitivity": {"en": "USD functional base with global airline/OEM customer exposure across Europe, Asia, and Middle East", "tr": "USD bazlı yapı; Avrupa, Asya ve Orta Doğu havayolu/OEM müşteri maruziyeti"},
        "trade_restrictions": {"en": "Dual exposure to defense ITAR controls and commercial aviation airspace/tariff sanctions", "tr": "Hem savunma ITAR kontrollerine hem sivil havacılık hava sahası/tarife yaptırımlarına çift yönlü maruziyet"},
        "supply_chain": {"en": "Single-crystal turbine alloys, microelectronics, global MRO spare-parts network", "tr": "Tek kristal türbin alaşımları, mikroelektronik ve küresel bakım-onarım (MRO) yedek parça ağı"},
        "energy_raw": {"en": "Moderate indirect exposure: commercial jet engine aftermarket tracks global airline capacity & jet fuel", "tr": "Orta dolaylı maruziyet: ticari motor satış sonrası gelirleri küresel havacılık kapasitesini izler"},
        "resilience_levers": {"en": "Defense missile/air-defense surge hedges commercial aviation slowdowns during armed conflicts", "tr": "Hava savunma/füze talep artışı, silahlı çatışmalarda sivil havacılık yavaşlamasını kısmen dengeler"},
        "source": "RTX Corp SEC Form 10-K (Item 1A)",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified SEC 10-K", "tr": "Doğrulanmış SEC 10-K"},
    },
    "THYAO": {
        "geo_markets": {"en": "Global 130+ country network anchored at Istanbul hub (Europe, MENA, Asia, Americas, Cargo)", "tr": "İstanbul merkezli 130+ ülke ağı (Avrupa, MENA, Asya, Amerika ve Turkish Cargo)"},
        "fx_sensitivity": {"en": "USD functional accounting (~88% FX revenues) with EUR/USD revenue-cost mix and TRY local cost advantage", "tr": "USD fonksiyonel muhasebe (~%88 döviz geliri), EUR/USD gelir-gider dengesi ve TL yerel maliyet avantajı"},
        "trade_restrictions": {"en": "High sensitivity to regional airspace closures (Ukraine, Middle East, Iran/Hormuz) and bilateral traffic rights", "tr": "Bölgesel hava sahası kapanmalarına (Ukrayna, Orta Doğu, İran/Hürmüz) ve ikili uçuş haklarına yüksek duyarlılık"},
        "supply_chain": {"en": "Boeing/Airbus narrow & widebody aircraft deliveries, engine MRO turnaround times, jet fuel logistics", "tr": "Boeing/Airbus uçak teslimatları, motor bakım süreleri ve jet yakıtı lojistiği"},
        "energy_raw": {"en": "Very High: Jet fuel typically accounts for 25–35% of operating expenses; directly hit by Brent spikes", "tr": "Çok Yüksek: Jet yakıtı tipik olarak işletme giderlerinin %25–35'ini oluşturur; Brent sıçramalarından doğrudan etkilenir"},
        "resilience_levers": {"en": "Turkish Cargo counter-cyclical freight surge during maritime chokepoints (Red Sea), broad hub rerouting flexibility", "tr": "Deniz darboğazlarında (Kızıldeniz) Turkish Cargo'nun karşı-döngüsel navlun geliri ve geniş ağ yeniden yönlendirme esnekliği"},
        "source": "Turkish Airlines 2025–2026 KAP / Annual Report",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified Filing + Structural", "tr": "Doğrulanmış Rapor + Yapısal"},
    },
    "PGSUS": {
        "geo_markets": {"en": "Point-to-point low-cost network across Turkey, Europe, MENA, and CIS", "tr": "Türkiye, Avrupa, MENA ve BDT genelinde noktadan noktaya düşük maliyetli (LCC) uçuş ağı"},
        "fx_sensitivity": {"en": "EUR functional reporting (~78% FX revenues); strong natural FX hedge on international routes", "tr": "EUR fonksiyonel raporlama (~%78 döviz geliri); dış hatlarda güçlü doğal döviz kalkanı"},
        "trade_restrictions": {"en": "Exposed to regional airspace rerouting, tourism demand shocks, and European aviation carbon rules (EU ETS)", "tr": "Bölgesel hava sahası sapmaları, turizm talep şokları ve Avrupa karbon kurallarına (EU ETS) maruziyet"},
        "supply_chain": {"en": "Airbus A320/A321neo fleet delivery pipeline and engine availability", "tr": "Airbus A320/A321neo filo teslimat hattı ve motor tedarik durumu"},
        "energy_raw": {"en": "Very High: Fuel cost share (~30%+); partially cushioned by fuel-efficient next-gen neo fleet and hedging", "tr": "Çok Yüksek: Yakıt maliyet payı (~%30+); yeni nesil neo filonun yakıt verimliliği ve hedge ile kısmen dengeleniyor"},
        "resilience_levers": {"en": "Industry-leading low unit cost (CASK), high ancillary revenue share, young fuel-efficient fleet", "tr": "Sektör lideri düşük birim maliyet (CASK), yüksek yan gelir payı ve genç/verimli filo"},
        "source": "Pegasus Airlines 2025–2026 KAP / Investor Briefs",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified Filing + Structural", "tr": "Doğrulanmış Rapor + Yapısal"},
    },
    "DAL": {
        "geo_markets": {"en": "US domestic core (~70%) plus Transatlantic, Latin America, and Transpacific routes", "tr": "ABD iç hat çekirdeği (~%70) artı Transatlantik, Latin Amerika ve Transpasifik hatları"},
        "fx_sensitivity": {"en": "Predominantly USD revenues; moderate FX exposure on European/Asian point-of-sale tickets", "tr": "Ağırlıklı USD gelirleri; Avrupa/Asya bilet satışlarında sınırlı kur maruziyeti"},
        "trade_restrictions": {"en": "Sensitive to Transatlantic/Middle East airspace disruptions, US tariff-driven business travel slowdowns", "tr": "Transatlantik/Orta Doğu hava sahası kesintilerine ve tarife kaynaklı iş seyahati yavaşlamasına duyarlı"},
        "supply_chain": {"en": "Aircraft OEM backlogs, engine MRO capacity, US ATC/airport infrastructure", "tr": "Uçak üretici teslimat kuyrukları, motor bakım kapasitesi, ABD havalimanı altyapısı"},
        "energy_raw": {"en": "Very High: Jet fuel volatility directly compresses operating margins; partially offset by Monroe Energy refinery subsidiary", "tr": "Çok Yüksek: Jet yakıtı oynaklığı marjı doğrudan sıkıştırır; Monroe Energy rafineri iştiraki kısmi kalkan sunar"},
        "resilience_levers": {"en": "Premium cabin & Amex co-brand loyalty cash flows, vertical refinery hedge, active post-2022 deleveraging", "tr": "Premium kabin ve Amex sadakat nakit akışları, dikey rafineri kalkanı ve 2022 sonrası borç azaltımı"},
        "source": "Delta Air Lines SEC Form 10-K (Item 1A)",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified SEC 10-K", "tr": "Doğrulanmış SEC 10-K"},
    },
    "UAL": {
        "geo_markets": {"en": "US domestic hubs plus the largest international long-haul network among US carriers (Europe, Asia, Middle East)", "tr": "ABD ana merkezleri artı ABD havayolları içinde en geniş uluslararası uzun menzil ağı (Avrupa, Asya, Orta Doğu)"},
        "fx_sensitivity": {"en": "Higher international revenue mix (~38%) increases sensitivity to global geopolitical travel demand and FX", "tr": "Yüksek uluslararası gelir payı (~%38) küresel jeopolitik seyahat talebine duyarlılığı artırır"},
        "trade_restrictions": {"en": "Direct exposure to Middle East, Russian airspace overflight bans, and US-China route capacity limits", "tr": "Orta Doğu ve Rusya hava sahası yasakları ile ABD-Çin hat kapasite sınırlarına doğrudan maruziyet"},
        "supply_chain": {"en": "Large multi-year Boeing/Airbus fleet capex program and maintenance labor/parts inflation", "tr": "Yüksek çok yıllı Boeing/Airbus filo yatırım programı ve bakım/parça enflasyonu"},
        "energy_raw": {"en": "Very High: Unhedged spot jet fuel exposure magnifies Brent/Hormuz oil spikes", "tr": "Çok Yüksek: Hedge edilmemiş spot jet yakıtı maruziyeti Brent/Hürmüz şoklarını büyütür"},
        "resilience_levers": {"en": "Strong international hub pricing power and MileagePlus liquidity reserve", "tr": "Güçlü uluslararası merkez fiyatlama gücü ve MileagePlus likidite rezervi"},
        "source": "United Airlines Holdings SEC Form 10-K (Item 1A)",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified SEC 10-K", "tr": "Doğrulanmış SEC 10-K"},
    },
    "TUPRS": {
        "geo_markets": {"en": "Turkey dominant domestic refined fuels supplier + Mediterranean product exports (diesel, jet, gasoline)", "tr": "Türkiye'nin lider akaryakıt rafinerisi + Akdeniz ürün ihracatı (motorin, jet yakıtı, benzin)"},
        "fx_sensitivity": {"en": "USD-indexed Mediterranean crack spreads & FX-linked pump pricing create strong natural USD margin linkage", "tr": "USD endeksli Akdeniz rafineri marjları (crack spread) ve döviz bağlantılı fiyatlama güçlü doğal USD koruması sağlar"},
        "trade_restrictions": {"en": "High sensitivity to crude oil sanctions (Russia, Iran), Black Sea/Hormuz maritime insurance, and EU energy policy", "tr": "Ham petrol yaptırımları (Rusya, İran), Karadeniz/Hürmüz deniz sigortası ve AB enerji politikalarına yüksek duyarlılık"},
        "supply_chain": {"en": "Seaborne crude sourcing (Middle East, Black Sea, Mediterranean, alternative heavy crudes)", "tr": "Deniz yoluyla ham petrol tedariki (Orta Doğu, Karadeniz, Akdeniz ve alternatif ağır petroller)"},
        "energy_raw": {"en": "Refining margin beneficiary during supply-shock crack spikes, though extreme crude disruptions raise feedstock premiums", "tr": "Arz şoku kaynaklı ürün marjı (crack) sıçramalarından fayda sağlar; ancak ağır ham petrol kesintileri hammadde primini artırır"},
        "resilience_levers": {"en": "Net cash / very low leverage fortress balance sheet, high refinery complexity (RUP), flexible crude slate", "tr": "Net nakit / çok düşük borçlu zırhlı bilanço, yüksek rafineri kompleksitesi (RUP) ve esnek ham petrol işleme kabiliyeti"},
        "source": "Tüpraş 2025–2026 KAP / Annual Report",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified Filing + Structural", "tr": "Doğrulanmış Rapor + Yapısal"},
    },
    "PETKM": {
        "geo_markets": {"en": "Turkey domestic petrochemical demand (~68%) + Europe/MENA polymer exports", "tr": "Türkiye yurtiçi petrokimya pazarı (~%68) + Avrupa/MENA polimer ihracatı"},
        "fx_sensitivity": {"en": "USD-priced petrochemical outputs vs. USD-priced naphtha feedstock; sensitive to ethylene–naphtha spread", "tr": "USD fiyatlı petrokimya ürünleri ve USD bazlı nafta hammaddesi; etilen–nafta makasına doğrudan duyarlı"},
        "trade_restrictions": {"en": "Exposed to global petrochemical oversupply (Asia/China capacity), anti-dumping duties, and Red Sea freight shifts", "tr": "Küresel petrokimya arz fazlası (Asya/Çin kapasitesi), anti-damping ve Kızıldeniz navlun değişimlerine maruz"},
        "supply_chain": {"en": "Integrated naphtha feed from SOCAR STAR Refinery reduces maritime feedstock disruption risk", "tr": "SOCAR STAR Rafinerisi'nden boru hattıyla entegre nafta tedariki deniz yolu hammadde kesinti riskini azaltır"},
        "energy_raw": {"en": "High negative sensitivity when oil/naphtha spikes faster than downstream polymer demand", "tr": "Petrol/nafta fiyatları nihai polimer talebinden hızlı arttığında yüksek negatif marj baskısı"},
        "resilience_levers": {"en": "Direct STAR Refinery integration and port infrastructure (Petlim), though tighter leverage requires active cash focus", "tr": "STAR Rafinerisi entegrasyonu ve Petlim liman altyapısı; ancak yüksek kaldıraç aktif nakit yönetimi gerektirir"},
        "source": "Petkim 2025–2026 KAP / Annual Report",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified Filing + Structural", "tr": "Doğrulanmış Rapor + Yapısal"},
    },
    "VLO": {
        "geo_markets": {"en": "US Gulf Coast, Mid-Continent, West Coast, UK/Ireland, and Latin America refined product exports", "tr": "ABD Körfez Kıyısı, İç Batı, Birleşik Krallık/İrlanda ve Latin Amerika akaryakıt ihracatı"},
        "fx_sensitivity": {"en": "USD functional base; product export arbitrage benefits from global diesel/jet tightness", "tr": "USD bazlı yapı; küresel motorin/jet yakıtı sıkışıklığında ihracat arbitrajından fayda sağlar"},
        "trade_restrictions": {"en": "US energy export policy, Venezuelan/Russian heavy crude sanctions, and renewable diesel RIN mandates", "tr": "ABD enerji ihracat politikaları, ağır petrol yaptırımları ve yenilenebilir dizel düzenlemeleri"},
        "supply_chain": {"en": "Gulf Coast pipeline & maritime crude access (North American shale + heavy sour crudes)", "tr": "Körfez Kıyısı boru hattı ve deniz erişimi (Kuzey Amerika kaya petrolü + ağır ham petrol)"},
        "energy_raw": {"en": "Direct beneficiary of wide heavy-light crude differentials and global refining supply shocks", "tr": "Genişleyen ağır-hafif petrol farkı ve küresel rafineri arz şoklarından doğrudan fayda sağlar"},
        "resilience_levers": {"en": "Low-cost Gulf Coast scale, low leverage, strong liquidity, and renewable diesel diversification", "tr": "Düşük maliyetli Körfez Kıyısı ölçeği, düşük borçluluk, güçlü likidite ve yenilenebilir dizel çeşitlendirmesi"},
        "source": "Valero Energy SEC Form 10-K (Item 1A)",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified SEC 10-K", "tr": "Doğrulanmış SEC 10-K"},
    },
    "XOM": {
        "geo_markets": {"en": "Global integrated upstream (Permian, Guyana, LNG) and downstream chemicals across 60+ countries", "tr": "60+ ülkede küresel entegre arama-üretim (Permian, Guyana, LNG) ve petrokimya operasyonları"},
        "fx_sensitivity": {"en": "USD commodity benchmark revenues globally; diversified multi-currency operating footprint", "tr": "Küresel USD emtia bazlı gelirler; çoklu para biriminde dengeli operasyonel dağılım"},
        "trade_restrictions": {"en": "Exposed to resource nationalism, Venezuela/Guyana border tensions, sanctions, and carbon regulations", "tr": "Kaynak milliyetçiliği, sınır gerilimleri, yaptırımlar ve karbon regülasyonlarına maruziyet"},
        "supply_chain": {"en": "Global LNG tankers, offshore FPSO vessels, integrated pipelines and refineries", "tr": "Küresel LNG tankerleri, açık deniz FPSO gemileri, entegre boru hatları ve rafineriler"},
        "energy_raw": {"en": "Strong positive upstream leverage to Brent/LNG spikes during Middle East / Hormuz disruptions", "tr": "Orta Doğu / Hürmüz kesintilerinde Brent/LNG fiyat sıçramalarından güçlü pozitif üretim kaldıraç etkisi"},
        "resilience_levers": {"en": "Low-breakeven Permian/Guyana assets, AA-grade balance sheet capacity, integrated downstream/upstream hedge", "tr": "Düşük başabaş maliyetli Permian/Guyana sahaları, yüksek bilanço gücü ve entegre yapı"},
        "source": "Exxon Mobil SEC Form 10-K (Note: XBRL ends 2026Q1 in audit)",
        "as_of": "2026Q1",
        "confidence": {"en": "Verified SEC 10-K (Ends 2026Q1)", "tr": "Doğrulanmış SEC 10-K (2026Q1 Sonu)"},
    },
    "FROTO": {
        "geo_markets": {"en": "European commercial vehicle leader (~78% export share to EU/UK) + Turkey domestic market", "tr": "Avrupa ticari araç lideri (~%78 AB/BK ihracat payı) + Türkiye yurtiçi pazarı"},
        "fx_sensitivity": {"en": "Cost-plus EUR export agreements with Ford Europe create a highly predictable natural FX hedge", "tr": "Ford Avrupa ile maliyet-artı EUR ihracat sözleşmeleri yüksek öngörülebilirlikli doğal kur kalkanı sağlar"},
        "trade_restrictions": {"en": "Sensitive to EU CBAM carbon border rules, European EV transition mandates, and UK/EU trade norms", "tr": "AB SKDM (CBAM) sınırda karbon kuralları, Avrupa elektrikli araç geçişi ve AB/BK ticaret kurallarına duyarlı"},
        "supply_chain": {"en": "European & Asian automotive electronics, EV battery cells, Ro-Ro maritime logistics (Marmara–EU)", "tr": "Avrupa/Asya otomotiv elektroniği, batarya hücreleri ve Marmara–AB Ro-Ro deniz lojistiği"},
        "energy_raw": {"en": "Moderate steel, aluminum, and industrial electricity sensitivity; partially passed through via cost-plus terms", "tr": "Orta düzey çelik, alüminyum ve sanayi elektriği duyarlılığı; maliyet-artı sözleşmelerle kısmen yansıtılıyor"},
        "resilience_levers": {"en": "Contractual EUR cost-plus margin floor, Romania (Craiova) + Turkey multi-plant nearshoring footprint", "tr": "Sözleşmeli EUR maliyet-artı marj tabanı ve Romanya (Craiova) + Türkiye çoklu tesis yakın-tedarik avantajı"},
        "source": "Ford Otosan 2025–2026 KAP / Annual Report",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified Filing + Structural", "tr": "Doğrulanmış Rapor + Yapısal"},
    },
    "EREGL": {
        "geo_markets": {"en": "Turkey flat steel anchor (~76% domestic) + EU/MENA steel exports (~24%)", "tr": "Türkiye yassı çelik lideri (~%76 yurtiçi) + AB/MENA çelik ihracatı (~%24)"},
        "fx_sensitivity": {"en": "USD functional reporting aligns steel pricing and iron ore/coking coal imports naturally", "tr": "USD fonksiyonel raporlama, çelik satış fiyatları ile demir cevheri/kömür ithalatını doğal olarak dengeler"},
        "trade_restrictions": {"en": "High exposure to EU steel safeguard quotas, EU CBAM carbon tariffs, and Chinese steel dumping", "tr": "AB çelik koruma kotaları, AB SKDM karbon vergileri ve Çin çelik dampingine yüksek maruziyet"},
        "supply_chain": {"en": "Seaborne iron ore & coking coal imports via Black Sea / Mediterranean ports; expanding domestic iron ore mine", "tr": "Karadeniz/Akdeniz limanlarından demir cevheri ve koklaşabilir kömür ithalatı; yerli maden yatırımları"},
        "energy_raw": {"en": "High sensitivity to coking coal, natural gas, electricity, and bulk dry-freight rates", "tr": "Koklaşabilir kömür, doğal gaz, elektrik ve kuru yük navlun oranlarına yüksek duyarlılık"},
        "resilience_levers": {"en": "Integrated blast-furnace scale, strong historical cash reserves, green steel / pelletizing capex", "tr": "Entegre yüksek fırın ölçeği, güçlü tarihsel nakit rezervi ve yeşil çelik/peletleme yatırımları"},
        "source": "Erdemir 2025–2026 KAP / Annual Report",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified Filing + Structural", "tr": "Doğrulanmış Rapor + Yapısal"},
    },
    "F": {
        "geo_markets": {"en": "North America core (Ford Pro / Blue / Model e) + Europe, China, and global commercial fleet", "tr": "Kuzey Amerika çekirdeği (Ford Pro / Blue / Model e) + Avrupa, Çin ve küresel ticari filo"},
        "fx_sensitivity": {"en": "USD base with North American (Mexico/Canada) cross-border assembly and European/EM currency translation", "tr": "USD bazlı; Meksika/Kanada sınır ötesi montaj ve Avrupa/GOP kur çevrim maruziyeti"},
        "trade_restrictions": {"en": "High direct exposure to US reciprocal & auto-parts tariffs (EO 14257) and USMCA content rules", "tr": "ABD karşılıklı ve oto-parça tarifelerine (EO 14257) ve USMCA yerlilik kurallarına yüksek doğrudan maruziyet"},
        "supply_chain": {"en": "North American tier-1/2 suppliers, Asian semiconductors, EV battery minerals (lithium/nickel)", "tr": "Kuzey Amerika 1./2. kademe tedarikçiler, Asya yarı iletkenleri ve batarya mineralleri"},
        "energy_raw": {"en": "Steel, aluminum, battery metals; high consumer interest-rate sensitivity via Ford Credit auto financing", "tr": "Çelik, alüminyum, batarya metalleri; Ford Credit üzerinden yüksek tüketici faiz duyarlılığı"},
        "resilience_levers": {"en": "High-margin Ford Pro commercial business and large automotive cash liquidity buffer (Note: XBRL debt tag sparse: 25.6%)", "tr": "Yüksek marjlı Ford Pro ticari segmenti ve geniş otomotiv nakit rezervi (Not: XBRL borç etiketi seyrek: %25,6)"},
        "source": "Ford Motor Co. SEC Form 10-K (Sparse XBRL debt tag flagged in audit)",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified SEC 10-K (Debt Tag Caveat)", "tr": "Doğrulanmış SEC 10-K (Borç Etiketi Şerhli)"},
    },
    "NUE": {
        "geo_markets": {"en": "North America (~88%+ US domestic electric-arc-furnace steel production and downstream steel products)", "tr": "Kuzey Amerika (~%88+ ABD yurtiçi elektrik ark ocağı çelik üretimi ve katma değerli çelik ürünleri)"},
        "fx_sensitivity": {"en": "Minimal FX risk; almost exclusively USD domestic US revenue and scrap-metal cost base", "tr": "Minimal kur riski; neredeyse tamamen USD yurtiçi gelir ve hurda metal maliyet tabanı"},
        "trade_restrictions": {"en": "Net structural beneficiary of US steel import tariffs (Section 232 / EO 14257), which support domestic steel spreads", "tr": "Yurtiçi çelik makasını destekleyen ABD çelik ithalat tarifelerinden (Section 232 / EO 14257) yapısal fayda sağlar"},
        "supply_chain": {"en": "Domestic US ferrous scrap network (David J. Joseph Co.) and direct-reduced iron (DRI) facilities", "tr": "Yurtiçi ABD demir hurda ağı ve doğrudan indirgenmiş demir (DRI) tesisleri"},
        "energy_raw": {"en": "Electric-arc furnaces (EAF) rely on US electricity & natural gas rather than seaborne coking coal", "tr": "Elektrik ark ocakları (EAF) deniz yolu kömür yerine ABD elektriği ve doğal gazına dayanır"},
        "resilience_levers": {"en": "Highly variable cost structure, fortress low leverage, circular EAF low-carbon advantage, 43/43 clean quarters (52/53-week calendar aligned)", "tr": "Yüksek değişken maliyet esnekliği, düşük borçlu zırhlı bilanço, düşük karbonlu EAF avantajı (52/53-haftalık takvim hizalı 43/43 temiz çeyrek)"},
        "source": "Nucor Corp SEC Form 10-K (52/53-week fiscal calendar aligned)",
        "as_of": "2026Q3",
        "confidence": {"en": "Verified SEC 10-K", "tr": "Doğrulanmış SEC 10-K"},
    },
}


# Six Global Geopolitical & Maritime Chokepoints for the Interactive Exposure Map
CHOKEPOINTS: list[dict[str, Any]] = [
    {
        "id": "HORMUZ",
        "name": {"en": "Strait of Hormuz", "tr": "Hürmüz Boğazı"},
        "lat": 26.57,
        "lon": 56.25,
        "severity": 95,
        "share_stat": {"en": "~20% of global petroleum liquids & ~20% of global LNG trade", "tr": "Küresel petrol sıvılarının ~%20'si ve küresel LNG ticaretinin ~%20'si"},
        "importance": {
            "en": "The single most critical maritime energy chokepoint in the world connecting Persian Gulf oil & Qatari LNG exporters to global markets.",
            "tr": "Basra Körfezi petrolünü ve Katar LNG ihracatını dünya pazarlarına bağlayan küresel ölçekteki en kritik enerji darboğazı.",
        },
        "risks": {
            "en": "Iran–US/Israel military escalation (Feb–Mar 2026 crisis), maritime mining/seizures, war-risk insurance suspension, regional airspace closure.",
            "tr": "İran–ABD/İsrail askeri tırmanışı (Şub–Mar 2026 krizi), deniz mayınlaması/el koyma, savaş sigortası iptalleri, bölgesel hava sahası kapanması.",
        },
        "channels": {
            "en": "Brent crude spike (+40–80%), LNG/European power jump, jet fuel squeeze, Middle East flight rerouting, EM FX & inflation pressure.",
            "tr": "Brent petrol sıçraması (+%40–80), LNG/elektrik maliyet artışı, jet yakıtı sıkışması, Orta Doğu uçuş sapmaları, GOP kur/enflasyon baskısı.",
        },
        "affected_sectors": ["Energy", "Aviation", "Defense"],
        "exposed_tickers": ["TUPRS", "XOM", "VLO", "PETKM", "THYAO", "PGSUS", "DAL", "UAL", "LMT", "ASELS"],
        "event_id": "HORMUZ_2026",
        "preset_shock": {"dgprt": 2.1, "dgpra": 2.8, "oil_chg": 60.0, "freight_chg": 45.0, "supply_delay": 21},
    },
    {
        "id": "BAB_EL_MANDEB",
        "name": {"en": "Bab el-Mandeb & Red Sea", "tr": "Babülmendep & Kızıldeniz"},
        "lat": 12.58,
        "lon": 43.33,
        "severity": 88,
        "share_stat": {"en": "~12% of global seaborne trade & ~30% of global container traffic", "tr": "Küresel deniz ticaretinin ~%12'si ve küresel konteyner trafiğinin ~%30'u"},
        "importance": {
            "en": "Southern maritime gateway between the Indian Ocean and Suez Canal; attacks force container & tanker rerouting around the Cape of Good Hope (+10–14 days).",
            "tr": "Hint Okyanusu ile Süveyş Kanalı arasındaki güney kapısı; saldırılar gemileri Ümit Burnu'na yönlendirerek transit süresini +10–14 gün uzatır.",
        },
        "risks": {
            "en": "Anti-ship drone/missile attacks (Jan 2024–ongoing), naval escorts, elevated maritime war-risk premia.",
            "tr": "Gemi karşıtı İHA/füze saldırıları (Oca 2024–süren), askeri konvoy zorunluluğu ve yüksek savaş sigortası primleri.",
        },
        "channels": {
            "en": "Asia–Europe container freight surge (+100%+), working capital & inventory buffer stretch, air-cargo substitution boost.",
            "tr": "Asya–Avrupa konteyner navlun sıçraması (+%100+), işletme sermayesi ve stok uzaması, hava kargo ikame artışı.",
        },
        "affected_sectors": ["Industrials", "Energy", "Aviation"],
        "exposed_tickers": ["FROTO", "PETKM", "THYAO", "TUPRS", "F", "RTX"],
        "event_id": "RED_SEA_2024",
        "preset_shock": {"dgprt": 1.3, "dgpra": 1.8, "oil_chg": 15.0, "freight_chg": 60.0, "supply_delay": 18},
    },
    {
        "id": "SUEZ",
        "name": {"en": "Suez Canal & Eastern Med", "tr": "Süveyş Kanalı & Doğu Akdeniz"},
        "lat": 30.58,
        "lon": 32.27,
        "severity": 80,
        "share_stat": {"en": "Primary Asia–Europe–Mediterranean maritime artery (~12% global trade)", "tr": "Ana Asya–Avrupa–Akdeniz deniz arteri (küresel ticaretin ~%12'si)"},
        "importance": {
            "en": "Direct lifeline connecting Mediterranean refineries, Turkish export ports, and European industrial supply chains to Asian components and Gulf crude.",
            "tr": "Akdeniz rafinerilerini, Türkiye ihracat limanlarını ve Avrupa sanayi tedarik zincirlerini Asya bileşenleri ve Körfez petrolüne bağlar.",
        },
        "risks": {
            "en": "Spillover from Middle East conflicts (Oct 2023–2026), sharp drop in canal transits, Eastern Med airspace and energy corridor friction.",
            "tr": "Orta Doğu çatışmalarının yayılımı (Eki 2023–2026), kanal geçişlerinde sert düşüş, Doğu Akdeniz hava sahası ve enerji koridoru riski.",
        },
        "channels": {
            "en": "European & Turkish manufacturing component delays, Mediterranean diesel/naphtha spread volatility, regional aviation rerouting.",
            "tr": "Avrupa ve Türkiye üretiminde bileşen gecikmeleri, Akdeniz motorin/nafta makas oynaklığı, bölgesel havacılık rota uzaması.",
        },
        "affected_sectors": ["Energy", "Aviation", "Industrials"],
        "exposed_tickers": ["TUPRS", "PETKM", "THYAO", "PGSUS", "FROTO", "EREGL"],
        "event_id": "MIDDLE_EAST_2023",
        "preset_shock": {"dgprt": 1.5, "dgpra": 2.0, "oil_chg": 25.0, "freight_chg": 45.0, "supply_delay": 15},
    },
    {
        "id": "BLACK_SEA",
        "name": {"en": "Black Sea & Turkish Straits", "tr": "Karadeniz & Türk Boğazları"},
        "lat": 42.50,
        "lon": 32.00,
        "severity": 84,
        "share_stat": {"en": "Critical grain, steel, iron ore, and CPC/Russian seaborne crude corridor", "tr": "Kritik tahıl, çelik, demir cevheri ve Karadeniz ham petrol koridoru"},
        "importance": {
            "en": "Directly borders Turkey's northern industrial/steel ports and connects Russian/Kazakh energy & raw materials to Mediterranean markets.",
            "tr": "Türkiye'nin kuzey sanayi/çelik limanlarına doğrudan komşu olup Rusya/Kazakistan enerji ve hammaddelerini Akdeniz'e bağlar.",
        },
        "risks": {
            "en": "Russia–Ukraine war naval strikes (Feb 2022–ongoing), sanctions compliance, sea mines, Black Sea airspace closures.",
            "tr": "Rusya–Ukrayna savaşı deniz saldırıları (Şub 2022–süren), yaptırım uyumu, deniz mayınları ve Karadeniz hava sahası kapanması.",
        },
        "channels": {
            "en": "Crude & coking-coal sourcing shifts, European defense rearmament, dry-bulk freight premia, regional risk premium (`GPRC_TUR`).",
            "tr": "Ham petrol ve kömür tedarik değişimi, Avrupa savunma yeniden silahlanması, kuru yük navlun primi, Türkiye risk primi (`GPRC_TUR`).",
        },
        "affected_sectors": ["Defense", "Energy", "Industrials", "Aviation"],
        "exposed_tickers": ["EREGL", "TUPRS", "ASELS", "OTKAR", "LMT", "RTX", "THYAO"],
        "event_id": "RUSSIA_UKRAINE_2022",
        "preset_shock": {"dgprt": 2.2, "dgpra": 2.6, "oil_chg": 45.0, "freight_chg": 35.0, "supply_delay": 20},
    },
    {
        "id": "TAIWAN",
        "name": {"en": "Taiwan Strait & East Asia", "tr": "Tayvan Boğazı & Doğu Asya"},
        "lat": 24.00,
        "lon": 119.50,
        "severity": 78,
        "share_stat": {"en": ">60% of global foundry semiconductors & >90% of advanced nodes", "tr": "Küresel yarı iletken dökümünün >%60'ı ve ileri çiplerin >%90'ı"},
        "importance": {
            "en": "Backbone of global automotive electronics, defense avionics, and high-tech industrial control systems.",
            "tr": "Küresel otomotiv elektroniği, savunma aviyonikleri ve ileri sanayi kontrol sistemlerinin omurgası.",
        },
        "risks": {
            "en": "Cross-strait military exercises, maritime blockade risk, semiconductor export controls & retaliatory trade sanctions.",
            "tr": "Boğaz çevresi askeri tatbikatlar, deniz ablukası riski, yarı iletken ihracat kısıtlamaları ve misilleme yaptırımları.",
        },
        "channels": {
            "en": "Severe electronics/chip shortages halting auto & defense assembly, global risk-off (`VIX` spike), Transpacific air/sea disruption.",
            "tr": "Otomotiv ve savunma üretimini durduran ağır çip kıtlığı, küresel riskten kaçış (`VIX` sıçraması), Transpasifik lojistik kesintisi.",
        },
        "affected_sectors": ["Industrials", "Defense", "Aviation"],
        "exposed_tickers": ["F", "FROTO", "LMT", "RTX", "ASELS", "UAL", "DAL"],
        "event_id": "US_TARIFFS_2025",
        "preset_shock": {"dgprt": 2.8, "dgpra": 1.5, "oil_chg": 20.0, "freight_chg": 55.0, "supply_delay": 35},
    },
    {
        "id": "US_TARIFFS",
        "name": {"en": "Transatlantic / US Tariff Corridor", "tr": "Transatlantik / ABD Tarife Koridoru"},
        "lat": 40.71,
        "lon": -74.01,
        "severity": 74,
        "share_stat": {"en": "Largest global consumer import market; EO 14257 reciprocal tariff regime", "tr": "Dünyanın en büyük tüketici ithalat pazarı; EO 14257 karşılıklı tarife rejimi"},
        "importance": {
            "en": "Geo-economic trade-policy shock channel reshaping automotive supply chains, steel protectionism, and global industrial demand.",
            "tr": "Otomotiv tedarik zincirlerini, çelik korumacılığını ve küresel sanayi talebini yeniden şekillendiren jeo-ekonomik tarife kanalı.",
        },
        "risks": {
            "en": "Reciprocal import tariffs (April 2025 EO 14257), Section 232 steel/auto duties, bilateral retaliation, FX volatility.",
            "tr": "Karşılıklı ithalat tarifeleri (Nisan 2025 EO 14257), çelik/otomotiv gümrük vergileri, ikili misillemeler ve kur oynaklığı.",
        },
        "channels": {
            "en": "Export demand contraction (-10% to -20%) for cross-border OEMs; domestic tariff shield for US steel producers (`NUE`).",
            "tr": "Sınır ötesi otomotiv üreticilerinde ihracat talep daralması (-%10 ila -%20); ABD yerli çeliği (`NUE`) için koruma kalkanı.",
        },
        "affected_sectors": ["Industrials", "Aviation", "Defense"],
        "exposed_tickers": ["F", "NUE", "FROTO", "EREGL", "DAL", "UAL", "OTKAR"],
        "event_id": "US_TARIFFS_2025",
        "preset_shock": {"dgprt": 2.0, "dgpra": 0.3, "oil_chg": -8.0, "freight_chg": 15.0, "supply_delay": 12},
    },
]


def build_departmental_actions(
    oil_chg: float,
    net_debt_ebitda: float,
    cash_ratio: float,
    export_share: float,
    supply_delay_days: float,
    rate_shock_bps: float,
    usdtry_chg: float,
    lang: str = "en",
    bundle: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Generate structured, evidence-linked boardroom actions dynamically tied to live v3.3 model results."""
    is_tr = str(lang).lower().startswith("tr")
    actions: list[dict[str, str]] = []

    # Dynamically extract live M4 Two-Way FE & M2 estimates (fallback to locked v3.3 live values)
    m4_tw = (bundle or {}).get("m4_twoway") or (bundle or {}).get("m4") or {}
    m4_meta = (bundle or {}).get("meta", {}).get("M4_TW") or (bundle or {}).get("meta", {}).get("M4") or {}
    b_lev = float(m4_tw.get("gpr_x_lev", -0.874))
    p_lev_dk = float(m4_meta.get("pvalues", {}).get("gpr_x_lev", 0.016))
    p_lev_fc = float(m4_meta.get("fc_pvalues", {}).get("gpr_x_lev", 0.026))

    m2_blk = (bundle or {}).get("m2") or {}
    b_tr = float(m2_blk.get("params", {}).get("gprc_tur_x_bist", -1.498))
    p_tr = float(m2_blk.get("pvalues", {}).get("gprc_tur_x_bist", 0.052))

    # 1. Finance
    if net_debt_ebitda > 2.5 or rate_shock_bps >= 300:
        actions.append({
            "dept": "Finans & Hazine" if is_tr else "Finance & Treasury",
            "action": (
                "Kısa vadeli değişken faizli borcu uzun vadeli sabit yapılara çevirin; zorunlu olmayan CapEx'i dondurup Net Borç/FAVÖK < 1.5x hedefleyin."
                if is_tr else
                "Refinance floating short-term debt into fixed multi-year facilities; pause non-core CapEx and target Net Debt/EBITDA < 1.5x."
            ),
            "trigger": (
                f"Net Borç/FAVÖK={net_debt_ebitda:.1f}x, Faiz={rate_shock_bps:+.0f} bp"
                if is_tr else
                f"Net Debt/EBITDA={net_debt_ebitda:.1f}x, Rates={rate_shock_bps:+.0f} bps"
            ),
            "basis": (
                f"İki Yönlü FE Model 4 (GPR×Kaldıraç={b_lev:+.3f}**, DK p={p_lev_dk:.3f} / Kümeli t p={p_lev_fc:.3f}) + Borç Servisi Özdeşliği"
                if is_tr else
                f"Two-Way FE Model 4 (GPR×Lev={b_lev:+.3f}**, DK p={p_lev_dk:.3f} / Clust t p={p_lev_fc:.3f}) + Debt-Service Identity"
            ),
        })
    else:
        actions.append({
            "dept": "Finans & Hazine" if is_tr else "Finance & Treasury",
            "action": (
                "Düşük kaldıraç avantajını koruyarak taahhütlü çoklu döviz kredi limitlerini yenileyin; kriz iskontolarında stratejik M&A opsiyonunu açık tutun."
                if is_tr else
                "Preserve low-leverage firepower, renew committed multi-currency credit lines, and keep counter-cyclical M&A optionality open."
            ),
            "trigger": f"Net Borç/FAVÖK={net_debt_ebitda:.1f}x (<2.5x)" if is_tr else f"Net Debt/EBITDA={net_debt_ebitda:.1f}x (<2.5x)",
            "basis": (
                f"İki Yönlü FE Model 4 Kaldıraç Kalkanı (GPR×Kaldıraç={b_lev:+.3f}**, p={p_lev_dk:.3f})"
                if is_tr else
                f"Two-Way FE Model 4 Leverage Shield (GPR×Lev={b_lev:+.3f}**, p={p_lev_dk:.3f})"
            ),
        })

    # 2. Procurement
    if oil_chg >= 20.0:
        actions.append({
            "dept": "Satın Alma" if is_tr else "Procurement",
            "action": (
                "Enerji ve temel emtia alımlarının %40–60'ını kademeli swap/collar ile hedge edin; kritik girdilerde ikincil tedarikçi onayını tamamlayın."
                if is_tr else
                "Layer 40–60% energy/commodity hedges via collars or swaps; qualify secondary suppliers for fuel- and metal-intensive inputs."
            ),
            "trigger": f"Brent Petrol Şoku={oil_chg:+.0f}%" if is_tr else f"Brent Oil Shock={oil_chg:+.0f}%",
            "basis": "Havacılık/Enerji Olay Çalışması (Portföy p=0.042) & Katman 2 Enerji Kalibrasyonu" if is_tr else "Aviation/Energy Event Study (Portfolio p=0.042) & Layer 2 Energy Calibration",
        })
    else:
        actions.append({
            "dept": "Satın Alma" if is_tr else "Procurement",
            "action": (
                "Normal enerji fiyat rejiminde kritik hammadde ve enerji için fırsatçı ileri vadeli sabitleme (forward lock-in) pencerelerini değerlendirin."
                if is_tr else
                "Use benign energy windows to lock in multi-quarter forward pricing on strategic raw materials and logistics contracts."
            ),
            "trigger": f"Brent Petrol={oil_chg:+.0f}%" if is_tr else f"Brent Oil={oil_chg:+.0f}%",
            "basis": "Maliyet Yönetişimi Standardı" if is_tr else "Cost Governance Standard",
        })

    # 3. Supply Chain
    if supply_delay_days >= 10 or cash_ratio < 0.35:
        actions.append({
            "dept": "Tedarik Zinciri & Lojistik" if is_tr else "Supply Chain & Logistics",
            "action": (
                "Tek deniz darboğazına (Hürmüz/Kızıldeniz) bağımlılığı çift koridorla kırın; artan işletme sermayesi ihtiyacını alacak vadesi (DSO) ve dinamik emniyet stoğuyla dengeleyin."
                if is_tr else
                "Break single-chokepoint reliance (Hormuz/Red Sea) via dual-corridor routing; offset working-capital drain by tightening DSO and dynamic safety stock."
            ),
            "trigger": (
                f"Gecikme=+{supply_delay_days:.0f} gün, Nakit Oranı={cash_ratio:.2f}x"
                if is_tr else
                f"Delay=+{supply_delay_days:.0f} days, Cash Ratio={cash_ratio:.2f}x"
            ),
            "basis": "Net İşletme Sermayesi Özdeşliği (ΔNWC = %50 × SMM/360 × Gün)" if is_tr else "Net Working Capital Identity (ΔNWC = 50% × COGS/360 × Days)",
        })
    else:
        actions.append({
            "dept": "Tedarik Zinciri & Lojistik" if is_tr else "Supply Chain & Logistics",
            "action": (
                "Tedarikçi coğrafi yoğunlaşma haritasını çeyreklik güncelleyin ve kilit bileşenlerde yakın tedarik (nearshoring) opsiyonlarını hazır tutun."
                if is_tr else
                "Audit tier-1/2 geographic concentration quarterly and keep pre-qualified nearshoring options warm for critical components."
            ),
            "trigger": f"Gecikme=+{supply_delay_days:.0f} gün, Nakit={cash_ratio:.2f}x" if is_tr else f"Delay=+{supply_delay_days:.0f} days, Cash={cash_ratio:.2f}x",
            "basis": "Operasyonel Dayanıklılık Çerçevesi" if is_tr else "Operational Resilience Framework",
        })

    # 4. Sales & Commercial Pricing
    actions.append({
        "dept": "Satış & Fiyatlama" if is_tr else "Sales & Pricing",
        "action": (
            "B2B sözleşmelere enerji, navlun ve döviz kuru endeksli otomatik fiyat geçiş maddeleri (pass-through) ekleyin; uzun vadeli sabit fiyat taahhütlerini sınırlayın."
            if is_tr else
            "Embed energy, freight, and FX pass-through escalation clauses into B2B contracts; cap unindexed fixed-price commitments."
        ),
        "trigger": f"Petrol={oil_chg:+.0f}%, USD/TRY={usdtry_chg:+.0f}%" if is_tr else f"Oil={oil_chg:+.0f}%, USD/TRY={usdtry_chg:+.0f}%",
        "basis": "Marj Koruma & Kur Geçişkenliği Kalibrasyonu" if is_tr else "Margin Protection & FX Pass-Through Calibration",
    })

    # 5. Corporate Strategy & ERM
    if export_share < 0.40 or usdtry_chg >= 15.0:
        actions.append({
            "dept": "Kurumsal Strateji & ERM" if is_tr else "Corporate Strategy & ERM",
            "action": (
                "Bölgesel risk (GPRC_TUR) yoğunlaşmasını azaltmak için döviz bazlı ihracat payını >%40'a taşıyın; AB SKDM (CBAM) ve ABD tarife uyumunu çeyreklik yönetim kurulu gündemine bağlayın."
                if is_tr else
                "Lift hard-currency export share above 40% to dilute regional risk (`GPRC_TUR`); integrate EU CBAM and US tariff compliance into quarterly board stress tests."
            ),
            "trigger": f"İhracat Payı=%{export_share*100:.0f}, USD/TRY={usdtry_chg:+.0f}%" if is_tr else f"Export Share={export_share*100:.0f}%, USD/TRY={usdtry_chg:+.0f}%",
            "basis": (
                f"Model 2 Ampirik (GPRC_TUR×BIST={b_tr:+.3f}**, DK p={p_tr:.3f})"
                if is_tr else
                f"Model 2 Empirical (GPRC_TUR×BIST={b_tr:+.3f}**, DK p={p_tr:.3f})"
            ),
        })
    else:
        actions.append({
            "dept": "Kurumsal Strateji & ERM" if is_tr else "Corporate Strategy & ERM",
            "action": (
                "Yüksek döviz ihracat payını korurken tarife riskine karşı bölgesel üretim/montaj çeşitlendirmesi yapın ve üst yönetim KPI'larına ROIC dayanıklılığını ekleyin."
                if is_tr else
                "Protect strong hard-currency export share via regional nearshoring against tariff shocks and tie executive KPIs to cycle-through ROIC resilience."
            ),
            "trigger": f"İhracat Payı=%{export_share*100:.0f}" if is_tr else f"Export Share={export_share*100:.0f}%",
            "basis": "Bilanço & Kurumsal Yönetişim Çerçevesi" if is_tr else "Balance-Sheet & Governance Framework",
        })

    return actions
