# Company Universe, Business-Model Comparability & Export Share Provenance (GeoFin v4.0)

## 1. Universe Rationale (16 Firms: 8 BIST vs. 8 US Peers)
GeoFin tracks 4 strategic sectors with distinct geopolitical transmission channels (Defense, Civil Aviation, Energy/Refining, and Export-Oriented Industrials). Within each sector, 2 liquid BIST leaders are paired with 2 global US peers filing on SEC EDGAR (`2016Q1–2026Q3`).

## 2. Sector Pairing & Structural Comparability Audit

| Sector | BIST Peers | US Peers | Comparability Assessment & Key Caveats |
|---|---|---|---|
| **Defense & Aerospace** | `ASELS`, `OTKAR` | `LMT`, `RTX` | **Partial Comparability:** `ASELS` and `LMT` are sovereign-backed defense electronics/prime contractors, whereas `OTKAR` mixes commercial buses with armored vehicles and `RTX` has ~45% commercial aerospace (Pratt & Whitney / Collins) exposure. |
| **Civil Aviation** | `THYAO`, `PGSUS` | `DAL`, `UAL` | **High Operational Comparability, Accounting Caveat:** All four face jet fuel, airspace, and fleet-financing shocks. However, IFRS 16 (`THYAO`, `PGSUS`) splits operating lease expense into depreciation + interest (lifting EBITDA margins) whereas US GAAP ASC 842 (`DAL`, `UAL`) keeps straight-line operating lease expense inside EBIT. |
| **Energy & Refining** | `TUPRS`, `PETKM` | `VLO`, `XOM` | **Important Upstream vs. Downstream Asymmetry:** `TUPRS` and `VLO` are pure-play refiners (crack-spread sensitive); `PETKM` is a petrochemical producer (naphtha feedstock importer, structurally hurt by crude surges); `XOM` is an integrated oil & gas supermajor (direct upstream beneficiary of Brent surges). |
| **Export Industrials** | `FROTO`, `EREGL` | `F`, `NUE` | **Moderate Comparability:** `FROTO` (Ford Otosan) is a high-export European commercial-vehicle contract manufacturer (cost-plus EUR agreements with Ford Europe), whereas `F` (Ford Motor) carries massive captive automotive financing (`Ford Credit`) and sparse standard XBRL debt tags (`25.6%`). `EREGL` (integrated BOF steelmaker) vs. `NUE` (electric-arc furnace EAF mini-mill) differ sharply in fixed vs. variable cost elasticity. |

## 3. Static `export_share_est` Provenance & Disclosure
The panel variable `export_share_est` is a **static firm-level structural estimate** (constant across quarters) compiled from FY2024–2025 annual reports and Form 10-K geographic revenue footnotes. It is **not** a time-varying quarterly series and carries measurement error where export mix shifted materially between 2016 and 2026:

| Ticker | Est. Share | Basis & Primary Filing Reference |
|---|---:|---|
| `ASELS` | `22%` | ASELSAN FY2024–2025 Annual Report / KAP — international defense backlog & direct export share |
| `OTKAR` | `65%` | Otokar FY2024–2025 Annual Report / KAP — export share across commercial bus & armored vehicle deliveries |
| `LMT` | `27%` | Lockheed Martin FY2024 Form 10-K (Note 17 / Geographic Information) — non-US customer sales |
| `RTX` | `35%` | RTX Corp FY2024 Form 10-K — non-US commercial aerospace & defense revenue |
| `THYAO` | `88%` | Turkish Airlines FY2024 Annual Report / KAP — hard-currency (USD/EUR) international passenger & cargo revenue |
| `PGSUS` | `78%` | Pegasus Airlines FY2024 Annual Report / KAP — international & EUR-indexed flight revenue |
| `DAL` | `30%` | Delta Air Lines FY2024 Form 10-K — Atlantic, Pacific, and Latin America route revenue share |
| `UAL` | `38%` | United Airlines FY2024 Form 10-K — international passenger & cargo share |
| `TUPRS` | `25%` | Tüpraş FY2024 Annual Report / KAP — direct export share (note: domestic refinery gate prices are also USD-indexed) |
| `PETKM` | `32%` | Petkim FY2024 Annual Report / KAP — direct export revenue share (domestic petrochemical pricing USD-benchmarked) |
| `VLO` | `28%` | Valero Energy FY2024 Form 10-K — non-US / export refined product sales |
| `XOM` | `58%` | Exxon Mobil FY2024 Form 10-K — non-US upstream, energy products & chemical sales |
| `FROTO` | `78%` | Ford Otosan FY2024 Annual Report / KAP — export vehicle revenue (predominantly EUR-denominated) |
| `EREGL` | `24%` | Erdemir FY2024 Annual Report / KAP — direct steel export share (USD functional currency) |
| `F` | `34%` | Ford Motor Co FY2024 Form 10-K — non-US automotive revenue share |
| `NUE` | `12%` | Nucor Corp FY2024 Form 10-K — non-US / export steel sales share |
