"""
GeoFin Resilience Engine (v4.0) — Central Configuration
Geopolitical Shocks, Corporate Balance Sheet Resilience & C-Suite Strategy (2016–2026)
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
VISUALS_DIR = BASE_DIR / "visuals"
OUTPUTS_DIR = BASE_DIR / "outputs"

START_DATE = "2016-01-01"
END_DATE = "2026-12-15"
START_YEAR = 2016
END_YEAR = 2026

# SEC Fair Access Policy requires a descriptive User-Agent (Organization/Name + Contact Email).
# Override via environment variable: set SEC_USER_AGENT="YourName Research your@email.com"
SEC_USER_AGENT = os.getenv(
    "SEC_USER_AGENT",
    ""  # Must be set via SEC_USER_AGENT env var before --live SEC API calls (SEC Fair Access Policy),
)

# Public Caldara & Iacoviello (2022, updated 2026) Geopolitical Risk Index dataset
GPR_MONTHLY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
GPR_DAILY_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"

# SEC Official JSON APIs (Zero API Key Required)
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# FRED Direct CSV Endpoints (Zero API Key Required)
FRED_SERIES = {
    "brent_usd": "DCOILBRENTEU",   # Crude Oil Prices: Brent - Europe
    "vix": "VIXCLS",               # CBOE Volatility Index
    "us10y": "DGS10",              # 10-Year US Treasury Constant Maturity Rate
    "dxy_broad": "DTWEXBGS",       # Nominal Broad U.S. Dollar Index
}

# Research Universe: 4 Strategic Sectors x 4 Peers (8 BIST + 8 US/Global SEC Peers)
COMPANIES = [
    # Defense & Aerospace
    {"ticker": "ASELS", "yf_ticker": "ASELS.IS", "name": "ASELSAN", "market": "BIST", "sector": "Defense", "benchmark": "XU100.IS", "export_share_est": 0.22},
    {"ticker": "OTKAR", "yf_ticker": "OTKAR.IS", "name": "Otokar", "market": "BIST", "sector": "Defense", "benchmark": "XU100.IS", "export_share_est": 0.65},
    {"ticker": "LMT",   "yf_ticker": "LMT",      "name": "Lockheed Martin", "market": "US", "sector": "Defense", "benchmark": "^GSPC", "export_share_est": 0.27},
    {"ticker": "RTX",   "yf_ticker": "RTX",      "name": "RTX Corp", "market": "US", "sector": "Defense", "benchmark": "^GSPC", "export_share_est": 0.35},

    # Civil Aviation
    {"ticker": "THYAO", "yf_ticker": "THYAO.IS", "name": "Turkish Airlines", "market": "BIST", "sector": "Aviation", "benchmark": "XU100.IS", "export_share_est": 0.88},
    {"ticker": "PGSUS", "yf_ticker": "PGSUS.IS", "name": "Pegasus Airlines", "market": "BIST", "sector": "Aviation", "benchmark": "XU100.IS", "export_share_est": 0.78},
    {"ticker": "DAL",   "yf_ticker": "DAL",      "name": "Delta Air Lines", "market": "US", "sector": "Aviation", "benchmark": "^GSPC", "export_share_est": 0.30},
    {"ticker": "UAL",   "yf_ticker": "UAL",      "name": "United Airlines", "market": "US", "sector": "Aviation", "benchmark": "^GSPC", "export_share_est": 0.38},

    # Energy & Refining / Petrochemicals
    {"ticker": "TUPRS", "yf_ticker": "TUPRS.IS", "name": "Tupras", "market": "BIST", "sector": "Energy", "benchmark": "XU100.IS", "export_share_est": 0.25},
    {"ticker": "PETKM", "yf_ticker": "PETKM.IS", "name": "Petkim", "market": "BIST", "sector": "Energy", "benchmark": "XU100.IS", "export_share_est": 0.32},
    {"ticker": "VLO",   "yf_ticker": "VLO",      "name": "Valero Energy", "market": "US", "sector": "Energy", "benchmark": "^GSPC", "export_share_est": 0.28},
    {"ticker": "XOM",   "yf_ticker": "XOM",      "name": "Exxon Mobil", "market": "US", "sector": "Energy", "benchmark": "^GSPC", "export_share_est": 0.58},

    # Export Industrials (Automotive & Steel)
    {"ticker": "FROTO", "yf_ticker": "FROTO.IS", "name": "Ford Otosan", "market": "BIST", "sector": "Industrials", "benchmark": "XU100.IS", "export_share_est": 0.78},
    {"ticker": "EREGL", "yf_ticker": "EREGL.IS", "name": "Erdemir", "market": "BIST", "sector": "Industrials", "benchmark": "XU100.IS", "export_share_est": 0.24},
    {"ticker": "F",     "yf_ticker": "F",        "name": "Ford Motor", "market": "US", "sector": "Industrials", "benchmark": "^GSPC", "export_share_est": 0.34},
    {"ticker": "NUE",   "yf_ticker": "NUE",      "name": "Nucor Corp", "market": "US", "sector": "Industrials", "benchmark": "^GSPC", "export_share_est": 0.12},
]

# Six Verified Geopolitical & Geo-Economic Shock Events (2018–2026)
SHOCK_EVENTS = [
    {
        "event_id": "TR_SANCTIONS_2018",
        "label": "TR-US Sanctions & Tariff Shock",
        "date": "2018-08-10",
        "type": "Geopolitical / Trade Threat",
        "channel": "FX & Regional Risk",
    },
    {
        "event_id": "RUSSIA_UKRAINE_2022",
        "label": "Russia-Ukraine War Outbreak",
        "date": "2022-02-24",
        "type": "Geopolitical Act (War)",
        "channel": "Energy, Defense & Airspace",
    },
    {
        "event_id": "MIDDLE_EAST_2023",
        "label": "Middle East Conflict Escalation",
        "date": "2023-10-09",  # First trading day after Oct 7, 2023
        "type": "Geopolitical Act (War)",
        "channel": "Regional Aviation & Defense",
    },
    {
        "event_id": "RED_SEA_2024",
        "label": "Red Sea Chokepoint Strikes",
        "date": "2024-01-12",
        "type": "Maritime / Supply Chokepoint",
        "channel": "Freight & Supply Chain",
    },
    {
        "event_id": "US_TARIFFS_2025",
        "label": "US Reciprocal Tariffs (EO 14257)",
        "date": "2025-04-02",  # Announced after US market close; primary market reaction occurs at t=+1 (2025-04-03), inside [-1,+5]
        "type": "Geo-Economic / Trade War",
        "channel": "Export Industrials & Global Demand",
    },
    {
        "event_id": "HORMUZ_2026",
        "label": "Iran War & Strait of Hormuz Crisis",
        "date": "2026-03-02",  # First trading day after Feb 28, 2026 outbreak
        "type": "Geopolitical Act & Energy Chokepoint",
        "channel": "Oil/LNG Surge, Aviation & EM Risk",
    },
]

# Geopolitical & Corporate Resilience NLP Lexicon (10-K Item 1A Risk Factors)
RISK_LEXICON = {
    "geopolitical_exposure": [
        "geopolitical", "sanction", "war", "military conflict", "tariff",
        "trade war", "export control", "embargo", "strait of hormuz",
        "red sea", "middle east", "ukraine", "russia", "national security",
    ],
    "resilience_governance": [
        "hedging", "dual sourcing", "diversification", "contingency plan",
        "business continuity", "liquidity buffer", "stress test",
        "enterprise risk management", "supply chain resilience", "cbam",
    ],
}

# TMS 29 (IAS 29) Hyperinflation Accounting Regime start for BIST financials (KGK mandate >= 31 Dec 2023)
TMS29_START_PERIOD = "2023Q4"

# Last fully completed macro & financial reporting quarter (excludes partial/provisional 2026Q4)
MAX_COMPLETED_QUARTER = "2026Q3"
# Snap 52/53-week fiscal quarter ends falling in first 7 days of Jan/Apr/Jul/Oct to prior calendar quarter
FISCAL_CALENDAR_SNAP_DAYS = 7

# Cross-country comparability conventions for corporate finance ratios:
# Standardized 25% marginal corporate tax rate avoids quarterly deferred-tax & TMS 29 ETR distortions.
STANDARD_TAX_RATE = 0.25
QUARTER_DAYS_CONVENTION = 90.0

# Economist / McKinsey Publication Color Palette
PALETTE = {
    "navy": "#1B365D",
    "slate": "#4A607A",
    "crimson": "#B81D24",
    "teal": "#008080",
    "amber": "#D97706",
    "light_gray": "#E5E7EB",
    "dark_text": "#1F2937",
    "muted_text": "#6B7280",
    "bg": "#FFFFFF",
}

SECTOR_COLORS = {
    "Defense": "#1B365D",
    "Aviation": "#B81D24",
    "Energy": "#D97706",
    "Industrials": "#008080",
}

# Analytical Provenance for Static Firm-Level Export/FX Revenue Share Estimates (`export_share_est`)
# See docs/COMPANY_UNIVERSE_AND_COMPARABILITY.md for full filing references & annual-report basis.
EXPORT_SHARE_PROVENANCE = {
    "ASELS": "ASELSAN 2024–2025 Annual Report / KAP (~22% direct international defense revenue share)",
    "OTKAR": "Otokar 2024–2025 Annual Report / KAP (~65% export share across bus & armored vehicle deliveries)",
    "LMT":   "Lockheed Martin FY2024 Form 10-K Note 17 (~27% international / non-US customer sales)",
    "RTX":   "RTX Corp FY2024 Form 10-K Segment & Geographic Footnote (~35% non-US revenue)",
    "THYAO": "Turkish Airlines FY2024 Annual Report / KAP (~88% hard-currency USD/EUR passenger & cargo revenue)",
    "PGSUS": "Pegasus Airlines FY2024 Annual Report / KAP (~78% international & EUR-indexed revenue)",
    "DAL":   "Delta Air Lines FY2024 Form 10-K Geographic Revenue Breakdown (~30% international passenger/cargo)",
    "UAL":   "United Airlines FY2024 Form 10-K Geographic Revenue Breakdown (~38% international routes)",
    "TUPRS": "Tüpraş FY2024 Annual Report / KAP (~25% direct export share; domestic pricing USD-benchmarked)",
    "PETKM": "Petkim FY2024 Annual Report / KAP (~32% direct export share; domestic pricing USD-indexed)",
    "VLO":   "Valero Energy FY2024 Form 10-K Geographic Footnote (~28% non-US / export refined product sales)",
    "XOM":   "Exxon Mobil FY2024 Form 10-K Geographic Footnote (~58% non-US upstream/downstream revenue)",
    "FROTO": "Ford Otosan FY2024 Annual Report / KAP (~78% export revenue, predominantly EUR-denominated)",
    "EREGL": "Erdemir FY2024 Annual Report / KAP (~24% direct export share; USD functional currency)",
    "F":     "Ford Motor Co FY2024 Form 10-K Geographic Footnote (~34% non-US automotive revenue)",
    "NUE":   "Nucor Corp FY2024 Form 10-K Geographic Footnote (~12% non-US / North American export share)",
}
