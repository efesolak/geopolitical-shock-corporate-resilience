"""
Market Prices, 10-Year Quarterly Financials & 10-K Risk Text Fetcher (v4.0 Verified)
Upgrades in v2.1:
  - Turkish Unicode-safe matching (fixes Python 'İ'/'I'/'ı' case-folding mismatch on BIST tables)
  - 25s HTTP timeout patch + automatic retry for Is Yatirim (eliminates 10s read timeouts)
  - Hardcoded verified SEC CIK registry (fixes XOM CIK 0000034088 vs duplicate ticker entry)
  - Institutional GAAP fallback for XOM, F, NUE (derives EBIT = PreTax + Interest when
    OperatingIncomeLoss is not explicitly tagged on the XBRL face)
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import time
from typing import Any
import numpy as np
import pandas as pd
import requests

import config
from src.io_utils import save_df

logger = logging.getLogger(__name__)

# Verified official SEC CIKs for all 8 US peers (prevents ticker-map collisions like XOM)
VERIFIED_US_CIKS = {
    "LMT": 936468,
    "RTX": 101829,
    "DAL": 27904,
    "UAL": 100517,
    "VLO": 1035002,
    "XOM": 34088,
    "F":   37996,
    "NUE": 73309,
}

# Turkish -> ASCII lowercase normalization table (eliminates İ/I/ı/i mismatches)
_TR_TRANS = str.maketrans({
    "İ": "i", "I": "i", "ı": "i", "i": "i",
    "Ş": "s", "ş": "s",
    "Ğ": "g", "ğ": "g",
    "Ü": "u", "ü": "u",
    "Ö": "o", "ö": "o",
    "Ç": "c", "ç": "c",
})


def norm_label(text: Any) -> str:
    """Normalize Turkish/English accounting labels into clean single-spaced ASCII lowercase."""
    s = str(text or "").strip().translate(_TR_TRANS).lower()
    s = s.replace("\u0307", "")
    s = re.sub(r"\s+", " ", s)
    return s


def fetch_daily_prices() -> pd.DataFrame:
    """Download adjusted daily closing prices for all 16 companies and both market benchmarks."""
    import yfinance as yf

    tickers = list(dict.fromkeys([c["yf_ticker"] for c in config.COMPANIES] + ["XU100.IS", "^GSPC"]))
    logger.info("Downloading daily prices for %d tickers (%s to %s)", len(tickers), config.START_DATE, config.END_DATE)

    raw = yf.download(tickers, start=config.START_DATE, end=config.END_DATE, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw.copy()

    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.sort_index()
    save_df(prices, config.DATA_PROCESSED, "prices_daily", index=True)
    logger.info("Saved prices_daily (%d trading days)", len(prices))
    return prices


BIST_LINE_MAP = {
    "revenue": [
        "satis gelirleri", "hasilat", "sales revenues", "revenue", "net sales",
    ],
    "gross_profit": [
        "brut kar (zarar)", "ticari faaliyetlerden brut kar (zarar)", "gross profit (loss)",
        "brut kar", "gross profit",
    ],
    "operating_income": [
        "faaliyet kari (zarari)", "esas faaliyet kari (zarari)", "net faaliyet kar/zarari",
        "operating profit (loss)", "operating income", "esas faaliyet kari", "faaliyet kari",
    ],
    "depreciation": [
        "amortisman ve itfa gideri ile ilgili duzeltmeler", "amortisman giderleri",
        "depreciation and amortization", "amortisman ve itfa giderleri",
    ],
    "net_income": [
        "donem net kar/zarari", "donem kari (zarari)", "ana ortaklik paylari",
        "net profit (loss)", "net income", "net donem kari",
    ],
    "interest_expense": [
        "finansman giderleri", "finansman gideri", "finansal giderler",
        "financing expenses", "financial expenses", "interest expense",
    ],
    "cash": [
        "nakit ve nakit benzerleri", "cash and cash equivalents",
    ],
    "receivables": [
        "ticari alacaklar", "kisa vadeli ticari alacaklar", "trade receivables",
    ],
    "inventories": [
        "stoklar", "inventories",
    ],
    "payables": [
        "ticari borclar", "kisa vadeli ticari borclar", "trade payables",
    ],
    "current_assets": [
        "donen varliklar", "toplam donen varliklar", "current assets", "total current assets",
    ],
    "current_liabilities": [
        "kisa vadeli yukumlulukler", "toplam kisa vadeli yukumlulukler",
        "short-term liabilities", "current liabilities", "total short-term liabilities",
    ],
    "total_assets": [
        "toplam varliklar", "varliklar toplami", "toplam aktifler", "total assets",
    ],
    "total_liabilities": [
        "toplam yukumlulukler", "total liabilities",
    ],
    "short_term_debt": [
        "kisa vadeli borclanmalar", "finansal borclar", "short-term borrowings",
        "uzun vadeli borclanmalarin kisa vadeli kisimlari",
    ],
    "long_term_debt": [
        "uzun vadeli borclanmalar", "long-term borrowings", "uzun vadeli finansal borclar",
    ],
    "equity": [
        "ozkaynaklar", "toplam ozkaynaklar", "ana ortakliga ait ozkaynaklar",
        "total equity", "shareholders equity", "equity",
    ],
    "retained_earnings": [
        "gecmis yillar kar/zararlari", "gecmis yillar karlari veya zararlari",
        "gecmis yillar karlari/zararlari", "retained earnings",
    ],
}


def _match_bist_row(df: pd.DataFrame, desc_cols: list[str], candidates: list[str]) -> pd.Series | None:
    """Find first matching financial line item row across TR/EN columns using Turkish-safe ASCII matching."""
    norm_cands = [norm_label(c) for c in candidates]
    for desc_col in desc_cols:
        norm_series = df[desc_col].map(norm_label)
        for cand in norm_cands:
            mask = norm_series == cand
            if mask.any():
                return df.loc[mask].iloc[0]
        for cand in norm_cands:
            mask = norm_series.str.contains(re.escape(cand), na=False) & ~norm_series.str.startswith("diger ")
            if mask.any():
                return df.loc[mask].iloc[0]
    return None


def parse_bist_financial_table(
    raw_df: pd.DataFrame,
    comp: dict[str, Any],
    currency_used: str,
    fx_map: dict[str, float],
) -> list[dict[str, Any]]:
    """Parse Is Yatirim statement table into standardized standalone quarterly rows."""
    if raw_df is None or raw_df.empty:
        return []

    period_cols = [c for c in raw_df.columns if re.match(r"^\d{4}/0?(3|6|9|12)$", str(c).strip())]
    if not period_cols:
        return []

    desc_cols = [
        c for c in raw_df.columns
        if any(k in str(c).lower() for k in ("desc", "name", "item", "kalem")) and c not in period_cols
    ]
    if not desc_cols:
        desc_cols = [c for c in raw_df.columns if c not in period_cols][:3]

    extracted: dict[str, dict[str, float]] = {p: {} for p in period_cols}
    for metric, names in BIST_LINE_MAP.items():
        row = _match_bist_row(raw_df, desc_cols, names)
        if row is not None:
            for p in period_cols:
                extracted[p][metric] = pd.to_numeric(row[p], errors="coerce")

    period_sorted = sorted(period_cols, key=lambda x: (int(str(x).split("/")[0]), int(str(x).split("/")[1])))
    ytd_items = ["revenue", "gross_profit", "operating_income", "depreciation", "net_income", "interest_expense"]
    prev_by_year: dict[int, tuple[int, dict[str, float]]] = {}

    records = []
    for p in period_sorted:
        yr, mo = map(int, str(p).split("/"))
        q_num = mo // 3
        quarter = f"{yr}Q{q_num}"
        vals = extracted[p].copy()

        q_vals = vals.copy()
        if q_num > 1:
            prev_entry = prev_by_year.get(yr)
            for item in ytd_items:
                curr_v = vals.get(item)
                if prev_entry is not None and prev_entry[0] == q_num - 1:
                    prev_v = prev_entry[1].get(item)
                    if pd.notna(curr_v) and pd.notna(prev_v):
                        q_vals[item] = curr_v - prev_v
                    else:
                        # Never leak a cumulative 6M/9M/12M YTD figure as a standalone 3M quarter
                        q_vals[item] = np.nan
                else:
                    # Prior quarter missing/skipped -> cannot derive exact 3M standalone flow
                    q_vals[item] = np.nan
        prev_by_year[yr] = (q_num, {item: vals.get(item, np.nan) for item in ytd_items})

        fx = fx_map.get(quarter, np.nan)
        scale = 1.0 if currency_used.upper() == "USD" else ((1.0 / fx) if (pd.notna(fx) and fx > 0) else np.nan)

        st_debt = q_vals.get("short_term_debt", np.nan)
        lt_debt = q_vals.get("long_term_debt", np.nan)
        total_debt = np.nansum([st_debt, lt_debt]) if (pd.notna(st_debt) or pd.notna(lt_debt)) else np.nan

        tot_liab = q_vals.get("total_liabilities", np.nan)
        if pd.isna(tot_liab) and pd.notna(q_vals.get("total_assets")) and pd.notna(q_vals.get("equity")):
            tot_liab = q_vals["total_assets"] - q_vals["equity"]

        records.append({
            "ticker": comp["ticker"],
            "name": comp["name"],
            "market": "BIST",
            "sector": comp["sector"],
            "quarter": quarter,
            "currency_orig": currency_used.upper(),
            "fx_to_usd": 1.0 if currency_used.upper() == "USD" else fx,
            "revenue_usd": q_vals.get("revenue", np.nan) * scale,
            "gross_profit_usd": q_vals.get("gross_profit", np.nan) * scale,
            "operating_income_usd": q_vals.get("operating_income", np.nan) * scale,
            "operating_income_reported_usd": q_vals.get("operating_income", np.nan) * scale,
            "ebit_derived_flag": 0,
            "depreciation_usd": abs(q_vals.get("depreciation", np.nan)) * scale if pd.notna(q_vals.get("depreciation")) else np.nan,
            "net_income_usd": q_vals.get("net_income", np.nan) * scale,
            "interest_expense_usd": abs(q_vals.get("interest_expense", np.nan)) * scale if pd.notna(q_vals.get("interest_expense")) else np.nan,
            "cash_usd": q_vals.get("cash", np.nan) * scale,
            "receivables_usd": q_vals.get("receivables", np.nan) * scale,
            "inventories_usd": q_vals.get("inventories", np.nan) * scale,
            "payables_usd": q_vals.get("payables", np.nan) * scale,
            "current_assets_usd": q_vals.get("current_assets", np.nan) * scale,
            "current_liabilities_usd": q_vals.get("current_liabilities", np.nan) * scale,
            "total_assets_usd": q_vals.get("total_assets", np.nan) * scale,
            "total_liabilities_usd": tot_liab * scale if pd.notna(tot_liab) else np.nan,
            "total_debt_usd": total_debt * scale if pd.notna(total_debt) else np.nan,
            "equity_usd": q_vals.get("equity", np.nan) * scale,
            "retained_earnings_usd": q_vals.get("retained_earnings", np.nan) * scale,
            "export_share_est": comp["export_share_est"],
        })
    return records


def _fetch_single_bist_with_retry(fetch_fn, sig, ticker: str, exchange: str) -> pd.DataFrame | None:
    """Fetch a single BIST ticker with elevated HTTP timeout (25s) and retry."""
    sym_param = "symbols" if "symbols" in sig.parameters else "symbol"
    orig_get = requests.get
    orig_session_req = requests.Session.request

    def _patched_get(*args, **kwargs):
        if isinstance(kwargs.get("timeout"), (int, float)) and kwargs["timeout"] < 25:
            kwargs["timeout"] = 25
        return orig_get(*args, **kwargs)

    def _patched_req(self, *args, **kwargs):
        if isinstance(kwargs.get("timeout"), (int, float)) and kwargs["timeout"] < 25:
            kwargs["timeout"] = 25
        return orig_session_req(self, *args, **kwargs)

    requests.get = _patched_get
    requests.Session.request = _patched_req
    try:
        for attempt in range(2):
            try:
                kwargs: dict[str, Any] = {
                    sym_param: [ticker] if sym_param == "symbols" else ticker,
                    "start_year": config.START_YEAR,
                    "end_year": config.END_YEAR,
                    "exchange": exchange,
                    "financial_group": "1",
                }
                valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
                df_try = fetch_fn(**valid_kwargs)
                if df_try is not None and not df_try.empty:
                    return df_try
            except Exception as exc:
                logger.warning("BIST %s (%s) attempt %d failed: %s", ticker, exchange, attempt + 1, exc)
                time.sleep(1.5)
        return None
    finally:
        requests.get = orig_get
        requests.Session.request = orig_session_req


def fetch_bist_financials(macro_q: pd.DataFrame) -> pd.DataFrame:
    """Fetch 2016–2026 quarterly financial statements for 8 BIST companies via isyatirimhisse."""
    from isyatirimhisse import fetch_financials

    bist_companies = [c for c in config.COMPANIES if c["market"] == "BIST"]
    sig = inspect.signature(fetch_financials)
    fx_map = dict(zip(macro_q["quarter"], macro_q["usdtry"])) if "usdtry" in macro_q.columns else {}

    all_records: list[dict[str, Any]] = []
    for comp in bist_companies:
        ticker = comp["ticker"]
        logger.info("Fetching BIST quarterly financials for %s (25s timeout, native USD preferred)", ticker)
        raw_df = None
        currency_used = "USD"
        for try_curr in ("USD", "TRY"):
            df_try = _fetch_single_bist_with_retry(fetch_financials, sig, ticker, try_curr)
            if df_try is not None and not df_try.empty:
                raw_df = df_try
                currency_used = try_curr
                break

        if raw_df is not None:
            parsed = parse_bist_financial_table(raw_df, comp, currency_used, fx_map)
            valid_ebit = sum(1 for r in parsed if pd.notna(r["operating_income_usd"]) and pd.notna(r["revenue_usd"]))
            logger.info("  -> %s: parsed %d quarters (%d with valid Revenue & EBIT)", ticker, len(parsed), valid_ebit)
            all_records.extend(parsed)
        time.sleep(0.5)

    return pd.DataFrame(all_records)


US_GAAP_FLOW_TAGS = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueGoodsNet",
        "SalesRevenueServicesNet",
        "RevenuesNetOfInterestExpense",
        "OilAndGasRevenue",
        "RegulatedAndUnregulatedOperatingRevenue",
    ],
    "gross_profit": ["GrossProfit"],
    "operating_income": [
        "OperatingIncomeLoss",
        "OperatingIncomeLossBeforeEquityMethodInvestments",
    ],
    "pretax_income": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic",
    ],
    "interest_expense": [
        "InterestExpense",
        "InterestAndDebtExpense",
        "InterestExpenseDebt",
    ],
    "depreciation": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "Depreciation",
        "DepreciationAmortizationAndAccretionNet",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
}

US_GAAP_STOCK_TAGS = {
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsAndShortTermInvestments",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "receivables": [
        "AccountsReceivableNetCurrent",
        "ReceivablesNetCurrent",
        "AccountsNotesAndLoansReceivableNetCurrent",
    ],
    "inventories": ["InventoryNet", "Inventories", "EnergyRelatedInventory"],
    "payables": ["AccountsPayableCurrent", "AccountsPayableAndAccruedLiabilitiesCurrent"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "short_term_debt": [
        "DebtCurrent",
        "ShortTermBorrowings",
        "LongTermDebtCurrent",
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
        "CommercialPaper",
    ],
    "long_term_debt": [
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligationsNoncurrent",
        "LongTermDebtExcludingCurrentMaturities",
    ],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "retained_earnings": ["RetainedEarningsAccumulatedDeficit"],
    "total_debt_combined": [
        "DebtAndCapitalLeaseObligations",
        "DebtLongtermAndShorttermCombinedAmount",
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligations",
    ],
}


def _validate_sec_user_agent() -> str:
    """Enforce SEC Fair Access Policy: block live SEC API requests unless a real contact header is configured."""
    ua = os.environ.get("SEC_USER_AGENT", "").strip() or getattr(config, "SEC_USER_AGENT", "").strip()
    bad_tokens = ("example.com", "geofin-open-project.org", "placeholder", "your@email", "set-sec_user_agent")
    if not ua or "@" not in ua or any(tok in ua.lower() for tok in bad_tokens):
        raise RuntimeError(
            "Valid SEC_USER_AGENT is required for live SEC EDGAR requests per SEC Fair Access Policy. "
            "Set environment variable SEC_USER_AGENT='FullName RealEmail@domain.com' before running --live."
        )
    return ua


def _sec_headers() -> dict[str, str]:
    return {"User-Agent": _validate_sec_user_agent(), "Accept-Encoding": "gzip, deflate"}


def fetch_sec_cik_map() -> dict[str, int]:
    """Return official verified CIK mapping, augmented with sec.gov/files/company_tickers.json."""
    cik_map: dict[str, int] = {}
    try:
        resp = requests.get(config.SEC_TICKERS_URL, headers=_sec_headers(), timeout=30)
        resp.raise_for_status()
        for v in resp.json().values():
            cik_map[str(v["ticker"]).upper()] = int(v["cik_str"])
    except Exception as exc:
        logger.warning("SEC ticker registry lookup fallback to verified CIK map: %s", exc)
    cik_map.update(VERIFIED_US_CIKS)
    return cik_map


def map_sec_end_date_to_quarter(dt_end: pd.Timestamp) -> str:
    """
    Map SEC period end date to its true calendar quarter.
    Handles 52/53-week fiscal calendars (e.g., Nucor Corp ending Q3 on Oct 3 or Q1 on Apr 4)
    by snapping dates in the first `FISCAL_CALENDAR_SNAP_DAYS` (7) days of Jan/Apr/Jul/Oct
    back to the preceding calendar quarter instead of shifting them forward by +1 quarter.
    """
    snap_days = getattr(config, "FISCAL_CALENDAR_SNAP_DAYS", 7)
    if dt_end.month in (1, 4, 7, 10) and dt_end.day <= snap_days:
        dt_adj = dt_end - pd.Timedelta(days=snap_days + 3)
        return dt_adj.to_period("Q").strftime("%YQ%q")
    return dt_end.to_period("Q").strftime("%YQ%q")


def _map_sec_fy_year(dt_end: pd.Timestamp) -> int:
    """Map 52/53-week fiscal year end date (e.g., Jan 1–7) to its true fiscal year."""
    snap_days = getattr(config, "FISCAL_CALENDAR_SNAP_DAYS", 7)
    if dt_end.month == 1 and dt_end.day <= snap_days:
        return int(dt_end.year - 1)
    return int(dt_end.year)


def _extract_us_flow_series(us_gaap: dict[str, Any], tags: list[str]) -> dict[str, float]:
    """
    Extract exact standalone quarterly flows (70–110d) and derive Q4 = FY - (Q1+Q2+Q3)
    STRICTLY within the same XBRL tag (prevents ASC 606 / concept-mismatch Q4 corruption).
    Within each tag, later filing dates (`filed`) supersede earlier filings (captures 10-Q/A & 10-K/A restatements).
    """
    merged: dict[str, tuple[str, float]] = {}
    max_q = getattr(config, "MAX_COMPLETED_QUARTER", f"{config.END_YEAR}Q4")

    for priority_idx, tag in enumerate(tags):
        if tag not in us_gaap:
            continue
        usd_facts = us_gaap[tag].get("units", {}).get("USD", [])
        tag_q: dict[str, tuple[str, float]] = {}
        tag_fy: dict[int, tuple[str, float]] = {}

        for fact in usd_facts:
            form = str(fact.get("form", ""))
            if form not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                continue
            start_s, end_s, val = fact.get("start"), fact.get("end"), fact.get("val")
            if not start_s or not end_s or val is None:
                continue
            try:
                dt_start = pd.Timestamp(start_s)
                dt_end = pd.Timestamp(end_s)
            except Exception:
                continue
            if dt_end.year < config.START_YEAR - 1 or dt_end.year > config.END_YEAR + 1:
                continue

            days = (dt_end - dt_start).days
            filed = str(fact.get("filed", ""))

            if 70 <= days <= 110:
                q_str = map_sec_end_date_to_quarter(dt_end)
                if q_str not in tag_q or filed >= tag_q[q_str][0]:
                    tag_q[q_str] = (filed, float(val))
            elif 335 <= days <= 395 and form.startswith("10-K"):
                fy_yr = _map_sec_fy_year(dt_end)
                if fy_yr not in tag_fy or filed >= tag_fy[fy_yr][0]:
                    tag_fy[fy_yr] = (filed, float(val))

        # Derive Q4 strictly from same-tag FY and Q1–Q3 components
        for yr, (fy_filed, fy_val) in tag_fy.items():
            q4_key = f"{yr}Q4"
            if q4_key not in tag_q:
                q1_e, q2_e, q3_e = tag_q.get(f"{yr}Q1"), tag_q.get(f"{yr}Q2"), tag_q.get(f"{yr}Q3")
                if q1_e is not None and q2_e is not None and q3_e is not None:
                    tag_q[q4_key] = (fy_filed, fy_val - (q1_e[1] + q2_e[1] + q3_e[1]))

        # Merge into multi-tag series preferring higher-priority concept first, latest filing within concept
        for q_str, (filed, val) in tag_q.items():
            rank_key = f"{99 - priority_idx:02d}_{filed}"
            if q_str not in merged or rank_key > merged[q_str][0]:
                merged[q_str] = (rank_key, val)

    return {
        q: v for q, (_, v) in merged.items()
        if config.START_YEAR <= int(q[:4]) <= config.END_YEAR and q <= max_q
    }


def _extract_us_stock_series(us_gaap: dict[str, Any], tags: list[str]) -> dict[str, float]:
    """Extract end-of-quarter balance sheet (instant) values from SEC companyfacts."""
    stocks: dict[str, tuple[str, float]] = {}
    max_q = getattr(config, "MAX_COMPLETED_QUARTER", f"{config.END_YEAR}Q4")
    for priority_idx, tag in enumerate(tags):
        if tag not in us_gaap:
            continue
        usd_facts = us_gaap[tag].get("units", {}).get("USD", [])
        for fact in usd_facts:
            form = str(fact.get("form", ""))
            if form not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                continue
            end_s, val = fact.get("end"), fact.get("val")
            if not end_s or val is None:
                continue
            try:
                dt_end = pd.Timestamp(end_s)
            except Exception:
                continue
            if dt_end.year < config.START_YEAR or dt_end.year > config.END_YEAR + 1:
                continue
            q_str = map_sec_end_date_to_quarter(dt_end)
            if not (config.START_YEAR <= int(q_str[:4]) <= config.END_YEAR and q_str <= max_q):
                continue
            filed = str(fact.get("filed", ""))
            rank_key = f"{99 - priority_idx:02d}_{filed}"
            if q_str not in stocks or rank_key > stocks[q_str][0]:
                stocks[q_str] = (rank_key, float(val))
    return {q: v for q, (_, v) in stocks.items()}


def parse_sec_companyfacts(facts_json: dict[str, Any], comp: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse SEC companyfacts JSON into standardized standalone quarterly USD records."""
    us_gaap = facts_json.get("facts", {}).get("us-gaap", {})
    if not us_gaap:
        return []

    metric_series: dict[str, dict[str, float]] = {}
    for metric, tags in US_GAAP_FLOW_TAGS.items():
        metric_series[metric] = _extract_us_flow_series(us_gaap, tags)
    for metric, tags in US_GAAP_STOCK_TAGS.items():
        metric_series[metric] = _extract_us_stock_series(us_gaap, tags)

    all_quarters = sorted(set().union(*[set(s.keys()) for s in metric_series.values()]))
    records = []
    for q in all_quarters:
        rev = metric_series["revenue"].get(q, np.nan)
        ta = metric_series["total_assets"].get(q, np.nan)
        if pd.isna(rev) and pd.isna(ta):
            continue

        # Preserve strictly reported OperatingIncomeLoss separately from PreTax+Interest proxy (e.g., XOM)
        opinc_reported = metric_series["operating_income"].get(q, np.nan)
        opinc = opinc_reported
        ebit_derived_flag = 0
        if pd.isna(opinc):
            pretax = metric_series["pretax_income"].get(q, np.nan)
            int_exp = metric_series["interest_expense"].get(q, np.nan)
            if pd.notna(pretax):
                opinc = pretax + (abs(int_exp) if pd.notna(int_exp) else 0.0)
                ebit_derived_flag = 1

        st_d = metric_series["short_term_debt"].get(q, np.nan)
        lt_d = metric_series["long_term_debt"].get(q, np.nan)
        comb_d = metric_series.get("total_debt_combined", {}).get(q, np.nan)
        if pd.notna(st_d) and pd.notna(lt_d):
            tot_debt = float(st_d) + float(lt_d)
        elif pd.notna(comb_d):
            tot_debt = float(comb_d)
        elif pd.notna(st_d) or pd.notna(lt_d):
            tot_debt = float(np.nansum([st_d, lt_d]))
        else:
            tot_debt = np.nan

        eq = metric_series["equity"].get(q, np.nan)
        tl = metric_series["total_liabilities"].get(q, np.nan)
        if pd.isna(tl) and pd.notna(ta) and pd.notna(eq):
            tl = ta - eq

        dep = metric_series["depreciation"].get(q, np.nan)
        records.append({
            "ticker": comp["ticker"],
            "name": comp["name"],
            "market": "US",
            "sector": comp["sector"],
            "quarter": q,
            "currency_orig": "USD",
            "fx_to_usd": 1.0,
            "revenue_usd": rev,
            "gross_profit_usd": metric_series["gross_profit"].get(q, np.nan),
            "operating_income_usd": opinc,
            "operating_income_reported_usd": opinc_reported,
            "ebit_derived_flag": ebit_derived_flag,
            "depreciation_usd": abs(dep) if pd.notna(dep) else np.nan,
            "net_income_usd": metric_series["net_income"].get(q, np.nan),
            "interest_expense_usd": abs(metric_series["interest_expense"].get(q, np.nan)) if pd.notna(metric_series["interest_expense"].get(q, np.nan)) else np.nan,
            "cash_usd": metric_series["cash"].get(q, np.nan),
            "receivables_usd": metric_series["receivables"].get(q, np.nan),
            "inventories_usd": metric_series["inventories"].get(q, np.nan),
            "payables_usd": metric_series["payables"].get(q, np.nan),
            "current_assets_usd": metric_series["current_assets"].get(q, np.nan),
            "current_liabilities_usd": metric_series["current_liabilities"].get(q, np.nan),
            "total_assets_usd": ta,
            "total_liabilities_usd": tl,
            "total_debt_usd": tot_debt,
            "equity_usd": eq,
            "retained_earnings_usd": metric_series["retained_earnings"].get(q, np.nan),
            "export_share_est": comp["export_share_est"],
        })
    return records


def _score_risk_text(text: str) -> tuple[float, float]:
    """
    Count exact word-boundary lexicon occurrences per 10,000 words in 10-K Item 1A Risk Factors.
    Uses regex word boundaries (`\b`) so short terms like 'war' do NOT match 'forward', 'software', or 'warranty'.
    Returns (NaN, NaN) for missing/short disclosures (never zero-imputes missing filings).
    """
    if not text or len(text) < 200:
        return (np.nan, np.nan)
    lower = text.lower()
    words = max(len(re.findall(r"\b\w+\b", lower)), 1)
    factor = 10000.0 / words
    geo_hits = sum(len(re.findall(rf"\b{re.escape(term.lower())}(?:s|es)?\b", lower)) for term in config.RISK_LEXICON["geopolitical_exposure"])
    gov_hits = sum(len(re.findall(rf"\b{re.escape(term.lower())}(?:s|es)?\b", lower)) for term in config.RISK_LEXICON["resilience_governance"])
    return (geo_hits * factor, gov_hits * factor)


def fetch_us_financials_and_risk_nlp(enable_nlp: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch exact US quarterly XBRL financials via SEC companyfacts JSON + optional 10-K NLP."""
    us_companies = [c for c in config.COMPANIES if c["market"] == "US"]
    cik_map = fetch_sec_cik_map()

    fin_records: list[dict[str, Any]] = []
    for comp in us_companies:
        ticker = comp["ticker"]
        cik = cik_map.get(ticker.upper())
        if not cik:
            continue
        url = config.SEC_COMPANYFACTS_URL.format(cik=cik)
        logger.info("Fetching SEC Company Facts JSON for %s (Verified CIK %010d)", ticker, cik)
        try:
            resp = requests.get(url, headers=_sec_headers(), timeout=45)
            resp.raise_for_status()
            parsed = parse_sec_companyfacts(resp.json(), comp)
            valid_ebit = sum(1 for r in parsed if pd.notna(r["operating_income_usd"]) and pd.notna(r["revenue_usd"]))
            logger.info("  -> %s: parsed %d quarters (%d with valid Revenue & EBIT)", ticker, len(parsed), valid_ebit)
            fin_records.extend(parsed)
        except Exception as exc:
            logger.warning("SEC Company Facts error for %s: %s", ticker, exc)
        time.sleep(0.2)

    nlp_records: list[dict[str, Any]] = []
    if enable_nlp:
        try:
            from edgar import Company, set_identity
            set_identity(_validate_sec_user_agent())
            for comp in us_companies:
                ticker = comp["ticker"]
                logger.info("Scoring SEC 10-K Item 1A Risk Factors NLP for %s", ticker)
                try:
                    company = Company(ticker)
                    ten_ks = company.get_filings(form="10-K").filter(date=f"{config.START_DATE}:{config.END_DATE}")
                    for f10k in ten_ks:
                        try:
                            tenk_obj = f10k.obj()
                            risk_text = getattr(tenk_obj, "risk_factors", None)
                            if not risk_text and hasattr(tenk_obj, "__getitem__"):
                                try:
                                    risk_text = tenk_obj["Item 1A"]
                                except Exception:
                                    risk_text = ""
                            geo_s, gov_s = _score_risk_text(str(risk_text or ""))
                            yr = pd.to_datetime(f10k.filing_date).year
                            if np.isfinite(geo_s) or np.isfinite(gov_s):
                                nlp_records.append({
                                    "ticker": ticker,
                                    "year": yr,
                                    "geo_risk_disclosure": geo_s,
                                    "resilience_gov_score": gov_s,
                                })
                        except Exception:
                            continue
                        time.sleep(0.15)
                except Exception as exc:
                    logger.warning("edgartools NLP error for %s: %s", ticker, exc)
        except Exception as exc:
            logger.warning("Skipping optional 10-K NLP enrichment (%s)", exc)

    fin_df = pd.DataFrame(fin_records)
    nlp_df = pd.DataFrame(nlp_records)
    if not nlp_df.empty:
        nlp_df = nlp_df.drop_duplicates(subset=["ticker", "year"], keep="last")
    return fin_df, nlp_df


def build_financial_panel(macro_q: pd.DataFrame, reuse_cached_nlp: bool = False) -> pd.DataFrame:
    """Combine BIST + US quarterly financials with NLP risk scores and save unified raw panel."""
    cached_nlp = pd.DataFrame()
    cached_raw_path = config.DATA_PROCESSED / "raw_financial_panel.csv"
    if reuse_cached_nlp and cached_raw_path.exists():
        try:
            old = pd.read_csv(cached_raw_path)
            if {"ticker", "year", "geo_risk_disclosure", "resilience_gov_score"}.issubset(old.columns):
                cached_nlp = (
                    old[["ticker", "year", "geo_risk_disclosure", "resilience_gov_score"]]
                    .dropna(subset=["resilience_gov_score"])
                    .drop_duplicates(subset=["ticker", "year"], keep="last")
                )
                logger.info("Reusing %d cached 10-K NLP firm-year scores (saves ~15 minutes!)", len(cached_nlp))
        except Exception as exc:
            logger.warning("Could not reuse cached NLP scores: %s", exc)

    bist_df = fetch_bist_financials(macro_q)
    us_df, fresh_nlp = fetch_us_financials_and_risk_nlp(enable_nlp=cached_nlp.empty)
    nlp_df = cached_nlp if not cached_nlp.empty else fresh_nlp

    panel = pd.concat([bist_df, us_df], ignore_index=True)
    panel["year"] = panel["quarter"].str.slice(0, 4).astype(int)

    if not nlp_df.empty:
        panel = panel.merge(nlp_df, on=["ticker", "year"], how="left")
    else:
        panel["geo_risk_disclosure"] = np.nan
        panel["resilience_gov_score"] = np.nan

    max_q = getattr(config, "MAX_COMPLETED_QUARTER", "2026Q3")
    panel = panel[panel["quarter"] <= max_q].copy()
    macro_q_cut = macro_q[macro_q["quarter"] <= max_q].copy()
    panel = panel.merge(macro_q_cut, on="quarter", how="left")
    save_df(panel, config.DATA_PROCESSED, "raw_financial_panel", index=False)
    logger.info("Saved raw_financial_panel (%d firm-quarters across %d firms)", len(panel), panel["ticker"].nunique())
    return panel
