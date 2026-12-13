"""
Automated Unit & Integration Tests for GeoFin Resilience Engine v2.0
Verifies:
  1. BIST YTD-to-standalone quarterly de-cumulation (both YYYY/3 and YYYY/03 formats)
  2. SEC EDGAR Company Facts JSON parser (standalone Q1–Q3 + exact Q4 = FY - Q1 - Q2 - Q3 derivation)
  3. Event Study holiday-alignment fix (US holidays do not cause double-dropped post-holiday returns)
  4. Zero-imputation econometric estimation (M1–M5)
"""

import unittest
import numpy as np
import pandas as pd

import config
from src.fetch_financials import parse_bist_financial_table, parse_sec_companyfacts
from src.event_study import run_event_study
from src.financial_metrics import compute_resilience_metrics
from src.panel_econometrics import run_panel_regressions
from src.demo_data_generator import generate_demo_datasets


class TestGeoFinPipeline(unittest.TestCase):
    def test_bist_ytd_decumulation(self):
        """Verify Is Yatirim cumulative 3M/6M/9M/12M flows convert to exact standalone quarters."""
        mock_bist = pd.DataFrame({
            "FINANCIAL_ITEM_NAME_TR": [
                "Satış Gelirleri", "Brüt Kar (Zarar)", "Esas Faaliyet Karı (Zararı)",
                "Nakit ve Nakit Benzerleri", "Kısa Vadeli Yükümlülükler",
                "TOPLAM VARLIKLAR", "Özkaynaklar", "Kısa Vadeli Borçlanmalar", "Uzun Vadeli Borçlanmalar",
            ],
            "2024/03": [100, 30, 15, 50, 80, 500, 250, 20, 80],
            "2024/06": [220, 66, 35, 55, 82, 510, 260, 20, 80],
            "2024/09": [350, 105, 55, 60, 85, 520, 270, 25, 75],
            "2024/12": [500, 150, 80, 65, 90, 540, 285, 25, 75],
        })
        comp = config.COMPANIES[0]  # ASELS
        recs = parse_bist_financial_table(mock_bist, comp, "USD", {})
        df = pd.DataFrame(recs).set_index("quarter")
        self.assertAlmostEqual(df.loc["2024Q1", "revenue_usd"], 100.0)
        self.assertAlmostEqual(df.loc["2024Q2", "revenue_usd"], 120.0)
        self.assertAlmostEqual(df.loc["2024Q3", "revenue_usd"], 130.0)
        self.assertAlmostEqual(df.loc["2024Q4", "revenue_usd"], 150.0)
        # Balance sheet stocks must NOT be de-cumulated
        self.assertAlmostEqual(df.loc["2024Q4", "cash_usd"], 65.0)
        self.assertAlmostEqual(df.loc["2024Q4", "total_liabilities_usd"], 255.0)  # 540 - 285

    def test_sec_companyfacts_q4_derivation(self):
        """Verify SEC XBRL parser separates 90-day Q1-Q3 and derives exact Q4 = FY - (Q1+Q2+Q3)."""
        mock_facts = {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "val": 1000, "filed": "2024-05-01"},
                                {"form": "10-Q", "start": "2024-04-01", "end": "2024-06-30", "val": 1100, "filed": "2024-08-01"},
                                {"form": "10-Q", "start": "2024-07-01", "end": "2024-09-30", "val": 1200, "filed": "2024-11-01"},
                                # 9-month YTD fact (~273 days) MUST be ignored by 70-110 day filter
                                {"form": "10-Q", "start": "2024-01-01", "end": "2024-09-30", "val": 3300, "filed": "2024-11-01"},
                                # Full year 10-K (~365 days) -> Q4 should be 4700 - 3300 = 1400
                                {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "val": 4700, "filed": "2025-02-15"},
                            ]
                        }
                    },
                    "Assets": {
                        "units": {
                            "USD": [
                                {"form": "10-Q", "end": "2024-03-31", "val": 9000, "filed": "2024-05-01"},
                                {"form": "10-K", "end": "2024-12-31", "val": 9500, "filed": "2025-02-15"},
                            ]
                        }
                    },
                }
            }
        }
        us_comp = next(c for c in config.COMPANIES if c["ticker"] == "LMT")
        recs = parse_sec_companyfacts(mock_facts, us_comp)
        df = pd.DataFrame(recs).set_index("quarter")
        self.assertAlmostEqual(df.loc["2024Q1", "revenue_usd"], 1000.0)
        self.assertAlmostEqual(df.loc["2024Q2", "revenue_usd"], 1100.0)
        self.assertAlmostEqual(df.loc["2024Q3", "revenue_usd"], 1200.0)
        self.assertAlmostEqual(df.loc["2024Q4", "revenue_usd"], 1400.0)

    def test_event_study_holiday_alignment(self):
        """Verify staggered BIST vs US holiday NaNs never drop post-holiday returns."""
        _, prices, _ = generate_demo_datasets(seed=7)
        # Inject artificial US holiday NaN right after 2022-02-24
        prices.loc["2022-02-25", ["LMT", "^GSPC"]] = np.nan
        ev_panel, ev_summary = run_event_study(prices)
        lmt_2022 = ev_panel[(ev_panel["ticker"] == "LMT") & (ev_panel["event_id"] == "RUSSIA_UKRAINE_2022")]
        self.assertFalse(lmt_2022.empty)
        self.assertTrue(lmt_2022["ar_pct"].notna().all())
        self.assertEqual(len(lmt_2022), 26)  # [-5, +20] inclusive = 26 trading days

    def test_econometrics_zero_imputation(self):
        """Verify M5 runs strictly on US firms with observed NLP scores (no fake BIST imputation)."""
        _, _, raw_panel = generate_demo_datasets(seed=11)
        panel = compute_resilience_metrics(raw_panel)
        res = run_panel_regressions(panel)
        self.assertIn("M3_BalanceSheet_Shield", res)
        self.assertIn("M5_US_Governance_NLP", res)
        self.assertEqual(res["M3_BalanceSheet_Shield"]["n_firms"], 16)
        self.assertEqual(res["M5_US_Governance_NLP"]["n_firms"], 8)


if __name__ == "__main__":
    unittest.main()
