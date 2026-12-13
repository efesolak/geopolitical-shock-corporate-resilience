"""
Automated Unit & Integration Tests for GeoFin Resilience Engine v2.1
All tests run in disk-isolated mode (`save=False`) so running tests NEVER overwrites live outputs.

Verifies:
  1. BIST YTD-to-standalone quarterly de-cumulation
  2. SEC EDGAR Company Facts JSON parser (standalone Q1–Q3 + exact Q4 derivation)
  3. Strict 4-quarter TTM (`min_periods=4`) and standardized 25% tax-rate ROIC math
  4. Event Study holiday alignment + pre-event window + Benjamini–Hochberg / Bonferroni bounds
  5. Zero-imputation econometric estimation (M1–M5) + explicit SE & robustness diagnostics
  6. Native Driscoll–Kraay estimator finite positive SEs
  7. Streamlit coefficient loader per-model provenance (never falsely marks missing keys Empirical)
  8. Disk isolation check (tests do not modify outputs/model_coefficients.json)
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.fetch_financials import parse_bist_financial_table, parse_sec_companyfacts
from src.event_study import run_event_study, benjamini_hochberg, bonferroni_adjust
from src.financial_metrics import compute_resilience_metrics
from src.panel_econometrics import run_panel_regressions
from src.demo_data_generator import generate_demo_datasets
from app.streamlit_app import load_model_bundle


class TestGeoFinPipelineV21(unittest.TestCase):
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
        self.assertAlmostEqual(df.loc["2024Q4", "cash_usd"], 65.0)
        self.assertAlmostEqual(df.loc["2024Q4", "total_liabilities_usd"], 255.0)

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
                                {"form": "10-Q", "start": "2024-01-01", "end": "2024-09-30", "val": 3300, "filed": "2024-11-01"},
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

    def test_ttm_strict_four_quarters_and_roic_math(self):
        """Verify TTM requires 4 full quarters (Q1-Q3 are NaN) and ROIC matches hand math."""
        rows = []
        for i, q in enumerate(["2024Q1", "2024Q2", "2024Q3", "2024Q4"]):
            rows.append({
                "ticker": "TEST", "name": "Test Corp", "market": "US", "sector": "Defense",
                "quarter": q, "revenue_usd": 1000.0, "gross_profit_usd": 400.0,
                "operating_income_usd": 100.0, "depreciation_usd": 50.0, "net_income_usd": 75.0,
                "cash_usd": 200.0, "receivables_usd": 100.0, "inventories_usd": 100.0,
                "payables_usd": 80.0, "current_assets_usd": 500.0, "current_liabilities_usd": 250.0,
                "total_assets_usd": 2000.0, "total_liabilities_usd": 1000.0,
                "total_debt_usd": 400.0, "equity_usd": 1000.0, "retained_earnings_usd": 500.0,
                "export_share_est": 0.5, "resilience_gov_score": 15.0,
            })
        out = compute_resilience_metrics(pd.DataFrame(rows), save=False)
        # Q1-Q3 TTM must be NaN under strict min_periods=4
        self.assertTrue(out.loc[:2, "ebit_ttm"].isna().all())
        self.assertAlmostEqual(out.loc[3, "ebit_ttm"], 400.0)
        # NOPAT = 400 * (1 - 0.25) = 300; Invested Capital = 400 + 1000 - 200 = 1200 -> ROIC = 25.0%
        self.assertAlmostEqual(out.loc[3, "roic"], 25.0)
        # Net Debt = 400 - 200 = 200; EBITDA TTM = 4 * 150 = 600 -> Net Debt/EBITDA = 1/3
        self.assertAlmostEqual(out.loc[3, "net_debt_to_ebitda"], 200.0 / 600.0)

    def test_multiple_testing_adjustments_ordering(self):
        """Verify BH FDR and Bonferroni satisfy 0 <= p <= q_bh <= p_bonf <= 1."""
        raw_p = pd.Series([0.002, 0.015, 0.04, 0.25, 0.80, np.nan])
        q_bh = benjamini_hochberg(raw_p)
        p_bonf = bonferroni_adjust(raw_p)
        for i in range(5):
            self.assertLessEqual(raw_p.iloc[i], q_bh.iloc[i] + 1e-12)
            self.assertLessEqual(q_bh.iloc[i], p_bonf.iloc[i] + 1e-12)
            self.assertLessEqual(p_bonf.iloc[i], 1.0)
        self.assertTrue(np.isnan(q_bh.iloc[5]))
        self.assertTrue(np.isnan(p_bonf.iloc[5]))

    def test_event_study_holiday_alignment_and_summary_columns(self):
        """Verify staggered holidays never drop post-holiday returns and summary includes BH/Bonferroni."""
        _, prices, _ = generate_demo_datasets(seed=7)
        prices.loc["2022-02-25", ["LMT", "^GSPC"]] = np.nan
        ev_panel, ev_summary = run_event_study(prices, save=False)
        lmt_2022 = ev_panel[(ev_panel["ticker"] == "LMT") & (ev_panel["event_id"] == "RUSSIA_UKRAINE_2022")]
        self.assertEqual(len(lmt_2022), 26)
        self.assertTrue(lmt_2022["ar_pct"].notna().all())
        for col in ("mean_car_m5_m1", "qval_bh_m1_p5", "pval_bonf_m1_p5", "qval_bh_0_p20", "pval_bonf_0_p20"):
            self.assertIn(col, ev_summary.columns)

    def test_econometrics_zero_imputation_and_diagnostics(self):
        """Verify M5 runs strictly on US firms and every model exports explicit SE & robustness diagnostics."""
        _, _, raw_panel = generate_demo_datasets(seed=11)
        panel = compute_resilience_metrics(raw_panel, save=False)
        res = run_panel_regressions(panel, save=False)
        self.assertIn("M3_BalanceSheet_Shield", res)
        self.assertIn("M4_ROIC_Shield", res)
        self.assertIn("M5_US_Governance_NLP", res)
        self.assertEqual(res["M3_BalanceSheet_Shield"]["n_firms"], 16)
        self.assertEqual(res["M5_US_Governance_NLP"]["n_firms"], 8)
        m4 = res["M4_ROIC_Shield"]
        self.assertIn("Driscoll-Kraay", m4["cov_type"])
        self.assertIn("fallback_triggered", m4)
        self.assertIsNotNone(m4["robustness_firm_clustered"])
        self.assertTrue(all(np.isfinite(v) and v > 0 for v in m4["std_errors"].values()))

    def test_streamlit_loader_detects_partial_or_missing_keys(self):
        """Verify missing model keys never produce a false all-empirical status."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "partial_coefs.json"
            payload = {
                "M3_BalanceSheet_Shield": {"n_obs": 500, "params": {"gprt_z": -0.5}},  # incomplete keys!
                "M4_ROIC_Shield": {
                    "n_obs": 500,
                    "n_firms": 16,
                    "cov_type": "Driscoll-Kraay (Bartlett)",
                    "params": {"gprt_z": 1.0, "gpra_z": 0.5, "gpr_x_lev": -0.6, "gpr_x_cash": 6.0, "brent_chg_10": -0.8},
                },
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            bundle = load_model_bundle(p)
            self.assertFalse(bundle["all_empirical"])
            self.assertIn("Partial Fallback", bundle["sources"]["M3"])
            self.assertEqual(bundle["sources"]["M4"], "Empirical")
            self.assertEqual(bundle["sources"]["M5"], "Fallback")

    def test_save_false_does_not_mutate_live_outputs(self):
        """Verify running compute/event/regression tests leaves live model_coefficients.json untouched."""
        coef_file = config.OUTPUTS_DIR / "model_coefficients.json"
        before = coef_file.read_text(encoding="utf-8") if coef_file.exists() else None
        _, prices, raw_panel = generate_demo_datasets(seed=3)
        panel = compute_resilience_metrics(raw_panel, save=False)
        run_event_study(prices, save=False)
        run_panel_regressions(panel, save=False)
        after = coef_file.read_text(encoding="utf-8") if coef_file.exists() else None
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
