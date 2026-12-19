"""
Automated Unit & Integration Tests for GeoFin Resilience Engine v2.2
All tests run in disk-isolated mode (`save=False`) so running tests NEVER overwrites live outputs.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.fetch_financials import (
    parse_bist_financial_table,
    parse_sec_companyfacts,
    map_sec_end_date_to_quarter,
)
from src.event_study import run_event_study, benjamini_hochberg, bonferroni_adjust
from src.financial_metrics import compute_resilience_metrics
from src.panel_econometrics import run_panel_regressions
from src.demo_data_generator import generate_demo_datasets
from app.streamlit_app import load_model_bundle


class TestGeoFinPipelineV22(unittest.TestCase):
    def test_bist_ytd_decumulation(self):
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
        recs = parse_bist_financial_table(mock_bist, config.COMPANIES[0], "USD", {})
        df = pd.DataFrame(recs).set_index("quarter")
        self.assertAlmostEqual(df.loc["2024Q1", "revenue_usd"], 100.0)
        self.assertAlmostEqual(df.loc["2024Q2", "revenue_usd"], 120.0)
        self.assertAlmostEqual(df.loc["2024Q3", "revenue_usd"], 130.0)
        self.assertAlmostEqual(df.loc["2024Q4", "revenue_usd"], 150.0)

    def test_sec_companyfacts_q4_derivation(self):
        mock_facts = {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "val": 1000, "filed": "2024-05-01"},
                                {"form": "10-Q", "start": "2024-04-01", "end": "2024-06-30", "val": 1100, "filed": "2024-08-01"},
                                {"form": "10-Q", "start": "2024-07-01", "end": "2024-09-30", "val": 1200, "filed": "2024-11-01"},
                                {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "val": 4700, "filed": "2025-02-15"},
                            ]
                        }
                    },
                    "Assets": {"units": {"USD": [{"form": "10-Q", "end": "2024-03-31", "val": 9000, "filed": "2024-05-01"}]}},
                }
            }
        }
        us_comp = next(c for c in config.COMPANIES if c["ticker"] == "LMT")
        recs = parse_sec_companyfacts(mock_facts, us_comp)
        df = pd.DataFrame(recs).set_index("quarter")
        self.assertAlmostEqual(df.loc["2024Q4", "revenue_usd"], 1400.0)

    def test_fiscal_calendar_52_53_week_snapping(self):
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-04-04")), "2026Q1")
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-07-04")), "2026Q2")
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-10-03")), "2026Q3")
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-01-03")), "2025Q4")
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-03-31")), "2026Q1")
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2025-12-31")), "2025Q4")

        mock_nue = {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {"form": "10-Q", "start": "2026-01-01", "end": "2026-04-04", "val": 9496, "filed": "2026-05-05"},
                                {"form": "10-Q", "start": "2026-04-05", "end": "2026-07-04", "val": 10397, "filed": "2026-08-05"},
                                {"form": "10-Q", "start": "2026-07-05", "end": "2026-10-03", "val": 11249, "filed": "2026-11-05"},
                            ]
                        }
                    },
                    "Assets": {"units": {"USD": [{"form": "10-Q", "end": "2026-10-03", "val": 38364, "filed": "2026-11-05"}]}},
                }
            }
        }
        nue_comp = next(c for c in config.COMPANIES if c["ticker"] == "NUE")
        recs = parse_sec_companyfacts(mock_nue, nue_comp)
        quarters = [r["quarter"] for r in recs]
        self.assertEqual(quarters, ["2026Q1", "2026Q2", "2026Q3"])

    def test_ttm_strict_four_quarters_roic_and_cutoff(self):
        rows = []
        for q in ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2026Q4"]:
            rows.append({
                "ticker": "TEST", "name": "Test Corp", "market": "US", "sector": "Defense",
                "quarter": q, "revenue_usd": 1000.0, "gross_profit_usd": 400.0,
                "operating_income_usd": 100.0, "depreciation_usd": 50.0, "net_income_usd": 75.0,
                "cash_usd": 200.0, "receivables_usd": 100.0, "inventories_usd": 100.0,
                "payables_usd": 80.0, "current_assets_usd": 500.0, "current_liabilities_usd": 250.0,
                "total_assets_usd": 2000.0, "total_liabilities_usd": 1000.0,
                "total_debt_usd": 400.0, "equity_usd": 1000.0, "retained_earnings_usd": 500.0,
                "export_share_est": 0.5, "resilience_gov_score": 2.0,
            })
        out = compute_resilience_metrics(pd.DataFrame(rows), save=False)
        self.assertNotIn("2026Q4", out["quarter"].values)
        self.assertTrue(out.loc[:2, "ebit_ttm"].isna().all())
        self.assertAlmostEqual(out.loc[3, "roic"], 25.0)
        self.assertAlmostEqual(out.loc[3, "net_debt_to_ebitda"], 200.0 / 600.0)

    def test_multiple_testing_adjustments_ordering(self):
        raw_p = pd.Series([0.002, 0.015, 0.04, 0.25, 0.80, np.nan])
        q_bh = benjamini_hochberg(raw_p)
        p_bonf = bonferroni_adjust(raw_p)
        for i in range(5):
            self.assertLessEqual(raw_p.iloc[i], q_bh.iloc[i] + 1e-12)
            self.assertLessEqual(q_bh.iloc[i], p_bonf.iloc[i] + 1e-12)
            self.assertLessEqual(p_bonf.iloc[i], 1.0)
        self.assertTrue(np.isnan(q_bh.iloc[5]))

    def test_event_study_holiday_alignment_and_summary_columns(self):
        _, prices, _ = generate_demo_datasets(seed=7)
        prices.loc["2022-02-25", ["LMT", "^GSPC"]] = np.nan
        ev_panel, ev_summary = run_event_study(prices, save=False)
        lmt_2022 = ev_panel[(ev_panel["ticker"] == "LMT") & (ev_panel["event_id"] == "RUSSIA_UKRAINE_2022")]
        self.assertEqual(len(lmt_2022), 26)
        self.assertTrue(lmt_2022["ar_pct"].notna().all())
        for col in ("mean_car_m5_m1", "qval_bh_m1_p5", "pval_bonf_m1_p5"):
            self.assertIn(col, ev_summary.columns)

    def test_econometrics_zero_imputation_and_diagnostics(self):
        _, _, raw_panel = generate_demo_datasets(seed=11)
        panel = compute_resilience_metrics(raw_panel, save=False)
        res = run_panel_regressions(panel, save=False)
        self.assertEqual(res["M3_BalanceSheet_Shield"]["n_firms"], 16)
        self.assertEqual(res["M5_US_Governance_NLP"]["n_firms"], 8)
        m4 = res["M4_ROIC_Shield"]
        self.assertIn("Driscoll-Kraay", m4["cov_type"])
        self.assertIsNotNone(m4["robustness_firm_clustered"])

    def test_v22_gpr_projection_gov_stats_and_subsamples(self):
        _, _, raw_panel = generate_demo_datasets(seed=17)
        panel = compute_resilience_metrics(raw_panel, save=False)
        res = run_panel_regressions(panel, save=False)
        self.assertIn("gpr_projection", res)
        self.assertIn("gov_score_stats", res)
        self.assertIn("robustness_subsamples", res)
        self.assertGreater(res["gpr_projection"]["r2"], 0.70)
        self.assertEqual(res["robustness_subsamples"]["M4_ROIC_Shield"]["excl_ford"]["n_firms"], 15)

    def test_streamlit_loader_detects_partial_or_missing_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "partial_coefs.json"
            payload = {
                "M3_BalanceSheet_Shield": {"n_obs": 500, "params": {"gprt_z": -0.5}},
                "M4_ROIC_Shield": {
                    "n_obs": 500, "n_firms": 16, "cov_type": "Driscoll-Kraay (Bartlett)",
                    "params": {"gprt_z": 1.0, "gpra_z": 0.5, "gpr_x_lev": -0.6, "gpr_x_cash": 6.0, "brent_chg_10": -0.8},
                },
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            bundle = load_model_bundle(p)
            self.assertFalse(bundle["all_empirical"])
            self.assertIn("Partial Fallback", bundle["sources"]["M3"])
            self.assertEqual(bundle["sources"]["M4"], "Empirical")

    def test_streamlit_loader_reads_v22_calibration_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v22_coefs.json"
            payload = {
                "max_completed_quarter": "2026Q3",
                "gpr_projection": {"w_gprt": 0.62, "w_gpra": 0.46, "r2": 0.996, "n_quarters": 43},
                "gov_score_stats": {"min": 0.0, "p25": 0.0, "median": 1.30, "mean": 2.13, "p75": 3.50, "max": 9.59, "n_obs": 299},
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            bundle = load_model_bundle(p)
            self.assertAlmostEqual(bundle["gpr_projection"]["w_gprt"], 0.62)
            self.assertAlmostEqual(bundle["gov_score_stats"]["median"], 1.30)
            self.assertEqual(bundle["max_completed_quarter"], "2026Q3")

    def test_save_false_does_not_mutate_live_outputs(self):
        coef_file = config.OUTPUTS_DIR / "model_coefficients.json"
        before = coef_file.read_text(encoding="utf-8") if coef_file.exists() else None
        _, prices, raw_panel = generate_demo_datasets(seed=3)
        panel = compute_resilience_metrics(raw_panel, save=False)
        run_event_study(prices, save=False)
        run_panel_regressions(panel, save=False)
        after = coef_file.read_text(encoding="utf-8") if coef_file.exists() else None
        self.assertEqual(before, after)




class TestGeoFinPlatformV30(unittest.TestCase):
    def test_i18n_bilingual_keys(self):
        from app.i18n import t
        self.assertIn("GeoFin", t("app_title", "en"))
        self.assertIn("Dayanıklılık", t("app_title", "tr"))
        self.assertIn("2026Q3", t("app_subtitle", "en", max_q="2026Q3"))

    def test_two_layer_scenario_and_working_capital_identity(self):
        from app.analytics_engine import load_model_bundle, run_scenario_simulation
        bundle = load_model_bundle(config.OUTPUTS_DIR / "model_coefficients.json")
        res = run_scenario_simulation(
            bundle,
            dgprt=1.5, dgpra=1.5, oil_chg=35.0, usdtry_chg=20.0, freight_chg=40.0,
            rate_shock_bps=500.0, export_demand_chg=-15.0, supply_delay_days=30.0,
            base_ebitda=16.0, base_roic=12.5, net_debt_ebitda=2.0, cash_ratio=0.45,
            export_share=0.50, revenue_ttm_m=3600.0, current_liab_m=1000.0,
        )
        # Exact accounting identity check: 3600 / 360 * 30 = $300.0M
        self.assertAlmostEqual(res["wc_need_m"], 300.0, places=4)
        self.assertLess(res["post_cash_ratio"], 0.45)
        self.assertIn(res["verdict_code"], ("FORTRESS", "MODERATE", "FRAGILE"))

    def test_three_case_comparison_monotonicity(self):
        from app.analytics_engine import load_model_bundle, build_three_case_comparison
        bundle = load_model_bundle(config.OUTPUTS_DIR / "model_coefficients.json")
        df3 = build_three_case_comparison(
            bundle,
            dict(base_ebitda=16.0, base_roic=12.5, net_debt_ebitda=2.5, cash_ratio=0.35, export_share=0.45),
            dict(dgprt=1.0, dgpra=1.0, oil_chg=20.0, usdtry_chg=10.0, freight_chg=20.0, rate_shock_bps=200.0, export_demand_chg=-5.0, supply_delay_days=10.0),
        )
        self.assertEqual(len(df3), 3)
        self.assertGreaterEqual(df3.iloc[2]["WC Cash Need ($M)"], df3.iloc[1]["WC Cash Need ($M)"])
        self.assertLessEqual(df3.iloc[2]["Post Cash Ratio (x)"], df3.iloc[0]["Post Cash Ratio (x)"])

    def test_sensitivity_grids_shapes_and_finite(self):
        from app.analytics_engine import load_model_bundle, compute_roic_sensitivity_matrix, compute_liquidity_sensitivity_matrix
        bundle = load_model_bundle(config.OUTPUTS_DIR / "model_coefficients.json")
        levs, gprs, rgrid = compute_roic_sensitivity_matrix(bundle, oil_chg=30.0, cash_ratio=0.40)
        self.assertEqual(rgrid.shape, (len(levs), len(gprs)))
        self.assertTrue(np.isfinite(rgrid).all())
        dels, bps, lgrid = compute_liquidity_sensitivity_matrix(3600.0, 500.0, 1000.0, 1500.0)
        self.assertEqual(lgrid.shape, (len(dels), len(bps)))
        self.assertTrue((lgrid >= 0).all())

    def test_company_profile_and_domain_metadata_coverage(self):
        from app.analytics_engine import load_workspace_data, build_company_profile
        from app.domain_data import COMPANY_PROFILES, CHOKEPOINTS
        ws = load_workspace_data()
        self.assertEqual(len(COMPANY_PROFILES), 16)
        self.assertEqual(len(CHOKEPOINTS), 6)
        prof = build_company_profile(ws["panel"], ws["quality"], ws["ev_firm"], "ASELS")
        self.assertEqual(prof["ticker"], "ASELS")
        self.assertEqual(prof["sector"], "Defense")
        self.assertGreaterEqual(len(prof["peers"]), 4)

    def test_turkey_risk_summary_builder(self):
        from app.analytics_engine import load_workspace_data, build_turkey_risk_summary
        ws = load_workspace_data()
        tr = build_turkey_risk_summary(ws["panel"], ws["macro"])
        self.assertIn("bist_vs_us", tr)
        self.assertIn("tms29_split", tr)
        self.assertEqual(len(tr["bist_firms"]), 8)

    def test_executive_pdf_export_en_and_tr(self):
        from app.analytics_engine import load_workspace_data, run_scenario_simulation, build_three_case_comparison
        from app.domain_data import build_departmental_actions
        from app.report_exporter import generate_executive_pdf
        ws = load_workspace_data()
        bp = dict(base_ebitda=18.0, base_roic=14.0, net_debt_ebitda=1.8, cash_ratio=0.50, export_share=0.55)
        sh = dict(dgprt=1.5, dgpra=1.5, oil_chg=35.0, usdtry_chg=20.0, freight_chg=30.0, rate_shock_bps=300.0, export_demand_chg=-10.0, supply_delay_days=15.0)
        sim = run_scenario_simulation(ws["bundle"], **sh, **bp)
        df3 = build_three_case_comparison(ws["bundle"], bp, sh)
        for lang in ("en", "tr"):
            acts = build_departmental_actions(35.0, 1.8, 0.50, 0.55, 15.0, 300.0, 20.0, lang=lang)
            pdf_b = generate_executive_pdf(entity_label="ASELS — ASELSAN", sim_result=sim, three_case_df=df3, actions=acts, bundle=ws["bundle"], quality_df=ws["quality"], lang=lang)
            self.assertTrue(pdf_b.startswith(b"%PDF"))
            self.assertGreater(len(pdf_b), 4000)

    def test_excel_workbook_export_sheets(self):
        import io
        from openpyxl import load_workbook
        from app.analytics_engine import load_workspace_data, run_scenario_simulation, build_three_case_comparison
        from app.domain_data import build_departmental_actions
        from app.report_exporter import generate_excel_workbook
        ws = load_workspace_data()
        bp = dict(base_ebitda=18.0, base_roic=14.0, net_debt_ebitda=1.8, cash_ratio=0.50, export_share=0.55)
        sh = dict(dgprt=1.5, dgpra=1.5, oil_chg=35.0, usdtry_chg=20.0, freight_chg=30.0, rate_shock_bps=300.0, export_demand_chg=-10.0, supply_delay_days=15.0)
        sim = run_scenario_simulation(ws["bundle"], **sh, **bp)
        df3 = build_three_case_comparison(ws["bundle"], bp, sh)
        acts = build_departmental_actions(35.0, 1.8, 0.50, 0.55, 15.0, 300.0, 20.0, lang="tr")
        xlsx_b = generate_excel_workbook(entity_label="ASELS", sim_result=sim, three_case_df=df3, actions=acts, panel_df=ws["panel"], ev_firm_df=ws["ev_firm"], quality_df=ws["quality"], lang="tr")
        wb = load_workbook(io.BytesIO(xlsx_b))
        self.assertEqual(wb.sheetnames, ["Executive_Summary", "Scenario_Comparison", "Company_Panel_Summary", "Historical_Event_CARs", "Data_Quality_Audit"])

    def test_ask_geofin_grounded_and_refusal_guardrail(self):
        from app.analytics_engine import load_workspace_data
        from app.ask_geofin import answer_geofin_query
        ws = load_workspace_data()
        r1 = answer_geofin_query("Why does ASELSAN have a different resilience profile?", panel=ws["panel"], ev_firm=ws["ev_firm"], ev_sector=ws["ev_sector"], quality=ws["quality"], bundle=ws["bundle"], lang="en")
        self.assertIn("ASELS", r1["answer"])
        self.assertTrue(len(r1["sources"]) >= 2)
        r2 = answer_geofin_query("Türkiye CDS kaç ve hisse hedef fiyat nedir?", panel=ws["panel"], ev_firm=ws["ev_firm"], ev_sector=ws["ev_sector"], quality=ws["quality"], bundle=ws["bundle"], lang="tr")
        self.assertIn("Veri Sınırı", r2["answer"])


if __name__ == "__main__":
    unittest.main()
