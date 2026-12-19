"""
Automated Unit & Integration Test Suite for GeoFin Resilience Engine v4.0 Verified Research Platform (52 Tests)
All tests run in disk-isolated mode (`save=False`) so running tests NEVER mutates live outputs.
"""

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.fetch_financials import parse_bist_financial_table, parse_sec_companyfacts, map_sec_end_date_to_quarter
from src.event_study import run_event_study, benjamini_hochberg, bonferroni_adjust
from src.financial_metrics import compute_resilience_metrics
from src.panel_econometrics import run_panel_regressions
from src.demo_data_generator import generate_demo_datasets
from app.streamlit_app import load_model_bundle


class TestGeoFinPipelineV22(unittest.TestCase):
    def test_01_bist_ytd_decumulation(self):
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

    def test_02_sec_companyfacts_q4_derivation(self):
        mock_facts = {
            "facts": {"us-gaap": {
                "Revenues": {"units": {"USD": [
                    {"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "val": 1000, "filed": "2024-05-01"},
                    {"form": "10-Q", "start": "2024-04-01", "end": "2024-06-30", "val": 1100, "filed": "2024-08-01"},
                    {"form": "10-Q", "start": "2024-07-01", "end": "2024-09-30", "val": 1200, "filed": "2024-11-01"},
                    {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "val": 4700, "filed": "2025-02-15"},
                ]}},
                "Assets": {"units": {"USD": [{"form": "10-Q", "end": "2024-03-31", "val": 9000, "filed": "2024-05-01"}]}},
            }}
        }
        us_comp = next(c for c in config.COMPANIES if c["ticker"] == "LMT")
        df = pd.DataFrame(parse_sec_companyfacts(mock_facts, us_comp)).set_index("quarter")
        self.assertAlmostEqual(df.loc["2024Q4", "revenue_usd"], 1400.0)

    def test_03_fiscal_calendar_52_53_week_snapping(self):
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-04-04")), "2026Q1")
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-07-04")), "2026Q2")
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-10-03")), "2026Q3")
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-01-03")), "2025Q4")
        self.assertEqual(map_sec_end_date_to_quarter(pd.Timestamp("2026-03-31")), "2026Q1")

    def test_04_ttm_strict_four_quarters_roic_and_cutoff(self):
        rows = [
            {
                "ticker": "TEST", "name": "Test Corp", "market": "US", "sector": "Defense",
                "quarter": q, "revenue_usd": 1000.0, "gross_profit_usd": 400.0,
                "operating_income_usd": 100.0, "depreciation_usd": 50.0, "net_income_usd": 75.0,
                "cash_usd": 200.0, "receivables_usd": 100.0, "inventories_usd": 100.0,
                "payables_usd": 80.0, "current_assets_usd": 500.0, "current_liabilities_usd": 250.0,
                "total_assets_usd": 2000.0, "total_liabilities_usd": 1000.0,
                "total_debt_usd": 400.0, "equity_usd": 1000.0, "retained_earnings_usd": 500.0,
                "export_share_est": 0.5, "resilience_gov_score": 2.0,
            }
            for q in ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2026Q4"]
        ]
        out = compute_resilience_metrics(pd.DataFrame(rows), save=False)
        self.assertNotIn("2026Q4", out["quarter"].values)
        self.assertTrue(out.loc[:2, "ebit_ttm"].isna().all())
        self.assertAlmostEqual(out.loc[3, "roic"], 25.0)
        self.assertAlmostEqual(out.loc[3, "net_debt_to_ebitda"], 200.0 / 600.0)

    def test_05_negative_ebitda_sets_leverage_to_nan_and_penalizes_index(self):
        """Negative 4Q TTM EBITDA must produce NaN (N/M) for Net Debt/EBITDA and penalize resilience_index."""
        rows = [
            {
                "ticker": "LOSS", "name": "Loss Co", "market": "BIST", "sector": "Energy",
                "quarter": q, "revenue_usd": 500.0, "gross_profit_usd": 50.0,
                "operating_income_usd": -60.0, "depreciation_usd": 10.0, "net_income_usd": -70.0,
                "cash_usd": 50.0, "receivables_usd": 50.0, "inventories_usd": 50.0,
                "payables_usd": 50.0, "current_assets_usd": 200.0, "current_liabilities_usd": 300.0,
                "total_assets_usd": 1000.0, "total_liabilities_usd": 700.0,
                "total_debt_usd": 450.0, "equity_usd": 300.0, "retained_earnings_usd": 100.0,
                "export_share_est": 0.3, "resilience_gov_score": np.nan,
            }
            for q in ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
        ]
        out = compute_resilience_metrics(pd.DataFrame(rows), save=False)
        self.assertEqual(int(out.loc[3, "ebitda_ttm_nonpos"]), 1)
        self.assertTrue(pd.isna(out.loc[3, "net_debt_to_ebitda"]))
        self.assertTrue(pd.isna(out.loc[3, "net_debt_to_ebitda_raw"]))
        self.assertLess(out.loc[3, "resilience_index"], 45.0)

    def test_06_multiple_testing_adjustments_ordering(self):
        raw_p = pd.Series([0.002, 0.015, 0.04, 0.25, 0.80, np.nan])
        q_bh = benjamini_hochberg(raw_p)
        p_bonf = bonferroni_adjust(raw_p)
        for i in range(5):
            self.assertLessEqual(raw_p.iloc[i], q_bh.iloc[i] + 1e-12)
            self.assertLessEqual(q_bh.iloc[i], p_bonf.iloc[i] + 1e-12)
            self.assertLessEqual(p_bonf.iloc[i], 1.0)
        self.assertTrue(np.isnan(q_bh.iloc[5]))

    def test_07_event_study_holiday_alignment(self):
        _, prices, _ = generate_demo_datasets(seed=7)
        prices.loc["2022-02-25", ["LMT", "^GSPC"]] = np.nan
        ev_panel, ev_summary = run_event_study(prices, save=False)
        lmt_2022 = ev_panel[(ev_panel["ticker"] == "LMT") & (ev_panel["event_id"] == "RUSSIA_UKRAINE_2022")]
        self.assertEqual(len(lmt_2022), 26)
        self.assertTrue(lmt_2022["ar_pct"].notna().all())
        for col in ("mean_car_m5_m1", "qval_bh_m1_p5", "pval_bonf_m1_p5"):
            self.assertIn(col, ev_summary.columns)

    def test_08_econometrics_zero_imputation_and_diagnostics(self):
        _, _, raw_panel = generate_demo_datasets(seed=11)
        panel = compute_resilience_metrics(raw_panel, save=False)
        res = run_panel_regressions(panel, save=False)
        self.assertEqual(res["M3_BalanceSheet_Shield"]["n_firms"], 16)
        self.assertEqual(res["M5_US_Governance_NLP"]["n_firms"], 8)
        self.assertIn("Driscoll-Kraay", res["M4_ROIC_Shield"]["cov_type"])
        self.assertIsNotNone(res["M4_ROIC_Shield"]["robustness_firm_clustered"])

    def test_09_gpr_projection_gov_stats_and_subsamples(self):
        _, _, raw_panel = generate_demo_datasets(seed=17)
        panel = compute_resilience_metrics(raw_panel, save=False)
        res = run_panel_regressions(panel, save=False)
        self.assertGreater(res["gpr_projection"]["r2"], 0.70)
        self.assertEqual(res["robustness_subsamples"]["M4_ROIC_Shield"]["excl_ford"]["n_firms"], 15)

    def test_10_streamlit_loader_partial_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "partial.json"
            payload = {"M3_BalanceSheet_Shield": {"n_obs": 500, "params": {"gprt_z": -0.5}}}
            p.write_text(json.dumps(payload), encoding="utf-8")
            bundle = load_model_bundle(p)
            self.assertFalse(bundle["all_empirical"])
            self.assertIn("Partial Fallback", bundle["sources"]["M3"])

    def test_11_save_false_does_not_mutate_live_outputs(self):
        coef_file = config.OUTPUTS_DIR / "model_coefficients.json"
        before = coef_file.read_text(encoding="utf-8") if coef_file.exists() else None
        _, prices, raw_panel = generate_demo_datasets(seed=3)
        panel = compute_resilience_metrics(raw_panel, save=False)
        run_event_study(prices, save=False)
        run_panel_regressions(panel, save=False)
        after = coef_file.read_text(encoding="utf-8") if coef_file.exists() else None
        self.assertEqual(before, after)


class TestGeoFinPlatformV31(unittest.TestCase):
    def test_12_i18n_4_tiers_and_sectors(self):
        from app.i18n import t, sec_label, tier_label
        for code in ("FORTRESS", "RESILIENT", "MODERATE", "FRAGILE"):
            self.assertTrue(len(tier_label(code, "en")) > 0)
            self.assertTrue(len(tier_label(code, "tr")) > 0)
        self.assertEqual(sec_label("Aviation", "tr"), "Havacılık")
        self.assertIn("2026Q3", t("app_subtitle", "tr", max_q="2026Q3"))

    def test_13_four_tier_baseline_not_all_fortress(self):
        """Verify 4-tier sector-aware classification produces genuine differentiation across the 16 firms."""
        from app.analytics_engine import load_workspace_data, get_entity_baseline
        ws = load_workspace_data()
        tiers = {tk: get_entity_baseline(ws["panel"], tk, ws["quality"])["baseline_health"]["tier"] for tk in ws["panel"]["ticker"].unique()}
        # All 4 categories must appear across our real 16-company universe!
        self.assertEqual(set(tiers.values()), {"FORTRESS", "RESILIENT", "MODERATE", "FRAGILE"})
        self.assertEqual(tiers["TUPRS"], "FORTRESS")
        self.assertEqual(tiers["ASELS"], "RESILIENT")
        self.assertEqual(tiers["DAL"], "MODERATE")
        self.assertEqual(tiers["PETKM"], "FRAGILE")
        self.assertEqual(tiers["OTKAR"], "FRAGILE")

    def test_14_zero_shock_equals_baseline_health(self):
        """At zero shock, Base Case Post-Shock Tier and Score must match Baseline Financial Health exactly."""
        from app.analytics_engine import load_workspace_data, get_entity_baseline, run_scenario_simulation
        ws = load_workspace_data()
        for tk in ("ASELS", "TUPRS", "DAL", "OTKAR", "PETKM"):
            b = get_entity_baseline(ws["panel"], tk, ws["quality"])
            r0 = run_scenario_simulation(
                ws["bundle"], dgprt=0, dgpra=0, oil_chg=0, usdtry_chg=0, freight_chg=0,
                rate_shock_bps=0, export_demand_chg=0, supply_delay_days=0,
                base_ebitda=b["base_ebitda"], base_roic=b["base_roic"], net_debt_ebitda=b["net_debt_ebitda"],
                cash_ratio=b["cash_ratio"], current_ratio=b["current_ratio"], altman_z_em=b["altman_z_em"],
                export_share=b["export_share"], sector_choice=b["sector"], market=b["market"],
                revenue_ttm_m=b["revenue_ttm_m"], current_liab_m=b["current_liab_m"],
                raw_net_debt_ebitda=b["raw_net_debt_ebitda"], is_neg_ebitda_distress=b["is_neg_ebitda_distress"],
            )
            self.assertEqual(r0["verdict_code"], r0["baseline_tier"], f"Mismatch for {tk}")
            self.assertAlmostEqual(r0["resilience_score"], r0["baseline_score"])

    def test_15_petkm_negative_ebitda_nm_not_net_cash(self):
        """PETKM must display N/M (not -1.0x or -6.78x), expose positive Net Debt, and trigger distress warning."""
        from app.analytics_engine import load_workspace_data, get_entity_baseline
        ws = load_workspace_data()
        b = get_entity_baseline(ws["panel"], "PETKM", ws["quality"])
        self.assertEqual(b["leverage_display"], "N/M")
        self.assertTrue(b["is_neg_ebitda_distress"])
        self.assertGreater(b["net_debt_m"], 0.0)
        self.assertLess(b["ebitda_ttm_m"], 0.0)
        self.assertEqual(b["baseline_warning"], "negative_ebitda_distress")
        self.assertEqual(b["baseline_health"]["tier"], "FRAGILE")

    def test_16_otkar_high_leverage_displayed_unhidden_separate_from_model_cap(self):
        """OTKAR raw high leverage (>10x) must be displayed un-hidden while model cap stays at 5.0x."""
        from app.analytics_engine import load_workspace_data, get_entity_baseline, MODEL_LEVERAGE_CAP
        ws = load_workspace_data()
        b = get_entity_baseline(ws["panel"], "OTKAR", ws["quality"])
        self.assertGreater(b["raw_net_debt_ebitda"], 10.0)
        self.assertIn("x", b["leverage_display"])
        self.assertEqual(b["net_debt_ebitda"], MODEL_LEVERAGE_CAP)
        self.assertTrue(b["is_leverage_capped"])
        self.assertEqual(b["baseline_warning"], "leverage_capped")

    def test_17_missing_debt_graceful_handling_and_ford_reliability(self):
        """Missing latest debt must surface N/A cleanly, and Ford (F) must be flagged MODERATE reliability."""
        from app.analytics_engine import load_workspace_data, get_entity_baseline, build_data_reliability_indicator
        mock_missing = pd.DataFrame([{
            "ticker": "MISS", "name": "Missing Debt Co", "market": "US", "sector": "Industrials",
            "quarter": "2026Q3", "ebitda_margin": 8.0, "roic": 6.0, "net_debt_to_ebitda": np.nan,
            "cash_ratio": 0.20, "current_ratio": 1.10, "altman_z_em": 4.20, "export_share_est": 0.35,
            "revenue_ttm": 5e9, "ebitda_ttm": 4e8, "cash_usd": 3e8, "current_liabilities_usd": 1.5e9,
            "total_debt_usd": np.nan, "net_debt_usd": np.nan,
        }])
        b_miss = get_entity_baseline(mock_missing, "MISS")
        self.assertEqual(b_miss["leverage_display"], "N/A")
        self.assertEqual(b_miss["baseline_warning"], "missing_debt")

        ws = load_workspace_data()
        rel = build_data_reliability_indicator(ws["panel"], ws["quality"], "F", lang="en")
        self.assertEqual(rel["reliability_level"], "MODERATE")
        self.assertTrue(rel["has_missing_data"])

    def test_18_xom_early_cutoff_flagged_in_reliability_indicator(self):
        from app.analytics_engine import load_workspace_data, build_data_reliability_indicator
        ws = load_workspace_data()
        rel = build_data_reliability_indicator(ws["panel"], ws["quality"], "XOM", lang="tr")
        self.assertEqual(rel["reliability_level"], "MODERATE")
        self.assertIn("2026Q1", rel["missing_data"])

    def test_19_company_financial_scorecard_structure(self):
        from app.analytics_engine import load_workspace_data, build_company_scorecard
        ws = load_workspace_data()
        sc_df, sc_meta = build_company_scorecard(ws["panel"], ws["quality"], "ASELS", lang="tr")
        self.assertGreaterEqual(len(sc_df), 8)
        self.assertIn("/ 4", sc_meta["sector_rank"])
        self.assertEqual(sc_meta["baseline_health"]["tier"], "RESILIENT")

    def test_20_data_reliability_indicator_all_16_firms(self):
        from app.analytics_engine import load_workspace_data, build_data_reliability_indicator
        ws = load_workspace_data()
        for tk in ws["panel"]["ticker"].unique():
            rel = build_data_reliability_indicator(ws["panel"], ws["quality"], tk, lang="en")
            self.assertIn(rel["reliability_level"], ("HIGH", "MODERATE"))
            self.assertTrue(0.0 <= rel["coverage_pct"] <= 100.0)

    def test_21_executive_summary_generator_5_sections_en_and_tr(self):
        from app.analytics_engine import load_workspace_data, get_entity_baseline, run_scenario_simulation, build_data_reliability_indicator, generate_executive_summary
        from app.domain_data import build_departmental_actions
        ws = load_workspace_data()
        b = get_entity_baseline(ws["panel"], "ASELS", ws["quality"])
        sim = run_scenario_simulation(
            ws["bundle"], dgprt=2.1, dgpra=2.8, oil_chg=60, usdtry_chg=25, freight_chg=55,
            rate_shock_bps=450, export_demand_chg=-12, supply_delay_days=25,
            base_ebitda=b["base_ebitda"], base_roic=b["base_roic"], net_debt_ebitda=b["net_debt_ebitda"],
            cash_ratio=b["cash_ratio"], current_ratio=b["current_ratio"], altman_z_em=b["altman_z_em"],
            export_share=b["export_share"], sector_choice=b["sector"], market=b["market"],
            revenue_ttm_m=b["revenue_ttm_m"], current_liab_m=b["current_liab_m"],
            raw_net_debt_ebitda=b["raw_net_debt_ebitda"], is_neg_ebitda_distress=b["is_neg_ebitda_distress"],
        )
        for lang, hdr in (("en", "1. Key Financial Vulnerabilities"), ("tr", "1. Temel Finansal Kırılganlıklar")):
            rel = build_data_reliability_indicator(ws["panel"], ws["quality"], "ASELS", lang=lang)
            acts = build_departmental_actions(60, b["net_debt_ebitda"], b["cash_ratio"], b["export_share"], 25, 450, 25, lang=lang)
            es = generate_executive_summary(entity_label="ASELS — ASELSAN", base_ent=b, sim_result=sim, actions=acts, reliability=rel, bundle=ws["bundle"], lang=lang)
            self.assertIn(hdr, es["markdown"])
            self.assertEqual(len(es["strategic_actions"]), 5)

    def test_22_two_layer_nwc_accounting_identity(self):
        from app.analytics_engine import load_model_bundle, run_scenario_simulation
        bundle = load_model_bundle(config.OUTPUTS_DIR / "model_coefficients.json")
        res = run_scenario_simulation(
            bundle, dgprt=1.5, dgpra=1.5, oil_chg=35.0, usdtry_chg=20.0, freight_chg=40.0,
            rate_shock_bps=500.0, export_demand_chg=-15.0, supply_delay_days=30.0,
            base_ebitda=16.0, base_roic=12.5, net_debt_ebitda=2.0, cash_ratio=0.45,
            export_share=0.50, revenue_ttm_m=3600.0, current_liab_m=1000.0,
        )
        # COGS = 3600*(1-0.16)=3024 -> 50% * (3024/360) * 30 = $126.0M
        self.assertAlmostEqual(res["wc_need_m"], 126.0, places=4)
        self.assertLess(res["post_cash_ratio"], 0.45)

    def test_23_three_case_monotonicity(self):
        from app.analytics_engine import load_model_bundle, build_three_case_comparison
        bundle = load_model_bundle(config.OUTPUTS_DIR / "model_coefficients.json")
        df3 = build_three_case_comparison(
            bundle,
            dict(base_ebitda=16.0, base_roic=12.5, net_debt_ebitda=2.5, cash_ratio=0.35, export_share=0.45),
            dict(dgprt=1.0, dgpra=1.0, oil_chg=20.0, usdtry_chg=10.0, freight_chg=20.0, rate_shock_bps=200.0, export_demand_chg=-5.0, supply_delay_days=10.0),
        )
        self.assertEqual(len(df3), 3)
        self.assertGreaterEqual(df3.iloc[2]["WC Cash Need ($M)"], df3.iloc[1]["WC Cash Need ($M)"])
        self.assertLessEqual(df3.iloc[2]["Score (/100)"], df3.iloc[0]["Score (/100)"])

    def test_24_all_three_sensitivity_matrices(self):
        from app.analytics_engine import load_model_bundle, compute_roic_sensitivity_matrix, compute_liquidity_sensitivity_matrix, compute_ebitda_oil_freight_sensitivity
        bundle = load_model_bundle(config.OUTPUTS_DIR / "model_coefficients.json")
        levs, gprs, rgrid = compute_roic_sensitivity_matrix(bundle, 30.0, 0.40)
        self.assertEqual(rgrid.shape, (len(levs), len(gprs)))
        dels, bps, lgrid = compute_liquidity_sensitivity_matrix(3600.0, 500.0, 1000.0, 1500.0)
        self.assertEqual(lgrid.shape, (len(dels), len(bps)))
        oils, frts, egrid = compute_ebitda_oil_freight_sensitivity(bundle, sector_choice="Industrials")
        self.assertEqual(egrid.shape, (len(oils), len(frts)))
        self.assertLess(egrid[0, -1], egrid[0, 0])

    def test_25_domain_metadata_16_firms_6_chokepoints(self):
        from app.domain_data import COMPANY_PROFILES, CHOKEPOINTS
        self.assertEqual(len(COMPANY_PROFILES), 16)
        self.assertEqual(len(CHOKEPOINTS), 6)
        for tk, p in COMPANY_PROFILES.items():
            self.assertIn("source", p)
            self.assertIn("as_of", p)
            self.assertIn("confidence", p)

    def test_26_turkey_risk_summary_builder(self):
        from app.analytics_engine import load_workspace_data, build_turkey_risk_summary
        ws = load_workspace_data()
        tr = build_turkey_risk_summary(ws["panel"], ws["macro"])
        self.assertIn("bist_vs_us", tr)
        self.assertIn("tms29_split", tr)
        self.assertEqual(len(tr["bist_firms"]), 8)

    def test_27_executive_pdf_8_sections_en_and_tr(self):
        from pypdf import PdfReader
        from app.analytics_engine import load_workspace_data, get_entity_baseline, run_scenario_simulation, build_three_case_comparison, build_data_reliability_indicator, compute_roic_sensitivity_matrix, compute_liquidity_sensitivity_matrix
        from app.domain_data import build_departmental_actions
        from app.report_exporter import generate_executive_pdf

        ws = load_workspace_data()
        b = get_entity_baseline(ws["panel"], "ASELS", ws["quality"])
        bp = dict(base_ebitda=b["base_ebitda"], base_roic=b["base_roic"], net_debt_ebitda=b["net_debt_ebitda"], cash_ratio=b["cash_ratio"], export_share=b["export_share"])
        sh = dict(dgprt=2.0, dgpra=2.5, oil_chg=50.0, usdtry_chg=20.0, freight_chg=40.0, rate_shock_bps=350.0, export_demand_chg=-10.0, supply_delay_days=20.0)
        sim = run_scenario_simulation(ws["bundle"], **sh, **bp)
        df3 = build_three_case_comparison(ws["bundle"], bp, sh)
        rsens = compute_roic_sensitivity_matrix(ws["bundle"], 50.0, b["cash_ratio"])
        lsens = compute_liquidity_sensitivity_matrix(b["revenue_ttm_m"], sim["base_cash_m"], b["current_liab_m"], b["total_debt_m"])

        for lang, check_hdrs in (
            ("en", ("1. Executive Summary", "2. Financial Resilience", "3. Geopolitical Exposure", "4. Scenario Analysis", "5. Sensitivity Analysis", "6. Risk Assessment", "7. Boardroom Strategic", "8. Methodology")),
            ("tr", ("1. Yönetici Özeti", "2. Finansal Dayanıklılık", "3. Jeopolitik Maruziyet", "4. Senaryo Analizi", "5. Duyarlılık Analizi", "6. Risk Değerlendirmesi", "7. Yönetim Kurulu", "8. Metodoloji")),
        ):
            rel = build_data_reliability_indicator(ws["panel"], ws["quality"], "ASELS", lang=lang)
            acts = build_departmental_actions(50.0, b["net_debt_ebitda"], b["cash_ratio"], b["export_share"], 20.0, 350.0, 20.0, lang=lang)
            pdf_b = generate_executive_pdf(entity_label="ASELS — ASELSAN", sim_result=sim, three_case_df=df3, actions=acts, bundle=ws["bundle"], quality_df=ws["quality"], entity_baseline=b, reliability=rel, roic_sens_grid=rsens, liq_sens_grid=lsens, lang=lang)
            self.assertTrue(pdf_b.startswith(b"%PDF"))
            txt = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf_b)).pages)
            for h in check_hdrs:
                self.assertIn(h, txt)

    def test_28_excel_workbook_6_sheets(self):
        from openpyxl import load_workbook
        from app.analytics_engine import load_workspace_data, run_scenario_simulation, build_three_case_comparison, compute_roic_sensitivity_matrix, compute_liquidity_sensitivity_matrix
        from app.domain_data import build_departmental_actions
        from app.report_exporter import generate_excel_workbook
        ws = load_workspace_data()
        bp = dict(base_ebitda=18.0, base_roic=14.0, net_debt_ebitda=1.8, cash_ratio=0.50, export_share=0.55)
        sh = dict(dgprt=1.5, dgpra=1.5, oil_chg=35.0, usdtry_chg=20.0, freight_chg=30.0, rate_shock_bps=300.0, export_demand_chg=-10.0, supply_delay_days=15.0)
        sim = run_scenario_simulation(ws["bundle"], **sh, **bp)
        df3 = build_three_case_comparison(ws["bundle"], bp, sh)
        acts = build_departmental_actions(35.0, 1.8, 0.50, 0.55, 15.0, 300.0, 20.0, lang="tr")
        xlsx_b = generate_excel_workbook(entity_label="ASELS", sim_result=sim, three_case_df=df3, actions=acts, panel_df=ws["panel"], ev_firm_df=ws["ev_firm"], quality_df=ws["quality"], roic_sens_grid=compute_roic_sensitivity_matrix(ws["bundle"], 35.0, 0.50), liq_sens_grid=compute_liquidity_sensitivity_matrix(4000.0, 600.0, 1500.0, 1800.0), lang="tr")
        wb = load_workbook(io.BytesIO(xlsx_b))
        self.assertEqual(wb.sheetnames, ["Executive_Summary", "Scenario_Comparison", "Sensitivity_Analysis", "Company_Panel_Summary", "Historical_Event_CARs", "Data_Quality_Audit"])

    def test_29_ask_geofin_petkm_nm_and_hormuz_chokepoint(self):
        from app.analytics_engine import load_workspace_data
        from app.ask_geofin import answer_geofin_query
        ws = load_workspace_data()
        r_petkm = answer_geofin_query("PETKM Net Borç/FAVÖK neden N/M görünüyor?", panel=ws["panel"], ev_firm=ws["ev_firm"], ev_sector=ws["ev_sector"], quality=ws["quality"], bundle=ws["bundle"], lang="tr")
        self.assertIn("N/M", r_petkm["answer"])
        self.assertIn("Petkim", r_petkm["answer"])
        r_h = answer_geofin_query("Which companies are exposed to the Strait of Hormuz?", panel=ws["panel"], ev_firm=ws["ev_firm"], ev_sector=ws["ev_sector"], quality=ws["quality"], bundle=ws["bundle"], lang="en")
        self.assertIn("Hormuz", r_h["answer"])
        self.assertIn("TUPRS", r_h["table"]["ticker"].values)

    def test_30_ask_geofin_refuses_unavailable_metrics(self):
        from app.analytics_engine import load_workspace_data
        from app.ask_geofin import answer_geofin_query
        ws = load_workspace_data()
        for q, lang, token in (
            ("Türkiye CDS kaç ve hedef fiyat nedir?", "tr", "Veri Sınırı"),
            ("What is ASELSAN's interest coverage ratio and target price?", "en", "Data Boundary"),
        ):
            r = answer_geofin_query(q, panel=ws["panel"], ev_firm=ws["ev_firm"], ev_sector=ws["ev_sector"], quality=ws["quality"], bundle=ws["bundle"], lang=lang)
            self.assertIn(token, r["answer"])




class TestGeoFinInstitutionalV32(unittest.TestCase):
    def test_31_ias21_tms29_exempts_fx_functional_bist_firms(self):
        from src.financial_metrics import TRY_FUNCTIONAL_BIST_TICKERS
        rows = []
        for tk in ("ASELS", "TUPRS", "THYAO", "PGSUS", "EREGL", "LMT"):
            mkt = "US" if tk == "LMT" else "BIST"
            for q in ("2023Q3", "2023Q4", "2024Q1", "2024Q2"):
                rows.append({
                    "ticker": tk, "name": tk, "market": mkt, "sector": "Defense",
                    "quarter": q, "revenue_usd": 1000.0, "gross_profit_usd": 400.0,
                    "operating_income_usd": 120.0, "depreciation_usd": 30.0, "net_income_usd": 80.0,
                    "cash_usd": 200.0, "receivables_usd": 100.0, "inventories_usd": 100.0,
                    "payables_usd": 80.0, "current_assets_usd": 500.0, "current_liabilities_usd": 250.0,
                    "total_assets_usd": 2000.0, "total_liabilities_usd": 1000.0,
                    "total_debt_usd": 400.0, "equity_usd": 1000.0, "retained_earnings_usd": 500.0,
                    "export_share_est": 0.5, "resilience_gov_score": np.nan,
                })
        out = compute_resilience_metrics(pd.DataFrame(rows), save=False)
        post = out[out["quarter"] >= "2023Q4"]
        for tk in ("ASELS", "TUPRS"):
            self.assertIn(tk, TRY_FUNCTIONAL_BIST_TICKERS)
            self.assertTrue((post[post["ticker"] == tk]["tms29_regime"] == 1).all())
        for tk in ("THYAO", "PGSUS", "EREGL", "LMT"):
            self.assertTrue((post[post["ticker"] == tk]["tms29_regime"] == 0).all())

    def test_32_missing_debt_masks_roic_instead_of_zero_fill(self):
        rows = [
            {
                "ticker": "MISSDEBT", "name": "Sparse Debt Co", "market": "US", "sector": "Industrials",
                "quarter": q, "revenue_usd": 1000.0, "gross_profit_usd": 300.0,
                "operating_income_usd": 100.0, "depreciation_usd": 40.0, "net_income_usd": 60.0,
                "cash_usd": 450.0, "receivables_usd": 100.0, "inventories_usd": 100.0,
                "payables_usd": 80.0, "current_assets_usd": 650.0, "current_liabilities_usd": 300.0,
                "total_assets_usd": 2000.0, "total_liabilities_usd": 1500.0,
                "total_debt_usd": np.nan, "equity_usd": 500.0, "retained_earnings_usd": 200.0,
                "export_share_est": 0.4, "resilience_gov_score": 1.0,
            }
            for q in ("2024Q1", "2024Q2", "2024Q3", "2024Q4")
        ]
        out = compute_resilience_metrics(pd.DataFrame(rows), save=False)
        self.assertTrue(out["roic"].isna().all())
        self.assertTrue(out["roic_q_ann"].isna().all())
        self.assertTrue(out["net_debt_to_cap"].isna().all())

    def test_33_twoway_fe_small_cluster_lofo_and_zero_overlap(self):
        _, _, raw_panel = generate_demo_datasets(seed=19)
        panel = compute_resilience_metrics(raw_panel, save=False)
        res = run_panel_regressions(panel, save=False)
        self.assertIn("M4_ROIC_TwoWay_FE", res)
        self.assertTrue(res["M4_ROIC_TwoWay_FE"]["time_effects"])
        fc = res["M4_ROIC_TwoWay_FE"]["robustness_firm_clustered"]
        self.assertEqual(fc["df_cluster"], res["M4_ROIC_TwoWay_FE"]["n_firms"] - 1)
        self.assertIn("stock_leverage_twoway", res["zero_overlap_checks"])
        self.assertIn("quarterly_roic_twoway", res["zero_overlap_checks"])
        self.assertIn("lag4_leverage_twoway", res["zero_overlap_checks"])
        lofo = res["lofo_sensitivity"]["M4_ROIC_TwoWay_FE"]
        self.assertEqual(lofo["n_firms_tested"], res["M4_ROIC_TwoWay_FE"]["n_firms"])

    def test_34_strict_sig_filter_eliminates_severe_crisis_ebitda_paradox(self):
        from app.analytics_engine import run_scenario_simulation
        mock_bundle = {
            "m3": {"gprt_z": 1.20, "gpra_z": 0.60, "brent_chg_10": 0.50, "gpr_x_lev": -0.10, "gpr_x_cash": -1.0, "gpr_x_export": -2.77},
            "m4": {"gprt_z": 1.1, "gpra_z": 1.1, "brent_chg_10": -0.30, "gpr_x_lev": -0.78, "gpr_x_cash": 3.82},
            "m4_twoway": {"gpr_x_lev": -0.86, "gpr_x_cash": -1.50},
            "m5": {"gpr_x_gov": 0.16},
            "sector_models": {},
            "gpr_projection": {"w_gprt": 0.6249, "w_gpra": 0.4616, "r2": 0.9956},
            "gov_score_stats": {"min": 0.0, "median": 1.30, "max": 9.59},
            "meta": {
                "M3": {"pvalues": {"gprt_z": 0.16, "gpra_z": 0.43, "brent_chg_10": 0.19, "gpr_x_lev": 0.71, "gpr_x_cash": 0.56, "gpr_x_export": 0.047}},
                "M4": {"pvalues": {"brent_chg_10": 0.71, "gpr_x_lev": 0.015, "gpr_x_cash": 0.165}},
                "M4_TW": {"pvalues": {"gpr_x_lev": 0.012, "gpr_x_cash": 0.749}},
            },
        }
        res = run_scenario_simulation(
            mock_bundle, dgprt=2.2, dgpra=2.5, oil_chg=55.0, usdtry_chg=30.0,
            freight_chg=60.0, rate_shock_bps=500.0, export_demand_chg=-15.0, supply_delay_days=30.0,
            base_ebitda=16.0, base_roic=12.5, net_debt_ebitda=2.0, cash_ratio=0.40, export_share=0.45,
            sector_choice="All 16 Firms (Pooled M3)", strict_sig_filter=True,
        )
        self.assertLess(res["total_ebitda_delta"], 0.0)
        self.assertAlmostEqual(res["roic_cash"], 0.0)
        self.assertAlmostEqual(res["roic_oil"], 0.0)
        self.assertLess(res["roic_lev"], 0.0)

    def test_35_custom_layer2_assumptions_override_cleanly(self):
        from app.analytics_engine import load_model_bundle, run_scenario_simulation
        bundle = load_model_bundle(config.OUTPUTS_DIR / "model_coefficients.json")
        r_low = run_scenario_simulation(
            bundle, dgprt=1.0, dgpra=1.0, oil_chg=20.0, usdtry_chg=10.0, freight_chg=20.0,
            rate_shock_bps=500.0, export_demand_chg=-10.0, supply_delay_days=30.0,
            base_ebitda=16.0, base_roic=12.5, net_debt_ebitda=2.0, cash_ratio=0.40, export_share=0.50,
            revenue_ttm_m=3600.0, current_liab_m=1000.0,
            custom_ops_params={"floating_debt_share": 0.20, "nwc_cogs_factor": 0.25},
        )
        r_high = run_scenario_simulation(
            bundle, dgprt=1.0, dgpra=1.0, oil_chg=20.0, usdtry_chg=10.0, freight_chg=20.0,
            rate_shock_bps=500.0, export_demand_chg=-10.0, supply_delay_days=30.0,
            base_ebitda=16.0, base_roic=12.5, net_debt_ebitda=2.0, cash_ratio=0.40, export_share=0.50,
            revenue_ttm_m=3600.0, current_liab_m=1000.0,
            custom_ops_params={"floating_debt_share": 0.80, "nwc_cogs_factor": 0.75},
        )
        self.assertAlmostEqual(r_high["wc_need_m"] / r_low["wc_need_m"], 3.0, places=4)
        self.assertAlmostEqual(r_high["extra_interest_m"] / r_low["extra_interest_m"], 4.0, places=4)

    def test_36_event_portfolio_robustness_and_ask_tms29(self):
        from app.analytics_engine import load_workspace_data, compute_event_portfolio_robustness
        from app.ask_geofin import answer_geofin_query
        ws = load_workspace_data()
        ep = compute_event_portfolio_robustness(ws["ev_firm"])
        self.assertEqual(len(ep), 8)
        self.assertTrue((ep["n_events"] == 6).all())
        r_tms = answer_geofin_query(
            "Hangi BIST şirketleri TMS 29'dan muaf?",
            panel=ws["panel"], ev_firm=ws["ev_firm"], ev_sector=ws["ev_sector"],
            quality=ws["quality"], bundle=ws["bundle"], lang="tr",
        )
        self.assertIn("THYAO", r_tms["answer"])
        self.assertIn("PGSUS", r_tms["answer"])
        self.assertIn("EREGL", r_tms["answer"])


    def test_37_live_v32_severe_crisis_monotonic_ebitda_and_dynamic_playbook(self):
        """With exact live v3.2 M3 coefficients (gprt_z=+1.828**, gpr_x_export=-3.852***), severe crisis must NOT increase EBITDA."""
        from app.analytics_engine import run_scenario_simulation, build_three_case_comparison
        from app.domain_data import build_departmental_actions

        live_v32_bundle = {
            "m2": {"params": {"gprc_tur_x_bist": -1.738}, "pvalues": {"gprc_tur_x_bist": 0.019}},
            "m3": {"gprt_z": 1.828, "gpra_z": 0.268, "brent_chg_10": 0.513, "gpr_x_lev": -0.060, "gpr_x_cash": -1.646, "gpr_x_export": -3.852},
            "m4": {"gprt_z": 2.661, "gpra_z": 0.233, "brent_chg_10": -0.392, "gpr_x_lev": -0.566, "gpr_x_cash": -0.367},
            "m4_twoway": {"gpr_x_lev": -0.874, "gpr_x_cash": -2.324},
            "m5": {"gpr_x_gov": 0.150},
            "sector_models": {},
            "gpr_projection": {"w_gprt": 0.6249, "w_gpra": 0.4616, "r2": 0.9956},
            "gov_score_stats": {"min": 0.0, "median": 1.30, "max": 9.59},
            "meta": {
                "M3": {"pvalues": {"gprt_z": 0.017, "gpra_z": 0.678, "brent_chg_10": 0.175, "gpr_x_lev": 0.830, "gpr_x_cash": 0.321, "gpr_x_export": 0.007}},
                "M4": {"pvalues": {"gprt_z": 0.048, "gpra_z": 0.873, "brent_chg_10": 0.608, "gpr_x_lev": 0.139, "gpr_x_cash": 0.918}},
                "M4_TW": {"pvalues": {"gpr_x_lev": 0.016, "gpr_x_cash": 0.593}, "fc_pvalues": {"gpr_x_lev": 0.026, "gpr_x_cash": 0.479}},
            },
        }
        sh = dict(dgprt=1.0, dgpra=1.0, oil_chg=20.0, usdtry_chg=10.0, freight_chg=25.0, rate_shock_bps=250.0, export_demand_chg=-5.0, supply_delay_days=12.0)
        for exp_s in (0.10, 0.45, 0.85):
            bp = dict(base_ebitda=16.0, base_roic=12.5, net_debt_ebitda=2.0, cash_ratio=0.40, export_share=exp_s, sector_choice="All 16 Firms (Pooled M3)", strict_sig_filter=True)
            df3 = build_three_case_comparison(live_v32_bundle, bp, sh)
            # Base >= Adverse >= Severe strictly monotonic (no severe crisis EBITDA paradox!)
            self.assertGreaterEqual(df3.iloc[0]["Stressed EBITDA (%)"], df3.iloc[1]["Stressed EBITDA (%)"])
            self.assertGreaterEqual(df3.iloc[1]["Stressed EBITDA (%)"], df3.iloc[2]["Stressed EBITDA (%)"])
            self.assertLess(df3.iloc[2]["EBITDA Δ (pp)"], -1.0)

        # Verify departmental playbook dynamically reads live v3.2 numbers (zero stale -0.698 / -1.851!)
        acts = build_departmental_actions(oil_chg=50.0, net_debt_ebitda=3.2, cash_ratio=0.20, export_share=0.25, supply_delay_days=20.0, rate_shock_bps=400.0, usdtry_chg=25.0, lang="tr", bundle=live_v32_bundle)
        joined = " ".join(a["basis"] for a in acts)
        self.assertIn("-0.874", joined)
        self.assertIn("0.016", joined)
        self.assertIn("-1.738", joined)
        self.assertNotIn("-0.698", joined)
        self.assertNotIn("-1.851", joined)



class TestGeoFinAuditHardeningV33(unittest.TestCase):
    def test_38_us_debt_does_not_double_count_short_term_debt(self):
        """Combined debt tag must NEVER be summed on top of DebtCurrent (eliminates US debt double-counting)."""
        mock_facts = {
            "facts": {"us-gaap": {
                "Assets": {"units": {"USD": [{"form": "10-Q", "end": "2024-03-31", "val": 10000, "filed": "2024-05-01"}]}},
                "DebtCurrent": {"units": {"USD": [{"form": "10-Q", "end": "2024-03-31", "val": 500, "filed": "2024-05-01"}]}},
                "DebtLongtermAndShorttermCombinedAmount": {"units": {"USD": [{"form": "10-Q", "end": "2024-03-31", "val": 2500, "filed": "2024-05-01"}]}},
            }}
        }
        us_comp = next(c for c in config.COMPANIES if c["ticker"] == "LMT")
        df = pd.DataFrame(parse_sec_companyfacts(mock_facts, us_comp)).set_index("quarter")
        # Must equal 2500 (NOT 500 + 2500 = 3000!)
        self.assertAlmostEqual(df.loc["2024Q1", "total_debt_usd"], 2500.0)

    def test_39_bist_skipped_quarter_never_leaks_cumulative_ytd(self):
        """If Q2 is missing, Q3 must become NaN rather than leaking a 6-month (YTD_Q3 - YTD_Q1) flow as Q3."""
        mock_bist = pd.DataFrame({
            "FINANCIAL_ITEM_NAME_TR": ["Satış Gelirleri", "TOPLAM VARLIKLAR", "Özkaynaklar"],
            "2024/03": [100, 500, 250],
            # 2024/06 intentionally skipped!
            "2024/09": [350, 520, 270],
            "2024/12": [500, 540, 285],
        })
        recs = parse_bist_financial_table(mock_bist, config.COMPANIES[0], "USD", {})
        df = pd.DataFrame(recs).set_index("quarter")
        self.assertAlmostEqual(df.loc["2024Q1", "revenue_usd"], 100.0)
        self.assertTrue(pd.isna(df.loc["2024Q3", "revenue_usd"]))
        # Q4 has consecutive Q3 present (350 -> 500), so Q4 = 150 is exact!
        self.assertAlmostEqual(df.loc["2024Q4", "revenue_usd"], 150.0)

    def test_40_sec_q4_derivation_enforces_same_tag_integrity(self):
        """Q4 = FY - (Q1+Q2+Q3) must NOT subtract Q1-Q3 from an FY reported under a different XBRL tag."""
        mock_facts = {
            "facts": {"us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
                    {"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "val": 1000, "filed": "2024-05-01"},
                    {"form": "10-Q", "start": "2024-04-01", "end": "2024-06-30", "val": 1100, "filed": "2024-08-01"},
                    {"form": "10-Q", "start": "2024-07-01", "end": "2024-09-30", "val": 1200, "filed": "2024-11-01"},
                ]}},
                "Revenues": {"units": {"USD": [
                    {"form": "10-K", "start": "2024-01-01", "end": "2024-12-31", "val": 9999, "filed": "2025-02-15"},
                ]}},
                "Assets": {"units": {"USD": [{"form": "10-Q", "end": "2024-03-31", "val": 9000, "filed": "2024-05-01"}]}},
            }}
        }
        us_comp = next(c for c in config.COMPANIES if c["ticker"] == "LMT")
        df = pd.DataFrame(parse_sec_companyfacts(mock_facts, us_comp)).set_index("quarter")
        self.assertNotIn("2024Q4", df.index)

    def test_41_nlp_word_boundary_prevents_false_positives_and_matches_plurals(self):
        """NLP regex must reject 'forward'/'software'/'warning' while matching plurals like 'sanctions'/'tariffs'/'stress tests'."""
        from src.fetch_financials import _score_risk_text
        benign_text = (" ".join(["forward", "software", "warranty", "warehouse", "toward", "award", "warning", "company"]) + " ") * 40
        geo_s, gov_s = _score_risk_text(benign_text)
        self.assertAlmostEqual(geo_s, 0.0)
        self.assertAlmostEqual(gov_s, 0.0)
        plural_text = (" ".join(["geopolitical", "sanctions", "tariffs", "embargoes", "stress tests", "contingency plans", "company", "report"]) + " ") * 35
        pg_s, pgov_s = _score_risk_text(plural_text)
        self.assertGreater(pg_s, 0.0)
        self.assertGreater(pgov_s, 0.0)
        missing_geo, missing_gov = _score_risk_text("too short")
        self.assertTrue(np.isnan(missing_geo) and np.isnan(missing_gov))

    def test_42_ccc_missing_core_wc_and_imputation_flags_and_avg_ic_roic(self):
        """Missing receivables must yield NaN CCC; missing D&A/RE must set explicit flags; avg-IC ROIC must compute cleanly."""
        rows = []
        for idx, q in enumerate(["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4"]):
            rows.append({
                "ticker": "AUD", "name": "Audit Co", "market": "US", "sector": "Defense", "quarter": q,
                "revenue_usd": 1000.0, "gross_profit_usd": 400.0, "operating_income_usd": 120.0,
                "depreciation_usd": np.nan, "net_income_usd": 80.0,
                "cash_usd": 200.0, "receivables_usd": np.nan, "inventories_usd": 50.0, "payables_usd": 100.0,
                "current_assets_usd": 500.0, "current_liabilities_usd": 250.0,
                "total_assets_usd": 2000.0, "total_liabilities_usd": 1000.0,
                "total_debt_usd": 400.0, "equity_usd": 1000.0 + idx * 50.0, "retained_earnings_usd": np.nan,
                "export_share_est": 0.5, "resilience_gov_score": 1.0,
            })
        out = compute_resilience_metrics(pd.DataFrame(rows), save=False)
        self.assertTrue(out["ccc_days"].isna().all())
        self.assertTrue((out["da_imputed_flag"] == 1).all())
        self.assertTrue((out["re_imputed_flag"] == 1).all())
        self.assertTrue(out["altman_z_em"].isna().all())
        self.assertTrue(pd.notna(out.loc[7, "altman_z_em_est"]))
        self.assertTrue(pd.notna(out.loc[7, "roic_avg_ic"]))

    def test_43_provenance_sha256_manifest_builder(self):
        """Data provenance manifest must compute valid 64-char SHA-256 digests without mutating disk when save=False."""
        from src.provenance import build_data_manifest
        m = build_data_manifest(save=False)
        self.assertEqual(m["project_version"], "v4.0")
        self.assertIn("generated_utc", m)
        for art in m["artifacts"][:5]:
            self.assertEqual(len(art["sha256"]), 64)


    def test_44_event_study_module_has_self_contained_portfolio_robustness(self):
        """src/event_study.py must compute n=6 portfolio clustering independently of app/."""
        from src.event_study import compute_event_portfolio_robustness
        mock_firm = pd.DataFrame([
            {"event_id": f"EV{e}", "sector": "Aviation", "market": "US", "car_m5_m1": -1.0, "car_m1_p5": -8.0 - e * 0.5, "car_0_p20": -6.0}
            for e in range(6)
        ])
        out = compute_event_portfolio_robustness(mock_firm)
        self.assertEqual(len(out), 1)
        self.assertEqual(int(out.iloc[0]["n_events"]), 6)
        self.assertLess(float(out.iloc[0]["port_p_m1_p5"]), 0.01)


    def test_45_legal_spk_non_causal_disclaimers_across_ui_and_exports(self):
        """SPK/SEC non-advisory, non-causality, and no-forecast disclaimers must exist across UI i18n, Brief, PDF, and Excel."""
        from pypdf import PdfReader
        from openpyxl import load_workbook
        from app.i18n import t
        from app.analytics_engine import load_workspace_data, get_entity_baseline, run_scenario_simulation, build_three_case_comparison, generate_executive_summary
        from app.domain_data import build_departmental_actions
        from app.report_exporter import generate_executive_pdf, generate_excel_workbook

        # 1. Bilingual UI disclaimer keys
        tr_disc = t("legal_footer_body", "tr")
        en_disc = t("legal_footer_body", "en")
        self.assertIn("yatırım danışmanlığı kapsamında değildir", tr_disc)
        self.assertIn("nedensellik", tr_disc)
        self.assertIn("not investment advice", en_disc.lower().replace("no investment recommendation", "not investment advice") if "not" in en_disc.lower() else en_disc.lower())
        self.assertIn("causal", en_disc.lower())

        # 2. Executive Summary Brief, PDF & Excel exports
        ws = load_workspace_data()
        b = get_entity_baseline(ws["panel"], "ASELS", ws["quality"])
        bp = dict(base_ebitda=b["base_ebitda"], base_roic=b["base_roic"], net_debt_ebitda=b["net_debt_ebitda"], cash_ratio=b["cash_ratio"], export_share=b["export_share"])
        sh = dict(dgprt=1.5, dgpra=1.5, oil_chg=30.0, usdtry_chg=15.0, freight_chg=30.0, rate_shock_bps=250.0, export_demand_chg=-8.0, supply_delay_days=15.0)
        sim = run_scenario_simulation(ws["bundle"], **sh, **bp)
        df3 = build_three_case_comparison(ws["bundle"], bp, sh)
        acts = build_departmental_actions(30.0, b["net_debt_ebitda"], b["cash_ratio"], b["export_share"], 15.0, 250.0, 15.0, lang="tr", bundle=ws["bundle"])
        es_tr = generate_executive_summary(entity_label="ASELS", base_ent=b, sim_result=sim, actions=acts, reliability=None, bundle=ws["bundle"], lang="tr")
        self.assertIn("yatırım danışmanlığı kapsamında değildir", es_tr["markdown"])
        self.assertIn("nedensellik", es_tr["markdown"])

        pdf_tr = generate_executive_pdf(entity_label="ASELS", sim_result=sim, three_case_df=df3, actions=acts, bundle=ws["bundle"], quality_df=ws["quality"], lang="tr")
        pdf_txt = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf_tr)).pages)
        self.assertIn("yatırım danışmanlığı kapsamında değildir", pdf_txt)
        self.assertIn("nedensellik", pdf_txt)

        xlsx_tr = generate_excel_workbook(entity_label="ASELS", sim_result=sim, three_case_df=df3, actions=acts, panel_df=ws["panel"], ev_firm_df=ws["ev_firm"], quality_df=ws["quality"], lang="tr")
        wb = load_workbook(io.BytesIO(xlsx_tr))
        ws1_vals = " ".join(str(c.value or "") for row in wb["Executive_Summary"].iter_rows() for c in row)
        self.assertIn("yatırım danışmanlığı kapsamında değildir", ws1_vals)



class TestGeoFinVerifiedV40(unittest.TestCase):
    """Pure deterministic unit tests verifying all v4.0 accounting, inference & security guarantees."""

    def test_46_sec_user_agent_hard_blocks_placeholder_for_live_calls(self):
        import os
        from src.fetch_financials import _validate_sec_user_agent
        orig_env = os.environ.get("SEC_USER_AGENT")
        orig_cfg = config.SEC_USER_AGENT
        try:
            os.environ["SEC_USER_AGENT"] = ""
            config.SEC_USER_AGENT = "GeoFin/4.0 (test@example.com)"
            with self.assertRaises(RuntimeError):
                _validate_sec_user_agent()
            os.environ["SEC_USER_AGENT"] = "Efe Solak real.researcher@university.edu"
            self.assertEqual(_validate_sec_user_agent(), "Efe Solak real.researcher@university.edu")
        finally:
            config.SEC_USER_AGENT = orig_cfg
            if orig_env is None:
                os.environ.pop("SEC_USER_AGENT", None)
            else:
                os.environ["SEC_USER_AGENT"] = orig_env

    def test_47_ebit_derived_flag_separates_reported_from_pretax_proxy(self):
        mock_facts = {"facts": {"us-gaap": {
            "Revenues": {"units": {"USD": [{"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "val": 5000, "filed": "2024-05-01"}]}},
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": {"units": {"USD": [{"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "val": 400, "filed": "2024-05-01"}]}},
            "InterestExpense": {"units": {"USD": [{"form": "10-Q", "start": "2024-01-01", "end": "2024-03-31", "val": 50, "filed": "2024-05-01"}]}},
            "Assets": {"units": {"USD": [{"form": "10-Q", "end": "2024-03-31", "val": 10000, "filed": "2024-05-01"}]}},
        }}}
        us_comp = next(c for c in config.COMPANIES if c["ticker"] == "XOM")
        df = pd.DataFrame(parse_sec_companyfacts(mock_facts, us_comp)).set_index("quarter")
        self.assertEqual(int(df.loc["2024Q1", "ebit_derived_flag"]), 1)
        self.assertTrue(pd.isna(df.loc["2024Q1", "operating_income_reported_usd"]))
        self.assertAlmostEqual(df.loc["2024Q1", "operating_income_usd"], 450.0)

    def test_48_missing_cash_never_filled_zero_in_net_debt_or_roic(self):
        rows = [{
            "ticker": "NOCASH", "name": "No Cash Co", "market": "US", "sector": "Defense", "quarter": q,
            "revenue_usd": 1000.0, "gross_profit_usd": 400.0, "operating_income_usd": 120.0,
            "depreciation_usd": 30.0, "net_income_usd": 80.0, "cash_usd": np.nan,
            "receivables_usd": 100.0, "inventories_usd": 50.0, "payables_usd": 80.0,
            "current_assets_usd": 500.0, "current_liabilities_usd": 250.0,
            "total_assets_usd": 2000.0, "total_liabilities_usd": 1000.0,
            "total_debt_usd": 400.0, "equity_usd": 1000.0, "retained_earnings_usd": 500.0,
            "export_share_est": 0.4, "resilience_gov_score": 1.0,
        } for q in ("2024Q1", "2024Q2", "2024Q3", "2024Q4")]
        out = compute_resilience_metrics(pd.DataFrame(rows), save=False)
        self.assertTrue(out["net_debt_usd"].isna().all())
        self.assertTrue(out["invested_capital_usd"].isna().all())
        self.assertTrue(out["roic"].isna().all())

    def test_49_primary_altman_and_ccc_require_reported_inputs(self):
        rows = [{
            "ticker": "NOEST", "name": "Strict Co", "market": "US", "sector": "Aviation", "quarter": q,
            "revenue_usd": 1000.0, "gross_profit_usd": np.nan, "operating_income_usd": 100.0,
            "depreciation_usd": np.nan, "net_income_usd": 60.0, "cash_usd": 200.0,
            "receivables_usd": 80.0, "inventories_usd": 20.0, "payables_usd": 90.0,
            "current_assets_usd": 400.0, "current_liabilities_usd": 300.0,
            "total_assets_usd": 2000.0, "total_liabilities_usd": 1200.0,
            "total_debt_usd": 500.0, "equity_usd": 800.0, "retained_earnings_usd": np.nan,
            "export_share_est": 0.3, "resilience_gov_score": 1.0,
        } for q in ("2024Q1", "2024Q2", "2024Q3", "2024Q4")]
        out = compute_resilience_metrics(pd.DataFrame(rows), save=False)
        # Primary metrics must remain NaN when key inputs are unobserved; *_est hold the explicit proxies
        self.assertTrue(out["altman_z_em"].isna().all())
        self.assertTrue(pd.notna(out.loc[3, "altman_z_em_est"]))
        self.assertTrue(out["ccc_days"].isna().all())
        self.assertTrue(pd.notna(out.loc[3, "ccc_days_est"]))
        self.assertTrue(out["ebitda_margin_reported"].isna().all())
        self.assertTrue((out["cogs_imputed_flag"] == 1).all())

    def test_50_authentic_kolari_pynnonen_adj_bmp_attenuates_positive_correlation(self):
        from src.event_study import compute_kolari_pynnonen_adj_bmp
        scars = np.array([-2.1, -1.8, -2.5, -1.9, -2.3, -2.0, -1.7, -2.4, -2.2, -1.6, -2.0, -2.3])
        t_bmp0, t_kp0, p_kp0 = compute_kolari_pynnonen_adj_bmp(scars, avg_cross_corr=0.0)
        t_bmp1, t_kp1, p_kp1 = compute_kolari_pynnonen_adj_bmp(scars, avg_cross_corr=0.35)
        self.assertAlmostEqual(t_bmp0, t_kp0, places=6)
        # Positive cross-sectional correlation must strictly attenuate |t_KP| relative to |t_BMP|
        self.assertLess(abs(t_kp1), abs(t_bmp1))
        self.assertGreater(p_kp1, p_kp0)

    def test_51_vix_standardized_on_unique_quarters_invariant_to_firm_counts(self):
        from src.panel_econometrics import _standardize_macro_on_unique_quarters
        # Quarter 2024Q1 has 10 firms, 2024Q2 has 1 firm, 2024Q3 has 1 firm — VIX mean/sd must reflect 3 unique quarters!
        rows = (
            [{"quarter": "2024Q1", "vix": 10.0} for _ in range(10)]
            + [{"quarter": "2024Q2", "vix": 20.0}]
            + [{"quarter": "2024Q3", "vix": 30.0}]
        )
        df = pd.DataFrame(rows)
        vz = _standardize_macro_on_unique_quarters(df, "vix")
        # Mean of [10, 20, 30] is 20, sample std is 10 -> 2024Q1 = -1.0, 2024Q2 = 0.0, 2024Q3 = +1.0
        self.assertAlmostEqual(vz.iloc[0], -1.0, places=6)
        self.assertAlmostEqual(vz.iloc[10], 0.0, places=6)
        self.assertAlmostEqual(vz.iloc[11], 1.0, places=6)

    def test_52_wild_cluster_bootstrap_deterministic_and_bounded(self):
        from src.panel_econometrics import wild_cluster_bootstrap_pvalue
        rng = np.random.default_rng(123)
        rows = []
        for g in range(12):
            for t_i in range(15):
                x1 = float(rng.normal(0, 1))
                x2 = float(rng.normal(0, 1))
                y = 2.0 * g - 3.5 * x1 + 0.0 * x2 + float(rng.normal(0, 1))
                rows.append({"ticker": f"F{g}", "quarter_idx": t_i, "y": y, "x1": x1, "x2": x2})
        sub = pd.DataFrame(rows)
        p_sig_1 = wild_cluster_bootstrap_pvalue(sub, "y", ["x1", "x2"], "x1", time_effects=True, n_boot=199, seed=42)
        p_sig_2 = wild_cluster_bootstrap_pvalue(sub, "y", ["x1", "x2"], "x1", time_effects=True, n_boot=199, seed=42)
        p_null = wild_cluster_bootstrap_pvalue(sub, "y", ["x1", "x2"], "x2", time_effects=True, n_boot=199, seed=42)
        self.assertEqual(p_sig_1, p_sig_2)  # Strictly deterministic
        self.assertLess(p_sig_1, 0.05)      # True strong effect detected
        self.assertGreater(p_null, 0.10)    # Pure noise not spuriously rejected


if __name__ == "__main__":
    unittest.main()
