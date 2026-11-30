"""Correctness checks for splitting, independent OLS reference, and buying rules."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy.stats import linregress

from regression.data import load_sales, load_auctions, split_sales, validate_features
from regression.model import fit_ols, fit_and_select, predict, design_matrix
from regression.decision import decide
from regression.evaluation import evaluate_auction, summarize_purchases, fit_metrics

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config.json").read_text())
        cls.sales = load_sales(ROOT / cls.config["sales_file"])
        cls.train, cls.test = split_sales(cls.sales)
        cls.model, cls.comparison = fit_and_select(cls.train, cls.config)
        cls.auction = load_auctions(ROOT / cls.config["auction_file"])

    def test_split_is_complete_disjoint_and_repeatable(self):
        self.assertEqual((len(self.train), len(self.test)), (168, 72))
        self.assertFalse(set(self.train.sale_id) & set(self.test.sale_id))
        self.assertEqual(set(self.train.sale_id) | set(self.test.sale_id), set(self.sales.sale_id))
        repeat, _ = split_sales(self.sales)
        self.assertEqual(list(repeat.sale_id), list(self.train.sale_id))

    def test_multiple_ols_matches_independent_sklearn_fit(self):
        features = self.model["features"]
        x = design_matrix(self.train, features)[:, 1:]
        independent = LinearRegression().fit(x, self.train.Sale_Price)
        beta = [self.model["coefficients"][f] for f in features]
        np.testing.assert_allclose(beta, independent.coef_, atol=1e-8, rtol=0)
        self.assertAlmostEqual(self.model["coefficients"]["Intercept"], independent.intercept_, places=7)
        np.testing.assert_allclose(predict(self.test, self.model), independent.predict(design_matrix(self.test, features)[:, 1:]), atol=1e-7, rtol=0)

    def test_t_inference_matches_scipy_for_one_predictor(self):
        # An independently implemented simple-regression result checks the shared OLS inference.
        actual = fit_ols(self.train, ["Mileage_K"])
        reference = linregress(self.train.Mileage_K, self.train.Sale_Price)
        row = actual["coefficient_table"][1]
        self.assertAlmostEqual(row["coefficient"], reference.slope, places=9)
        self.assertAlmostEqual(row["standard_error"], reference.stderr, places=9)
        self.assertAlmostEqual(row["p_value"], reference.pvalue, places=13)

    def test_selection_is_training_only(self):
        changed = self.sales.copy()
        changed.loc[changed.sale_id.isin(self.test.sale_id), "Sale_Price"] = 999999999
        changed_train, _ = split_sales(changed)
        model, comparison = fit_and_select(changed_train, self.config)
        self.assertEqual(model, self.model)
        self.assertEqual(comparison, self.comparison)
        self.assertEqual(self.model["dropped_features"], ["Num_Owners"])

    def test_baseline_uses_training_mean(self):
        self.assertAlmostEqual(self.model["training_mean_sale_price"], self.train.Sale_Price.mean())
        self.assertNotAlmostEqual(self.model["training_mean_sale_price"], self.sales.Sale_Price.mean())

    def test_break_even_prediction_is_pass(self):
        constant = {"features": [], "coefficients": {"Intercept": 10000.0}, "training_mean_sale_price": 10000.0, "preparation_cost": 1500.0}
        for rule in ["baseline", "v1"]:
            self.assertEqual(decide({}, 8500, constant, rule)["decision"], "PASS")
            self.assertEqual(decide({}, 8499.99, constant, rule)["decision"], "BUY")

    def test_auction_sale_outcomes_never_change_decisions(self):
        detail, _ = evaluate_auction(self.auction, self.model)
        changed = self.auction.copy()
        changed["Later_Sale_Price"] += 1000000
        second, _ = evaluate_auction(changed, self.model)
        for col in ["v1_prediction", "baseline_prediction", "v1_buy", "baseline_buy"]:
            np.testing.assert_array_equal(detail[col], second[col])

    def test_losing_bought_and_passed_lots_are_counted_correctly(self):
        toy = pd.DataFrame({"Later_Sale_Price": [1700, 1500, 1600, 1], "Auction_Price": [100]*4, "buy": [True, True, True, False]})
        result = summarize_purchases(toy, "buy", 1500)
        self.assertEqual(result["cars_bought"], 3)
        self.assertEqual(result["money_losing_cars_bought"], 1)
        self.assertEqual(result["break_even_cars_bought"], 1)
        self.assertEqual(result["total_profit_dollars"], 0)

    def test_auction_totals_reconcile_to_lot_decisions(self):
        detail, result = evaluate_auction(self.auction, self.model)
        for rule in ["baseline", "v1"]:
            selected = detail.loc[detail[rule + "_buy"]]
            self.assertEqual(result[rule]["cars_bought"], len(selected))
            self.assertEqual(result[rule]["total_profit_dollars"], detail[rule + "_realized_profit"].sum())
            self.assertEqual(result[rule]["money_losing_cars_bought"], int((selected.profit_if_bought < 0).sum()))

    def test_r_squared_can_be_negative_for_training_mean_baseline(self):
        metrics = fit_metrics([1, 2, 3], [5, 5, 5])
        self.assertLess(metrics["r_squared"], 0)
        self.assertAlmostEqual(metrics["rmse_dollars"], np.sqrt(29/3))

    def test_missing_or_unsupported_input_is_rejected(self):
        example = json.loads((ROOT / self.config["example_file"]).read_text())
        for col, value in [("Accident", "unknown"), ("Mileage_K", None), ("Horsepower", -1)]:
            bad = dict(example, **{col: value})
            with self.assertRaises(ValueError):
                decide(bad, 25500, self.model)
        with self.assertRaises(ValueError):
            decide(example, -100, self.model)


if __name__ == "__main__":
    unittest.main()
