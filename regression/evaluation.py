"""Held-out price fit and a separate fixed-price auction backtest."""
import numpy as np
from .model import predict


def fit_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    sse = float(np.sum((actual - predicted) ** 2))
    sst = float(np.sum((actual - actual.mean()) ** 2))
    if len(actual) < 2 or sst <= 0:
        raise ValueError("R-squared requires at least two observations and a varying outcome.")
    return {"rows": len(actual), "r_squared": 1 - sse / sst,
            "rmse_dollars": float(np.sqrt(sse / len(actual))), "sse_dollars_squared": sse}


def evaluate_test(test, model):
    detail = test.copy()
    detail["baseline_prediction"] = model["training_mean_sale_price"]
    detail["v1_prediction"] = predict(test, model)
    for rule in ["baseline", "v1"]:
        detail[rule + "_error"] = detail.Sale_Price - detail[rule + "_prediction"]
    metrics = {rule: fit_metrics(test.Sale_Price, detail[rule + "_prediction"]) for rule in ["baseline", "v1"]}
    metrics["rmse_reduction_pct"] = 100 * (1 - metrics["v1"]["rmse_dollars"] / metrics["baseline"]["rmse_dollars"])
    return detail, metrics


def summarize_purchases(detail, buy_column, preparation_cost):
    bought = detail[detail[buy_column]].copy()
    profit = bought.Later_Sale_Price - bought.Auction_Price - preparation_cost
    return {"cars_bought": len(bought), "money_losing_cars_bought": int((profit < 0).sum()),
            "break_even_cars_bought": int((profit == 0).sum()), "total_profit_dollars": float(profit.sum()),
            "purchase_and_preparation_outlay_dollars": float((bought.Auction_Price + preparation_cost).sum())}


def evaluate_auction(auction, model):
    detail = auction.copy()
    # Predictions and decisions are computed before looking at Later_Sale_Price.
    detail["baseline_prediction"] = model["training_mean_sale_price"]
    detail["v1_prediction"] = predict(auction, model)
    for rule in ["baseline", "v1"]:
        detail[rule + "_predicted_margin"] = detail[rule + "_prediction"] - detail.Auction_Price - model["preparation_cost"]
        detail[rule + "_buy"] = detail[rule + "_predicted_margin"] > 0
    detail["profit_if_bought"] = detail.Later_Sale_Price - detail.Auction_Price - model["preparation_cost"]
    result = {}
    for rule in ["baseline", "v1"]:
        detail[rule + "_realized_profit"] = np.where(detail[rule + "_buy"], detail.profit_if_bought, 0.0)
        result[rule] = summarize_purchases(detail, rule + "_buy", model["preparation_cost"])
    result["profit_improvement_dollars"] = result["v1"]["total_profit_dollars"] - result["baseline"]["total_profit_dollars"]
    result["auction_lots_evaluated"] = len(detail)
    result["assumptions"] = ["Each selected car can be acquired at the recorded winning bid.",
                              "Preparation costs exactly $1,500 per purchased car, as assigned.",
                              "Retail proceeds equal Later_Sale_Price. No extra costs, budget constraint or capacity limit.",
                              "The 40-lot result is one retrospective auction, not a forecast of recurring profit."]
    return detail, result
