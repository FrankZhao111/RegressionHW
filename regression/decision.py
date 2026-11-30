"""Buy/pass decisions use only the car, winning bid, saved fit and $1,500 cost."""
import math
import pandas as pd
from .model import predict


def decide(car: dict, auction_price: float, model: dict, rule="v1") -> dict:
    auction_price = float(auction_price)
    if not math.isfinite(auction_price) or auction_price <= 0:
        raise ValueError("Auction price must be a positive finite dollar amount.")
    if rule not in ["baseline", "v1"]:
        raise ValueError("Rule must be baseline or v1.")
    predicted = float(model["training_mean_sale_price"]) if rule == "baseline" else float(predict(pd.DataFrame([car]), model)[0])
    cost = float(model["preparation_cost"])
    margin = predicted - auction_price - cost
    return {"rule": rule, "decision": "BUY" if margin > 0 else "PASS",
            "predicted_retail_price": predicted, "auction_price": auction_price,
            "preparation_cost": cost, "predicted_margin": margin,
            "auction_price_must_be_below": predicted - cost,
            "meaning": "Expected margin from the point prediction. Actual profit is unknown until retail sale."}
