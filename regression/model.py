"""Multiple linear OLS with classical t inference, using NumPy and SciPy.

No test observations or auction information enter this module's fitting function.
"""
import numpy as np
import pandas as pd
from scipy.stats import t

from .data import FEATURES, validate_features


def design_matrix(frame, features):
    clean = validate_features(frame, features)
    values = []
    for col in features:
        values.append(clean[col].eq("yes").astype(float).to_numpy() if col == "Accident" else clean[col].to_numpy(dtype=float))
    return np.column_stack([np.ones(len(clean)), *values])


def fit_ols(train, features):
    x = design_matrix(train, features)
    y = train.Sale_Price.to_numpy(dtype=float)
    n, p = x.shape
    if n <= p or np.linalg.matrix_rank(x) != p:
        raise ValueError("OLS inference requires more rows than parameters and a full-rank design.")
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    sse = float(residual @ residual)
    sst = float((y - y.mean()) @ (y - y.mean()))
    if sst <= 0:
        raise ValueError("Sale_Price must vary in the training data.")
    r2 = 1 - sse / sst
    df = n - p
    # QR avoids forming and inverting X'X for the covariance calculation.
    _, r = np.linalg.qr(x, mode="reduced")
    inv_r = np.linalg.solve(r, np.eye(p))
    se = np.sqrt(np.diag(inv_r @ inv_r.T) * sse / df)
    stats = beta / se
    p_values = 2 * t.sf(abs(stats), df)
    critical = t.ppf(0.975, df)
    rows = []
    for name, b, error, statistic, probability in zip(["Intercept"] + features, beta, se, stats, p_values):
        rows.append({"term": name, "coefficient": float(b), "standard_error": float(error),
                     "t_statistic": float(statistic), "p_value": float(probability),
                     "ci_95_low": float(b - critical * error), "ci_95_high": float(b + critical * error)})
    return {"family": "Multiple linear ordinary least squares", "features": list(features),
            "coefficients": {row["term"]: row["coefficient"] for row in rows},
            "coefficient_table": rows, "training_rows": n, "parameter_count_including_intercept": p,
            "residual_degrees_of_freedom": df, "training_sse": sse, "training_r_squared": r2,
            "training_adjusted_r_squared": 1 - (1 - r2) * (n - 1) / df,
            "training_mean_sale_price": float(y.mean()),
            "encoding": "Accident: yes=1, no=0. Continuous fields stay in original units; no scaling or imputation.",
            "inference": "Classical two-sided OLS t p-values and 95% intervals, conditional on the specified linear model and usual independent, constant-variance error assumptions. Coefficients are associations, not causal effects."}


def fit_and_select(train, config):
    full = fit_ols(train, FEATURES)
    optional = config["optional_feature"]
    reduced = fit_ols(train, [col for col in FEATURES if col != optional])
    optional_p = next(row["p_value"] for row in full["coefficient_table"] if row["term"] == optional)
    drop = optional_p >= config["drop_p_value_threshold"] and reduced["training_adjusted_r_squared"] >= full["training_adjusted_r_squared"]
    selected = reduced if drop else full
    comparison = {"selection_basis": "Training p-value and adjusted R-squared only",
                  "rule": config["selection_rule"], "selected": "reduced" if drop else "full",
                  "dropped_features": [optional] if drop else [], "optional_feature_full_model_p_value": optional_p,
                  "full": full, "reduced": reduced}
    selected = dict(selected, model_name="v1", dropped_features=comparison["dropped_features"],
                    preparation_cost=config["preparation_cost"])
    return selected, comparison


def predict(frame: pd.DataFrame, model: dict) -> np.ndarray:
    x = design_matrix(frame, model["features"])
    beta = np.array([model["coefficients"][name] for name in ["Intercept"] + model["features"]])
    return x @ beta
