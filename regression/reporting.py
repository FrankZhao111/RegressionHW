"""Save charts and an explanation whose numbers come directly from the fit."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_figures(output, test, train, model, fit, business):
    folder = Path(output) / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    lower = min(test.Sale_Price.min(), test.v1_prediction.min(), test.baseline_prediction.min()) - 1500
    upper = max(test.Sale_Price.max(), test.v1_prediction.max(), test.baseline_prediction.max()) + 1500
    fig, ax = plt.subplots(figsize=(7.5, 5.4), layout="constrained")
    ax.scatter(test.Sale_Price, test.baseline_prediction, s=28, alpha=.65, color="#88939f", label="Baseline")
    ax.scatter(test.Sale_Price, test.v1_prediction, s=30, alpha=.8, color="#245a7a", label="v1")
    ax.plot([lower, upper], [lower, upper], color="#333333", linestyle="--", label="Perfect prediction")
    ax.set(xlim=(lower, upper), ylim=(lower, upper), xlabel="Actual retail sale price ($)", ylabel="Predicted retail sale price ($)", title=f"Held-out price predictions: {len(test)} test cars")
    ax.legend(frameon=False)
    for ext in ["png", "pdf", "svg"]: fig.savefig(folder / f"test_predicted_vs_actual.{ext}", dpi=180)
    plt.close(fig)
    from .model import predict
    fitted = predict(train, model)
    residual = train.Sale_Price.to_numpy() - fitted
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    ax.scatter(fitted, residual, s=25, alpha=.7, color="#245a7a")
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set(xlabel="Training fitted sale price ($)", ylabel="Actual minus fitted ($)", title="Training residual check")
    fig.savefig(folder / "training_residuals.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    names = ["Baseline", "v1"]
    values = [business[r]["total_profit_dollars"] for r in ["baseline", "v1"]]
    bars = ax.bar(names, values, color=["#88939f", "#245a7a"], width=.55)
    ax.axhline(0, color="#333333", linewidth=.8)
    ax.bar_label(bars, labels=[f"${v:,.0f}" for v in values], padding=5)
    ax.set(ylabel="Realized profit ($)", title="Same 40 auction lots, different buying rules")
    ax.margins(y=.2)
    fig.savefig(folder / "auction_profit_comparison.png", dpi=180); plt.close(fig)


def write_analysis(output, model, comparison, fit, business, example):
    p = Path(output)
    full, reduced = comparison["full"], comparison["reduced"]
    b, v = fit["baseline"], fit["v1"]
    auction_b, auction_v = business["baseline"], business["v1"]
    lines = ["# Used-car regression: analysis and presentation preparation", "",
             "## Question and data", "",
             "Can the dealer estimate retail prices well enough to improve auction purchases?",
             "The assignment supplies 240 prior-year retail sales and a separate recent auction of 40 cars. Exact calendar dates and the original collection/generation method are not supplied. Treat them as course-provided case data; do not describe them as independently verified real-world transactions.",
             "Each sales row is one car. Sale_Price is the dollar outcome. The five supplied inputs are Mileage_K (thousands of miles), Age_Years, Horsepower, Accident (yes/no), and Num_Owners.",
             "A seeded random 70/30 split gives 168 training and 72 test sales. All features are complete. No imputation, scaling, test fitting or auction fitting is performed.", "",
             "## Model selection uses training only", "",
             f"Full five-feature training adjusted R² = {full['training_adjusted_r_squared']:.9f}. Num_Owners coefficient = ${full['coefficients']['Num_Owners']:.6f} per owner and p = {comparison['optional_feature_full_model_p_value']:.9f}.",
             f"Four-feature training adjusted R² = {reduced['training_adjusted_r_squared']:.9f}. Selected model: {comparison['selected']}. The tiny adjusted-R² increase supports parsimony, not a large performance gain. A high p-value does not establish that owners never matter in other datasets.",
             f"Selection rule: {comparison['rule']}",
             f"v1 inputs: {', '.join(model['features'])}. Accident is yes=1 and no=0. OLS includes an intercept and uses original measurement units.", "",
             "## Selected coefficients", "", "All interpretations hold the other included features fixed. These are fitted associations, not causal estimates.", "",
             "| Term | Coefficient ($) | Standard error | Two-sided p-value | 95% interval |",
             "| --- | ---: | ---: | ---: | --- |"]
    for row in model["coefficient_table"]:
        lines.append(f"| {row['term']} | {row['coefficient']:.6f} | {row['standard_error']:.6f} | {row['p_value']:.6g} | [{row['ci_95_low']:.3f}, {row['ci_95_high']:.3f}] |")
    c = model["coefficients"]
    lines += ["", f"Prediction = {c['Intercept']:.9f} {c['Mileage_K']:+.9f} × Mileage_K {c['Age_Years']:+.9f} × Age_Years {c['Horsepower']:+.9f} × Horsepower {c['Accident']:+.9f} × Accident_yes.",
              "Mileage_K changes by one for each 1,000 miles. The age coefficient is per year, horsepower per hp, and the accident coefficient compares yes to no. The intercept describes all-zero inputs, outside the observed car range, so it is primarily part of the fitted equation.",
              "Classical p-values use t = coefficient / SE and n-p residual degrees of freedom, where p includes the intercept. They depend on the specified linear model and usual independent, constant-variance error assumptions. Examine the training residual plot; no causal claim follows from significance.", "",
              "## Held-out baseline versus v1", "",
              f"Baseline predicts the training mean, ${model['training_mean_sale_price']:,.9f}, for every test or auction car. It does not use the overall 240-car mean or the test mean.", "",
              "| Metric on 72 unseen sales | Baseline | v1 |", "| --- | ---: | ---: |",
              f"| R² | {b['r_squared']:.9f} | {v['r_squared']:.9f} |",
              f"| RMSE ($) | {b['rmse_dollars']:.9f} | {v['rmse_dollars']:.9f} |", "",
              "R² = 1 - sum((actual-predicted)²) / sum((actual-test_mean)²). Baseline R² can be negative because its prediction is the training mean rather than the test mean. RMSE = sqrt(mean((actual-predicted)²)); it is a typical prediction-error measure in dollars, with extra weight on large errors.",
              f"Test RMSE falls by {fit['rmse_reduction_pct']:.6f}%. This is price-prediction fit. Auction profit is evaluated separately.", "",
              "## Buying rule and auction results", "",
              "BUY when predicted retail price > auction price + $1,500; otherwise PASS. Exact equality is PASS. The bid ceiling is predicted retail price minus $1,500, and the recorded price must be strictly below it. This implements the assignment's zero expected-margin threshold, not a risk cushion.",
              "Later_Sale_Price is used only after decisions to calculate profit. Actual profit for a selected lot is Later_Sale_Price - Auction_Price - $1,500. Passed lots contribute zero profit. A money-losing purchase has profit strictly below zero; break-even purchases are counted separately.", "",
              "| Result on the same 40 lots | Baseline | v1 |", "| --- | ---: | ---: |",
              f"| Cars bought | {auction_b['cars_bought']} | {auction_v['cars_bought']} |",
              f"| Losing purchases | {auction_b['money_losing_cars_bought']} | {auction_v['money_losing_cars_bought']} |",
              f"| Break-even purchases | {auction_b['break_even_cars_bought']} | {auction_v['break_even_cars_bought']} |",
              f"| Total realized profit | ${auction_b['total_profit_dollars']:,.0f} | ${auction_v['total_profit_dollars']:,.0f} |",
              f"| Purchase plus preparation outlay | ${auction_b['purchase_and_preparation_outlay_dollars']:,.0f} | ${auction_v['purchase_and_preparation_outlay_dollars']:,.0f} |", "",
              f"Profit difference = ${auction_v['total_profit_dollars']:,.0f} - (${auction_b['total_profit_dollars']:,.0f}) = ${business['profit_improvement_dollars']:,.0f}. This is a realized comparison on one provided auction, not an assumed monthly saving or a guarantee.",
              "The backtest assumes each selected car can be obtained at the recorded bid, the assigned $1,500 covers preparation, retail proceeds match the market-service figure, and there are no additional costs, capital limit or capacity constraint.", "",
              "## Separate realistic example", "",
              "The example has 45,000 miles, age 4, 200 hp, no accident, two previous owners, and a $25,500 auction price. It is not added to the training data; there is no observed sale outcome for this hypothetical example.",
              f"v1 predicts ${example['v1']['predicted_retail_price']:,.6f}, giving expected margin ${example['v1']['predicted_margin']:,.6f} and {example['v1']['decision']}. Baseline predicts ${example['baseline']['predicted_retail_price']:,.6f}, expected margin ${example['baseline']['predicted_margin']:,.6f}, and {example['baseline']['decision']}.", "",
              "## Assignment presentation", "",
              "The submission is one PDF with a title slide (Frank Zhao and the repository URL) and two business slides. The assignment says the student must write final slide wording. The presentation folder provides numeric reference material, an editable reference deck, and a calculation guide. Rewrite the final interpretation in your own words.",
              "Slide 1 content: source, row counts, period, split, selected model, dropped feature, training adjusted R², test R²/RMSE comparison, and the test predicted-versus-actual chart. Slide 2 content: the buy/pass rule, example, auction purchases/losses/profit, profit improvement and assumptions.", "",
              "## Reproduce", "", "Run `python run_model.py`. Use `python predict.py --car examples/new_car.json` for a saved-model decision. Run `python -m unittest discover -s tests -v` for meaningful correctness and leakage checks.", ""]
    (p / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
