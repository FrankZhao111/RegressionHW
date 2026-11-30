# Used-car regression: analysis and presentation preparation

## Question and data

Can the dealer estimate retail prices well enough to improve auction purchases?
The assignment supplies 240 prior-year retail sales and a separate recent auction of 40 cars. Exact calendar dates and the original collection/generation method are not supplied. Treat them as course-provided case data; do not describe them as independently verified real-world transactions.
Each sales row is one car. Sale_Price is the dollar outcome. The five supplied inputs are Mileage_K (thousands of miles), Age_Years, Horsepower, Accident (yes/no), and Num_Owners.
A seeded random 70/30 split gives 168 training and 72 test sales. All features are complete. No imputation, scaling, test fitting or auction fitting is performed.

## Model selection uses training only

Full five-feature training adjusted R² = 0.869054373. Num_Owners coefficient = $62.924806 per owner and p = 0.865345892.
Four-feature training adjusted R² = 0.869834547. Selected model: reduced. The tiny adjusted-R² increase supports parsimony, not a large performance gain. A high p-value does not establish that owners never matter in other datasets.
Selection rule: Drop Num_Owners only if its full-model training p-value is at least 0.05 and removal does not reduce training adjusted R-squared. Never use test fit or auction profit to choose the model.
v1 inputs: Mileage_K, Age_Years, Horsepower, Accident. Accident is yes=1 and no=0. OLS includes an intercept and uses original measurement units.

## Selected coefficients

All interpretations hold the other included features fixed. These are fitted associations, not causal estimates.

| Term | Coefficient ($) | Standard error | Two-sided p-value | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Intercept | 21762.398033 | 1023.723137 | 7.35315e-49 | [19740.929, 23783.867] |
| Mileage_K | -78.153292 | 13.594546 | 4.31637e-08 | [-104.997, -51.309] |
| Age_Years | -1291.631057 | 176.780859 | 1.15857e-11 | [-1640.707, -942.555] |
| Horsepower | 75.020353 | 4.733197 | 7.78557e-35 | [65.674, 84.367] |
| Accident | -2176.637725 | 509.237516 | 3.25314e-05 | [-3182.191, -1171.085] |

Prediction = 21762.398033120 -78.153292240 × Mileage_K -1291.631057414 × Age_Years +75.020352533 × Horsepower -2176.637724947 × Accident_yes.
Mileage_K changes by one for each 1,000 miles. The age coefficient is per year, horsepower per hp, and the accident coefficient compares yes to no. The intercept describes all-zero inputs, outside the observed car range, so it is primarily part of the fitted equation.
Classical p-values use t = coefficient / SE and n-p residual degrees of freedom, where p includes the intercept. They depend on the specified linear model and usual independent, constant-variance error assumptions. Examine the training residual plot; no causal claim follows from significance.

## Held-out baseline versus v1

Baseline predicts the training mean, $25,851.190476190, for every test or auction car. It does not use the overall 240-car mean or the test mean.

| Metric on 72 unseen sales | Baseline | v1 |
| --- | ---: | ---: |
| R² | -0.013677854 | 0.822679013 |
| RMSE ($) | 6494.153971748 | 2716.143256383 |

R² = 1 - sum((actual-predicted)²) / sum((actual-test_mean)²). Baseline R² can be negative because its prediction is the training mean rather than the test mean. RMSE = sqrt(mean((actual-predicted)²)); it is a typical prediction-error measure in dollars, with extra weight on large errors.
Test RMSE falls by 58.175564%. This is price-prediction fit. Auction profit is evaluated separately.

## Buying rule and auction results

BUY when predicted retail price > auction price + $1,500; otherwise PASS. Exact equality is PASS. The bid ceiling is predicted retail price minus $1,500, and the recorded price must be strictly below it. This implements the assignment's zero expected-margin threshold, not a risk cushion.
Later_Sale_Price is used only after decisions to calculate profit. Actual profit for a selected lot is Later_Sale_Price - Auction_Price - $1,500. Passed lots contribute zero profit. A money-losing purchase has profit strictly below zero; break-even purchases are counted separately.

| Result on the same 40 lots | Baseline | v1 |
| --- | ---: | ---: |
| Cars bought | 14 | 17 |
| Losing purchases | 10 | 6 |
| Break-even purchases | 0 | 0 |
| Total realized profit | $-6,000 | $15,800 |
| Purchase plus preparation outlay | $254,800 | $404,000 |

Profit difference = $15,800 - ($-6,000) = $21,800. This is a realized comparison on one provided auction, not an assumed monthly saving or a guarantee.
The backtest assumes each selected car can be obtained at the recorded bid, the assigned $1,500 covers preparation, retail proceeds match the market-service figure, and there are no additional costs, capital limit or capacity constraint.

## Separate realistic example

The example has 45,000 miles, age 4, 200 hp, no accident, two previous owners, and a $25,500 auction price. It is not added to the training data; there is no observed sale outcome for this hypothetical example.
v1 predicts $28,083.046159, giving expected margin $1,083.046159 and BUY. Baseline predicts $25,851.190476, expected margin $-1,148.809524, and PASS.

## Assignment presentation

The submission is one PDF with a title slide (Frank Zhao and the repository URL) and two business slides. The assignment says the student must write final slide wording. The presentation folder provides numeric reference material, an editable reference deck, and a calculation guide. Rewrite the final interpretation in your own words.
Slide 1 content: source, row counts, period, split, selected model, dropped feature, training adjusted R², test R²/RMSE comparison, and the test predicted-versus-actual chart. Slide 2 content: the buy/pass rule, example, auction purchases/losses/profit, profit improvement and assumptions.

## Reproduce

Run `python run_model.py`. Use `python predict.py --car examples/new_car.json` for a saved-model decision. Run `python -m unittest discover -s tests -v` for meaningful correctness and leakage checks.
