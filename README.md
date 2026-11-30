# Used-car prices: auction buying with linear regression

Frank Zhao's regression assignment. Predict a car's retail sale price, then buy at auction only when the prediction exceeds the recorded bid plus the assignment's $1,500 preparation cost.

## Run it

Python 3.12 is the tested environment. From this repository:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell with `.venv\Scripts\Activate.ps1`, on Git Bash with `source .venv/Scripts/activate`, or on macOS/Linux with `source .venv/bin/activate`. Then:

```bash
python -m pip install -r requirements.txt
python run_model.py
python -m unittest discover -s tests -v
python predict.py --car examples/new_car.json
```

`run_model.py` runs the entire assignment and regenerates the numeric outputs, charts and detailed analysis. No API keys, database or app deployment is needed. The model uses NumPy/SciPy for OLS coefficients and classical inference, with independent reference checks against scikit-learn and SciPy.

## What was fitted

- Course-provided data: 240 cars sold in the last year, one row per car. Exact dates and original data collection/generation method were not supplied.
- Seed-42 random 70/30 split: **168 training, 72 test**. The separate **40 auction lots never enter training or feature selection**.
- Outcome: `Sale_Price`, dollars. Selected v1 inputs: `Mileage_K`, `Age_Years`, `Horsepower`, and `Accident` (yes=1, no=0), with an intercept. Original units; no scaling or imputation.
- The full model also includes `Num_Owners`. Its training p-value is 0.865346. Dropping it raises training adjusted R² from 0.869054 to **0.869835**, so v1 uses four inputs. The small increase supports the simpler model. Selection uses training data only.
- The baseline always predicts the **training** mean, **$25,851.190476**.

## Results

| On 72 held-out retail sales | Baseline | v1 |
| --- | ---: | ---: |
| R² | -0.013678 | 0.822679 |
| Typical error, RMSE | $6,494.15 | $2,716.14 |

| On the separate 40 auction lots | Baseline | v1 |
| --- | ---: | ---: |
| Cars bought | 14 | 17 |
| Money-losing purchases | 10 | 6 |
| Total realized profit | -$6,000 | $15,800 |
| Purchase plus preparation outlay | $254,800 | $404,000 |

**Profit improvement: $21,800 on this auction.** The model still buys six cars that lose money. The comparison assumes acquisition at recorded bids, $1,500 preparation per selected car, the provided later sale proceeds, and no additional cost, capital constraint or capacity limit. It uses different purchase outlays and is not a comparison under equal capital budgets. Do not extrapolate this one-auction result into guaranteed recurring profit.

## Decision function

`regression/decision.py:decide(car, auction_price, model, rule="v1")` returns BUY/PASS, predicted retail price, expected margin and the strict bid ceiling. Equality is PASS. It never reads a later sale outcome.

The separate example in `examples/new_car.json` has 45,000 miles, age 4, 200 hp, no accident and a $25,500 bid. Baseline: **PASS**. v1 predicts **$28,083.05**, an expected margin of **$1,083.05**, and returns **BUY**. This example has no observed retail outcome, so its predicted margin is not reported as realized profit.

## Files to read

- [Detailed analysis and number explanations](outputs/analysis.md)
- [Selected coefficient table, standard errors and p-values](outputs/coefficients.csv)
- [Training comparison of full and reduced models](outputs/training_model_comparison.json)
- [Test metrics](outputs/test_metrics.json) and [each test prediction](outputs/test_predictions.csv)
- [Every auction decision and profit](outputs/auction_decisions.csv), with [summary](outputs/auction_summary.json)
- [Saved model](outputs/model.json) and [example output](outputs/example_decision.json)
- [Predicted versus actual chart](outputs/figures/test_predicted_vs_actual.png)
- [Data dictionary](docs/data_dictionary.md), [method and assumptions](docs/method.md), and [original assignment](docs/assignment.md)

## Presentation

The assignment requires **one PDF: title slide plus two business slides**, and explicitly says the student must write the final slides. The `presentation/` folder contains an editable three-slide reference deck, its PDF export and a calculation guide. Use these to understand the numbers and write your own final wording.

- [Reference PDF](presentation/Regression_Reference.pdf)
- [Editable reference PPTX](presentation/Regression_Reference.pptx)
- [Presenter calculation guide](presentation/Presenter_Guide.pdf)

The code reproduces every numeric item on those slides. Slide authoring source is in `tools/`; rebuilding presentations is optional and separate from running the model. The PDF guide requires the optional `tools/requirements-presentation.txt`. The editable PPTX builder requires the managed `@oai/artifact-tool` authoring runtime and finalization helpers documented in `tools/README.md`.
