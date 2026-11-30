# Method and reproducibility

1. Validate the two source tables without changing source bytes. Randomly split the 240 sales 70/30 with seed 42. Add only a stable source row ID for traceability.
2. Encode Accident as yes=1 and no=0. Fit an intercept and all five features with ordinary least squares. Keep the continuous variables in their original units. Scaling is unnecessary for the fitted predictions of this unregularized OLS model and raw units make the coefficients interpretable.
3. Compare one simpler model that omits Num_Owners. Use only its full-model training p-value and the two training adjusted R-squared values. Drop it if p is at least .05 and adjusted R-squared does not decrease. This is a modest training-based simplification, not a claim that the feature has no value in other samples. Freeze v1 before evaluating test or auction outcomes.
4. For the 72 held-out sales, compare the training-mean baseline to the selected v1. R-squared uses the held-out outcome mean in its denominator; the baseline prediction remains the training mean. RMSE is the square root of mean squared dollar error.
5. For the independent 40-lot auction table, calculate baseline and v1 retail estimates from training only. BUY strictly when predicted retail exceeds recorded bid plus $1,500. Compute actual profit after decisions, using Later_Sale_Price only for scoring. Count negative profit as a loss and zero as break-even.
6. Report the observed one-auction profit difference without extrapolating to a month or year. The recorded-bid acquisition assumption, fixed preparation cost and absence of additional costs or capital limits are part of the supplied case.

## Inference

OLS solves the full-rank least-squares problem using NumPy's `lstsq`. For inference, a QR decomposition gives the coefficient covariance without directly inverting X'X. With n training observations and p parameters including the intercept, residual variance is SSE/(n-p). Standard errors are square roots of covariance diagonal elements. Classical t statistics are coefficient/SE and two-sided p-values use the Student t distribution with n-p degrees of freedom. Adjusted R-squared is 1-(1-R-squared)*(n-1)/(n-p).

The usual independent, constant-variance error assumptions and the specified linear relationship underlie the reported classical inference. These are conditional associations and p-values do not establish causation. P-values from this training-selected model are not selection-adjusted confirmatory evidence. `tests/test_workflow.py` compares multiple-regression estimates/predictions to scikit-learn and simple-regression standard errors/p-values to SciPy's independent `linregress` implementation.

## Validation and limitations

The test set evaluates prediction, not a subsequent refit. Auction profit does not select features or a safety margin. There is no guarantee of profit on each bought car. One random split and one auction limit generalization. Mileage and age correlate, so read each coefficient as holding the others fixed. The intercept describes a hypothetical zero-input car outside the observed domain. Manufacturer, trim, location and market dates are unavailable. No claim is made that the provided case data represent today's market.
