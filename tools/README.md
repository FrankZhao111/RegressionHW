# Optional presentation authoring

The core assignment runs with `python run_model.py`; no presentation package is needed to reproduce its numeric results.

The assignment requires student-written final slides. `presentation/Regression_Reference.pptx` and its PDF are editable reference materials, with source in `build_reference.mjs`. The calculation guide comes from `build_guide.py`. Write the final slide interpretation in your own words before submission.

## Calculation guide

```bash
python -m pip install -r tools/requirements-presentation.txt
python tools/build_guide.py
```

## Editable reference deck

The JavaScript builder requires the managed `@oai/artifact-tool` runtime plus presentation finalization helpers. It reads the committed JSON/CSV outputs and creates native editable tables and a scatter chart. Source data in the chart is rounded to currency cents; numeric evaluation uses full precision. These managed authoring dependencies are not required to run the model and are not vendored into this repo.

In that authoring environment, copy the builder into a private build folder, link its `node_modules` to `CODEX_PRIMARY_RUNTIME_NODE_MODULES`, set the documented runtime variables, and pass this repository's absolute path as the script argument. `REGRESSION_PRESENTATION_WORK` selects a separate scratch folder. Increment `REGRESSION_DECK_REVISION` for a new export so prior drafts and validation records remain intact. The final validated PPTX is copied into `presentation/Regression_Reference.pptx`.

Export the resulting PPTX with LibreOffice to create the reference PDF:

```bash
soffice --headless --convert-to pdf --outdir presentation presentation/Regression_Reference.pptx
```

The sources for all slide numbers are `outputs/model.json`, `training_model_comparison.json`, `test_metrics.json`, `test_predictions.csv`, `auction_summary.json` and `example_decision.json`. `run_model.py` reproduces these files. Speaker notes explain the comparisons and assumptions.
