"""Reproduce the regression assignment: python run_model.py."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn

from regression.data import load_sales, load_auctions, split_sales
from regression.model import fit_and_select
from regression.decision import decide
from regression.evaluation import evaluate_test, evaluate_auction
from regression.reporting import save_figures, write_analysis

ROOT = Path(__file__).resolve().parent


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(config_path=ROOT / "config.json", output_override=None, charts=True):
    config = json.loads(Path(config_path).read_text())
    output = Path(output_override) if output_override is not None else ROOT / config["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    sales = load_sales(ROOT / config["sales_file"])
    train, test = split_sales(sales, config["random_seed"], config["test_fraction"])
    split = sales.copy()
    split["split"] = np.where(split.sale_id.isin(train.sale_id), "train", "test")
    split.to_csv(output / "sales_split.csv", index=False)
    print(f"[1] Sales: {len(sales)}; train: {len(train)}; test: {len(test)}. Seed {config['random_seed']}.")

    # Freeze the selection and model before evaluating any test/auction outcome.
    model, comparison = fit_and_select(train, config)
    write_json(output / "model.json", model)
    write_json(output / "training_model_comparison.json", comparison)
    pd.DataFrame(model["coefficient_table"]).to_csv(output / "coefficients.csv", index=False)
    pd.DataFrame(comparison["full"]["coefficient_table"]).to_csv(output / "full_model_coefficients.csv", index=False)
    print(f"[2] Selected {comparison['selected']} model; dropped: {model['dropped_features']}; training adjusted R2: {model['training_adjusted_r_squared']:.6f}.")
    print(pd.DataFrame(model["coefficient_table"])[["term", "coefficient", "p_value"]].to_string(index=False))

    test_detail, fit = evaluate_test(test, model)
    test_detail.sort_values("sale_id").to_csv(output / "test_predictions.csv", index=False)
    write_json(output / "test_metrics.json", fit)
    print("[3] Test comparison:")
    for rule in ["baseline", "v1"]:
        print(f"    {rule}: R2={fit[rule]['r_squared']:.6f}; RMSE=${fit[rule]['rmse_dollars']:,.2f}")

    auction = load_auctions(ROOT / config["auction_file"])
    auction_detail, business = evaluate_auction(auction, model)
    auction_detail.to_csv(output / "auction_decisions.csv", index=False)
    write_json(output / "auction_summary.json", business)
    print(f"[4] Auction comparison on {len(auction)} lots:")
    for rule in ["baseline", "v1"]:
        v = business[rule]
        print(f"    {rule}: buy {v['cars_bought']}; losing purchases {v['money_losing_cars_bought']}; total profit ${v['total_profit_dollars']:,.0f}")
    print(f"    Profit improvement: ${business['profit_improvement_dollars']:,.0f}")

    car = json.loads((ROOT / config["example_file"]).read_text())
    example = {"input": car, **{rule: decide(car, car["Auction_Price"], model, rule) for rule in ["baseline", "v1"]}}
    write_json(output / "example_decision.json", example)
    print(f"[5] Separate example: baseline {example['baseline']['decision']}; v1 {example['v1']['decision']}.")
    audit = {"sales_rows": len(sales), "auction_rows": len(auction), "train_rows": len(train), "test_rows": len(test),
             "missing_source_values": 0, "imputed_values": 0,
             "sales_duplicate_rows": int(pd.read_csv(ROOT/config['sales_file']).duplicated().sum()),
             "auction_duplicate_rows": int(pd.read_csv(ROOT/config['auction_file']).duplicated().sum()),
             "train_test_ids_disjoint": not bool(set(train.sale_id) & set(test.sale_id)),
             "sales_period": "The last year, as described by the supplied assignment; exact dates not provided",
             "auction_period": "One recent auction, as described by the supplied assignment; exact date not provided",
             "provenance": "Course-provided CSVs. Original collection or synthetic-generation method not supplied."}
    write_json(output / "data_audit.json", audit)
    write_json(output / "run_manifest.json", {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
              "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "config": config,
              "sha256": {name: hashlib.sha256((ROOT / config[name]).read_bytes()).hexdigest() for name in ["sales_file", "auction_file"]},
              "notes": "No timestamp: identical inputs/config reproduce identical numeric files. Auction outcomes and test fit never select features."})
    write_analysis(output, model, comparison, fit, business, example)
    if charts:
        save_figures(output, test_detail, train, model, fit, business)
    print(f"[6] Outputs saved to {output}")
    return {"model": model, "comparison": comparison, "fit": fit, "business": business, "example": example}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Optional destination for a fresh reproduction")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()
    run(output_override=args.output_dir, charts=not args.no_charts)
