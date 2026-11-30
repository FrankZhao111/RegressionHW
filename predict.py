"""Use the saved model without refitting: python predict.py --car examples/new_car.json."""
import argparse
import json
from pathlib import Path
from regression.decision import decide

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--car", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "outputs/model.json")
    parser.add_argument("--auction-price", type=float, help="Override the car file's Auction_Price")
    args = parser.parse_args()
    car = json.loads(args.car.read_text())
    price = args.auction_price if args.auction_price is not None else car["Auction_Price"]
    model = json.loads(args.model.read_text())
    result = {rule: decide(car, price, model, rule) for rule in ["baseline", "v1"]}
    print(json.dumps(result, indent=2))
