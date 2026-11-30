"""Validate the two distinct datasets and make a reproducible sales-only split."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = ["Mileage_K", "Age_Years", "Horsepower", "Accident", "Num_Owners"]


def validate_features(frame: pd.DataFrame, required=None) -> pd.DataFrame:
    required = FEATURES if required is None else required
    absent = set(required) - set(frame.columns)
    if absent:
        raise ValueError(f"Missing features: {sorted(absent)}")
    clean = frame.copy()
    for col in required:
        if col == "Accident":
            clean[col] = clean[col].astype("string").str.strip().str.lower()
            if not clean[col].isin(["yes", "no"]).all():
                raise ValueError("Accident must be yes or no; unknown is not no.")
            continue
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
        if clean[col].isna().any() or not np.isfinite(clean[col]).all():
            raise ValueError(f"{col} must contain finite observed numbers.")
        lower = 1 if col == "Num_Owners" else 0
        if (clean[col] < lower).any() or (col == "Horsepower" and (clean[col] <= 0).any()):
            raise ValueError(f"Invalid value in {col}.")
        if col == "Num_Owners" and not np.equal(clean[col], np.floor(clean[col])).all():
            raise ValueError("Num_Owners must be a whole number.")
    return clean


def load_sales(path: str | Path) -> pd.DataFrame:
    frame = validate_features(pd.read_csv(path))
    frame = validate_price(frame, "Sale_Price")
    frame.insert(0, "sale_id", np.arange(1, len(frame) + 1))
    return frame


def validate_price(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if name not in frame:
        raise ValueError(f"Missing column: {name}")
    frame[name] = pd.to_numeric(frame[name], errors="coerce")
    if frame[name].isna().any() or not np.isfinite(frame[name]).all() or (frame[name] <= 0).any():
        raise ValueError(f"{name} must contain positive finite dollar amounts.")
    return frame


def load_auctions(path: str | Path) -> pd.DataFrame:
    frame = validate_features(pd.read_csv(path))
    frame = validate_price(validate_price(frame, "Auction_Price"), "Later_Sale_Price")
    if "Lot" not in frame or frame.Lot.isna().any() or not frame.Lot.is_unique:
        raise ValueError("Every auction lot needs a distinct, observed lot number.")
    return frame


def split_sales(frame, seed=42, test_fraction=0.3):
    train, test = train_test_split(frame, test_size=test_fraction, shuffle=True, random_state=seed)
    return train.copy(), test.copy()
