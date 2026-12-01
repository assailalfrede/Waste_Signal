"""
WasteSignal - train_model.py

Creates a small DEMONSTRATION dataset, trains a scikit-learn model that
predicts the waste risk of a product, prints its accuracy, and saves the
trained model to model/waste_model.joblib

Run it once with:  python train_model.py
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "waste_model.joblib")

PRODUCT_TYPES = ["Dairy", "Fruits and Vegetables", "Bakery", "Packaged Food", "Other"]
USAGE_RATES = ["High", "Medium", "Low"]
DAILY_USAGE = {"High": 1.0, "Medium": 0.5, "Low": 0.25}
PERISHABLE = {"Dairy", "Fruits and Vegetables", "Bakery"}

FEATURES = ["product_type", "remaining_quantity", "days_until_expiry", "usage_rate"]
TARGET = "waste_risk"


def label_risk(product_type, quantity, days_left, usage_rate):
    """Rule used only to LABEL the demonstration data."""
    days_needed = quantity / DAILY_USAGE[usage_rate]
    if days_left == 0 or days_needed > days_left:
        return "High"
    if days_needed > days_left * 0.7 or (product_type in PERISHABLE and days_left <= 3):
        return "Medium"
    return "Low"


def make_dataset(rows=800, noise=0.05, seed=42):
    """Build a clearly labeled demonstration dataset with a little label noise."""
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(rows):
        product_type = rng.choice(PRODUCT_TYPES)
        usage_rate = rng.choice(USAGE_RATES)
        quantity = int(rng.integers(1, 11))
        days_left = int(rng.integers(0, 31))
        risk = label_risk(product_type, quantity, days_left, usage_rate)
        if rng.random() < noise:
            risk = rng.choice(["Low", "Medium", "High"])
        records.append([product_type, quantity, days_left, usage_rate, risk])
    return pd.DataFrame(records, columns=FEATURES + [TARGET])


def main():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    data = make_dataset()

    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocess = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), ["product_type", "usage_rate"])],
        remainder="passthrough",
    )
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", DecisionTreeClassifier(max_depth=8, random_state=42)),
    ])
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("Rows in dataset:", len(data))
    print("Test accuracy:", round(accuracy, 3))
    print(classification_report(y_test, predictions))

    joblib.dump(model, MODEL_PATH)

    print("Model saved to", MODEL_PATH)


if __name__ == "__main__":
    main()
