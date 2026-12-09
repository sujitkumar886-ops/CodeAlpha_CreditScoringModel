"""
Use the trained model to score customers.

Usage:
    python predict.py                      # demo on 5 sample customers
    python predict.py --csv customers.csv  # score your own CSV
                                           # (same columns as the German Credit data)
"""
import argparse

import joblib
import pandas as pd

from Scroing import MODEL_PATH, add_features, load_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="CSV file with customer data")
    args = parser.parse_args()

    bundle = joblib.load(MODEL_PATH)
    model, threshold = bundle["model"], bundle["threshold"]

    if args.csv:
        X = pd.read_csv(args.csv)
    else:
        X, _ = load_data()
        X = X.sample(5, random_state=1)

    X = add_features(X)
    proba = model.predict_proba(X)[:, 1]

    out = pd.DataFrame(
        {
            "creditworthy_probability": proba.round(3),
            "decision": ["APPROVE" if p >= threshold else "REJECT" for p in proba],
        },
        index=X.index,
    )
    print(out)


if __name__ == "__main__":
    main()
