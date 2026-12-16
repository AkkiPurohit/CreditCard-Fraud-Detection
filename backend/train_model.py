"""
Train a credit-card fraud detector and save model.pkl for the Flask backend.

How to run (from backend folder):
    .venv\Scripts\activate
    python train_model.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "creditcard.csv")
MODEL_PATH = os.path.join(HERE, "model.pkl")

def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Could not find {CSV_PATH}. Put creditcard.csv in the backend folder.")

    df = pd.read_csv(CSV_PATH)
    df.columns = [str(c).strip() for c in df.columns]

    feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    needed = set(feature_cols + ["Class"])
    missing = sorted(needed - set(df.columns))
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    df["Class"] = pd.to_numeric(df["Class"], errors="coerce")
    df["Class"] = df["Class"].replace([np.inf, -np.inf], np.nan).fillna(0).astype(int)

    X = df[feature_cols]
    y = df["Class"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs"))
    ])

    pipe.fit(X_train, y_train)

    proba_val = pipe.predict_proba(X_val)[:, 1]
    roc = roc_auc_score(y_val, proba_val)
    ap = average_precision_score(y_val, proba_val)
    print(f"Validation ROC-AUC:          {roc:.4f}")
    print(f"Validation Average Precision:{ap:.4f}")

    preds_05 = (proba_val >= 0.5).astype(int)
    print("\nClassification report @0.5 threshold:\n")
    print(classification_report(y_val, preds_05, digits=4))

    joblib.dump(pipe, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
