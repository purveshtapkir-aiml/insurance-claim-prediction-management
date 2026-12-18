"""Train the Claimwise vehicle claim-occurrence model.

Usage:
  python train_model.py "D:\\ML Project (insurance detection)\\Insurance claims data.csv"

This model predicts claim_status=1 (claim made), not claim approval. Positive
oversampling is limited to training partitions; validation/test remain natural.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "claim_status"
# Customer-friendly subset shown on the web form. No claim outcome or ID is used.
FEATURES = [
    "subscription_length", "vehicle_age", "customer_age", "region_code",
    "segment", "model", "fuel_type", "ncap_rating",
]


def oversample(X, y):
    training = X.reset_index(drop=True).copy()
    training[TARGET] = np.asarray(y)
    negative = training[training[TARGET] == 0]
    positive = training[training[TARGET] == 1]
    if negative.empty or positive.empty:
        raise ValueError("Both claim_status classes must appear in the training set.")
    positive = positive.sample(n=len(negative), replace=True, random_state=SEED)
    balanced = pd.concat([negative, positive], ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return balanced.drop(columns=TARGET), balanced[TARGET].astype(int)


def build_pipeline(X, classifier):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    prep = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([("preprocessor", prep), ("classifier", classifier)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Path to the vehicle insurance CSV")
    parser.add_argument("--output", default=".", help="Output folder for artifacts")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv_path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("claim_status must contain only 0 and 1 values.")

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=.40, random_state=SEED, stratify=y
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=.50, random_state=SEED, stratify=y_temp
    )
    X_train_bal, y_train_bal = oversample(X_train, y_train)

    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=180, max_depth=18, min_samples_leaf=5,
            n_jobs=-1, random_state=SEED,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=180, max_depth=18, min_samples_leaf=5,
            n_jobs=-1, random_state=SEED,
        ),
        "Logistic Regression": LogisticRegression(max_iter=2000),
    }
    fitted, rows = {}, []
    for name, classifier in candidates.items():
        model = build_pipeline(X_train, classifier)
        model.fit(X_train_bal, y_train_bal)
        probability = model.predict_proba(X_valid)[:, 1]
        row = {
            "model": name,
            "validation_roc_auc": roc_auc_score(y_valid, probability),
            "validation_average_precision": average_precision_score(y_valid, probability),
        }
        for threshold in (.10, .20, .30, .40, .50):
            pred = (probability >= threshold).astype(int)
            row[f"precision_at_{threshold:.2f}"] = precision_score(y_valid, pred, zero_division=0)
            row[f"recall_at_{threshold:.2f}"] = recall_score(y_valid, pred, zero_division=0)
            row[f"f1_at_{threshold:.2f}"] = f1_score(y_valid, pred, zero_division=0)
        rows.append(row)
        fitted[name] = model

    report = pd.DataFrame(rows).sort_values("validation_average_precision", ascending=False)
    report.to_csv(out / "model_validation_results.csv", index=False)
    print(f"Rows: {len(df):,}; claims (1): {(y == 1).sum():,} ({y.mean():.1%})")
    print("Validation model/threshold comparison (test data remains untouched):")
    print(report.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    winner = report.iloc[0]["model"]
    X_fit = pd.concat([X_train, X_valid], ignore_index=True)
    y_fit = pd.concat([y_train, y_valid], ignore_index=True)
    X_fit_bal, y_fit_bal = oversample(X_fit, y_fit)
    final_model = build_pipeline(X, candidates[winner])
    final_model.fit(X_fit_bal, y_fit_bal)
    test_probability = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_probability >= .50).astype(int)
    print(f"\nSelected by validation average precision: {winner}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, test_probability):.3f}")
    print(f"Test average precision: {average_precision_score(y_test, test_probability):.3f}")
    print(f"Test class-1 precision/recall at .50: {precision_score(y_test, test_pred, zero_division=0):.3f} / {recall_score(y_test, test_pred, zero_division=0):.3f}")
    print(f"Test confusion matrix [[TN, FP], [FN, TP]]: {confusion_matrix(y_test, test_pred).tolist()}")

    joblib.dump(final_model, out / "claim_model.joblib")
    categories = {
        "region_code": sorted(df["region_code"].dropna().astype(str).unique().tolist()),
        "segment": sorted(df["segment"].dropna().astype(str).unique().tolist()),
        "model": sorted(df["model"].dropna().astype(str).unique().tolist()),
        "fuel_type": sorted(df["fuel_type"].dropna().astype(str).unique().tolist()),
        "ncap_rating": sorted(int(value) for value in df["ncap_rating"].dropna().unique()),
        "features": FEATURES,
    }
    (out / "model_metadata.json").write_text(json.dumps(categories, indent=2), encoding="utf-8")
    print(f"Saved model artifacts to {out.resolve()}")
    print("Thresholds are not selected automatically; choose using the validation report and project goal.")


if __name__ == "__main__":
    main()
