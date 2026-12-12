"""
Heart Disease Prediction - model training script
================================================
Run:  python python_src/train_models.py

What this script does
1. Loads dataset/heart_disease.csv
2. Cleans the data (removes duplicate rows, treats 0 cholesterol / 0 BP as missing)
3. Splits into train / test BEFORE doing anything else (so there is no data leakage)
4. Compares 6 models using 5-fold cross validation
5. Trains the final Stacking model, tests it, and saves it with joblib
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              ExtraTreesClassifier, StackingClassifier)
from sklearn.neural_network import MLPClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "dataset", "heart_disease.csv")
SAVE_DIR = os.path.join(BASE_DIR, "saved_models")

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs",
            "restecg", "thalach", "exang", "oldpeak", "slope"]


# ---------------------------------------------------------------- 1. load + clean
def load_clean_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # some versions of the csv use long column names
    rename_map = {
        "chest_pain_type": "cp", "resting_bp_s": "trestbps",
        "cholesterol": "chol", "fasting_blood_sugar": "fbs",
        "resting_ecg": "restecg", "max_heart_rate": "thalach",
        "exercise_angina": "exang", "st_slope": "slope",
    }
    df = df.rename(columns=rename_map)
    print(f"Rows in csv file          : {len(df)}")

    # IMPORTANT FIX: the csv has many repeated rows. If the same patient is in both
    # the train set and the test set, the model just "remembers" it and the score
    # becomes fake (precision = 1.0, roc_auc = 1.0). So we remove duplicates first.
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Rows after removing dups  : {len(df)}")

    # cholesterol = 0 and blood pressure = 0 are not possible -> they are missing values
    df["chol"] = df["chol"].replace(0, np.nan)
    df["trestbps"] = df["trestbps"].replace(0, np.nan)
    print(f"Missing cholesterol       : {df['chol'].isna().sum()}")
    print(f"Missing resting BP        : {df['trestbps'].isna().sum()}")
    return df


# ---------------------------------------------------------------- 2. models
def make_pipeline(model):
    # imputer + scaler are fitted ONLY on the training data inside the pipeline
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def get_models():
    stacking = StackingClassifier(
        estimators=[
            ("gb", GradientBoostingClassifier(random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)),
            ("et", ExtraTreesClassifier(n_estimators=200, max_depth=6, random_state=42)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5,
    )
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Stacking (final model)": stacking,
    }


# ---------------------------------------------------------------- 3. main
def main():
    df = load_clean_data()
    X = df[FEATURES]
    y = df["target"].astype(int)

    # split first, then everything else
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\nTrain rows: {len(X_train)} | Test rows: {len(X_test)}")

    # leakage check (should print 0)
    train_keys = set(map(tuple, X_train.fillna(-1).values))
    same = sum(tuple(r) in train_keys for r in X_test.fillna(-1).values)
    print(f"Test rows that also exist in train set: {same}  (must be 0)")

    # ---- 5-fold cross validation on the whole clean data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_results = []

    print("\n5-fold cross-validation (mean of 5 folds)")
    print("-" * 86)
    print(f"{'Model':<24}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}{'ROC-AUC':>10}")
    print("-" * 86)
    for name, model in get_models().items():
        s = cross_validate(make_pipeline(model), X, y, cv=cv, scoring=scoring)
        row = {"model": name}
        for m in scoring:
            row[m] = round(float(s["test_" + m].mean()), 4)
        cv_results.append(row)
        print(f"{name:<24}{row['accuracy']:>10.3f}{row['precision']:>11.3f}"
              f"{row['recall']:>9.3f}{row['f1']:>8.3f}{row['roc_auc']:>10.3f}")
    print("-" * 86)

    # ---- final model: train on train split, test on unseen test split
    final_name = "Stacking (final model)"
    final_model = make_pipeline(get_models()[final_name])
    final_model.fit(X_train, y_train)
    pred = final_model.predict(X_test)
    proba = final_model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    test_scores = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }
    print(f"\nFinal model on the unseen test set ({len(y_test)} patients):")
    for k, v in test_scores.items():
        print(f"  {k:<10}: {v}")
    print(f"  confusion matrix -> TN={tn} FP={fp} FN={fn} TP={tp}")

    # ---- save model + metrics (the website reads metrics.json)
    os.makedirs(SAVE_DIR, exist_ok=True)
    joblib.dump(final_model, os.path.join(SAVE_DIR, "heart_model.joblib"))
    metrics = {
        "rows_original_csv": int(len(pd.read_csv(DATA_PATH))),
        "rows_after_cleaning": int(len(df)),
        "cross_validation": cv_results,
        "final_model": final_name,
        "test_scores": test_scores,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    with open(os.path.join(SAVE_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved: saved_models/heart_model.joblib and saved_models/metrics.json")


if __name__ == "__main__":
    main()
