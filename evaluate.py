"""Leakage-free re-evaluation of the SVM study on Breast_cancer_data.csv.

Educational benchmark only. Nothing here is a diagnostic tool or medical advice.

What this script does
1. Validates the input file (569 rows, five numeric features, binary label).
2. Holds out 30% of rows, stratified by label (random_state=42), before any fitting.
3. Tunes an SVM with scaling *inside* the cross-validated pipeline, using the
   training rows only.
4. Compares it with a majority-class baseline and a scaled logistic regression.
5. Replays the original notebook's steps so the historical 92.98% / 94.74%
   figures can be checked against the current library versions.

Label mapping in the file: 0 = malignant, 1 = benign (212 and 357 rows).
Run:  python evaluate.py          (writes results/metrics.json)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Breast_cancer_data.csv"
FEATURES = ["mean_radius", "mean_texture", "mean_perimeter", "mean_area", "mean_smoothness"]
TARGET = "diagnosis"
LABELS = {0: "malignant", 1: "benign"}
SEED = 42


def load(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = FEATURES + [TARGET]
    if list(df.columns) != expected:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError("Missing values found")
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("diagnosis must be 0/1")
    return df


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def summarise(name: str, y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    n = int(cm.sum())
    correct = int(np.trace(cm))
    lo, hi = wilson(correct, n)
    return {
        "model": name,
        "n_test": n,
        "accuracy": correct / n,
        "accuracy_95ci": [lo, hi],
        # rows = true label, cols = predicted label, order [malignant, benign]
        "confusion_matrix": cm.tolist(),
        "malignant_total": int(cm[0].sum()),
        "malignant_missed": int(cm[0, 1]),
        "benign_total": int(cm[1].sum()),
        "benign_flagged_malignant": int(cm[1, 0]),
        "malignant_recall": cm[0, 0] / cm[0].sum(),
        "benign_recall": cm[1, 1] / cm[1].sum(),
    }


def split(df: pd.DataFrame, stratify: bool = True):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=0.3, random_state=SEED,
                            stratify=y if stratify else None)


GRID = {
    "svc__kernel": ["linear", "rbf"],
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": ["scale", 0.01, 0.1, 1],
}


def svm_search() -> GridSearchCV:
    """Scaler and SVM in one pipeline, so each CV fold scales on its own training part."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return GridSearchCV(make_pipeline(StandardScaler(), SVC()), GRID,
                        cv=cv, scoring="accuracy", n_jobs=1)


def leakage_free(df: pd.DataFrame) -> dict:
    X_tr, X_te, y_tr, y_te = split(df, stratify=True)
    svm = svm_search().fit(X_tr, y_tr)
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    rows = [
        summarise("Majority class (always benign)", y_te, dummy.predict(X_te)),
        summarise("Logistic regression (scaled)", y_te, logit.predict(X_te)),
        summarise("SVM, scaling inside CV search", y_te, svm.predict(X_te)),
    ]
    return {
        "split": "70/30 stratified, random_state=42",
        "n_train": int(len(y_tr)),
        "svm_best_params": svm.best_params_,
        "svm_cv_accuracy": float(svm.best_score_),
        "results": rows,
        "same_split_as_notebook": summarise(
            "SVM pipeline on the notebook's unstratified split", *_on_notebook_split(df)),
        "repeated_nested_cv": repeated_nested_cv(df),
    }


def _on_notebook_split(df: pd.DataFrame):
    X_tr, X_te, y_tr, y_te = split(df, stratify=False)
    return y_te, svm_search().fit(X_tr, y_tr).predict(X_te)


def repeated_nested_cv(df: pd.DataFrame, repeats: int = 5) -> dict:
    """Outer 5-fold x `repeats`, inner grid search: how much does accuracy move with the split?"""
    X, y = df[FEATURES], df[TARGET]
    accs, recalls = [], []
    for r in range(repeats):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
        for tr, te in outer.split(X, y):
            pred = svm_search().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
            accs.append(accuracy_score(y.iloc[te], pred))
            yt = y.iloc[te].to_numpy()
            recalls.append(float(((pred == 0) & (yt == 0)).sum() / (yt == 0).sum()))
    a = np.array(accs)
    return {"outer_folds": len(a), "accuracy_mean": float(a.mean()),
            "accuracy_min": float(a.min()), "accuracy_max": float(a.max()),
            "accuracy_p05": float(np.percentile(a, 5)), "accuracy_p95": float(np.percentile(a, 95)),
            "malignant_recall_mean": float(np.mean(recalls)),
            "fold_accuracies": [float(v) for v in a]}


def historical_replay(df: pd.DataFrame) -> dict:
    """Re-run the notebook's own steps (unstratified 70/30 split, random_state=42)."""
    X_tr, X_te, y_tr, y_te = split(df, stratify=False)
    linear = SVC(kernel="linear", random_state=SEED).fit(X_tr, y_tr)
    scaler = StandardScaler().fit(X_tr)  # notebook scaled before the search
    search = RandomizedSearchCV(
        SVC(),
        {"C": [0.1, 1, 10, 100], "kernel": ["linear", "rbf", "poly", "sigmoid"],
         "gamma": ["scale", "auto", 0.1, 1, 10]},
        n_iter=20, cv=5, random_state=SEED, n_jobs=1,
    ).fit(scaler.transform(X_tr), y_tr)
    tuned = SVC(**search.best_params_).fit(scaler.transform(X_tr), y_tr)
    return {
        "note": "Replays notebook cells 18-43 with the installed library versions.",
        "results": [
            summarise("Historical replay: linear SVM, unscaled", y_te, linear.predict(X_te)),
            summarise("Historical replay: tuned SVM", y_te, tuned.predict(scaler.transform(X_te))),
        ],
        "tuned_params": search.best_params_,
        "notebook_reported": {"linear_svm_accuracy": 0.9298, "tuned_svm_accuracy": 0.9474},
    }


def main() -> dict:
    df = load()
    out = {
        "dataset": {"rows": int(len(df)), "malignant": int((df[TARGET] == 0).sum()),
                    "benign": int((df[TARGET] == 1).sum())},
        "leakage_free": leakage_free(df),
        "historical_replay": historical_replay(df),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    for block in ("leakage_free", "historical_replay"):
        for r in out[block]["results"]:
            print(f"{r['model']:<45} acc={r['accuracy']:.4f}  "
                  f"malignant missed {r['malignant_missed']}/{r['malignant_total']}  "
                  f"benign flagged {r['benign_flagged_malignant']}/{r['benign_total']}")
    lf = out["leakage_free"]
    print("SVM best params:", lf["svm_best_params"])
    r = lf["same_split_as_notebook"]
    print(f"{r['model']}: acc={r['accuracy']:.4f} malignant missed {r['malignant_missed']}/{r['malignant_total']}")
    print("Repeated nested CV:", {k: round(v, 4) for k, v in lf["repeated_nested_cv"].items() if k != "fold_accuracies"})
    return out


if __name__ == "__main__":
    main()
