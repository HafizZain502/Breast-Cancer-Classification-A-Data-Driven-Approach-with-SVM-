"""Known-answer checks for evaluate.py (educational benchmark, not a medical tool)."""
import pytest
from sklearn.preprocessing import StandardScaler

import evaluate as ev


@pytest.fixture(scope="module")
def df():
    return ev.load()


def test_schema_and_label_mapping(df):
    assert df.shape == (569, 6)
    # Wisconsin Diagnostic data: 212 malignant (0) and 357 benign (1)
    assert (df.diagnosis == 0).sum() == 212
    assert (df.diagnosis == 1).sum() == 357


def test_split_sizes_and_stratification(df):
    X_tr, X_te, y_tr, y_te = ev.split(df, stratify=True)
    assert len(X_te) == 171 and len(X_tr) == 398
    assert abs((y_te == 0).mean() - (df.diagnosis == 0).mean()) < 0.01
    assert set(X_tr.index).isdisjoint(X_te.index)


def test_scaler_lives_inside_the_search_pipeline():
    search = ev.svm_search()
    first_step = search.estimator.steps[0][1]
    assert isinstance(first_step, StandardScaler)


def test_majority_baseline_and_wilson():
    r = ev.summarise("x", [0, 0, 1, 1], [1, 1, 1, 1])
    assert r["accuracy"] == 0.5 and r["malignant_missed"] == 2
    lo, hi = ev.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)


def test_historical_notebook_figures_replay(df):
    out = ev.historical_replay(df)
    linear, tuned = out["results"]
    # Notebook cell 26 printed 92.98%, cell 43 printed 94.74% on 171 test rows
    assert linear["accuracy"] == pytest.approx(159 / 171)
    assert tuned["accuracy"] == pytest.approx(162 / 171)
    # Classification report: malignant recall 0.89 -> 56 of 63 caught, 7 missed
    assert linear["malignant_missed"] == 7
