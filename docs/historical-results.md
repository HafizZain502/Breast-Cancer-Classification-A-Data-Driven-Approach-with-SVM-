# Historical results (original notebook, October 2023)

These figures come from the stored outputs of
[`Breast Cancer Diagnosis using Support Vector Machines..ipynb`](../Breast%20Cancer%20Diagnosis%20using%20Support%20Vector%20Machines..ipynb).
The notebook and the PDF export [`BREAST CANCER znML.pdf`](../BREAST%20CANCER%20znML.pdf) are kept unchanged as historical artifacts.

| Step (notebook cell) | Setup | Reported result |
|---|---|---|
| Linear SVM (cell 26) | 70/30 split, `random_state=42`, unscaled features | Accuracy 92.98% on 171 test rows |
| Tuned SVM (cell 43) | StandardScaler fitted on the training rows, then `RandomizedSearchCV` (20 draws, 5-fold) | Accuracy 94.74% on 171 test rows |

Status in December 2026: both numbers **replay exactly** with `python evaluate.py`
(section `historical_replay` of `results/metrics.json`, checked by `tests/test_evaluate.py`).

Two corrections to the notebook's prose:

- Cell 32 lists 5 false negatives. The stored classification report (malignant recall 0.89 on 63 malignant rows) means 7 malignant tumours were predicted benign and 5 benign tumours were flagged malignant. The replay confirms 7 and 5.
- The 94.74% comes from one split. Across 25 outer folds of a repeated nested cross-validation, accuracy ranged from 88.5% to 97.4% (mean 93.0%), so the gain from tuning is within split-to-split noise.

The notebook scaled the training rows once before the randomized search, so each inner fold saw scaling statistics from its own validation part. The effect is small here, but `evaluate.py` keeps the scaler inside the search pipeline.
