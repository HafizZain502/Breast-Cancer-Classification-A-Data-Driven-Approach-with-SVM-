# Evaluating SVM Classification on a Public Benchmark

How much of a support vector machine's reported accuracy holds up when the test rows stay out of every fitting step, and how many malignant tumours does it still miss? This repository answers that for a five-feature extract of a well-known public tumour-measurement dataset. It started as a coursework notebook in October 2023 and was re-evaluated with a scripted, leakage-free pipeline in December 2026.

**Educational benchmark only.** This is not a diagnostic tool and gives no medical advice. The data are cell-nucleus measurements from digitised images, not patient records you could act on.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy-by-fold-dark.svg">
  <img alt="Dot plot of 25 held-out fold accuracies for a tuned SVM, ranging from 88.5% to 97.4% with a mean of 93.0%. The notebook's single-split result of 94.74% falls inside that range." src="assets/accuracy-by-fold-light.svg" width="720">
</picture>

| What was measured | Result |
|---|---|
| Accuracy across 25 held-out folds (5 x 5 nested CV) | mean 93.0%, range 88.5% to 97.4% |
| Share of malignant tumours caught, same folds | 87.6% on average |
| Always-benign baseline on the 30% hold-out | 62.6% |
| Notebook's tuned SVM, replayed exactly | 94.74% (162 of 171) |

## Result on a held-out set

`evaluate.py` holds out 30% of the rows (171), stratified by label, before anything is fitted. Scaling and the SVM sit in one pipeline inside a 5-fold grid search on the remaining 398 rows. Counts are from that single hold-out set (64 malignant, 107 benign).

| Model | Accuracy (95% interval) | Malignant missed | Benign flagged as malignant |
|---|---|---|---|
| Always predict benign | 62.6% (55.1–69.5) | 64 of 64 | 0 of 107 |
| Logistic regression, scaled | 89.5% (84.0–93.2) | 5 of 64 | 13 of 107 |
| SVM, scaling inside CV (RBF, C=10, gamma=0.01) | 90.6% (85.3–94.2) | 5 of 64 | 11 of 107 |

The same pipeline scores 97.1% on the notebook's original unstratified split. Moving from one random split to another changes accuracy by several points, which is larger than the gain the notebook attributed to tuning. The fold-level spread in the chart is the more honest summary.

How to read it: a missed malignant tumour (a false negative) is the costly error here. The better models still miss 5 of 64 malignant cases (about 1 in 13) on this hold-out set, and about 1 in 8 on average across the 25 folds. What would change the picture: the 25 other measurements in the full dataset, a decision threshold chosen for recall, or an external test set.

## Historical results (October 2023)

The original notebook reported 92.98% for a linear SVM and 94.74% after scaling and a randomized search. Both figures **replay exactly** under the current library versions (`historical_replay` in `results/metrics.json`). The notebook's prose lists 5 false negatives; its own classification report implies 7 malignant tumours predicted benign, and the replay confirms 7. Details: [docs/historical-results.md](docs/historical-results.md).

The original files are unchanged:

- [`Breast Cancer Diagnosis using Support Vector Machines..ipynb`](Breast%20Cancer%20Diagnosis%20using%20Support%20Vector%20Machines..ipynb) (the double dot is part of the file name)
- [`BREAST CANCER znML.pdf`](BREAST%20CANCER%20znML.pdf), a PDF export of the 2023 work, kept as a historical artifact

## Data

[`Breast_cancer_data.csv`](Breast_cancer_data.csv): 569 rows, five features (`mean_radius`, `mean_texture`, `mean_perimeter`, `mean_area`, `mean_smoothness`) and `diagnosis`, where **0 = malignant (212 rows) and 1 = benign (357 rows)**. No missing values. The row and class counts match the Breast Cancer Wisconsin (Diagnostic) dataset by Wolberg, Street and Mangasarian, distributed by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). This file keeps 5 of its 30 measurements. The exact source of this extract is not recorded in the original notebook.

Limitations: 569 rows from a single historical clinical source; five correlated size features (radius, perimeter and area correlate above 0.98); one label definition; no external validation.

## Reproduce

```bash
python -m pip install -r requirements.txt
python evaluate.py              # prints the tables above, writes results/metrics.json (about 25 s)
python -m pytest -q             # 5 checks, including the historical replay
python scripts/make_chart.py    # redraws assets/ from results/metrics.json
```

Tested with Python 3.14.6, scikit-learn 1.9.0, pandas 3.0.3 and numpy 2.4.6 on macOS.

## About this project

Coursework study by Hafiz Zain Waheed, re-evaluated in 2026 as part of a portfolio clean-up. More work: [zainwaheed.com](https://zainwaheed.com/).
