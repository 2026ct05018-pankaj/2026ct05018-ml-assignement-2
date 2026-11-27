# Income Classification: comparing five machine-learning models

## a. Problem statement

Build and evaluate five classification algorithms on one public dataset. The task is to predict whether a person's annual income is **greater than $50,000** (`>50K`) or **at most $50,000** (`<=50K`) from demographic and employment-related attributes. The comparison uses accuracy, ROC-AUC, precision, recall, F1, and Matthews correlation coefficient (MCC).

## b. Dataset description

- **Dataset:** Adult / Census Income
- **Source:** UCI Machine Learning Repository, distributed through [OpenML dataset 1590](https://www.openml.org/d/1590)
- **Why selected:** It is a public, real-world binary classification dataset with substantially more than 1,000 records and 12 features. It includes both numerical and categorical features, missing values, and an imbalanced target, so it supports the required preprocessing and evaluation exercises.
- **Target:** `income` (`>50K` is treated as the positive class).
- **Features:** 14 predictors spanning numerical attributes (including age, hours worked, capital gain/loss, and education number) and categorical attributes (including workclass, education, occupation, marital status, and native country). The script derives numeric/categorical columns from the downloaded data and records the exact feature lists in `outputs/experiment_report.json`.
- **Missing values and duplicates:** `?` is normalized to a missing value; duplicate rows are removed before splitting. Missing-value counts and the number of removed duplicates are recorded by the run.
- **Class balance:** The script reports both target counts and writes `outputs/class_distribution.png`; the split is stratified so the train and test partitions retain the overall class proportions.

## c. GitHub Repository Link

[https://github.com/2026ct05018-pankaj/2026ct05018-ml-assignement-2](https://github.com/2026ct05018-pankaj/2026ct05018-ml-assignement-2)

Repository files include the training source (`model/train.py`), dependencies (`requirements.txt`), this README, and `test_data.csv`. Running the script replaces the small checked-in example in `test_data.csv` with the actual labeled 20% stratified holdout used for evaluation.

## d. Models used

All models use the same fixed 80:20 stratified train/test split (`random_state=42`). Imputation, one-hot encoding, and numerical scaling are inside each model's scikit-learn pipeline, so transformations are fitted only on training data. Categorical variables use most-frequent imputation and one-hot encoding; numeric variables use median imputation and standard scaling. AUC is ROC-AUC for the positive `>50K` class. Precision, recall, and F1 are positive-class metrics; MCC is binary MCC.

1. **Logistic Regression:** `max_iter=2000`, balanced class weights.
2. **Decision Tree:** Gini split criterion (scikit-learn default), balanced class weights, fixed seed.
3. **kNN:** 5 neighbors, distance weighting.
4. **Naive Bayes:** Gaussian Naive Bayes; encoded features are made dense for this estimator.
5. **Random Forest (Ensemble):** 300 trees, balanced-subsample class weights, fixed seed.

### Comparison table

The numerical results must come from running the experiment in the intended environment; they are not fabricated here. `outputs/metrics.csv` is the authoritative results table. After running, transfer its values into this table for the submitted PDF.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |
| Decision Tree | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |
| kNN | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |
| Naive Bayes | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |
| Random Forest (Ensemble) | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |

### Metric visualizations

Running the code creates `outputs/metric_comparison.png` (all six evaluation metrics for all five models) and `outputs/class_distribution.png` (target balance). Include the metric comparison image in the report/PDF.

### Observations on model performance

Complete these observations from the generated metrics and plots after running the experiment. Discuss the positive-class precision/recall trade-off as well as MCC/AUC; do not infer a winner from accuracy alone when classes are imbalanced.

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Add an observation based on `outputs/metrics.csv` and the metric plot. |
| Decision Tree | Add an observation based on `outputs/metrics.csv` and the metric plot. |
| kNN | Add an observation based on `outputs/metrics.csv` and the metric plot. |
| Naive Bayes | Add an observation based on `outputs/metrics.csv` and the metric plot. |
| Random Forest (Ensemble) | Add an observation based on `outputs/metrics.csv` and the metric plot. |
| **Overall winner for this dataset** | Select and justify a model using the chosen evaluation priorities and class imbalance. |

## Execution instructions

Python 3.10 or later is recommended. The first run requires internet access to retrieve the public data from OpenML.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python model/train.py
```

The run writes metrics to `outputs/metrics.csv`, dataset/preprocessing details to `outputs/experiment_report.json`, visualizations to `outputs/`, fitted pipelines to `models/*.joblib`, and the labeled held-out test split to `test_data.csv`. Generated model files and outputs are excluded from Git by `.gitignore`; include the generated artifacts you want to submit by removing or adjusting those ignore rules before committing.

## BITS Virtual Lab screenshot and submission notes

Run the experiment in the BITS Virtual Lab and capture a screenshot showing the successful execution/results. Add that screenshot to the assignment PDF; it cannot be produced by this repository update. Before submission, run the script, update the results/observations above from the generated metrics, ensure the generated `test_data.csv` is committed, and include this README content in the single PDF as required.
