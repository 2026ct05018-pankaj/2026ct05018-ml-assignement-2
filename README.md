# GCAT Launch Outcome Classification

**BITS ID: 2026CT05018**

## a. Problem statement

Build and evaluate five classification models that predict whether a historical orbital launch is successful (`Success`) or not (`Failure`, partial, or other recognized non-success). This binary target is derived from the outcome field in Jonathan's Space Report / GCAT launch data.

## b. Dataset description

- **Dataset:** Jonathan's Space Report / GCAT Orbital Launch Log
- **Official source:** [planet4589.org/space/gcat/data/launchlog](https://planet4589.org/space/gcat/data/launchlog/)
- **Why selected:** It is a maintained public record of orbital launch attempts, exceeds 1,000 rows, contains numerical and categorical fields, and supports preprocessing and class-imbalance analysis.
- **Target:** `launch_success`: `1` for an outcome containing **success**, and `0` for **failure**, **partial**, loss, accident, or another recognized non-success value. Outcome labels are normalized only after the launch record is available; they are not used as predictors.
- **Minimum features:** The script uses launch year, month, quarter, day-of-week, day-of-year, and decade plus GCAT vehicle, site, provider/agency, orbit/destination, payload/mission, and country fields. It removes constants and verifies that at least 12 usable predictor columns remain.
- **Missing values:** Normalized to `NaN` where applicable; missing numeric values use training-set median imputation and missing categorical values use training-set most-frequent imputation.
- **Duplicates:** Duplicate launch data is removed before splitting. Exact duplicate predictor/target rows are also removed.
- **Class imbalance:** The split is stratified; class counts are saved in `outputs/experiment_report.json` and `outputs/class_distribution.png`.

## c. GitHub Repository Link

[https://github.com/2026ct05018-pankaj/2026ct05018-ml-assignement-2](https://github.com/2026ct05018-pankaj/2026ct05018-ml-assignement-2)

## d. Models used

All models use a fixed 80:20 stratified train/test split with `random_state=42`. The imputer, encoder/scaler, and estimator are combined in each pipeline so that preprocessing is fitted only on training data.

1. Logistic Regression: `max_iter=2000`, balanced class weights.
2. Decision Tree: balanced class weights, fixed seed.
3. kNN: five neighbors, distance weighting, scaled numeric features.
4. Gaussian Naive Bayes: dense one-hot and numeric features.
5. Random Forest: 300 trees, balanced-subsample weights, fixed seed.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |
| Decision Tree | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |
| kNN | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |
| Naive Bayes | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |
| Random Forest (Ensemble) | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment | Run experiment |

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Complete after running `outputs/metrics.csv`. |
| Decision Tree | Complete after running `outputs/metrics.csv`. |
| kNN | Complete after running `outputs/metrics.csv`. |
| Naive Bayes | Complete after running `outputs/metrics.csv`. |
| Random Forest (Ensemble) | Complete after running `outputs/metrics.csv`. |
| **Overall winner for this dataset** | Select using AUC/MCC and the target class imbalance. |

### Visualization outputs

- `outputs/metric_comparison.png` — metric comparison across five models
- `outputs/class_distribution.png` — success versus non-success class distribution

## Execution instructions

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python model/train.py
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python model/train.py
```

The script downloads the official launch log, caches it at `data/gcat.tsv.gz`, writes the labeled 20% test split to `test_data.csv`, saves fitted models under `models/`, and writes metrics and plots under `outputs/`.

Update the table and observations with values from `outputs/metrics.csv`, then include this README in the required submission PDF. Capture the successful BITS Virtual Lab execution and include that screenshot in the PDF.
