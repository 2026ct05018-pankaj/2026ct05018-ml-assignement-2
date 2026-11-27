"""Train and evaluate five classifiers on Jonathan's Space Report / GCAT launch data.

Run from the repository root: python model/train.py

The script downloads gcat_launchlog.tsv from the official GCAT data directory,
retains one row per launch, derives a binary outcome label, creates more than
12 predictors, performs an 80:20 stratified split, and exports the test split.
All preprocessing learned from data is enclosed in per-model pipelines.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from joblib import dump

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TARGET = "launch_success"
GCAT_URL = "https://planet4589.org/space/gcat/data/launchlog/gcat.tsv.gz"


def find_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    normalized = {str(c).strip().lower(): c for c in frame.columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return str(normalized[candidate.lower()])
    return ""


def download_gcat() -> pd.DataFrame:
    response = requests.get(GCAT_URL, timeout=60)
    response.raise_for_status()
    cache = ROOT / "data" / "gcat.tsv.gz"
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(response.content)

    compression = "gzip" if response.content.startswith(b"\x1f\x8b") else None
    frame = pd.read_csv(cache, sep="\t", compression=compression, comment="#", low_memory=False)
    return frame


def make_preprocessor(numeric_columns: list[str], categorical_columns: list[str], dense: bool = False) -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, numeric_columns),
        ("categorical", categorical, categorical_columns),
    ], sparse_threshold=0.0 if dense else 0.3)


def prepare_launch_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    date_col = find_column(frame, ("Launch_Date", "Launch date", "Date", "LDate"))
    outcome_col = find_column(frame, ("Outcome", "Launch Outcome", "Status", "Result"))
    vehicle_col = find_column(frame, ("LV_Type", "LVType", "Vehicle", "Launch_Vehicle", "Rocket"))
    site_col = find_column(frame, ("Site", "Launch_Site", "Pad", "Launch site"))
    provider_col = find_column(frame, ("Provider", "Agency", "Launch_Provider", "LV_Agency"))
    orbit_col = find_column(frame, ("Orbit", "Destination", "Apogee", "Perigee", "Orbit Category"))
    payload_col = find_column(frame, ("Payload", "Mission", "Launch_Mission", "Name"))
    country_col = find_column(frame, ("LVCountry", "LV_Country", "Country", "State"))

    if not outcome_col:
        raise RuntimeError("GCAT Outcome column was not found. Inspect data/gcat.tsv.gz and update find_column().")
    if not date_col:
        raise RuntimeError("GCAT launch date column was not found.")

    outcome = frame[outcome_col].astype("string").str.strip().str.lower()
    success_pattern = outcome.str.contains(r"\bsuccess\b|^s\b|^ok\b", regex=True, na=False)
    failure_pattern = outcome.str.contains(r"fail|loss|destroy|partial|accident|uncertain", regex=True, na=False)
    if success_pattern.sum() == 0:
        raise RuntimeError("Could not identify successful GCAT outcomes.")

    # Failure/partial labels are 0, clear success labels are 1.
    y = pd.Series(np.select([success_pattern, failure_pattern], [1, 0], default=np.nan), index=frame.index, dtype="float")
    valid = y.notna()
    frame = frame.loc[valid].copy()
    y = y.loc[valid].astype(int)

    date = pd.to_datetime(frame[date_col], errors="coerce", utc=True)
    features: dict[str, pd.Series] = {
        "launch_year": date.dt.year,
        "launch_month": date.dt.month,
        "launch_quarter": date.dt.quarter,
        "launch_dayofweek": date.dt.dayofweek,
        "launch_dayofyear": date.dt.dayofyear,
        "launch_decade": (date.dt.year // 10) * 10,
    }

    source_columns = [c for c in [vehicle_col, site_col, provider_col, orbit_col,
                                  payload_col, country_col] if c]
    for col in source_columns:
        features[col] = frame[col].fillna("Unknown").astype(str).str.strip()

    X = pd.DataFrame(features, index=frame.index)
    # Remove sparse identifier-like or uniquely expressed fields and constants.
    X = X.loc[:, X.nunique(dropna=False) > 1]
    if X.shape[1] < 12:
        raise RuntimeError(f"Only {X.shape[1]} usable features found; expected at least 12.")

    duplicates_removed = int(frame.duplicated().sum())
    frame_with_y = X.copy()
    frame_with_y[TARGET] = y
    frame_with_y = frame_with_y.drop_duplicates().reset_index(drop=True)
    y = frame_with_y[TARGET]
    X = frame_with_y.drop(columns=[TARGET])

    metadata = {
        "dataset": "Jonathan's Space Report / GCAT Launch Log",
        "source_url": GCAT_URL,
        "source_column_mapping": {
            "date": date_col,
            "outcome": outcome_col,
            "vehicle": vehicle_col,
            "site": site_col,
            "provider": provider_col,
            "orbit": orbit_col,
            "payload/mission": payload_col,
            "country": country_col,
        },
        "rows_after_duplicate_removal": int(len(X)),
        "raw_duplicate_candidates_removed": duplicates_removed,
        "feature_count": int(X.shape[1]),
        "target": TARGET,
        "positive_class": "Success",
        "negative_class": "Failure/partial/other recognized launch outcome",
    }
    return X, y, metadata


def main() -> None:
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    frame = download_gcat()
    X, y, metadata = prepare_launch_data(frame)

    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [c for c in X.columns if c not in numeric_columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    test_frame = X_test.copy()
    test_frame[TARGET] = y_test
    test_frame.to_csv(ROOT / "test_data.csv", index=False)

    specifications = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
        "kNN": KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
    }

    results = []
    for name, estimator in specifications.items():
        preprocessor = make_preprocessor(numeric_columns, categorical_columns, dense=(name == "Naive Bayes"))
        pipeline = Pipeline([("preprocess", preprocessor), ("classifier", estimator)])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)
        positive_index = list(pipeline.named_steps["classifier"].classes_).index(1)
        predicted = pipeline.predict(X_test)
        scores = {
            "Accuracy": accuracy_score(y_test, predicted),
            "AUC": roc_auc_score(y_test, probabilities[:, positive_index]),
            "Precision": precision_score(y_test, predicted, pos_label=1, zero_division=0),
            "Recall": recall_score(y_test, predicted, pos_label=1, zero_division=0),
            "F1": f1_score(y_test, predicted, pos_label=1, zero_division=0),
            "MCC": matthews_corrcoef(y_test, predicted),
        }
        results.append({"Model": name, **scores})
        dump(pipeline, ROOT / "models" / f"{name.lower().replace(' ', '_')}.joblib")
        print(name + ": " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items()))

    result_frame = pd.DataFrame(results)
    result_frame.to_csv(ROOT / "outputs" / "metrics.csv", index=False)

    metadata.update({
        "numeric_features": numeric_columns,
        "categorical_features": categorical_columns,
        "missing_values_by_feature": {k: int(v) for k, v in X.isna().sum().items()},
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split": "80:20 stratified",
        "random_seed": SEED,
        "results": {row["Model"]: {k: v for k, v in row.items() if k != "Model"} for row in results},
    })
    (ROOT / "outputs" / "experiment_report.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    ax = result_frame.set_index("Model")[metrics].plot(kind="bar", figsize=(12, 6), ylim=(-1, 1), rot=15)
    ax.set_title("GCAT launch classifiers: metric comparison")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(ROOT / "outputs" / "metric_comparison.png", dpi=180)
    plt.close()

    y.map({0: "Failure/other", 1: "Success"}).value_counts().plot(kind="bar", color=["#F58518", "#4C78A8"])
    plt.title("GCAT target class distribution")
    plt.xlabel("Launch outcome")
    plt.ylabel("Records")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(ROOT / "outputs" / "class_distribution.png", dpi=180)
    plt.close()

    print(f"\nRows: {len(X):,}; features: {len(X.columns)}; train/test: {len(X_train):,}/{len(X_test):,}")
    print("Metrics:", ROOT / "outputs" / "metrics.csv")
    print("Report:", ROOT / "outputs" / "experiment_report.json")


if __name__ == "__main__":
    main()
