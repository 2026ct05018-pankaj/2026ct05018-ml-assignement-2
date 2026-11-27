"""Train and evaluate five classifiers on the UCI Adult (Census Income) dataset.

Run from the repository root with: python model/train.py
The first run downloads the dataset through scikit-learn/OpenML. All learned
preprocessing is contained in each sklearn Pipeline and is fitted on training
folds only. The held-out 20% split is exported to test_data.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import fetch_openml


ROOT = Path(__file__).resolve().parents[1]
TARGET = "income"
SEED = 42


def load_dataset() -> pd.DataFrame:
    """Fetch the public UCI Adult dataset (OpenML data ID 1590)."""
    data = fetch_openml(data_id=1590, as_frame=True)
    frame = data.frame.copy()
    # Standardize names so the code remains robust to OpenML naming metadata.
    frame.columns = [str(column).strip().lower().replace("_", "-") for column in frame.columns]
    if TARGET not in frame.columns:
        target = data.target.copy()
        target.name = TARGET
        frame[TARGET] = target
    frame = frame.replace("?", np.nan)
    frame[TARGET] = frame[TARGET].astype(str).str.strip().str.rstrip(".")
    return frame


def make_preprocessor(numeric_columns: list[str], categorical_columns: list[str], *, dense: bool = False) -> ColumnTransformer:
    """Build preprocessing that is learned inside each model's training pipeline."""
    numeric_steps = Pipeline(
        steps=[("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    categorical_steps = Pipeline(
        steps=[("impute", SimpleImputer(strategy="most_frequent")), ("encode", encoder)]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, numeric_columns),
            ("categorical", categorical_steps, categorical_columns),
        ],
        remainder="drop",
        sparse_threshold=0.0 if dense else 0.3,
    )


def main() -> None:
    outputs = ROOT / "outputs"
    models_dir = ROOT / "models"
    outputs.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    data = load_dataset()
    before_dedup = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(data)

    X = data.drop(columns=[TARGET])
    y = data[TARGET].astype(str)
    positive_label = ">50K"
    if positive_label not in set(y.unique()):
        raise ValueError(f"Expected positive class {positive_label!r}; found {sorted(y.unique())}")

    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [column for column in X.columns if column not in numeric_columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )
    # Keep the labeled, untouched holdout as an explicit reproducible test artifact.
    test_frame = X_test.copy()
    test_frame[TARGET] = y_test
    test_frame.to_csv(ROOT / "test_data.csv", index=False)

    model_specs = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
        "kNN": KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=SEED, class_weight="balanced_subsample", n_jobs=-1
        ),
    }

    results: list[dict[str, float | str]] = []
    observations: dict[str, dict[str, float | str]] = {}
    for name, estimator in model_specs.items():
        # GaussianNB requires dense input; other estimators retain sparse one-hot data.
        preprocessor = make_preprocessor(
            numeric_columns, categorical_columns, dense=(name == "Naive Bayes")
        )
        pipeline = Pipeline(steps=[("preprocess", preprocessor), ("classifier", estimator)])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)
        class_names = list(pipeline.named_steps["classifier"].classes_)
        positive_index = class_names.index(positive_label)
        y_pred = pipeline.predict(X_test)
        y_score = probabilities[:, positive_index]
        scores = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "AUC": roc_auc_score((y_test == positive_label).astype(int), y_score),
            "Precision": precision_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
            "Recall": recall_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
            "F1": f1_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
            "MCC": matthews_corrcoef(y_test, y_pred),
        }
        results.append({"Model": name, **scores})
        observations[name] = scores
        dump(pipeline, models_dir / f"{name.lower().replace(' ', '_')}.joblib")
        print(f"{name}: " + ", ".join(f"{metric}={value:.4f}" for metric, value in scores.items()))

    result_frame = pd.DataFrame(results)
    result_frame.to_csv(outputs / "metrics.csv", index=False)
    class_counts = y.value_counts().rename_axis(TARGET).reset_index(name="count")
    report = {
        "dataset": "UCI Adult / Census Income (OpenML data ID 1590)",
        "rows_after_duplicate_removal": int(len(data)),
        "duplicate_rows_removed": int(duplicates_removed),
        "feature_count": int(X.shape[1]),
        "numeric_features": numeric_columns,
        "categorical_features": categorical_columns,
        "missing_values_by_feature": {key: int(value) for key, value in X.isna().sum().items()},
        "class_distribution": {str(key): int(value) for key, value in y.value_counts().items()},
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split": "80:20 stratified",
        "random_seed": SEED,
        "positive_class_for_precision_recall_auc": positive_label,
        "results": observations,
    }
    (outputs / "experiment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    class_counts.to_csv(outputs / "class_distribution.csv", index=False)

    metrics = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    ax = result_frame.set_index("Model")[metrics].plot(kind="bar", figsize=(12, 6), ylim=(-1, 1), rot=15)
    ax.set_title("Classifier comparison on the stratified test set")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", ncol=3)
    plt.tight_layout()
    plt.savefig(outputs / "metric_comparison.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4))
    y.value_counts().reindex(["<=50K", ">50K"]).plot(kind="bar", color=["#4C78A8", "#F58518"])
    plt.title("Target class distribution")
    plt.xlabel("Annual income")
    plt.ylabel("Records")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(outputs / "class_distribution.png", dpi=180)
    plt.close()

    print(f"\nRows after de-duplication: {len(data):,} (removed {duplicates_removed:,} duplicates)")
    print(f"Train/test rows: {len(X_train):,}/{len(X_test):,}; class distribution and missing values: outputs/experiment_report.json")
    print(f"Metrics: {outputs / 'metrics.csv'}")
    print(f"Plots: {outputs / 'metric_comparison.png'} and {outputs / 'class_distribution.png'}")
    print(f"Held-out test rows exported to: {ROOT / 'test_data.csv'}")


if __name__ == "__main__":
    main()
