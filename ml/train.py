"""Training, model comparison, and evaluation pipeline for HealthTrack AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB

from ml.catalog import CANONICAL_SYMPTOMS
from ml.dataset import DEFAULT_DATASET_PATH, save_mock_dataset

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "model_pipeline.joblib"
DEFAULT_METRICS_PATH = DEFAULT_ARTIFACTS_DIR / "model_metrics.json"


def build_candidate_models(random_seed: int = 42) -> Dict[str, Any]:
    """Return candidate classification models to benchmark during training."""
    return {
        "LogisticRegression": LogisticRegression(
            C=1.5,
            max_iter=1000,
            random_state=random_seed,
        ),
        "ComplementNB": ComplementNB(alpha=0.8),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=2,
            random_state=random_seed,
        ),
    }


def evaluate_and_select_model(
    df: pd.DataFrame,
    random_seed: int = 42,
) -> Tuple[str, Any, Dict[str, Any]]:
    """Benchmark candidate models via 5-fold CV and hold-out test split, then fit best model on full data."""
    X = df[CANONICAL_SYMPTOMS].astype(float)
    y = df["condition"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=random_seed,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
    candidates = build_candidate_models(random_seed=random_seed)
    comparison: Dict[str, Dict[str, float]] = {}

    best_name = ""
    best_score = -1.0

    for name, estimator in candidates.items():
        cv_scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1_macro"],
            n_jobs=1,
        )

        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        y_proba = estimator.predict_proba(X_test)

        test_accuracy = float(accuracy_score(y_test, y_pred))
        test_f1_macro = float(f1_score(y_test, y_pred, average="macro"))
        test_top3_acc = float(
            top_k_accuracy_score(y_test, y_proba, k=3, labels=estimator.classes_)
        )

        comparison[name] = {
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "cv_f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
            "test_accuracy": round(test_accuracy, 4),
            "test_f1_macro": round(test_f1_macro, 4),
            "test_top3_accuracy": round(test_top3_acc, 4),
        }

        # Prioritize Top-3 clinical ranking accuracy, with Macro-F1 and CV accuracy as tie-breakers.
        composite = 0.50 * test_top3_acc + 0.30 * test_f1_macro + 0.20 * test_accuracy
        if composite > best_score:
            best_score = composite
            best_name = name

    # Refit the winning model architecture on the entire dataset for production inference.
    final_model = build_candidate_models(random_seed=random_seed)[best_name]
    final_model.fit(X, y)

    metrics_report: Dict[str, Any] = {
        "selected_model": best_name,
        "dataset_rows": int(len(df)),
        "num_features": len(CANONICAL_SYMPTOMS),
        "num_conditions": int(y.nunique()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_comparison": comparison,
    }
    return best_name, final_model, metrics_report


def train_and_save(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Load (or generate) the mock dataset, train/evaluate models, and persist artifacts."""
    if not dataset_path.exists():
        save_mock_dataset(dataset_path)

    df = pd.read_csv(dataset_path)
    best_name, final_model, metrics_report = evaluate_and_select_model(
        df, random_seed=random_seed
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_model,
        "model_name": best_name,
        "feature_names": CANONICAL_SYMPTOMS,
        "classes": list(final_model.classes_),
        "trained_at_utc": metrics_report["trained_at_utc"],
        "dataset_rows": metrics_report["dataset_rows"],
    }
    joblib.dump(bundle, model_path)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")
    return metrics_report


if __name__ == "__main__":
    report = train_and_save()
    print(f"Selected model: {report['selected_model']}")
    print(json.dumps(report["candidate_comparison"], indent=2))
