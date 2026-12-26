"""60/20/20 splitting, model training, probability calibration audit, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_economics.config import SplitConfig
from churn_economics.features import PreparedDataset


@dataclass
class SplitData:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split_60_20_20(dataset: PreparedDataset, cfg: SplitConfig = SplitConfig()) -> SplitData:
    """Stratified 60 / 20 / 20 split with strict ID disjointness verification."""
    df = dataset.df
    y = df[dataset.target_col].to_numpy()
    temp_frac = cfg.val_frac + cfg.test_frac
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_frac,
        stratify=y,
        random_state=cfg.random_state,
    )
    rel_test_frac = cfg.test_frac / temp_frac
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test_frac,
        stratify=temp_df[dataset.target_col].to_numpy(),
        random_state=cfg.random_state,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    id_col = dataset.id_col
    assert set(train_df[id_col]).isdisjoint(set(val_df[id_col]))
    assert set(train_df[id_col]).isdisjoint(set(test_df[id_col]))
    assert set(val_df[id_col]).isdisjoint(set(test_df[id_col]))
    return SplitData(train=train_df, val=val_df, test=test_df)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def calibration_curve_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Return reliability diagram bin statistics."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            rows.append(
                {
                    "bin": i,
                    "bin_mid": 0.5 * (lo + hi),
                    "count": cnt,
                    "mean_pred": float(np.mean(y_prob[mask])),
                    "observed_rate": float(np.mean(y_true[mask])),
                }
            )
    return pd.DataFrame(rows)


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Discrimination, calibration, and top-decile lift metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

    base_rate = float(np.mean(y_true))
    top_k = max(int(np.ceil(0.10 * len(y_true))), 1)
    top_idx = np.argsort(y_prob)[::-1][:top_k]
    top_decile_rate = float(np.mean(y_true[top_idx]))
    lift_top10 = top_decile_rate / max(base_rate, 1e-9)

    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob, n_bins=10),
        "top_decile_lift": float(lift_top10),
        "mean_predicted_prob": float(np.mean(y_prob)),
        "actual_churn_rate": base_rate,
    }


def _make_preprocessor(categorical_cols: list[str], numeric_cols: list[str], scale_numeric: bool) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_cols),
            ("cat", Pipeline(cat_steps), categorical_cols),
        ],
        remainder="drop",
    )


class PostHocCalibratedModel:
    """Wraps a fitted sklearn Pipeline with a validation-fitted Platt or Isotonic calibrator."""

    def __init__(self, base_pipeline: Pipeline, method: str = "platt"):
        self.base_pipeline = base_pipeline
        self.method = method
        self._calibrator: Any = None

    def fit_calibrator(self, X_val: pd.DataFrame, y_val: np.ndarray) -> "PostHocCalibratedModel":
        raw_p = np.clip(self.base_pipeline.predict_proba(X_val)[:, 1], 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(raw_p, y_val)
            self._calibrator = iso
        else:
            logits = np.log(raw_p / (1.0 - raw_p)).reshape(-1, 1)
            lr = LogisticRegression(C=1.0)
            lr.fit(logits, y_val)
            self._calibrator = lr
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw_p = np.clip(self.base_pipeline.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            p1 = np.asarray(self._calibrator.predict(raw_p), dtype=float)
        else:
            logits = np.log(raw_p / (1.0 - raw_p)).reshape(-1, 1)
            p1 = self._calibrator.predict_proba(logits)[:, 1]
        return np.column_stack([1.0 - p1, p1])


@dataclass
class ModelSuiteResult:
    models: dict[str, Any]
    val_metrics: pd.DataFrame
    selected_model_name: str
    selected_model: Any
    unweighted_lgbm_pipeline: Pipeline


def train_and_audit_models(
    dataset: PreparedDataset,
    splits: SplitData,
    random_state: int = 42,
) -> ModelSuiteResult:
    """Train candidate models on train (60%) and audit calibration on validation (20%).

    Explicitly contrasts `class_weight='balanced'` against unweighted and calibrated
    estimators to quantify probability distortion before profit thresholding.
    """
    X_train = splits.train[dataset.feature_cols]
    y_train = splits.train[dataset.target_col].to_numpy()
    X_val = splits.val[dataset.feature_cols]
    y_val = splits.val[dataset.target_col].to_numpy()

    logreg = Pipeline(
        [
            ("prep", _make_preprocessor(dataset.categorical_cols, dataset.numeric_cols, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=random_state)),
        ]
    )

    lgbm_params = dict(
        n_estimators=220,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=3.0,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )

    lgbm_balanced = Pipeline(
        [
            ("prep", _make_preprocessor(dataset.categorical_cols, dataset.numeric_cols, scale_numeric=False)),
            ("clf", LGBMClassifier(class_weight="balanced", **lgbm_params)),
        ]
    )

    lgbm_unweighted = Pipeline(
        [
            ("prep", _make_preprocessor(dataset.categorical_cols, dataset.numeric_cols, scale_numeric=False)),
            ("clf", LGBMClassifier(class_weight=None, **lgbm_params)),
        ]
    )

    logreg.fit(X_train, y_train)
    lgbm_balanced.fit(X_train, y_train)
    lgbm_unweighted.fit(X_train, y_train)

    lgbm_platt = PostHocCalibratedModel(lgbm_unweighted, method="platt").fit_calibrator(X_val, y_val)

    models: dict[str, Any] = {
        "logreg_unweighted": logreg,
        "lgbm_balanced_weights": lgbm_balanced,
        "lgbm_unweighted": lgbm_unweighted,
        "lgbm_platt_calibrated": lgbm_platt,
    }

    rows = []
    for name, mdl in models.items():
        p_val = mdl.predict_proba(X_val)[:, 1]
        m = compute_classification_metrics(y_val, p_val)
        m["model"] = name
        rows.append(m)

    val_df = pd.DataFrame(rows).set_index("model")

    # Select among properly calibrated candidates (exclude class_weight='balanced' if ECE > 0.06)
    eligible = val_df[val_df["ece"] <= 0.06]
    if eligible.empty:
        eligible = val_df
    # Minimize Brier score (proper scoring rule combining discrimination + calibration)
    best_name = str(eligible["brier"].idxmin())

    return ModelSuiteResult(
        models=models,
        val_metrics=val_df,
        selected_model_name=best_name,
        selected_model=models[best_name],
        unweighted_lgbm_pipeline=lgbm_unweighted,
    )
