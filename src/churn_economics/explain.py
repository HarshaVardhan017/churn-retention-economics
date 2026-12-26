"""Grouped permutation importance (collinearity-aware) and TreeSHAP local/global explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline


def grouped_permutation_importance(
    model: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_groups: dict[str, list[str]],
    n_repeats: int = 12,
    random_state: int = 42,
) -> pd.DataFrame:
    """Measure ROC-AUC drop when permuting individual features OR collinear feature groups jointly.

    Why grouped permutation matters:
    In Telco (`tenure_months` + `TotalCharges`) and KKBox (`hours_30d` + `hours_90d` + `active_days_30d`),
    permuting one correlated column leaves its twin intact or creates impossible feature combinations.
    Shuffling correlated groups together measures the true predictive contribution of that signal block.
    """
    rng = np.random.default_rng(random_state)
    base_auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

    rows = []
    for group_label, cols in feature_groups.items():
        valid_cols = [c for c in cols if c in X_test.columns]
        if not valid_cols:
            continue
        drops = np.empty(n_repeats, dtype=float)
        for r in range(n_repeats):
            X_perm = X_test.copy()
            perm_idx = rng.permutation(len(X_test))
            for col in valid_cols:
                X_perm[col] = X_test[col].iloc[perm_idx].to_numpy()
            perm_auc = float(roc_auc_score(y_test, model.predict_proba(X_perm)[:, 1]))
            drops[r] = base_auc - perm_auc

        rows.append(
            {
                "feature_group": group_label,
                "columns": ", ".join(valid_cols),
                "auc_drop_mean": float(np.mean(drops)),
                "auc_drop_std": float(np.std(drops)),
            }
        )

    return pd.DataFrame(rows).sort_values("auc_drop_mean", ascending=False).reset_index(drop=True)


def _map_transformed_to_raw_feature(
    transformed_names: list[str],
    raw_feature_cols: list[str],
) -> list[str]:
    """Map ColumnTransformer output names (e.g. `cat__Contract_Month-to-month`) back to raw feature names."""
    mapped: list[str] = []
    sorted_raw = sorted(raw_feature_cols, key=len, reverse=True)
    for tname in transformed_names:
        clean = tname.split("__", 1)[-1]
        matched = clean
        for rcol in sorted_raw:
            if clean == rcol or clean.startswith(f"{rcol}_"):
                matched = rcol
                break
        mapped.append(matched)
    return mapped


def compute_shap_summary_and_drivers(
    lgbm_pipeline: Pipeline,
    X_explain: pd.DataFrame,
    raw_feature_cols: list[str],
    top_k: int = 3,
) -> tuple[pd.DataFrame, list[list[dict[str, Any]]], np.ndarray, list[str]]:
    """Compute exact TreeSHAP values aggregated back to original domain features."""
    prep = lgbm_pipeline.named_steps["prep"]
    clf = lgbm_pipeline.named_steps["clf"]

    X_trans = prep.transform(X_explain)
    trans_names = list(prep.get_feature_names_out())
    parent_features = _map_transformed_to_raw_feature(trans_names, raw_feature_cols)

    explainer = shap.TreeExplainer(clf)
    raw_shap = explainer.shap_values(X_trans)
    if isinstance(raw_shap, list):
        shap_matrix = np.asarray(raw_shap[1], dtype=float)
    else:
        shap_matrix = np.asarray(raw_shap, dtype=float)

    # Aggregate one-hot SHAP columns by additivity back into parent domain feature
    unique_parents = list(dict.fromkeys(raw_feature_cols))
    agg_shap = np.zeros((len(X_explain), len(unique_parents)), dtype=float)
    for j, p_name in enumerate(unique_parents):
        idxs = [k for k, mapped in enumerate(parent_features) if mapped == p_name]
        if idxs:
            agg_shap[:, j] = np.sum(shap_matrix[:, idxs], axis=1)

    global_df = (
        pd.DataFrame(
            {
                "feature": unique_parents,
                "mean_abs_shap": np.mean(np.abs(agg_shap), axis=0),
                "mean_signed_shap": np.mean(agg_shap, axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    local_drivers: list[list[dict[str, Any]]] = []
    for i in range(len(X_explain)):
        row_vals = agg_shap[i]
        order = np.argsort(np.abs(row_vals))[::-1][:top_k]
        drivers_i = []
        for idx in order:
            fname = unique_parents[idx]
            sv = float(row_vals[idx])
            drivers_i.append(
                {
                    "feature": fname,
                    "value": X_explain.iloc[i][fname],
                    "shap_log_odds": round(sv, 4),
                    "direction": "raises_risk" if sv > 0 else "lowers_risk",
                }
            )
        local_drivers.append(drivers_i)

    return global_df, local_drivers, agg_shap, unique_parents
