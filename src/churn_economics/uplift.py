"""Causal Uplift Modeling (S-, T-, X-Learners, Qini curves, AUUC, ROI) on real Hillstrom 64k RCT."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


@dataclass
class UpliftEvaluationResult:
    ate_observed_test: float
    learner_metrics: pd.DataFrame
    qini_curves: dict[str, pd.DataFrame]
    best_learner: str
    segment_breakdown: pd.DataFrame
    roi_comparison: pd.DataFrame
    test_predictions: pd.DataFrame


def prepare_hillstrom_rct(df: pd.DataFrame, target_col: str = "visit") -> tuple[pd.DataFrame, list[str], list[str]]:
    """Format Kevin Hillstrom's 64,000-customer RCT (Any E-Mail treatment vs No E-Mail control)."""
    clean = df.copy()
    clean["treatment"] = (clean["segment"].astype(str).str.strip() != "No E-Mail").astype(int)
    clean["target"] = pd.to_numeric(clean[target_col], errors="coerce").fillna(0).astype(int)

    categorical_cols = ["zip_code", "channel", "history_segment"]
    numeric_cols = ["recency", "history", "mens", "womens", "newbie"]
    feature_cols = categorical_cols + numeric_cols
    return clean, feature_cols, categorical_cols


def qini_curve_and_auuc(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_score: np.ndarray,
    n_points: int = 100,
) -> tuple[pd.DataFrame, float, float]:
    """Compute empirical Qini curve, Qini coefficient / AUUC, and Uplift@20% on RCT data.

    At population fraction k, incremental gains (Qini) are:
        Q(k) = Y_T(k) - Y_C(k) * (N_T(k) / max(N_C(k), 1))
    comparing cumulative treated conversions against control-scaled counterfactual conversions.
    """
    y = np.asarray(y_true, dtype=float)
    t = np.asarray(treatment, dtype=int)
    s = np.asarray(uplift_score, dtype=float)

    order = np.argsort(s)[::-1]
    y_ord = y[order]
    t_ord = t[order]
    n = len(y)

    cum_nt = np.cumsum(t_ord == 1).astype(float)
    cum_nc = np.cumsum(t_ord == 0).astype(float)
    cum_yt = np.cumsum(y_ord * (t_ord == 1))
    cum_yc = np.cumsum(y_ord * (t_ord == 0))

    scale = np.where(cum_nc > 0, cum_nt / np.maximum(cum_nc, 1.0), 0.0)
    qini_all = cum_yt - cum_yc * scale

    grid_idx = np.unique(np.linspace(0, n - 1, n_points, dtype=int))
    fracs = (grid_idx + 1) / n
    qini_vals = qini_all[grid_idx]
    random_line = fracs * qini_all[-1]

    curve_df = pd.DataFrame(
        {
            "population_fraction": np.concatenate([[0.0], fracs]),
            "incremental_outcomes": np.concatenate([[0.0], qini_vals]),
            "random_baseline": np.concatenate([[0.0], random_line]),
        }
    )

    # Normalized Qini area above random targeting
    auuc_net = float(
        np.trapezoid(
            curve_df["incremental_outcomes"] - curve_df["random_baseline"],
            curve_df["population_fraction"],
        )
    )

    # Uplift at top 20%
    k20 = max(int(0.20 * n), 1)
    yt20, nt20 = np.sum(y_ord[:k20][t_ord[:k20] == 1]), np.sum(t_ord[:k20] == 1)
    yc20, nc20 = np.sum(y_ord[:k20][t_ord[:k20] == 0]), np.sum(t_ord[:k20] == 0)
    uplift_at_20 = float((yt20 / max(nt20, 1)) - (yc20 / max(nc20, 1)))

    return curve_df, auuc_net, uplift_at_20


def run_hillstrom_uplift_suite(
    raw_hillstrom: pd.DataFrame,
    target_col: str = "visit",
    conversion_value: float = 45.0,
    contact_cost: float = 2.00,
    random_state: int = 42,
) -> UpliftEvaluationResult:
    """Train S-Learner, T-Learner, and X-Learner on Hillstrom 64k RCT and compare campaign ROI.

    Economic setup:
    Suppose a targeted retention outreach / voucher costs `contact_cost` ($2.00) and each
    re-engaged customer visit/activity generates `conversion_value` ($45.00) in retained value.
    Break-even CATE tau* = 2.00 / 45.00 = +4.44 percentage points of incremental lift.
    """
    df, feature_cols, categorical_cols = prepare_hillstrom_rct(raw_hillstrom, target_col=target_col)
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    # Stratified split on joint (treatment, target) so RCT arm balance is exact across train/val/test
    strata = df["treatment"].astype(str) + "_" + df["target"].astype(str)
    train_df, temp_df = train_test_split(df, test_size=0.40, stratify=strata, random_state=random_state)
    temp_strata = temp_df["treatment"].astype(str) + "_" + temp_df["target"].astype(str)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_strata, random_state=random_state)

    prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )
    X_tr = prep.fit_transform(train_df[feature_cols])
    t_tr = train_df["treatment"].to_numpy(dtype=int)
    y_tr = train_df["target"].to_numpy(dtype=int)

    X_val = prep.transform(val_df[feature_cols])
    t_val = val_df["treatment"].to_numpy(dtype=int)
    y_val = val_df["target"].to_numpy(dtype=int)

    X_te = prep.transform(test_df[feature_cols])
    t_te = test_df["treatment"].to_numpy(dtype=int)
    y_te = test_df["target"].to_numpy(dtype=int)

    clf_kwargs = dict(
        n_estimators=180,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=80,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )

    # 1. S-Learner: single estimator with treatment indicator column
    s_clf = LGBMClassifier(**clf_kwargs)
    s_clf.fit(np.column_stack([X_tr, t_tr]), y_tr)

    def predict_s(X_mat: np.ndarray) -> np.ndarray:
        p1 = s_clf.predict_proba(np.column_stack([X_mat, np.ones(len(X_mat))]))[:, 1]
        p0 = s_clf.predict_proba(np.column_stack([X_mat, np.zeros(len(X_mat))]))[:, 1]
        return p1 - p0

    # 2. T-Learner: separate treated and control outcome estimators
    m1 = LGBMClassifier(**clf_kwargs).fit(X_tr[t_tr == 1], y_tr[t_tr == 1])
    m0 = LGBMClassifier(**clf_kwargs).fit(X_tr[t_tr == 0], y_tr[t_tr == 0])

    def predict_t(X_mat: np.ndarray) -> np.ndarray:
        return m1.predict_proba(X_mat)[:, 1] - m0.predict_proba(X_mat)[:, 1]

    # 3. X-Learner: cross-fitted imputed individual treatment effects weighted by propensity e(x)
    d1 = y_tr[t_tr == 1].astype(float) - m0.predict_proba(X_tr[t_tr == 1])[:, 1]
    d0 = m1.predict_proba(X_tr[t_tr == 0])[:, 1] - y_tr[t_tr == 0].astype(float)

    reg_kwargs = dict(
        n_estimators=160,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=100,
        reg_lambda=5.0,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    tau1_reg = LGBMRegressor(**reg_kwargs).fit(X_tr[t_tr == 1], d1)
    tau0_reg = LGBMRegressor(**reg_kwargs).fit(X_tr[t_tr == 0], d0)
    prop_clf = LGBMClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=random_state, verbose=-1)
    prop_clf.fit(X_tr, t_tr)

    def predict_x(X_mat: np.ndarray) -> np.ndarray:
        e_x = np.clip(prop_clf.predict_proba(X_mat)[:, 1], 0.05, 0.95)
        return e_x * tau0_reg.predict(X_mat) + (1.0 - e_x) * tau1_reg.predict(X_mat)

    predictors = {
        "S-Learner": predict_s,
        "T-Learner": predict_t,
        "X-Learner": predict_x,
    }

    # Select best meta-learner on validation AUUC, then score held-out test set ONCE
    val_auuc = {}
    for name, fn in predictors.items():
        _, auuc_v, _ = qini_curve_and_auuc(y_val, t_val, fn(X_val))
        val_auuc[name] = auuc_v
    best_learner = max(val_auuc, key=val_auuc.get)

    ate_te = float(np.mean(y_te[t_te == 1]) - np.mean(y_te[t_te == 0]))
    qini_curves: dict[str, pd.DataFrame] = {}
    metric_rows = []
    test_cate_map: dict[str, np.ndarray] = {}

    for name, fn in predictors.items():
        cate_te = fn(X_te)
        test_cate_map[name] = cate_te
        q_df, auuc_te, up20_te = qini_curve_and_auuc(y_te, t_te, cate_te)
        qini_curves[name] = q_df
        metric_rows.append(
            {
                "learner": name,
                "val_qini_auuc": val_auuc[name],
                "test_qini_auuc": auuc_te,
                "uplift_at_top20pct": up20_te,
                "mean_predicted_cate": float(np.mean(cate_te)),
                "observed_rct_ate": ate_te,
            }
        )

    best_cate = test_cate_map[best_learner]
    p0_base = m0.predict_proba(X_te)[:, 1]  # Baseline retention/engagement without outreach
    breakeven_cate = contact_cost / conversion_value

    # Uplift quartiles (equal-sized n=3,200 test bins) with empirical RCT standard errors
    quartile_ranks = pd.qcut(
        pd.Series(best_cate).rank(method="first"),
        q=4,
        labels=[
            "Q1: Bottom 25% CATE (Sure Things / Low Lift)",
            "Q2: 25-50% CATE (Marginal Lift)",
            "Q3: 50-75% CATE (Moderate Persuadables)",
            "Q4: Top 25% CATE (High Persuadables)",
        ],
    )

    test_out = test_df[feature_cols].copy().reset_index(drop=True)
    test_out["treatment"] = t_te
    test_out["target"] = y_te
    test_out["baseline_p0"] = p0_base
    test_out["predicted_cate"] = best_cate
    test_out["causal_segment"] = quartile_ranks.astype(str)

    seg_rows = []
    for seg_name, grp in test_out.groupby("causal_segment", observed=True):
        yt = grp.loc[grp["treatment"] == 1, "target"]
        yc = grp.loc[grp["treatment"] == 0, "target"]
        p_t, n_t = float(yt.mean()), max(len(yt), 1)
        p_c, n_c = float(yc.mean()), max(len(yc), 1)
        emp_lift = p_t - p_c
        se_lift = float(np.sqrt((p_t * (1.0 - p_t) / n_t) + (p_c * (1.0 - p_c) / n_c)))
        seg_rows.append(
            {
                "causal_segment": str(seg_name),
                "customers": int(len(grp)),
                "share": float(len(grp) / len(test_out)),
                "mean_predicted_cate": float(grp["predicted_cate"].mean()),
                "empirical_rct_lift": emp_lift,
                "empirical_lift_se": se_lift,
                "empirical_net_roi_per_targeted": emp_lift * conversion_value - contact_cost,
            }
        )
    seg_df = pd.DataFrame(seg_rows).sort_values("mean_predicted_cate", ascending=False).reset_index(drop=True)

    # Compare 3 targeting policies on held-out RCT test set using IPW / empirical subgroup lift
    def evaluate_rct_policy(mask: np.ndarray, policy_name: str) -> dict[str, float | str]:
        n_targeted = int(np.sum(mask))
        if n_targeted < 20:
            return {
                "policy": policy_name,
                "targeted_customers": n_targeted,
                "targeted_share": float(n_targeted / len(y_te)),
                "empirical_lift": 0.0,
                "incremental_conversions": 0.0,
                "net_profit": 0.0,
            }
        sub_y = y_te[mask]
        sub_t = t_te[mask]
        rate_t = float(np.mean(sub_y[sub_t == 1])) if np.any(sub_t == 1) else 0.0
        rate_c = float(np.mean(sub_y[sub_t == 0])) if np.any(sub_t == 0) else 0.0
        lift = rate_t - rate_c
        inc_conv = lift * n_targeted
        net_prof = inc_conv * conversion_value - n_targeted * contact_cost
        return {
            "policy": policy_name,
            "targeted_customers": n_targeted,
            "targeted_share": float(n_targeted / len(y_te)),
            "empirical_lift": lift,
            "incremental_conversions": inc_conv,
            "net_profit": net_prof,
        }

    uplift_mask = best_cate >= breakeven_cate
    k_match = max(int(np.sum(uplift_mask)), 1)
    # Naive churn-risk targeting: targets lowest baseline engagement (1 - p0_base) at same budget k_match!
    churn_risk_order = np.argsort(1.0 - p0_base)[::-1]
    naive_risk_mask = np.zeros(len(y_te), dtype=bool)
    naive_risk_mask[churn_risk_order[:k_match]] = True

    roi_df = pd.DataFrame(
        [
            evaluate_rct_policy(uplift_mask, f"Causal Uplift ({best_learner}: CATE >= ${contact_cost:.0f}/${conversion_value:.0f})"),
            evaluate_rct_policy(naive_risk_mask, "Naive Churn-Risk Targeting (same budget)"),
            evaluate_rct_policy(np.ones(len(y_te), dtype=bool), "Blanket Campaign (contact 100%)"),
        ]
    )

    return UpliftEvaluationResult(
        ate_observed_test=ate_te,
        learner_metrics=pd.DataFrame(metric_rows),
        qini_curves=qini_curves,
        best_learner=best_learner,
        segment_breakdown=seg_df,
        roi_comparison=roi_df,
        test_predictions=test_out,
    )
