"""Survival analysis (Kaplan-Meier, Log-Rank, CoxPH) and survival-discounted dynamic CLV."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from lifelines.utils import concordance_index
from scipy.stats import spearmanr


@dataclass
class SurvivalSuiteResult:
    cph: CoxPHFitter
    design_columns: list[str]
    numeric_means: pd.Series
    numeric_stds: pd.Series
    c_index_train: float
    c_index_test: float
    hazard_summary: pd.DataFrame
    km_curves: dict[str, pd.DataFrame]
    logrank_p_value: float
    logrank_stat: float
    ph_diagnostic: pd.DataFrame
    test_remaining_clv: np.ndarray


def fit_kaplan_meier_segments(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    segment_col: str,
) -> tuple[dict[str, pd.DataFrame], float, float]:
    """Fit Kaplan-Meier survival curves with 95% CIs per segment + multivariate log-rank test."""
    curves: dict[str, pd.DataFrame] = {}

    km_all = KaplanMeierFitter()
    km_all.fit(df[duration_col], event_observed=df[event_col], label="Overall")
    ci_all = km_all.confidence_interval_survival_function_
    curves["Overall"] = pd.DataFrame(
        {
            "timeline": km_all.survival_function_.index.to_numpy(dtype=float),
            "survival": km_all.survival_function_["Overall"].to_numpy(dtype=float),
            "ci_lower": ci_all.iloc[:, 0].to_numpy(dtype=float),
            "ci_upper": ci_all.iloc[:, 1].to_numpy(dtype=float),
        }
    )

    for seg_val, grp in df.groupby(segment_col):
        if len(grp) < 25:
            continue
        label = f"{segment_col}={seg_val}"
        km = KaplanMeierFitter()
        km.fit(grp[duration_col], event_observed=grp[event_col], label=label)
        ci = km.confidence_interval_survival_function_
        curves[label] = pd.DataFrame(
            {
                "timeline": km.survival_function_.index.to_numpy(dtype=float),
                "survival": km.survival_function_[label].to_numpy(dtype=float),
                "ci_lower": ci.iloc[:, 0].to_numpy(dtype=float),
                "ci_upper": ci.iloc[:, 1].to_numpy(dtype=float),
            }
        )

    lr = multivariate_logrank_test(df[duration_col], df[segment_col], df[event_col])
    return curves, float(lr.test_statistic), float(lr.p_value)


def _encode_cox_design(
    df: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    duration_col: str,
    numeric_means: pd.Series | None = None,
    numeric_stds: pd.Series | None = None,
    design_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Create standardized, drop-first encoded design matrix for CoxPH (excluding duration_col)."""
    cov_cols = [c for c in feature_cols if c != duration_col]
    cat_use = [c for c in categorical_cols if c in cov_cols]
    num_use = [c for c in cov_cols if c not in cat_use]

    num_df = df[num_use].apply(pd.to_numeric, errors="coerce").copy()
    if numeric_means is None:
        numeric_means = num_df.median()
    num_df = num_df.fillna(numeric_means)
    if numeric_stds is None:
        numeric_stds = num_df.std().replace(0.0, 1.0).fillna(1.0)
    num_scaled = (num_df - numeric_means) / numeric_stds

    if cat_use:
        cat_df = pd.get_dummies(df[cat_use].astype(str), drop_first=True, dtype=float)
        X = pd.concat([num_scaled, cat_df], axis=1)
    else:
        X = num_scaled

    if design_columns is None:
        # Drop near-zero variance columns to ensure well-conditioned Hessian
        keep = [c for c in X.columns if float(X[c].std()) > 1e-4]
        design_columns = keep

    X = X.reindex(columns=design_columns, fill_value=0.0)
    return X, numeric_means, numeric_stds, design_columns


def predict_conditional_remaining_clv(
    cph: CoxPHFitter,
    X_design: pd.DataFrame,
    current_tenure_months: np.ndarray,
    monthly_revenue: np.ndarray,
    horizon_months: int = 36,
    monthly_discount_rate: float = 0.01,
    gross_margin: float = 0.75,
) -> np.ndarray:
    """Vectorized conditional survival Customer Lifetime Value over `horizon_months`.

    Under CoxPH, S_i(t) = S_0(t) ** exp(eta_i).
    Given customer i is currently active at tenure tau_i, conditional survival m months ahead is:
        S_i(tau_i + m | T > tau_i) = (S_0(tau_i + m) / S_0(tau_i)) ** exp(eta_i)

    Beyond max observed follow-up T_max, baseline survival S_0(t) is smoothly extrapolated
    using the average tail hazard rate over the final third of observed follow-up.
    """
    base_sf = cph.baseline_survival_
    t_grid = base_sf.index.to_numpy(dtype=float)
    s0_grid = np.clip(base_sf.iloc[:, 0].to_numpy(dtype=float), 1e-8, 1.0)

    # Estimate tail monthly hazard rate for t > t_max
    t_max = float(t_grid[-1])
    t_anchor_idx = max(int(0.65 * len(t_grid)), 0)
    dt_tail = max(t_max - float(t_grid[t_anchor_idx]), 1.0)
    tail_hazard = max(-np.log(s0_grid[-1] / max(s0_grid[t_anchor_idx], 1e-8)) / dt_tail, 1e-4)

    def eval_s0(times: np.ndarray) -> np.ndarray:
        in_range = np.interp(np.minimum(times, t_max), t_grid, s0_grid, left=1.0)
        excess = np.maximum(times - t_max, 0.0)
        return in_range * np.exp(-tail_hazard * excess)

    tau = np.maximum(np.asarray(current_tenure_months, dtype=float), 0.0)
    months = np.arange(1, horizon_months + 1, dtype=float)[None, :]  # (1, H)
    future_t = tau[:, None] + months                                 # (N, H)

    s0_now = np.clip(eval_s0(tau), 1e-8, 1.0)[:, None]               # (N, 1)
    s0_future = np.clip(eval_s0(future_t), 1e-10, 1.0)               # (N, H)
    base_ratio = np.clip(s0_future / s0_now, 0.0, 1.0)

    partial_hazard = np.clip(cph.predict_partial_hazard(X_design).to_numpy(dtype=float), 0.02, 50.0)
    cond_survival = np.power(base_ratio, partial_hazard[:, None])    # (N, H)

    discount_factors = 1.0 / np.power(1.0 + monthly_discount_rate, months)  # (1, H)
    expected_discounted_months = np.sum(cond_survival * discount_factors, axis=1)

    rev = np.asarray(monthly_revenue, dtype=float)
    return rev * gross_margin * expected_discounted_months


def run_survival_suite(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    categorical_cols: list[str],
    duration_col: str = "tenure_months",
    event_col: str = "churn",
    monthly_revenue_col: str = "monthly_revenue",
    segment_col: str = "Contract",
    horizon_months: int = 36,
    monthly_discount_rate: float = 0.01,
    gross_margin: float = 0.75,
    penalizer: float = 0.08,
    max_fit_rows: int = 80_000,
    random_state: int = 42,
) -> SurvivalSuiteResult:
    """Fit Kaplan-Meier, Log-Rank, and penalized CoxPH; audit PH assumption and compute dynamic CLV.

    On very large cohorts (e.g. ~970k real Kaggle KKBox subscribers), parameter estimation and
    Schoenfeld residuals use a stratified `max_fit_rows` sample so `lifelines` stays well inside
    Colab's 12 GB RAM, while C-index and 36-month CLV score 100% of the held-out test set.
    """
    rng = np.random.default_rng(random_state)
    if len(train_df) > max_fit_rows:
        fit_idx = rng.choice(len(train_df), size=max_fit_rows, replace=False)
        train_fit_df = train_df.iloc[fit_idx].reset_index(drop=True)
    else:
        train_fit_df = train_df

    km_source = pd.concat([train_fit_df, test_df.iloc[: min(len(test_df), 40_000)]], ignore_index=True)
    km_curves, lr_stat, lr_p = fit_kaplan_meier_segments(
        km_source, duration_col=duration_col, event_col=event_col, segment_col=segment_col
    )

    X_train, means, stds, cols = _encode_cox_design(
        train_fit_df, feature_cols, categorical_cols, duration_col
    )
    X_test, _, _, _ = _encode_cox_design(
        test_df, feature_cols, categorical_cols, duration_col, means, stds, cols
    )

    cox_train = X_train.copy()
    cox_train[duration_col] = train_fit_df[duration_col].to_numpy(dtype=float)
    cox_train[event_col] = train_fit_df[event_col].to_numpy(dtype=int)

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(cox_train, duration_col=duration_col, event_col=event_col)

    risk_train = cph.predict_partial_hazard(X_train).to_numpy(dtype=float)
    risk_test = cph.predict_partial_hazard(X_test).to_numpy(dtype=float)
    c_train = float(
        concordance_index(train_fit_df[duration_col].to_numpy(), -risk_train, train_fit_df[event_col].to_numpy())
    )
    c_test = float(
        concordance_index(test_df[duration_col].to_numpy(), -risk_test, test_df[event_col].to_numpy())
    )

    summary = cph.summary[
        ["coef", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "z", "p"]
    ].copy()
    summary = summary.rename(
        columns={
            "exp(coef)": "hazard_ratio",
            "exp(coef) lower 95%": "hr_ci_lower",
            "exp(coef) upper 95%": "hr_ci_upper",
            "p": "p_value",
        }
    ).sort_values("z", key=lambda s: s.abs(), ascending=False)

    # Schoenfeld residual rank-time correlation diagnostic (subsample to <= 25k rows if large)
    sch_source = cox_train.iloc[: min(len(cox_train), 25_000)]
    schoenfeld = cph.compute_residuals(sch_source, kind="schoenfeld")
    event_times = sch_source.loc[schoenfeld.index, duration_col].to_numpy(dtype=float)
    ph_rows = []
    for col in schoenfeld.columns[:10]:
        rho, pval = spearmanr(event_times, schoenfeld[col].to_numpy(dtype=float))
        ph_rows.append({"covariate": col, "spearman_rho_time": float(rho), "p_value": float(pval)})
    ph_diag_df = pd.DataFrame(ph_rows)

    test_clv = predict_conditional_remaining_clv(
        cph=cph,
        X_design=X_test,
        current_tenure_months=test_df[duration_col].to_numpy(dtype=float),
        monthly_revenue=test_df[monthly_revenue_col].to_numpy(dtype=float),
        horizon_months=horizon_months,
        monthly_discount_rate=monthly_discount_rate,
        gross_margin=gross_margin,
    )

    return SurvivalSuiteResult(
        cph=cph,
        design_columns=cols,
        numeric_means=means,
        numeric_stds=stds,
        c_index_train=c_train,
        c_index_test=c_test,
        hazard_summary=summary,
        km_curves=km_curves,
        logrank_p_value=lr_p,
        logrank_stat=lr_stat,
        ph_diagnostic=ph_diag_df,
        test_remaining_clv=test_clv,
    )
