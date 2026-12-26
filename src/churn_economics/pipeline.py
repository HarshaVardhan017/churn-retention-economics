"""End-to-end execution pipeline across Telco, KKBox (DuckDB), and Hillstrom 64k RCT."""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from churn_economics.config import EconomicsConfig, ProjectPaths, SplitConfig
from churn_economics.economics import (
    customer_campaign_payoff,
    evaluate_campaign_on_test,
    run_144_cell_sensitivity,
    sweep_profit_thresholds,
)
from churn_economics.explain import (
    compute_shap_summary_and_drivers,
    grouped_permutation_importance,
)
from churn_economics.features import (
    PreparedDataset,
    build_kkbox_features_duckdb,
    build_telco_features,
)
from churn_economics.ingest import ensure_kkbox_data, fetch_hillstrom, fetch_telco
from churn_economics.models import (
    compute_classification_metrics,
    split_60_20_20,
    train_and_audit_models,
)
from churn_economics.plots import (
    plot_calibration_audit,
    plot_feature_drivers,
    plot_profit_curve,
    plot_sensitivity_heatmap,
    plot_survival_and_clv,
    plot_uplift_qini_and_segments,
)
from churn_economics.survival import run_survival_suite
from churn_economics.uplift import run_hillstrom_uplift_suite


def _feature_groups_for(dataset: PreparedDataset) -> dict[str, list[str]]:
    if dataset.name == "ibm_telco":
        return {
            "Tenure + TotalCharges (joint)": ["tenure_months", "TotalCharges", "historical_rate_delta"],
            "Contract Type": ["Contract"],
            "MonthlyCharges + Rate": ["MonthlyCharges", "charge_per_service"],
            "InternetService": ["InternetService"],
            "Security & TechSupport": ["OnlineSecurity", "TechSupport", "has_support_or_security"],
            "PaymentMethod": ["PaymentMethod"],
            "PaperlessBilling": ["PaperlessBilling"],
            "Streaming Bundle": ["StreamingTV", "StreamingMovies", "active_service_count"],
        }
    return {
        "Engagement Volume (7d/30d/90d)": ["hours_7d", "hours_30d", "hours_90d", "active_days_30d", "active_days_90d"],
        "Engagement Decay & Recency": ["engagement_decay_ratio", "short_term_velocity_7d_30d", "days_since_last_listen"],
        "Auto-Renew Lock-in": ["latest_auto_renew", "auto_renew_share", "latest_payment_method"],
        "Prior Cancellation History": ["prior_cancel_count"],
        "Tenure & Billing Cycles": ["tenure_months", "tx_count", "cumulative_spend"],
        "Plan Length & Expiry Window": ["latest_plan_days", "days_to_expiry_at_cutoff"],
        "Promo & Discount Dependency": ["avg_discount_ratio", "promo_tx_share"],
        "Track Completion & Skips": ["completion_rate_30d", "skip_rate_30d", "avg_unique_tracks_30d"],
    }


def run_churn_track(
    dataset: PreparedDataset,
    segment_col: str,
    title_prefix: str,
    paths: ProjectPaths,
    split_cfg: SplitConfig,
    econ_cfg: EconomicsConfig,
) -> dict[str, Any]:
    """Run full 60/20/20 classification, calibration, profit, survival-CLV, and SHAP track."""
    splits = split_60_20_20(dataset, split_cfg)
    suite = train_and_audit_models(dataset, splits, random_state=split_cfg.random_state)

    X_val = splits.val[dataset.feature_cols]
    y_val = splits.val[dataset.target_col].to_numpy()
    X_test = splits.test[dataset.feature_cols]
    y_test = splits.test[dataset.target_col].to_numpy()

    # Calibration audit curves on validation
    val_probs = {name: mdl.predict_proba(X_val)[:, 1] for name, mdl in suite.models.items()}
    val_eces = {name: float(suite.val_metrics.loc[name, "ece"]) for name in suite.models}
    plot_calibration_audit(
        y_val=y_val,
        prob_by_model=val_probs,
        ece_by_model=val_eces,
        out_path=paths.figures_dir / f"calibration_audit_{dataset.name}.png",
        title_prefix=title_prefix,
    )

    # Survival analysis & conditional 36-month CLV (fit on train, evaluate on test)
    surv = run_survival_suite(
        train_df=splits.train,
        test_df=splits.test,
        feature_cols=dataset.feature_cols,
        categorical_cols=dataset.categorical_cols,
        duration_col=dataset.duration_col,
        event_col=dataset.target_col,
        monthly_revenue_col=dataset.monthly_revenue_col,
        segment_col=segment_col,
        horizon_months=econ_cfg.clv_horizon_months,
        monthly_discount_rate=econ_cfg.monthly_discount_rate,
        gross_margin=econ_cfg.gross_margin,
    )
    plot_survival_and_clv(
        km_curves=surv.km_curves,
        clv_values=surv.test_remaining_clv,
        logrank_p=surv.logrank_p_value,
        c_index_test=surv.c_index_test,
        out_path=paths.figures_dir / f"survival_and_clv_{dataset.name}.png",
        title_prefix=title_prefix,
    )

    # Profit threshold sweep on VALIDATION only
    p_val_selected = suite.selected_model.predict_proba(X_val)[:, 1]
    curve_df, val_opt_threshold = sweep_profit_thresholds(y_val, p_val_selected, econ_cfg)
    blanket_val = float(
        np.sum(
            customer_campaign_payoff(
                y_val, econ_cfg.customer_value, econ_cfg.offer_cost, econ_cfg.save_rate, econ_cfg.contact_cost
            )
        )
    )
    plot_profit_curve(
        curve_df=curve_df,
        best_threshold=val_opt_threshold,
        bayes_threshold=econ_cfg.bayes_optimal_threshold,
        blanket_val_profit=blanket_val,
        out_path=paths.figures_dir / f"profit_curve_{dataset.name}.png",
        title_prefix=title_prefix,
    )

    # Also quantify how much profit is lost if one naively applies Bayes cutoff to `class_weight='balanced'`!
    p_test_selected = suite.selected_model.predict_proba(X_test)[:, 1]
    p_test_balanced = suite.models["lgbm_balanced_weights"].predict_proba(X_test)[:, 1]
    test_metrics_selected = compute_classification_metrics(y_test, p_test_selected)
    test_metrics_balanced = compute_classification_metrics(y_test, p_test_balanced)

    campaign_eval = evaluate_campaign_on_test(
        y_test=y_test,
        p_test=p_test_selected,
        locked_val_threshold=val_opt_threshold,
        cfg=econ_cfg,
        individual_clv=surv.test_remaining_clv,
    )
    # Naive balanced-weights profit if using theoretical Bayes threshold without recalibrating
    payoffs_test = customer_campaign_payoff(
        y_test, econ_cfg.customer_value, econ_cfg.offer_cost, econ_cfg.save_rate, econ_cfg.contact_cost
    )
    uncalibrated_balanced_profit = float(np.sum(payoffs_test[p_test_balanced >= econ_cfg.bayes_optimal_threshold]))

    # 144-cell stress test on held-out test set
    sens_df, sens_summary = run_144_cell_sensitivity(
        y_test=y_test,
        p_test=p_test_selected,
        locked_threshold=val_opt_threshold,
        cfg=econ_cfg,
    )
    plot_sensitivity_heatmap(
        grid_df=sens_df,
        out_path=paths.figures_dir / f"sensitivity_heatmap_{dataset.name}.png",
        title_prefix=title_prefix,
    )

    # Collinearity-aware grouped permutation importance (cap evaluation slice at 25k rows on 970k KKBox)
    if len(X_test) > 25_000:
        rng_perm = np.random.default_rng(split_cfg.random_state)
        perm_slice = rng_perm.choice(len(X_test), size=25_000, replace=False)
        X_perm_eval = X_test.iloc[perm_slice].reset_index(drop=True)
        y_perm_eval = y_test[perm_slice]
    else:
        X_perm_eval = X_test
        y_perm_eval = y_test

    perm_df = grouped_permutation_importance(
        model=suite.selected_model,
        X_test=X_perm_eval,
        y_test=y_perm_eval,
        feature_groups=_feature_groups_for(dataset),
        n_repeats=10,
        random_state=split_cfg.random_state,
    )
    shap_sample = X_test.iloc[: min(800, len(X_test))].reset_index(drop=True)
    shap_global_df, local_drivers, _, _ = compute_shap_summary_and_drivers(
        lgbm_pipeline=suite.unweighted_lgbm_pipeline,
        X_explain=shap_sample,
        raw_feature_cols=dataset.feature_cols,
        top_k=3,
    )
    plot_feature_drivers(
        perm_df=perm_df,
        shap_df=shap_global_df,
        out_path=paths.figures_dir / f"feature_drivers_{dataset.name}.png",
        title_prefix=title_prefix,
    )

    # Persist scored test customers table for Streamlit customer-level drill-down (cap at 5,000 rows for Git size)
    max_saved_rows = min(5_000, len(splits.test))
    scored_customers = splits.test.iloc[:max_saved_rows][
        [dataset.id_col, dataset.target_col, dataset.duration_col, dataset.monthly_revenue_col]
    ].copy()
    p_sub = p_test_selected[:max_saved_rows]
    clv_sub = surv.test_remaining_clv[:max_saved_rows]
    scored_customers["churn_prob"] = p_sub
    scored_customers["remaining_clv_36m"] = clv_sub
    scored_customers["targeted_static_policy"] = (p_sub >= val_opt_threshold).astype(int)
    scored_customers["expected_net_benefit_dynamic"] = (
        p_sub * econ_cfg.save_rate * (clv_sub - econ_cfg.offer_cost)
        - (1.0 - p_sub) * econ_cfg.offer_cost
    )
    scored_customers["top_shap_drivers"] = [
        json.dumps(local_drivers[i], default=str) if i < len(local_drivers) else "[]"
        for i in range(len(scored_customers))
    ]
    scored_customers.to_csv(paths.metrics_dir / f"scored_test_{dataset.name}.csv", index=False)
    sens_df.to_csv(paths.metrics_dir / f"sensitivity_{dataset.name}.csv", index=False)
    curve_df.to_csv(paths.metrics_dir / f"profit_curve_{dataset.name}.csv", index=False)
    surv.hazard_summary.head(15).to_csv(paths.metrics_dir / f"cox_hazards_{dataset.name}.csv")

    return {
        "dataset_name": dataset.name,
        "is_real_observational": dataset.is_real_observational,
        "n_total": int(len(dataset.df)),
        "n_train": int(len(splits.train)),
        "n_val": int(len(splits.val)),
        "n_test": int(len(splits.test)),
        "base_churn_rate": float(dataset.df[dataset.target_col].mean()),
        "selected_model": suite.selected_model_name,
        "validation_model_comparison": suite.val_metrics.reset_index().to_dict(orient="records"),
        "test_metrics_selected": test_metrics_selected,
        "test_metrics_balanced_weights": test_metrics_balanced,
        "campaign_economics": {
            "val_locked_threshold": campaign_eval.threshold_used,
            "bayes_theoretical_threshold": campaign_eval.bayes_threshold,
            "targeted_share": campaign_eval.targeted_share,
            "precision_at_threshold": campaign_eval.precision_at_threshold,
            "recall_at_threshold": campaign_eval.recall_at_threshold,
            "model_profit": campaign_eval.model_profit,
            "model_profit_ci_90": list(campaign_eval.model_profit_ci),
            "blanket_profit": campaign_eval.blanket_profit,
            "blanket_profit_ci_90": list(campaign_eval.blanket_profit_ci),
            "swing_vs_blanket": campaign_eval.swing_vs_blanket,
            "swing_ci_90": list(campaign_eval.swing_ci),
            "profit_per_customer_scored": campaign_eval.profit_per_customer,
            "uncalibrated_balanced_weights_profit_at_bayes_cutoff": uncalibrated_balanced_profit,
            "dynamic_survival_clv_policy_profit": campaign_eval.dynamic_clv_policy_profit,
            "uniform_cutoff_under_heterogeneous_clv_profit": campaign_eval.dynamic_clv_static_threshold_profit,
        },
        "sensitivity_144_cells": sens_summary,
        "survival": {
            "cox_c_index_train": surv.c_index_train,
            "cox_c_index_test": surv.c_index_test,
            "logrank_stat": surv.logrank_stat,
            "logrank_p_value": surv.logrank_p_value,
            "median_remaining_clv_36m": float(np.median(surv.test_remaining_clv)),
            "mean_remaining_clv_36m": float(np.mean(surv.test_remaining_clv)),
            "top_hazard_ratios": surv.hazard_summary.head(8).reset_index().to_dict(orient="records"),
            "ph_schoenfeld_check": surv.ph_diagnostic.to_dict(orient="records"),
        },
        "top_grouped_permutation_importance": perm_df.to_dict(orient="records"),
        "top_shap_features": shap_global_df.head(10).to_dict(orient="records"),
    }


def run_all(kkbox_users: int = 12_000) -> dict[str, Any]:
    paths = ProjectPaths().ensure()
    split_cfg = SplitConfig()
    econ_cfg = EconomicsConfig()

    print("[1/3] Running Track A: Real IBM Telco Observational Benchmark (7,043 customers)...")
    telco_raw = fetch_telco(paths.raw_dir)
    telco_ds = build_telco_features(telco_raw)
    telco_res = run_churn_track(
        dataset=telco_ds,
        segment_col="Contract",
        title_prefix="IBM Telco (Real)",
        paths=paths,
        split_cfg=split_cfg,
        econ_cfg=econ_cfg,
    )

    print("[2/3] Running Track B: WSDM KKBox Out-of-Core DuckDB Relational Log Pipeline...")
    kkbox_dir, is_real_kkbox = ensure_kkbox_data(paths.raw_dir, mode="auto", n_users=kkbox_users)
    kkbox_ds = build_kkbox_features_duckdb(kkbox_dir, cutoff_date=20170228, is_real_kaggle=is_real_kkbox)
    kkbox_title = "KKBox Kaggle (Real)" if is_real_kkbox else "KKBox Relational Logs (DuckDB)"
    kkbox_res = run_churn_track(
        dataset=kkbox_ds,
        segment_col="latest_auto_renew",
        title_prefix=kkbox_title,
        paths=paths,
        split_cfg=split_cfg,
        econ_cfg=econ_cfg,
    )

    print("[3/3] Running Track C: Kevin Hillstrom 64,000-Customer Real RCT Causal Uplift...")
    hillstrom_raw = fetch_hillstrom(paths.raw_dir)
    uplift_res = run_hillstrom_uplift_suite(
        hillstrom_raw,
        target_col="visit",
        conversion_value=45.0,
        contact_cost=2.0,
        random_state=split_cfg.random_state,
    )
    plot_uplift_qini_and_segments(
        qini_curves=uplift_res.qini_curves,
        segment_df=uplift_res.segment_breakdown,
        out_path=paths.figures_dir / "hillstrom_uplift_qini.png",
    )
    uplift_res.roi_comparison.to_csv(paths.metrics_dir / "hillstrom_uplift_roi.csv", index=False)
    uplift_res.segment_breakdown.to_csv(paths.metrics_dir / "hillstrom_causal_segments.csv", index=False)

    summary = {
        "economics_assumptions": {
            "customer_value": econ_cfg.customer_value,
            "offer_cost": econ_cfg.offer_cost,
            "contact_cost": econ_cfg.contact_cost,
            "save_rate": econ_cfg.save_rate,
            "bayes_optimal_threshold": econ_cfg.bayes_optimal_threshold,
            "clv_horizon_months": econ_cfg.clv_horizon_months,
            "monthly_discount_rate": econ_cfg.monthly_discount_rate,
            "gross_margin": econ_cfg.gross_margin,
        },
        "telco": telco_res,
        "kkbox": kkbox_res,
        "hillstrom_uplift": {
            "n_total_rct": int(len(hillstrom_raw)),
            "observed_test_ate": uplift_res.ate_observed_test,
            "best_learner_by_val_auuc": uplift_res.best_learner,
            "learner_comparison": uplift_res.learner_metrics.to_dict(orient="records"),
            "causal_segments": uplift_res.segment_breakdown.to_dict(orient="records"),
            "policy_roi_comparison": uplift_res.roi_comparison.to_dict(orient="records"),
        },
    }

    summary_path = paths.metrics_dir / "summary_results.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! Results written to {summary_path} and figures to {paths.figures_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Churn, Survival-CLV, SHAP, and RCT Uplift pipeline.")
    parser.add_argument("--kkbox-users", type=int, default=12_000, help="Subscribers for KKBox benchmark if Kaggle files absent")
    args = parser.parse_args()
    run_all(kkbox_users=args.kkbox_users)


if __name__ == "__main__":
    main()
