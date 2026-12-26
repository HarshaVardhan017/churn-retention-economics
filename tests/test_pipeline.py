"""Statistical invariant and point-in-time anti-leakage tests for churn-retention-economics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn_economics.config import EconomicsConfig, SplitConfig
from churn_economics.economics import expected_net_benefit, sweep_profit_thresholds
from churn_economics.features import build_kkbox_features_duckdb
from churn_economics.ingest import generate_kkbox_relational_logs
from churn_economics.models import expected_calibration_error, split_60_20_20, train_and_audit_models
from churn_economics.survival import run_survival_suite
from churn_economics.uplift import qini_curve_and_auuc


def test_bayes_optimal_threshold_zero_enb_identity() -> None:
    """At the theoretical Bayes cutoff p*, Expected Net Benefit must equal 0 identically."""
    cfg = EconomicsConfig(customer_value=500.0, offer_cost=50.0, contact_cost=5.0, save_rate=0.30)
    p_star = cfg.bayes_optimal_threshold
    enb_at_star = float(
        expected_net_benefit(
            y_prob=np.array([p_star]),
            customer_value=cfg.customer_value,
            offer_cost=cfg.offer_cost,
            save_rate=cfg.save_rate,
            contact_cost=cfg.contact_cost,
        )[0]
    )
    assert abs(enb_at_star) < 1e-12
    # Slightly higher risk -> strictly positive ENB; slightly lower -> strictly negative ENB
    assert float(expected_net_benefit(np.array([p_star + 0.01]), 500.0, 50.0, 0.30, 5.0)[0]) > 0.0
    assert float(expected_net_benefit(np.array([p_star - 0.01]), 500.0, 50.0, 0.30, 5.0)[0]) < 0.0


def test_duckdb_kkbox_point_in_time_anti_leakage(tmp_path: Path) -> None:
    """Injecting post-cutoff transactions and user logs must have ZERO effect on engineered features."""
    kk_dir = tmp_path / "kkbox_clean"
    generate_kkbox_relational_logs(kk_dir, n_users=300, cutoff_date=20170228, seed=7)

    # Remove all post-cutoff rows first to form a clean pre-cutoff baseline
    tx_df = pd.read_csv(kk_dir / "transactions_v2.csv")
    logs_df = pd.read_csv(kk_dir / "user_logs_v2.csv")
    tx_pre = tx_df[tx_df["transaction_date"] <= 20170228].copy()
    logs_pre = logs_df[logs_df["date"] <= 20170228].copy()
    tx_pre.to_csv(kk_dir / "transactions_v2.csv", index=False)
    logs_pre.to_csv(kk_dir / "user_logs_v2.csv", index=False)

    baseline = build_kkbox_features_duckdb(kk_dir, cutoff_date=20170228).df.sort_values("customer_id").reset_index(drop=True)

    # Now poison the raw tables with extreme post-cutoff March 2017 cancellations and listening spikes
    poison_tx = pd.DataFrame(
        {
            "msno": baseline["customer_id"].iloc[:50].to_numpy(),
            "payment_method_id": 99,
            "payment_plan_days": 365,
            "plan_list_price": 9999,
            "actual_amount_paid": 0,
            "is_auto_renew": 0,
            "transaction_date": 20170315,
            "membership_expire_date": 20180315,
            "is_cancel": 1,
        }
    )
    poison_logs = pd.DataFrame(
        {
            "msno": baseline["customer_id"].iloc[:50].to_numpy(),
            "date": 20170310,
            "num_25": 500,
            "num_50": 500,
            "num_75": 500,
            "num_985": 500,
            "num_100": 5000,
            "num_unq": 4000,
            "total_secs": 999999.0,
        }
    )
    pd.concat([tx_pre, poison_tx], ignore_index=True).to_csv(kk_dir / "transactions_v2.csv", index=False)
    pd.concat([logs_pre, poison_logs], ignore_index=True).to_csv(kk_dir / "user_logs_v2.csv", index=False)

    after_poison = build_kkbox_features_duckdb(kk_dir, cutoff_date=20170228).df.sort_values("customer_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(baseline, after_poison)


def test_split_calibration_and_survival_clv_invariants(tmp_path: Path) -> None:
    """Verify 60/20/20 split disjointness, balanced-weights ECE inflation, and positive survival CLV."""
    kk_dir = tmp_path / "kkbox_small"
    generate_kkbox_relational_logs(kk_dir, n_users=1500, cutoff_date=20170228, seed=11)
    ds = build_kkbox_features_duckdb(kk_dir, cutoff_date=20170228)

    splits = split_60_20_20(ds, SplitConfig(random_state=11))
    assert len(splits.train) + len(splits.val) + len(splits.test) == 1500
    assert abs(len(splits.train) / 1500 - 0.60) < 0.01

    suite = train_and_audit_models(ds, splits, random_state=11)
    ece_bal = float(suite.val_metrics.loc["lgbm_balanced_weights", "ece"])
    ece_unw = float(suite.val_metrics.loc["lgbm_unweighted", "ece"])
    # On ~13-20% base churn, class_weight='balanced' dramatically inflates ECE relative to unweighted GBDT
    assert ece_bal > ece_unw + 0.05

    surv = run_survival_suite(
        train_df=splits.train,
        test_df=splits.test,
        feature_cols=ds.feature_cols,
        categorical_cols=ds.categorical_cols,
        duration_col=ds.duration_col,
        event_col=ds.target_col,
        monthly_revenue_col=ds.monthly_revenue_col,
        segment_col="latest_auto_renew",
    )
    assert surv.c_index_test > 0.60
    assert np.all(np.isfinite(surv.test_remaining_clv))
    assert np.all(surv.test_remaining_clv > 0.0)


def test_qini_curve_detects_positive_heterogeneous_treatment_effect() -> None:
    """When uplift score aligns with true CATE in an RCT, Qini AUUC must exceed random targeting (> 0)."""
    rng = np.random.default_rng(99)
    n = 4000
    true_cate = rng.uniform(-0.05, 0.25, size=n)
    treatment = rng.integers(0, 2, size=n)
    base_p = 0.15
    prob = np.clip(base_p + treatment * true_cate, 0.01, 0.99)
    y = (rng.random(n) < prob).astype(int)

    _, auuc_net, uplift20 = qini_curve_and_auuc(y, treatment, true_cate)
    assert auuc_net > 10.0
    assert uplift20 > 0.12


def test_duckdb_unions_v1_history_and_v2_march_supplement(tmp_path: Path) -> None:
    """Verify official Kaggle split (v1 history <= Feb 28 + v2 March supplement) unions cleanly without leakage."""
    kk_dir = tmp_path / "kkbox_split"
    generate_kkbox_relational_logs(kk_dir, n_users=200, cutoff_date=20170228, seed=21)

    # Split transactions & user_logs into v1 (pre-Feb 15) and v2 (post-Feb 15 including March post-cutoff rows)
    tx = pd.read_csv(kk_dir / "transactions_v2.csv")
    tx[tx["transaction_date"] <= 20170215].to_csv(kk_dir / "transactions.csv", index=False)
    tx[tx["transaction_date"] > 20170215].to_csv(kk_dir / "transactions_v2.csv", index=False)

    logs = pd.read_csv(kk_dir / "user_logs_v2.csv")
    logs[logs["date"] <= 20170228].to_csv(kk_dir / "user_logs.csv", index=False)
    # Put post-cutoff March logs exclusively into user_logs_v2.csv (exact real WSDM layout!)
    march_logs = logs.iloc[:40].copy()
    march_logs["date"] = 20170312
    march_logs["total_secs"] = 888888.0
    march_logs.to_csv(kk_dir / "user_logs_v2.csv", index=False)

    ds = build_kkbox_features_duckdb(kk_dir, cutoff_date=20170228, is_real_kaggle=True)
    assert ds.name == "kkbox_kaggle"
    assert ds.is_real_observational is True
    assert len(ds.df) == 200
    assert float(ds.df["hours_30d"].sum()) > 0.0


def test_survival_suite_large_cohort_above_25k_rows() -> None:
    """Regression test: ensure CoxPH + Schoenfeld residuals never mismatch index lengths above 25k rows."""
    rng = np.random.default_rng(123)
    n = 30_000
    df = pd.DataFrame(
        {
            "tenure_months": rng.uniform(1.0, 60.0, size=n),
            "churn": rng.binomial(1, 0.10, size=n),
            "monthly_revenue": rng.uniform(15.0, 80.0, size=n),
            "latest_auto_renew": rng.choice(["0", "1"], size=n),
            "hours_30d": rng.exponential(10.0, size=n),
        }
    )
    res = run_survival_suite(
        train_df=df.iloc[:26_000].reset_index(drop=True),
        test_df=df.iloc[26_000:].reset_index(drop=True),
        feature_cols=["tenure_months", "monthly_revenue", "latest_auto_renew", "hours_30d"],
        categorical_cols=["latest_auto_renew"],
        segment_col="latest_auto_renew",
        max_fit_rows=25_500,
    )
    assert len(res.test_remaining_clv) == 4_000
    assert not res.ph_diagnostic.empty


