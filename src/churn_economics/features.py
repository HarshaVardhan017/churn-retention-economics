"""Leakage-safe point-in-time feature engineering (DuckDB out-of-core for KKBox + Telco)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


@dataclass
class PreparedDataset:
    name: str
    is_real_observational: bool
    df: pd.DataFrame
    feature_cols: list[str]
    categorical_cols: list[str]
    numeric_cols: list[str]
    target_col: str = "churn"
    duration_col: str = "tenure_months"
    monthly_revenue_col: str = "monthly_revenue"
    id_col: str = "customer_id"


def _resolve_kkbox_file(kkbox_dir: Path, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        p = kkbox_dir / name
        if p.exists():
            return p.as_posix()
    raise FileNotFoundError(f"None of {candidates} found in {kkbox_dir}")


def _resolve_kkbox_file_list(kkbox_dir: Path, candidates: tuple[str, ...]) -> str:
    """Return DuckDB list literal of ALL matching files (e.g. v1 base + v2 March supplement)."""
    found = [(kkbox_dir / name).as_posix() for name in candidates if (kkbox_dir / name).exists()]
    if not found:
        raise FileNotFoundError(f"None of {candidates} found in {kkbox_dir}")
    quoted = ", ".join(f"'{p}'" for p in found)
    return f"[{quoted}]"


def build_kkbox_features_duckdb(
    kkbox_dir: Path,
    cutoff_date: int = 20170228,
    is_real_kaggle: bool = False,
    memory_limit: str = "7GB",
) -> PreparedDataset:
    """Aggregate multi-million-row KKBox relational logs in DuckDB with strict temporal cutoff.

    Handles both single-file logs AND the official Kaggle WSDM split where `transactions.csv` /
    `user_logs.csv` hold history up to 2017-02-28 while `transactions_v2.csv` / `user_logs_v2.csv`
    contain the March 2017 supplement.

    Point-in-time invariance guarantee:
    Every `transactions` row with `transaction_date > cutoff_date` and every `user_logs`
    row with `date > cutoff_date` is excluded inside SQL BEFORE aggregation.
    """
    has_train_v2 = (kkbox_dir / "train_v2.csv").exists()
    train_path = _resolve_kkbox_file(kkbox_dir, ("train_v2.csv", "train.csv"))
    if not has_train_v2 and cutoff_date == 20170228:
        # Original `train.csv` predicts Feb 2017 churn, so snapshot cutoff is Jan 31, 2017
        cutoff_date = 20170131

    members_path = _resolve_kkbox_file(kkbox_dir, ("members_v3.csv", "members.csv"))
    tx_paths_sql = _resolve_kkbox_file_list(kkbox_dir, ("transactions.csv", "transactions_v2.csv"))
    logs_paths_sql = _resolve_kkbox_file_list(kkbox_dir, ("user_logs.csv", "user_logs_v2.csv"))

    cutoff_str = f"{str(cutoff_date)[:4]}-{str(cutoff_date)[4:6]}-{str(cutoff_date)[6:8]}"
    min_log_dt = pd.Timestamp(cutoff_str) - pd.Timedelta(days=91)
    min_log_int = int(min_log_dt.strftime("%Y%m%d"))

    query = f"""
    WITH cutoff AS (
        SELECT DATE '{cutoff_str}' AS cutoff_dt, {int(cutoff_date)} AS cutoff_int, {min_log_int} AS min_log_int
    ),
    tx_clean AS (
        SELECT
            t.msno,
            CAST(t.payment_method_id AS INTEGER) AS payment_method_id,
            CAST(t.payment_plan_days AS DOUBLE) AS payment_plan_days,
            CAST(t.plan_list_price AS DOUBLE) AS plan_list_price,
            CAST(t.actual_amount_paid AS DOUBLE) AS actual_amount_paid,
            CAST(t.is_auto_renew AS INTEGER) AS is_auto_renew,
            CAST(t.is_cancel AS INTEGER) AS is_cancel,
            TRY_STRPTIME(CAST(t.transaction_date AS VARCHAR), '%Y%m%d')::DATE AS tx_dt,
            TRY_STRPTIME(CAST(t.membership_expire_date AS VARCHAR), '%Y%m%d')::DATE AS exp_dt
        FROM read_csv_auto({tx_paths_sql}, union_by_name=true) t, cutoff c
        WHERE CAST(t.transaction_date AS INTEGER) <= c.cutoff_int
    ),
    tx_agg AS (
        SELECT
            msno,
            COUNT(*) AS tx_count,
            COUNT(DISTINCT payment_method_id) AS distinct_payment_methods,
            AVG(is_auto_renew) AS auto_renew_share,
            ARG_MAX(is_auto_renew, tx_dt) AS latest_auto_renew,
            ARG_MAX(payment_method_id, tx_dt) AS latest_payment_method,
            ARG_MAX(payment_plan_days, tx_dt) AS latest_plan_days,
            ARG_MAX(plan_list_price, tx_dt) AS latest_list_price,
            ARG_MAX(actual_amount_paid, tx_dt) AS latest_amount_paid,
            SUM(is_cancel) AS prior_cancel_count,
            SUM(actual_amount_paid) AS cumulative_spend,
            AVG(
                CASE WHEN plan_list_price > 0
                     THEN GREATEST(plan_list_price - actual_amount_paid, 0.0) / plan_list_price
                     ELSE 0.0 END
            ) AS avg_discount_ratio,
            AVG(CASE WHEN actual_amount_paid < plan_list_price THEN 1.0 ELSE 0.0 END) AS promo_tx_share,
            DATE_DIFF('day', (SELECT cutoff_dt FROM cutoff), MAX(exp_dt)) AS days_to_expiry_at_cutoff
        FROM tx_clean
        GROUP BY msno
    ),
    logs_clean AS (
        SELECT
            l.msno,
            TRY_STRPTIME(CAST(l.date AS VARCHAR), '%Y%m%d')::DATE AS log_dt,
            DATE_DIFF('day', TRY_STRPTIME(CAST(l.date AS VARCHAR), '%Y%m%d')::DATE, c.cutoff_dt) AS days_ago,
            CAST(l.num_25 AS DOUBLE) AS num_25,
            CAST(l.num_50 AS DOUBLE) AS num_50,
            CAST(l.num_75 AS DOUBLE) AS num_75,
            CAST(l.num_985 AS DOUBLE) AS num_985,
            CAST(l.num_100 AS DOUBLE) AS num_100,
            CAST(l.num_unq AS DOUBLE) AS num_unq,
            GREATEST(CAST(l.total_secs AS DOUBLE), 0.0) AS total_secs
        FROM read_csv_auto({logs_paths_sql}, union_by_name=true) l, cutoff c
        WHERE CAST(l.date AS INTEGER) >= c.min_log_int
          AND CAST(l.date AS INTEGER) <= c.cutoff_int
          AND l.msno IN (SELECT msno FROM read_csv_auto('{train_path}'))
    ),
    logs_agg AS (
        SELECT
            msno,
            COUNT(*) FILTER (WHERE days_ago < 7) AS active_days_7d,
            COUNT(*) FILTER (WHERE days_ago < 30) AS active_days_30d,
            COUNT(*) FILTER (WHERE days_ago < 90) AS active_days_90d,
            COALESCE(SUM(total_secs) FILTER (WHERE days_ago < 7), 0.0) / 3600.0 AS hours_7d,
            COALESCE(SUM(total_secs) FILTER (WHERE days_ago < 30), 0.0) / 3600.0 AS hours_30d,
            COALESCE(SUM(total_secs) FILTER (WHERE days_ago < 90), 0.0) / 3600.0 AS hours_90d,
            COALESCE(SUM(total_secs) FILTER (WHERE days_ago >= 30 AND days_ago < 90), 0.0) / 3600.0 AS hours_prev60d,
            COALESCE(AVG(num_unq) FILTER (WHERE days_ago < 30), 0.0) AS avg_unique_tracks_30d,
            COALESCE(
                SUM(num_100) FILTER (WHERE days_ago < 30)
                / NULLIF(SUM(num_25 + num_50 + num_75 + num_985 + num_100) FILTER (WHERE days_ago < 30), 0.0),
                0.0
            ) AS completion_rate_30d,
            COALESCE(
                SUM(num_25) FILTER (WHERE days_ago < 30)
                / NULLIF(SUM(num_25 + num_50 + num_75 + num_985 + num_100) FILTER (WHERE days_ago < 30), 0.0),
                0.0
            ) AS skip_rate_30d,
            MIN(days_ago) AS days_since_last_listen
        FROM logs_clean
        GROUP BY msno
    )
    SELECT
        tr.msno AS customer_id,
        CAST(tr.is_churn AS INTEGER) AS churn,
        COALESCE(CAST(m.city AS VARCHAR), 'unknown') AS city,
        CASE
            WHEN m.bd IS NULL OR CAST(m.bd AS INTEGER) < 12 OR CAST(m.bd AS INTEGER) > 85 THEN -1
            ELSE CAST(m.bd AS INTEGER)
        END AS age_clean,
        CASE
            WHEN m.gender IS NULL OR TRIM(CAST(m.gender AS VARCHAR)) = '' THEN 'unknown'
            ELSE LOWER(TRIM(CAST(m.gender AS VARCHAR)))
        END AS gender,
        COALESCE(CAST(m.registered_via AS VARCHAR), 'unknown') AS registered_via,
        GREATEST(
            DATE_DIFF(
                'day',
                COALESCE(
                    TRY_STRPTIME(CAST(m.registration_init_time AS VARCHAR), '%Y%m%d')::DATE,
                    (SELECT cutoff_dt FROM cutoff) - INTERVAL 90 DAY
                ),
                (SELECT cutoff_dt FROM cutoff)
            ) / 30.4375,
            0.5
        ) AS tenure_months,
        COALESCE(tx.tx_count, 0) AS tx_count,
        COALESCE(tx.distinct_payment_methods, 0) AS distinct_payment_methods,
        COALESCE(tx.auto_renew_share, 0.0) AS auto_renew_share,
        COALESCE(tx.latest_auto_renew, 0) AS latest_auto_renew,
        COALESCE(CAST(tx.latest_payment_method AS VARCHAR), 'unknown') AS latest_payment_method,
        COALESCE(tx.latest_plan_days, 30.0) AS latest_plan_days,
        COALESCE(tx.prior_cancel_count, 0) AS prior_cancel_count,
        COALESCE(tx.cumulative_spend, 0.0) AS cumulative_spend,
        COALESCE(tx.avg_discount_ratio, 0.0) AS avg_discount_ratio,
        COALESCE(tx.promo_tx_share, 0.0) AS promo_tx_share,
        COALESCE(tx.days_to_expiry_at_cutoff, 0) AS days_to_expiry_at_cutoff,
        -- Convert NT$ ~149/month plan price into USD-equivalent ~$15-50 scale or keep normalized monthly revenue
        GREATEST(
            COALESCE(tx.latest_amount_paid, 149.0) * (30.0 / GREATEST(COALESCE(tx.latest_plan_days, 30.0), 7.0)) / 3.0,
            5.0
        ) AS monthly_revenue,
        COALESCE(lg.active_days_7d, 0) AS active_days_7d,
        COALESCE(lg.active_days_30d, 0) AS active_days_30d,
        COALESCE(lg.active_days_90d, 0) AS active_days_90d,
        COALESCE(lg.hours_7d, 0.0) AS hours_7d,
        COALESCE(lg.hours_30d, 0.0) AS hours_30d,
        COALESCE(lg.hours_90d, 0.0) AS hours_90d,
        -- Engagement velocity / decay slope: recent 30d pace vs prior 60d monthly pace
        (COALESCE(lg.hours_30d, 0.0) + 0.5)
            / ((COALESCE(lg.hours_prev60d, 0.0) / 2.0) + 0.5) AS engagement_decay_ratio,
        (COALESCE(lg.hours_7d, 0.0) * (30.0 / 7.0) + 0.25)
            / (COALESCE(lg.hours_30d, 0.0) + 0.25) AS short_term_velocity_7d_30d,
        COALESCE(lg.avg_unique_tracks_30d, 0.0) AS avg_unique_tracks_30d,
        COALESCE(lg.completion_rate_30d, 0.0) AS completion_rate_30d,
        COALESCE(lg.skip_rate_30d, 0.0) AS skip_rate_30d,
        COALESCE(lg.days_since_last_listen, 90) AS days_since_last_listen
    FROM read_csv_auto('{train_path}') tr
    LEFT JOIN read_csv_auto('{members_path}') m ON tr.msno = m.msno
    LEFT JOIN tx_agg tx ON tr.msno = tx.msno
    LEFT JOIN logs_agg lg ON tr.msno = lg.msno
    """

    tmp_dir = (kkbox_dir / "_duckdb_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"SET memory_limit = '{memory_limit}';")
        con.execute(f"SET temp_directory = '{tmp_dir.as_posix()}';")
        con.execute("SET preserve_insertion_order = false;")
        df = con.execute(query).df()
    finally:
        con.close()

    categorical_cols = ["city", "gender", "registered_via", "latest_payment_method"]
    exclude = {"customer_id", "churn"}
    feature_cols = [c for c in df.columns if c not in exclude]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    label = "kkbox_kaggle" if is_real_kaggle else "kkbox_relational_benchmark"
    return PreparedDataset(
        name=label,
        is_real_observational=is_real_kaggle,
        df=df,
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
    )


def build_telco_features(raw_df: pd.DataFrame) -> PreparedDataset:
    """Clean IBM Telco Customer Churn dataset and engineer domain features."""
    df = raw_df.copy()
    df["customer_id"] = df["customerID"].astype(str)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce").fillna(0.0)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").astype(float)
    df["tenure_months"] = np.maximum(pd.to_numeric(df["tenure"], errors="coerce").fillna(0.0).astype(float), 0.5)
    df["monthly_revenue"] = df["MonthlyCharges"]
    df["churn"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)

    # Domain interaction features
    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    df["active_service_count"] = sum((df[c].astype(str) == "Yes").astype(int) for c in service_cols)
    df["has_support_or_security"] = (
        (df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")
    ).astype(int)
    df["charge_per_service"] = df["MonthlyCharges"] / (df["active_service_count"] + 1.0)
    # Deviation between cumulative total charges and tenure * current monthly rate (captures price hikes/promos)
    df["historical_rate_delta"] = df["MonthlyCharges"] - (df["TotalCharges"] / df["tenure_months"])

    categorical_cols = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]
    numeric_cols = [
        "SeniorCitizen",
        "tenure_months",
        "MonthlyCharges",
        "TotalCharges",
        "active_service_count",
        "has_support_or_security",
        "charge_per_service",
        "historical_rate_delta",
    ]
    feature_cols = categorical_cols + numeric_cols

    keep_cols = ["customer_id", "churn", "monthly_revenue"] + [
        c for c in feature_cols if c not in {"customer_id", "churn", "monthly_revenue"}
    ]
    return PreparedDataset(
        name="ibm_telco",
        is_real_observational=True,
        df=df[keep_cols].copy(),
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
    )
