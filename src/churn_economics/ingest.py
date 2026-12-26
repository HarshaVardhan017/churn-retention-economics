"""Data ingestion for IBM Telco, Kevin Hillstrom RCT, and WSDM KKBox relational logs."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests

TELCO_URLS = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/plotly/datasets/master/telco-customer-churn-by-IBM.csv",
)

HILLSTROM_URLS = (
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
    "https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
)


def _download_with_fallback(urls: tuple[str, ...], dest: Path, timeout: int = 45) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest

    errors: list[str] = []
    headers = {"User-Agent": "churn-retention-economics/0.1 (research benchmark)"}
    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            if len(resp.content) < 10_000:
                raise ValueError(f"Payload unexpectedly small ({len(resp.content)} bytes)")
            dest.write_bytes(resp.content)
            return dest
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {exc}")

    raise RuntimeError(f"Failed to download {dest.name}. Attempts:\n" + "\n".join(errors))


def fetch_telco(raw_dir: Path) -> pd.DataFrame:
    """Download and load the real IBM Telco Customer Churn dataset (7,043 customers)."""
    csv_path = _download_with_fallback(TELCO_URLS, raw_dir / "telco_churn.csv")
    df = pd.read_csv(csv_path)
    if len(df) < 7000 or "Churn" not in df.columns:
        raise ValueError(f"Unexpected Telco schema or row count: {df.shape}")
    return df


def fetch_hillstrom(raw_dir: Path) -> pd.DataFrame:
    """Download and load Kevin Hillstrom's 64,000-customer E-Mail Analytics RCT."""
    csv_path = _download_with_fallback(HILLSTROM_URLS, raw_dir / "hillstrom_rct.csv")
    df = pd.read_csv(csv_path)
    required = {"segment", "visit", "conversion", "spend", "recency", "history"}
    missing = required - set(df.columns)
    if len(df) != 64_000 or missing:
        raise ValueError(f"Unexpected Hillstrom RCT dataset: shape={df.shape}, missing={missing}")
    return df


def has_real_kkbox_files(kkbox_dir: Path) -> bool:
    """Check whether real Kaggle WSDM KKBox files exist in `data/raw/kkbox/`."""
    has_train = (kkbox_dir / "train_v2.csv").exists() or (kkbox_dir / "train.csv").exists()
    has_members = (kkbox_dir / "members_v3.csv").exists() or (kkbox_dir / "members.csv").exists()
    has_tx = (kkbox_dir / "transactions_v2.csv").exists() or (kkbox_dir / "transactions.csv").exists()
    has_logs = (kkbox_dir / "user_logs_v2.csv").exists() or (kkbox_dir / "user_logs.csv").exists()
    return bool(has_train and has_members and has_tx and has_logs)


def download_kkbox_via_kaggle(kkbox_dir: Path) -> Path:
    """Download official KKBox competition files using the Kaggle CLI if configured."""
    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        raise RuntimeError(
            "Kaggle CLI not found. Install `pip install kaggle`, accept rules at "
            "https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules, "
            "place `~/.kaggle/kaggle.json`, and re-run."
        )
    kkbox_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [kaggle_exe, "competitions", "download", "-c", "kkbox-churn-prediction-challenge", "-p", str(kkbox_dir)],
        check=True,
    )
    return kkbox_dir


def generate_kkbox_relational_logs(
    kkbox_dir: Path,
    n_users: int = 12_000,
    cutoff_date: int = 20170228,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate schema-exact WSDM KKBox multi-table relational logs for out-of-core DuckDB testing.

    Creates the 4 exact Kaggle WSDM tables (`train_v2.csv`, `members_v3.csv`,
    `transactions_v2.csv`, `user_logs_v2.csv`) with ~500k+ daily streaming rows,
    realistic temporal engagement decay prior to churn, auto-renew lock-in,
    plan discounts, AND post-cutoff March 2017 transactions to test point-in-time
    leakage prevention.
    """
    kkbox_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": kkbox_dir / "train_v2.csv",
        "members": kkbox_dir / "members_v3.csv",
        "transactions": kkbox_dir / "transactions_v2.csv",
        "user_logs": kkbox_dir / "user_logs_v2.csv",
        "marker": kkbox_dir / "_SYNTHETIC_KKBOX_SCHEMA_BENCHMARK.txt",
    }
    if all(p.exists() for p in paths.values()):
        return paths

    rng = np.random.default_rng(seed)
    msnos = np.array([f"msno_{i:06d}" for i in range(n_users)])

    # 1. Members table (`members_v3.csv`)
    cities = rng.choice([1, 4, 5, 6, 13, 15, 22], size=n_users, p=[0.32, 0.12, 0.14, 0.10, 0.16, 0.08, 0.08])
    ages = np.where(rng.random(n_users) < 0.18, 0, rng.integers(16, 58, size=n_users))  # KKBox has ~20% 0/missing bd
    genders = rng.choice(["male", "female", ""], size=n_users, p=[0.42, 0.40, 0.18])
    registered_via = rng.choice([3, 4, 7, 9], size=n_users, p=[0.20, 0.25, 0.38, 0.17])
    tenure_days = rng.integers(45, 1600, size=n_users)

    cutoff_ts = pd.Timestamp("2017-02-28")
    reg_dates = [
        int((cutoff_ts - pd.Timedelta(days=int(td))).strftime("%Y%m%d"))
        for td in tenure_days
    ]
    members_df = pd.DataFrame(
        {
            "msno": msnos,
            "city": cities,
            "bd": ages,
            "gender": genders,
            "registered_via": registered_via,
            "registration_init_time": reg_dates,
        }
    )

    # Latent user propensity & subscription structure
    is_auto_renew_user = (registered_via == 7) | (rng.random(n_users) < 0.45)
    plan_choice = rng.choice([30, 90, 180, 365], size=n_users, p=[0.76, 0.10, 0.06, 0.08])
    list_price_map = {30: 149, 90: 447, 180: 894, 365: 1788}
    base_price = np.array([list_price_map[int(p)] for p in plan_choice])
    has_discount = rng.random(n_users) < 0.22
    actual_paid = np.where(has_discount, np.round(base_price * 0.80).astype(int), base_price)
    payment_method = np.where(is_auto_renew_user, rng.choice([36, 40, 41], size=n_users), rng.choice([29, 32, 38], size=n_users))

    # Engagement baseline and recent 30d decay factor
    base_daily_prob = np.clip(rng.beta(2.2, 2.5, size=n_users), 0.04, 0.96)
    recent_decay = np.clip(rng.normal(0.92, 0.35, size=n_users), 0.05, 1.50)
    prior_cancel_flag = rng.random(n_users) < 0.14

    # True churn logit driven by realistic KKBox signals (~9-12% churn rate matching WSDM train_v2)
    logit = (
        -0.45
        - 1.65 * is_auto_renew_user.astype(float)
        - 0.75 * np.log1p(tenure_days / 180.0)
        - 1.45 * (recent_decay - 0.85)
        - 0.90 * (base_daily_prob - 0.45)
        + 1.15 * prior_cancel_flag.astype(float)
        + 0.45 * (plan_choice > 30).astype(float)  # non-recurring multi-month gift cards expire & churn more
        + 0.35 * has_discount.astype(float)        # promo hunters churn when promo expires
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    is_churn = (rng.random(n_users) < churn_prob).astype(int)

    train_df = pd.DataFrame({"msno": msnos, "is_churn": is_churn})

    # 2. Transactions table (`transactions_v2.csv`) across last 6 billing cycles + post-cutoff trap
    tx_rows: list[tuple] = []
    for i in range(n_users):
        n_cycles = min(max(int(tenure_days[i] // max(int(plan_choice[i]), 30)), 1), 8)
        pm = int(payment_method[i])
        ar = int(is_auto_renew_user[i])
        pdays = int(plan_choice[i])
        lprice = int(base_price[i])
        apaid = int(actual_paid[i])

        for c in range(n_cycles):
            days_back = (n_cycles - 1 - c) * min(pdays, 30) + int(rng.integers(2, 18))
            tx_dt = cutoff_ts - pd.Timedelta(days=days_back)
            exp_dt = tx_dt + pd.Timedelta(days=pdays)
            cancel_here = int(prior_cancel_flag[i] and c == max(n_cycles - 2, 0))
            pm_c = pm if not (cancel_here and rng.random() < 0.4) else 38
            tx_rows.append(
                (
                    msnos[i],
                    pm_c,
                    pdays,
                    lprice,
                    apaid,
                    ar,
                    int(tx_dt.strftime("%Y%m%d")),
                    int(exp_dt.strftime("%Y%m%d")),
                    cancel_here,
                )
            )

        # Intentional post-cutoff transaction (March 2017, > 20170228):
        # In real KKBox transactions_v2.csv, post-cutoff cancellations directly leak `is_churn`
        # if a pipeline forgets `transaction_date <= cutoff_date`.
        if is_churn[i] == 1 and rng.random() < 0.85:
            leak_dt = cutoff_ts + pd.Timedelta(days=int(rng.integers(2, 25)))
            tx_rows.append(
                (
                    msnos[i],
                    pm,
                    pdays,
                    lprice,
                    0,
                    0,
                    int(leak_dt.strftime("%Y%m%d")),
                    int(leak_dt.strftime("%Y%m%d")),
                    1,
                )
            )

    transactions_df = pd.DataFrame(
        tx_rows,
        columns=[
            "msno",
            "payment_method_id",
            "payment_plan_days",
            "plan_list_price",
            "actual_amount_paid",
            "is_auto_renew",
            "transaction_date",
            "membership_expire_date",
            "is_cancel",
        ],
    )

    # 3. Daily User Logs table (`user_logs_v2.csv`) over 90-day observation window (vectorized)
    day_offsets = np.arange(90, 0, -1)  # 90 days ending on cutoff_date (2017-02-28)
    date_ints = np.array(
        [int((cutoff_ts - pd.Timedelta(days=int(d - 1))).strftime("%Y%m%d")) for d in day_offsets]
    )
    # Shape: (n_users, 90)
    is_recent_30d = day_offsets <= 30
    daily_p_matrix = base_daily_prob[:, None] * np.where(
        is_recent_30d[None, :], np.clip(recent_decay[:, None], 0.05, 1.3), 1.0
    )
    # Users haven't streamed before they registered
    valid_tenure_mask = day_offsets[None, :] <= tenure_days[:, None]
    active_mask = (rng.random((n_users, 90)) < np.clip(daily_p_matrix, 0.01, 0.98)) & valid_tenure_mask

    user_idx, day_idx = np.where(active_mask)
    n_logs = len(user_idx)
    user_decay_for_row = recent_decay[user_idx]

    num_100 = rng.poisson(lam=np.clip(14.0 * user_decay_for_row, 2.0, 35.0)).astype(int)
    num_25 = rng.poisson(lam=np.clip(4.5 / np.maximum(user_decay_for_row, 0.3), 1.0, 18.0)).astype(int)
    num_50 = rng.poisson(lam=2.2, size=n_logs).astype(int)
    num_75 = rng.poisson(lam=1.6, size=n_logs).astype(int)
    num_985 = rng.poisson(lam=1.3, size=n_logs).astype(int)
    total_tracks = np.maximum(num_25 + num_50 + num_75 + num_985 + num_100, 1)
    num_unq = np.maximum((total_tracks * rng.uniform(0.55, 0.95, size=n_logs)).astype(int), 1)
    total_secs = np.round(
        num_100 * rng.uniform(195.0, 245.0, size=n_logs)
        + num_985 * 190.0
        + num_75 * 145.0
        + num_50 * 95.0
        + num_25 * 35.0,
        2,
    )

    user_logs_df = pd.DataFrame(
        {
            "msno": msnos[user_idx],
            "date": date_ints[day_idx],
            "num_25": num_25,
            "num_50": num_50,
            "num_75": num_75,
            "num_985": num_985,
            "num_100": num_100,
            "num_unq": num_unq,
            "total_secs": total_secs,
        }
    )

    train_df.to_csv(paths["train"], index=False)
    members_df.to_csv(paths["members"], index=False)
    transactions_df.to_csv(paths["transactions"], index=False)
    user_logs_df.to_csv(paths["user_logs"], index=False)
    paths["marker"].write_text(
        f"Schema-exact KKBox benchmark logs: {n_users} users, "
        f"{len(transactions_df)} transactions, {len(user_logs_df)} daily user_logs.\n",
        encoding="utf-8",
    )
    return paths


def ensure_kkbox_data(
    raw_dir: Path,
    mode: Literal["auto", "real_only", "synthetic"] = "auto",
    n_users: int = 12_000,
) -> tuple[Path, bool]:
    """Return `(kkbox_dir, is_real_kaggle)` ensuring relational tables are ready."""
    kkbox_dir = raw_dir / "kkbox"
    marker = kkbox_dir / "_SYNTHETIC_KKBOX_SCHEMA_BENCHMARK.txt"
    if mode != "synthetic" and has_real_kkbox_files(kkbox_dir) and not marker.exists():
        return kkbox_dir, True
    if mode == "real_only":
        raise FileNotFoundError(
            f"Real Kaggle KKBox CSVs not found in {kkbox_dir}. "
            "Place `train_v2.csv`, `members_v3.csv`, `transactions_v2.csv`, `user_logs_v2.csv` there "
            "or run `download_kkbox_via_kaggle()`."
        )
    generate_kkbox_relational_logs(kkbox_dir, n_users=n_users)
    return kkbox_dir, False
