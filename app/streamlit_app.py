"""Interactive Streamlit Retention Economics, Survival-CLV, SHAP, and Causal Uplift Workbench."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "reports" / "metrics"
FIGURES_DIR = ROOT / "reports" / "figures"

st.set_page_config(
    page_title="Churn & Retention Economics Workbench",
    layout="wide",
)


@st.cache_data
def load_summary() -> dict:
    path = METRICS_DIR / "summary_results.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_scored_customers(dataset_name: str) -> pd.DataFrame:
    return pd.read_csv(METRICS_DIR / f"scored_test_{dataset_name}.csv")


def main() -> None:
    st.title("Customer Churn, Survival-CLV & Causal Uplift Workbench")
    st.caption(
        "From raw churn probabilities to calibrated retention ROI, survival-discounted CLV, "
        "customer-level TreeSHAP explanations, and 64,000-customer RCT uplift targeting."
    )

    summary = load_summary()
    if not summary:
        st.warning(
            "Pipeline outputs not found yet. Run `python -m churn_economics.pipeline` first to generate "
            "held-out evaluations and figures."
        )
        return

    with st.sidebar:
        st.header("1. Cohort & Data Track")
        track_choice = st.radio(
            "Select Churn Dataset",
            options=["telco", "kkbox"],
            format_func=lambda k: (
                "IBM Telco (Real Observational, n=7,043)"
                if k == "telco"
                else f"KKBox Relational Logs (DuckDB, n={summary['kkbox']['n_total']:,})"
            ),
        )
        track = summary[track_choice]
        ds_name = track["dataset_name"]

        st.header("2. Live Retention Unit Economics")
        v_const = st.slider("Assumed Static Retained Value V ($)", 100, 1500, 500, step=25)
        c_offer = st.slider("Offer Redemption Cost C_offer ($)", 10, 200, 50, step=5)
        c_contact = st.slider("Outreach Contact Cost C_contact ($)", 0, 25, 0, step=1)
        r_save = st.slider("Intervention Save Rate r_save", 0.05, 0.70, 0.30, step=0.05)

        denom = r_save * (v_const - c_offer) + c_offer
        p_star = min(max((c_offer + c_contact) / denom, 0.0), 1.0) if denom > 0 else 1.0
        st.metric("Bayes-Optimal Churn Cutoff p*", f"{p_star:.1%}")

    scored = load_scored_customers(ds_name)
    y_true = scored["churn"].to_numpy(dtype=int)
    p_hat = scored["churn_prob"].to_numpy(dtype=float)
    clv_i = scored["remaining_clv_36m"].to_numpy(dtype=float)
    cohort_scale = float(track["n_test"]) / max(len(scored), 1)

    # Live recomputation under sidebar parameters on held-out test set (scaled if >5k test slice)
    static_payoff = np.where(y_true == 1, r_save * (v_const - c_offer) - c_contact, -c_offer - c_contact)
    targeted_bayes = p_hat >= p_star
    live_static_profit = float(np.sum(static_payoff[targeted_bayes])) * cohort_scale
    live_blanket_profit = float(np.sum(static_payoff)) * cohort_scale

    # Dynamic Survival-CLV targeting under heterogeneous customer CLV
    hetero_payoff = np.where(y_true == 1, r_save * (clv_i - c_offer) - c_contact, -c_offer - c_contact)
    enb_dynamic = p_hat * r_save * (clv_i - c_offer) - (1.0 - p_hat) * c_offer - c_contact
    live_dynamic_clv_profit = float(np.sum(hetero_payoff[enb_dynamic > 0])) * cohort_scale

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Profit & Calibration Audit",
            "2. Survival Analysis & Dynamic CLV",
            "3. Customer SHAP Triage Queue",
            "4. Causal Uplift (Hillstrom 64k RCT)",
        ]
    )

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Held-Out Test ROC-AUC", f"{track['test_metrics_selected']['roc_auc']:.3f}")
        c2.metric(
            "Calibration Error (ECE)",
            f"{track['test_metrics_selected']['ece']:.3f}",
            delta=f"{track['test_metrics_selected']['ece'] - track['test_metrics_balanced_weights']['ece']:.3f} vs balanced weights",
            delta_color="inverse",
        )
        c3.metric(
            "Live Model Campaign Profit",
            f"${live_static_profit:,.0f}",
            delta=f"${live_static_profit - live_blanket_profit:+,.0f} vs blanket",
        )
        c4.metric(
            "Survival-CLV Weighted Policy Profit",
            f"${live_dynamic_clv_profit:,.0f}",
            help="Targets customers where individual p_i * r_save * (CLV_i - C_offer) - (1 - p_i) * C_offer > 0",
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.image(str(FIGURES_DIR / f"calibration_audit_{ds_name}.png"), use_container_width=True)
        with col_b:
            st.image(str(FIGURES_DIR / f"profit_curve_{ds_name}.png"), use_container_width=True)

        st.subheader("144-Cell Cost x Save-Rate Stress Test")
        s144 = track["sensitivity_144_cells"]
        st.write(
            f"Across **{s144['total_cells']}** combinations of offer cost and save rate, the validation-locked policy "
            f"is net-profitable in **{s144['profitable_cells']} / {s144['total_cells']}** scenarios and outperforms a "
            f"blanket campaign in **{s144['beats_blanket_cells']} / {s144['total_cells']}** scenarios."
        )
        st.image(str(FIGURES_DIR / f"sensitivity_heatmap_{ds_name}.png"), use_container_width=True)

    with tab2:
        surv = track["survival"]
        s1, s2, s3 = st.columns(3)
        s1.metric("CoxPH Held-Out C-Index", f"{surv['cox_c_index_test']:.3f}")
        s2.metric("Median 36m Remaining CLV", f"${surv['median_remaining_clv_36m']:,.0f}")
        s3.metric("Mean 36m Remaining CLV", f"${surv['mean_remaining_clv_36m']:,.0f}")

        st.image(str(FIGURES_DIR / f"survival_and_clv_{ds_name}.png"), use_container_width=True)
        st.subheader("Top Cox Proportional Hazards Drivers")
        st.dataframe(pd.DataFrame(surv["top_hazard_ratios"]), use_container_width=True)

    with tab3:
        st.image(str(FIGURES_DIR / f"feature_drivers_{ds_name}.png"), use_container_width=True)
        st.subheader("Prioritized Retention Queue (Ranked by Dynamic Expected Net Benefit)")
        queue = scored.copy()
        queue["live_dynamic_enb"] = np.round(enb_dynamic, 2)
        queue = queue.sort_values("live_dynamic_enb", ascending=False).reset_index(drop=True)
        st.dataframe(
            queue[["customer_id", "churn_prob", "remaining_clv_36m", "live_dynamic_enb", "tenure_months", "monthly_revenue"]].head(25),
            use_container_width=True,
        )

        selected_cid = st.selectbox("Inspect Individual Customer TreeSHAP Risk Drivers", queue["customer_id"].head(100))
        cust_row = queue[queue["customer_id"] == selected_cid].iloc[0]
        drivers = json.loads(cust_row["top_shap_drivers"])
        st.write(
            f"**Customer `{selected_cid}`** — Churn Probability: **{cust_row['churn_prob']:.1%}** | "
            f"36m Remaining CLV: **${cust_row['remaining_clv_36m']:,.0f}** | "
            f"Expected Net Benefit of Outreach: **${cust_row['live_dynamic_enb']:,.2f}**"
        )
        if drivers:
            st.table(pd.DataFrame(drivers))

    with tab4:
        up = summary["hillstrom_uplift"]
        u1, u2, u3 = st.columns(3)
        u1.metric("Hillstrom RCT Sample Size", f"{up['n_total_rct']:,}")
        u2.metric("Observed Test ATE (Treatment - Control)", f"{up['observed_test_ate'] * 100:+.2f} pp")
        u3.metric("Selected Meta-Learner (Val AUUC)", up["best_learner_by_val_auuc"])

        st.image(str(FIGURES_DIR / "hillstrom_uplift_qini.png"), use_container_width=True)
        col_u1, col_u2 = st.columns(2)
        with col_u1:
            st.subheader("Causal Customer Segments (Held-Out RCT)")
            st.dataframe(pd.DataFrame(up["causal_segments"]), use_container_width=True)
        with col_u2:
            st.subheader("Campaign ROI: Causal Uplift vs Naive Churn-Risk Targeting")
            st.dataframe(pd.DataFrame(up["policy_roi_comparison"]), use_container_width=True)


if __name__ == "__main__":
    main()
