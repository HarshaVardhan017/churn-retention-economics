"""Publication-grade diagnostic plots for calibration, profit, stress-testing, survival, SHAP, and uplift."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from churn_economics.models import calibration_curve_table

sns.set_theme(style="whitegrid", context="notebook")


def plot_calibration_audit(
    y_val: np.ndarray,
    prob_by_model: dict[str, np.ndarray],
    ece_by_model: dict[str, float],
    out_path: Path,
    title_prefix: str,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="#555555", lw=1.3, label="Perfect calibration")
    palette = {
        "lgbm_balanced_weights": "#d95f02",
        "lgbm_unweighted": "#1b9e77",
        "lgbm_platt_calibrated": "#2b5c8f",
        "logreg_unweighted": "#7570b3",
    }
    for name, probs in prob_by_model.items():
        tbl = calibration_curve_table(y_val, probs, n_bins=10)
        ece = ece_by_model[name]
        ax.plot(
            tbl["mean_pred"],
            tbl["observed_rate"],
            marker="o",
            lw=2.0,
            color=palette.get(name, None),
            label=f"{name} (ECE={ece:.3f})",
        )
    ax.set_title(f"{title_prefix}: Reliability Diagram (Validation)")
    ax.set_xlabel("Mean Predicted Churn Probability")
    ax.set_ylabel("Observed Churn Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8.5)

    ax2 = axes[1]
    for name in ("lgbm_balanced_weights", "lgbm_unweighted"):
        if name in prob_by_model:
            ax2.hist(
                prob_by_model[name],
                bins=25,
                alpha=0.55,
                density=True,
                color=palette.get(name),
                label=f"{name} (mean={np.mean(prob_by_model[name]):.3f})",
            )
    ax2.axvline(float(np.mean(y_val)), color="black", linestyle=":", lw=1.8, label=f"Base rate ({np.mean(y_val):.3f})")
    ax2.set_title("Why `class_weight='balanced'` Breaks Thresholds")
    ax2.set_xlabel("Predicted Churn Probability")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_profit_curve(
    curve_df: pd.DataFrame,
    best_threshold: float,
    bayes_threshold: float,
    blanket_val_profit: float,
    out_path: Path,
    title_prefix: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(curve_df["threshold"], curve_df["total_profit"], color="#1b9e77", lw=2.4, label="Validation net profit")
    ax.axhline(0.0, color="#666666", lw=1.1, linestyle="--", label="Do nothing ($0)")
    ax.axhline(blanket_val_profit, color="#d95f02", lw=1.4, linestyle=":", label=f"Blanket campaign (${blanket_val_profit:,.0f})")
    ax.axvline(best_threshold, color="#2b5c8f", lw=1.8, linestyle="-.", label=f"Val-optimal cutoff ({best_threshold:.3f})")
    ax.axvline(bayes_threshold, color="#7570b3", lw=1.5, linestyle="--", label=f"Bayes theoretical cutoff ({bayes_threshold:.3f})")

    ax.set_title(f"{title_prefix}: Cost-Sensitive Profit vs. Decision Threshold")
    ax.set_xlabel("Churn Probability Cutoff (target if p >= cutoff)")
    ax.set_ylabel("Expected Campaign Net Profit ($)")
    ax.legend(loc="best", fontsize=8.8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_sensitivity_heatmap(
    grid_df: pd.DataFrame,
    out_path: Path,
    title_prefix: str,
) -> Path:
    piv = grid_df.pivot(index="offer_cost", columns="save_rate", values="model_profit") / 1000.0
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    sns.heatmap(
        piv,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        center=0.0,
        cbar_kws={"label": "Test Net Profit ($ thousands)"},
        ax=ax,
        annot_kws={"size": 7.5},
    )
    ax.set_title(f"{title_prefix}: 144-Cell Stress Test (Test Profit $k at Locked Validation Cutoff)")
    ax.set_xlabel("Intervention Save Rate")
    ax.set_ylabel("Offer Redemption Cost ($)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_survival_and_clv(
    km_curves: dict[str, pd.DataFrame],
    clv_values: np.ndarray,
    logrank_p: float,
    c_index_test: float,
    out_path: Path,
    title_prefix: str,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    ax = axes[0]
    for label, cdf in km_curves.items():
        if label == "Overall":
            ax.step(cdf["timeline"], cdf["survival"], where="post", lw=2.3, color="black", label="Overall")
        else:
            line = ax.step(cdf["timeline"], cdf["survival"], where="post", lw=1.8, label=label)[0]
            ax.fill_between(
                cdf["timeline"],
                cdf["ci_lower"],
                cdf["ci_upper"],
                step="post",
                alpha=0.14,
                color=line.get_color(),
            )
    p_txt = "p < 1e-16" if logrank_p < 1e-16 else f"p={logrank_p:.2e}"
    ax.set_title(f"{title_prefix}: Kaplan-Meier Curves (Log-Rank {p_txt})")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Retention Probability S(t)")
    ax.set_ylim(0.0, 1.03)
    ax.legend(fontsize=8.2, loc="lower left")

    ax2 = axes[1]
    clv_cap = float(np.percentile(clv_values, 99.0))
    clv_plot = clv_values[clv_values <= max(clv_cap, 1.0)]
    ax2.hist(clv_plot, bins=32, color="#2b5c8f", alpha=0.82, edgecolor="white")
    ax2.axvline(float(np.median(clv_values)), color="#d95f02", lw=2.0, linestyle="--", label=f"Median CLV = ${np.median(clv_values):,.0f}")
    ax2.axvline(float(np.mean(clv_values)), color="#1b9e77", lw=2.0, linestyle="-.", label=f"Mean CLV = ${np.mean(clv_values):,.0f}")
    ax2.set_title(f"CoxPH 36-Month Conditional Remaining CLV (Test C-index={c_index_test:.3f})")
    ax2.set_xlabel("Discounted Remaining CLV ($)")
    ax2.set_ylabel("Held-Out Test Customers")
    ax2.legend(fontsize=8.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_feature_drivers(
    perm_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    out_path: Path,
    title_prefix: str,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))

    top_perm = perm_df.head(10).iloc[::-1]
    axes[0].barh(
        top_perm["feature_group"],
        top_perm["auc_drop_mean"],
        xerr=top_perm["auc_drop_std"],
        color="#2b5c8f",
        alpha=0.88,
    )
    axes[0].set_title(f"{title_prefix}: Grouped Permutation Importance")
    axes[0].set_xlabel("Test ROC-AUC Drop When Shuffled Jointly")

    top_shap = shap_df.head(10).iloc[::-1]
    axes[1].barh(top_shap["feature"], top_shap["mean_abs_shap"], color="#1b9e77", alpha=0.88)
    axes[1].set_title(f"{title_prefix}: Global TreeSHAP Attribution")
    axes[1].set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_uplift_qini_and_segments(
    qini_curves: dict[str, pd.DataFrame],
    segment_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    ax = axes[0]
    colors = {"S-Learner": "#7570b3", "T-Learner": "#d95f02", "X-Learner": "#1b9e77"}
    first_df = next(iter(qini_curves.values()))
    ax.plot(
        first_df["population_fraction"] * 100,
        first_df["random_baseline"],
        "--",
        color="#555555",
        lw=1.5,
        label="Random targeting",
    )
    for name, qdf in qini_curves.items():
        ax.plot(
            qdf["population_fraction"] * 100,
            qdf["incremental_outcomes"],
            lw=2.2,
            color=colors.get(name),
            label=name,
        )
    ax.set_title("Hillstrom 64k RCT: Held-Out Test Qini Curves")
    ax.set_xlabel("% of Customers Targeted (Ranked by Predicted CATE)")
    ax.set_ylabel("Cumulative Incremental Visits Above Control")
    ax.legend(fontsize=8.8)

    ax2 = axes[1]
    sdf = segment_df.iloc[::-1]
    xerr = sdf["empirical_lift_se"] * 1.645 * 100 if "empirical_lift_se" in sdf.columns else None
    bar_colors = ["#2b5c8f" if v < 4.44 else "#1b9e77" for v in sdf["empirical_rct_lift"] * 100]
    ax2.barh(sdf["causal_segment"], sdf["empirical_rct_lift"] * 100, xerr=xerr, color=bar_colors, alpha=0.88)
    ax2.axvline(4.44, color="#d95f02", linestyle="--", lw=1.6, label=r"Break-even lift (\$2 / \$45 = 4.44 pp)")
    ax2.set_title("Observed RCT Lift by Predicted CATE Quartile (90% CI)")
    ax2.set_xlabel("Empirical Treatment - Control Lift (Percentage Points)")
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
