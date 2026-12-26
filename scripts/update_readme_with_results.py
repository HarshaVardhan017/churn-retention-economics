"""Rewrite README.md Track A & Track B benchmark table and KKBox figures from summary_results.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "reports" / "metrics" / "summary_results.json"
README_PATH = ROOT / "README.md"


def _fmt_dollars(val: float, escaped: bool = True) -> str:
    sign = "+" if val >= 0 else "−"
    sym = r"\$" if escaped else "$"
    return f"{sign}{sym}{abs(val):,.0f}"


def build_table_markdown(summary: dict) -> str:
    t = summary["telco"]
    k = summary["kkbox"]

    te_t = t["test_metrics_selected"]
    tb_t = t["test_metrics_balanced_weights"]
    ce_t = t["campaign_economics"]
    sv_t = t["survival"]
    s144_t = t["sensitivity_144_cells"]

    te_k = k["test_metrics_selected"]
    tb_k = k["test_metrics_balanced_weights"]
    ce_k = k["campaign_economics"]
    sv_k = k["survival"]
    s144_k = k["sensitivity_144_cells"]

    is_real_kk = bool(k.get("is_real_observational", False))
    kk_header = (
        f"Track B: Official Kaggle WSDM KKBox (`n = {k['n_total']:,}`)"
        if is_real_kk
        else f"Track B: KKBox DuckDB Relational Logs (`n = {k['n_total']:,}`)*"
    )

    ece_ratio_t = max(tb_t["ece"] / max(te_t["ece"], 1e-6), 1.0)
    ece_ratio_k = max(tb_k["ece"] / max(te_k["ece"], 1e-6), 1.0)

    dyn_t = ce_t["dynamic_survival_clv_policy_profit"]
    uni_t = ce_t["uniform_cutoff_under_heterogeneous_clv_profit"]
    dyn_k = ce_k["dynamic_survival_clv_policy_profit"]
    uni_k = ce_k["uniform_cutoff_under_heterogeneous_clv_profit"]

    lines = [
        "<!-- BENCHMARK_TABLE_START -->",
        f"| Metric (Held-Out 20% Test Split) | Track A: Real IBM Telco (`n = {t['n_total']:,}`) | {kk_header} |",
        "| --- | --- | --- |",
        f"| Base churn rate | **{t['base_churn_rate']:.1%}** | **{k['base_churn_rate']:.1%}** |",
        f"| ROC-AUC / PR-AUC | **{te_t['roc_auc']:.3f}** / **{te_t['pr_auc']:.3f}** | **{te_k['roc_auc']:.3f}** / **{te_k['pr_auc']:.3f}** |",
        (
            f"| Calibration ECE (`selected` vs `class_weight=\"balanced\"`) | "
            f"**{te_t['ece']:.3f}** vs `{tb_t['ece']:.3f}` (**{ece_ratio_t:.0f}x lower error**) | "
            f"**{te_k['ece']:.3f}** vs `{tb_k['ece']:.3f}` (**{ece_ratio_k:.0f}x lower error**) |"
        ),
        f"| Validation-locked cutoff vs Bayes $p^*$ (`0.2703`) | **{ce_t['val_locked_threshold']:.4f}** | **{ce_k['val_locked_threshold']:.4f}** |",
        (
            f"| **Model-targeted campaign net profit** (90% bootstrap CI) | "
            f"**{_fmt_dollars(ce_t['model_profit'])}** (`{_fmt_dollars(ce_t['model_profit_ci_90'][0], False)}` to `{_fmt_dollars(ce_t['model_profit_ci_90'][1], False)}`) | "
            f"**{_fmt_dollars(ce_k['model_profit'])}** (`{_fmt_dollars(ce_k['model_profit_ci_90'][0], False)}` to `{_fmt_dollars(ce_k['model_profit_ci_90'][1], False)}`) |"
        ),
        (
            f"| Blanket \"offer everyone\" campaign (90% bootstrap CI) | "
            f"**{_fmt_dollars(ce_t['blanket_profit'])}** (`{_fmt_dollars(ce_t['blanket_profit_ci_90'][0], False)}` to `{_fmt_dollars(ce_t['blanket_profit_ci_90'][1], False)}`) | "
            f"**{_fmt_dollars(ce_k['blanket_profit'])}** (`{_fmt_dollars(ce_k['blanket_profit_ci_90'][0], False)}` to `{_fmt_dollars(ce_k['blanket_profit_ci_90'][1], False)}`) |"
        ),
        (
            f"| **Net profit swing vs blanket** | "
            f"**{_fmt_dollars(ce_t['swing_vs_blanket'])}** (**\\${ce_t['swing_vs_blanket'] / max(t['n_test'], 1):.2f} / test customer**) | "
            f"**{_fmt_dollars(ce_k['swing_vs_blanket'])}** (**\\${ce_k['swing_vs_blanket'] / max(k['n_test'], 1):.2f} / test customer**) |"
        ),
        (
            f"| Naive `class_weight=\"balanced\"` profit at Bayes cutoff | "
            f"{_fmt_dollars(ce_t['uncalibrated_balanced_weights_profit_at_bayes_cutoff'])} | "
            f"**{_fmt_dollars(ce_k['uncalibrated_balanced_weights_profit_at_bayes_cutoff'])}** |"
        ),
        (
            f"| 144-cell stress test (`offer_cost` $\\times$ `save_rate`) | "
            f"Profitable in **{s144_t['profitable_cells']}/144**; beats blanket in **{s144_t['beats_blanket_cells']}/144** | "
            f"Profitable in **{s144_k['profitable_cells']}/144**; beats blanket in **{s144_k['beats_blanket_cells']}/144** |"
        ),
        (
            f"| **CoxPH Survival Held-Out C-Index** | "
            f"**{sv_t['cox_c_index_test']:.3f}** (median 36m CLV: **\\${sv_t['median_remaining_clv_36m']:,.0f}**) | "
            f"**{sv_k['cox_c_index_test']:.3f}** (median 36m CLV: **\\${sv_k['median_remaining_clv_36m']:,.0f}**) |"
        ),
        (
            f"| **Dynamic Survival-CLV targeting** vs uniform cutoff | "
            f"**{_fmt_dollars(dyn_t)}** vs {_fmt_dollars(uni_t)} | "
            f"**{_fmt_dollars(dyn_k)}** vs {_fmt_dollars(uni_k)} |"
        ),
    ]

    if is_real_kk:
        lines.extend(
            [
                "",
                f"*Track B evaluated on the official **Kaggle WSDM - KKBox's Churn Prediction Challenge** dataset (`n = {k['n_total']:,}` subscribers in `train_v2.csv`, aggregated out-of-core in DuckDB over `members_v3.csv`, `transactions.csv` + `transactions_v2.csv`, and `user_logs.csv` + `user_logs_v2.csv` strictly gated at snapshot `cutoff_date <= 20170228`).*",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "*\\*Note on Track B data provenance: Run [`notebooks/colab_kkbox_full_benchmark.ipynb`](notebooks/colab_kkbox_full_benchmark.ipynb) on Google Colab (click **Open in Colab** above) to stream and score the full 30 GB / ~970k-subscriber official Kaggle WSDM KKBox archive and automatically update this table.*",
            ]
        )
    lines.append("<!-- BENCHMARK_TABLE_END -->")
    return "\n".join(lines)


def build_kkbox_figures_markdown(summary: dict) -> str:
    ds_name = summary["kkbox"]["dataset_name"]
    is_real_kk = bool(summary["kkbox"].get("is_real_observational", False))
    heading = (
        "### Official Kaggle WSDM KKBox (30 GB Out-of-Core DuckDB) Diagnostics"
        if is_real_kk
        else "### WSDM KKBox Out-of-Core DuckDB Diagnostics"
    )
    return "\n".join(
        [
            "<!-- KKBOX_FIGURES_START -->",
            heading,
            f"![KKBox Calibration Audit](reports/figures/calibration_audit_{ds_name}.png)",
            f"![KKBox Profit Curve](reports/figures/profit_curve_{ds_name}.png)",
            f"![KKBox Survival and CLV](reports/figures/survival_and_clv_{ds_name}.png)",
            f"![KKBox Feature Drivers](reports/figures/feature_drivers_{ds_name}.png)",
            "<!-- KKBOX_FIGURES_END -->",
        ]
    )


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")

    new_table = build_table_markdown(summary)
    new_figs = build_kkbox_figures_markdown(summary)

    readme_updated, n1 = re.subn(
        r"<!-- BENCHMARK_TABLE_START -->.*?<!-- BENCHMARK_TABLE_END -->",
        lambda _: new_table,
        readme,
        flags=re.DOTALL,
    )
    readme_updated, n2 = re.subn(
        r"<!-- KKBOX_FIGURES_START -->.*?<!-- KKBOX_FIGURES_END -->",
        lambda _: new_figs,
        readme_updated,
        flags=re.DOTALL,
    )
    if n1 != 1 or n2 != 1:
        raise RuntimeError(f"Expected markers in README.md (matched table={n1}, figs={n2})")

    README_PATH.write_text(readme_updated, encoding="utf-8")
    print(f"Updated README.md successfully (kkbox dataset_name={summary['kkbox']['dataset_name']}).")


if __name__ == "__main__":
    main()
