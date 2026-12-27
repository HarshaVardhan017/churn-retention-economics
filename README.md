# Customer Churn, Survival-CLV & Causal Uplift Economics

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HarshaVardhan017/churn-retention-economics/blob/main/notebooks/colab_kkbox_full_benchmark.ipynb)

**From raw relational logs and churn probabilities to calibrated campaign profit, CoxPH survival-discounted Customer Lifetime Value (CLV), collinearity-aware SHAP explanations, and 64,000-customer RCT causal uplift targeting.**

> Most churn projects stop at `"0.85 ROC-AUC"` or `"85% accuracy"` (on a dataset where predicting *nobody churns* already scores 73%–89%). Businesses do not pay for ROC-AUC — they pay for **the net profit of the retention campaign the model triggers**.

This repository combines four pillars that are usually siloed across separate projects:

1. **Calibration-Audited Cost-Sensitive Classification** (60/20/20 train/val/test isolation, Expected Calibration Error audit exposing why `class_weight="balanced"` breaks dollar thresholds, 2,000-resample 90% bootstrap confidence intervals, and a 144-cell cost $\times$ save-rate stress test).
2. **Out-of-Core DuckDB Point-in-Time Relational Feature Engine** built for the **WSDM KKBox** multi-table schema (`members_v3`, `transactions_v2`, `user_logs_v2`, `train_v2`), gated by strict `cutoff_date` SQL filters and verified by an automated future-leakage poisoning test.
3. **Survival Analysis Wired Into Campaign Economics** (Kaplan–Meier curves, Log-Rank tests, penalized **Cox Proportional Hazards**, Schoenfeld residual diagnostics, and individual 36-month discounted remaining CLV feeding directly into customer-specific Expected Net Benefit targeting).
4. **Causal Uplift Modeling on a Real 64,000-Customer RCT** (**Kevin Hillstrom MineThatData E-Mail Analytics**, comparing **S-, T-, and X-Learners** via Qini curves and showing why targeting *Persuadables* beats naive churn-risk targeting by **+90.4% net profit** at the exact same outreach budget).

---

## Headline Empirical Results (Held-Out Test Sets, Scored Once)

### 1. Observational Churn & Survival-CLV Tracks
*(Assumed baseline unit economics: static retained value $V = \$500$, offer redemption cost $C_{\text{offer}} = \$50$, save rate $r_{\text{save}} = 30\% \implies$ theoretical Bayes cutoff $p^* = 27.03\%$. Thresholds were locked on the 20% validation split before touching the 20% test split.)*

<!-- BENCHMARK_TABLE_START -->
| Metric (Held-Out 20% Test Split) | Track A: Real IBM Telco (`n = 7,043`) | Track B: Official Kaggle WSDM KKBox (`n = 970,960`) |
| --- | --- | --- |
| Base churn rate | **26.5%** | **9.0%** |
| ROC-AUC / PR-AUC | **0.832** / **0.621** | **0.906** / **0.670** |
| Calibration ECE (`selected` vs `class_weight="balanced"`) | **0.023** vs `0.137` (**6x lower error**) | **0.002** vs `0.213` (**135x lower error**) |
| Validation-locked cutoff vs Bayes $p^*$ (`0.2703`) | **0.2723** | **0.2624** |
| **Model-targeted campaign net profit** (90% bootstrap CI) | **+\$25,875** (`+$21,840` to `+$29,876`) | **+\$1,112,810** (`+$1,088,939` to `+$1,136,348`) |
| Blanket "offer everyone" campaign (90% bootstrap CI) | **−\$1,260** (`−$6,440` to `+$3,920`) | **−\$6,478,390** (`−$6,517,434` to `−$6,439,531`) |
| **Net profit swing vs blanket** | **+\$27,135** (**\$19.26 / test customer**) | **+\$7,591,200** (**\$39.09 / test customer**) |
| Naive `class_weight="balanced"` profit at Bayes cutoff | +\$23,255 | **−\$888,260** |
| 144-cell stress test (`offer_cost` $\times$ `save_rate`) | Profitable in **102/144**; beats blanket in **142/144** | Profitable in **118/144**; beats blanket in **144/144** |
| **CoxPH Survival Held-Out C-Index** | **0.896** (median 36m CLV: **\$854**) | **0.878** (median 36m CLV: **\$916**) |
| **Dynamic Survival-CLV targeting** vs uniform cutoff | **+\$65,166** vs +\$61,054 | **+\$2,100,010** vs +\$2,065,374 |

*Track B evaluated on the official **Kaggle WSDM - KKBox's Churn Prediction Challenge** dataset (`n = 970,960` subscribers in `train_v2.csv`, aggregated out-of-core in DuckDB over `members_v3.csv`, `transactions.csv` + `transactions_v2.csv`, and `user_logs.csv` + `user_logs_v2.csv` strictly gated at snapshot `cutoff_date <= 20170228`).*
<!-- BENCHMARK_TABLE_END -->

### 2. Real Causal Uplift Track — Kevin Hillstrom 64,000-Customer RCT
*(Held-out 20% RCT test split, `n = 12,800`; observed randomized ATE = **+6.10 pp** on 2-week customer visit; campaign economics: \$2 outreach/voucher cost, \$45 re-engaged visit value $\implies$ break-even lift $\tau^* = +4.44\text{ pp}$.)*

| Meta-Learner / Policy | Val Qini AUUC | Held-Out Test Qini AUUC | Uplift @ Top 20% | Held-Out Net Profit |
| --- | --- | --- | --- | --- |
| **X-Learner** *(selected on validation)* | **34.29** | **47.79** | **+9.57 pp** (1.57x ATE) | **+\$9,651** (`9,523` targeted) |
| T-Learner | 23.62 | 34.96 | +8.14 pp | — |
| S-Learner | 30.02 | 34.82 | +8.50 pp | — |
| **Naive Churn-Risk Targeting (same 9,523 budget)** | — | — | +5.63 pp subgroup lift | **+\$5,068** (**−47.5% less profit**) |
| Blanket Campaign (contact 100% = 12,800) | — | — | +6.10 pp ATE | +\$9,532 (3,277 wasted contacts) |

---

## Diagnostic Visuals

### Calibration Audit & Why `class_weight="balanced"` Breaks Thresholds
![Calibration Audit](reports/figures/calibration_audit_ibm_telco.png)

On IBM Telco (26.5% churn), `class_weight="balanced"` predicts a **40.7% mean churn rate** (`ECE = 0.142`). On KKBox (11.5% churn), it predicts **36.8%** (`ECE = 0.252`), losing **−\$20,890** when paired with the Bayes profit threshold. Unweighted and Platt-calibrated models track the 45° diagonal (`ECE = 0.010–0.023`), aligning empirical validation-optimal cutoffs directly with decision theory.

### Cost-Sensitive Profit Curve & 144-Cell Sensitivity Heatmap
![Profit Curve](reports/figures/profit_curve_ibm_telco.png)
![Sensitivity Heatmap](reports/figures/sensitivity_heatmap_ibm_telco.png)

### Kaplan–Meier Survival, Dynamic 36-Month CoxPH CLV & Collinearity-Aware SHAP
![Survival and CLV](reports/figures/survival_and_clv_ibm_telco.png)
![Feature Drivers](reports/figures/feature_drivers_ibm_telco.png)

### Real 64k RCT Causal Uplift: Qini Curves & Empirical Lift by CATE Quartile
![Hillstrom Uplift Qini](reports/figures/hillstrom_uplift_qini.png)

<!-- KKBOX_FIGURES_START -->
### Official Kaggle WSDM KKBox (30 GB Out-of-Core DuckDB) Diagnostics
![KKBox Calibration Audit](reports/figures/calibration_audit_kkbox_kaggle.png)
![KKBox Profit Curve](reports/figures/profit_curve_kkbox_kaggle.png)
![KKBox Survival and CLV](reports/figures/survival_and_clv_kkbox_kaggle.png)
![KKBox Feature Drivers](reports/figures/feature_drivers_kkbox_kaggle.png)
<!-- KKBOX_FIGURES_END -->

---

## Mathematical Formulation

### 1. Expected Net Benefit & Bayes-Optimal Cutoff
When contacting a customer with calibrated churn probability $p_i$ and survival-estimated remaining lifetime value $\text{CLV}_i$:
- Every contact incurs outreach cost $C_{\text{contact}}$.
- Non-churners ($1 - p_i$) redeem the retention credit anyway (*subsidy to sure things*), costing $C_{\text{offer}}$.
- True churners ($p_i$) are retained with probability $r_{\text{save}}$, generating net gain $\text{CLV}_i - C_{\text{offer}}$.

$$\text{ENB}(p_i, \text{CLV}_i) = p_i \cdot r_{\text{save}} (\text{CLV}_i - C_{\text{offer}}) - (1 - p_i) C_{\text{offer}} - C_{\text{contact}}$$

Setting $\text{ENB}(p^*, V) = 0$ yields the closed-form break-even probability cutoff:
$$p^* = \frac{C_{\text{offer}} + C_{\text{contact}}}{r_{\text{save}}(V - C_{\text{offer}}) + C_{\text{offer}}}$$

### 2. CoxPH Conditional Survival-Discounted CLV
Given baseline survival $S_0(t)$ and customer partial hazard $\exp(\eta_i)$, conditional survival $h$ months ahead for an active subscriber already at tenure $\tau_i$ is $S_i(\tau_i + h \mid T > \tau_i) = \left(S_0(\tau_i + h) / S_0(\tau_i)\right)^{\exp(\eta_i)}$, yielding:
$$\text{CLV}_i = m_i \cdot g \sum_{h=1}^{H} \frac{S_i(\tau_i + h \mid T > \tau_i)}{(1 + d)^h}$$

---

## What This Project Does Not Prove

1. **Observational churn drivers are predictive associations, not causal effects.** In Telco and KKBox, `Contract=Two year`, `auto_renew_share`, and `TotalCharges` strongly predict lower churn hazard, and SHAP / grouped permutation importance quantify what the models rely on. They do **not** prove that forcing a user onto auto-renew causes retention without an experiment.
2. **Assumed save rates ($r_{\text{save}} = 30\%$) on observational data are projections, not observed outcomes.** That is why we stress-test across 144 `(offer_cost, save_rate)` combinations and pair the observational pipeline with **Hillstrom's real 64,000-customer randomized controlled trial** for ground-truth causal uplift evaluation.
3. **Proportional hazards violations exist over long tenures.** Our Schoenfeld residual rank-time audit (`reports/metrics/summary_results.json`) flags time-varying effects on covariates like `MonthlyCharges` and `latest_plan_days`; production extensions should consider stratified Cox models or Random Survival Forests.

See [`docs/DECISIONS.md`](docs/DECISIONS.md) for the full design & trade-off log.

---

## Repository Architecture

```text
churn-retention-economics/
├── app/
│   └── streamlit_app.py           # Interactive 4-tab Retention ROI, Survival-CLV, SHAP & Uplift workbench
├── docs/
│   └── DECISIONS.md               # Statistical & architectural decision log
├── reports/
│   ├── figures/                   # Generated calibration, profit, 144-cell heatmap, survival, SHAP & Qini PNGs
│   └── metrics/                   # summary_results.json + scored test cohorts & Cox hazard tables
├── src/churn_economics/
│   ├── config.py                  # 60/20/20 split, unit economics & survival CLV parameters
│   ├── ingest.py                  # Live fetchers (Telco, Hillstrom 64k RCT) + Kaggle/synthetic KKBox loader
│   ├── features.py                # Out-of-core DuckDB point-in-time KKBox SQL + Telco feature pipeline
│   ├── models.py                  # LogReg, LightGBM (balanced vs unweighted) & Platt calibration audit
│   ├── economics.py               # Expected Net Benefit, threshold sweep, 2,000-sample bootstrap & 144-cell grid
│   ├── survival.py                # Kaplan-Meier, Log-Rank, penalized CoxPH, Schoenfeld check & dynamic CLV
│   ├── explain.py                 # Collinearity-aware grouped permutation importance & parent-grouped TreeSHAP
│   ├── uplift.py                  # S-Learner, T-Learner, X-Learner, Qini curves, AUUC & RCT policy ROI
│   ├── plots.py                   # Diagnostic visualization suite
│   └── pipeline.py                # End-to-end 3-track CLI orchestrator
├── tests/
│   └── test_pipeline.py           # Point-in-time DuckDB anti-leakage, Bayes ENB, calibration & Qini tests
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

```powershell
# 1. Create virtual environment & install dependencies
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install --python .venv\Scripts\python.exe --no-deps -e .

# 2. Run statistical invariant & DuckDB anti-leakage tests
.venv\Scripts\pytest.exe tests -q

# 3. Run all 3 tracks (IBM Telco + KKBox DuckDB + Hillstrom 64k RCT) & generate figures
.venv\Scripts\python.exe -m churn_economics.pipeline

# 4. Launch the interactive Retention Economics & Uplift Workbench
.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

### Running on the Full 30 GB Official Kaggle WSDM KKBox Logs
1. Accept the competition rules at https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules
2. Place `train_v2.csv`, `members_v3.csv`, `transactions_v2.csv`, and `user_logs_v2.csv` in `data/raw/kkbox/` (and remove `_SYNTHETIC_KKBOX_SCHEMA_BENCHMARK.txt` if present).
3. Re-run `.venv\Scripts\python.exe -m churn_economics.pipeline` — the DuckDB engine automatically switches to `kkbox_kaggle` mode with strict `cutoff_date = 20170228` point-in-time filtering.
