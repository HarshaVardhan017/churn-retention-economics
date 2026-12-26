# Architectural & Modeling Decisions (`DECISIONS.md`)

This log records the statistical and methodological decisions made in `churn-retention-economics`, including trade-offs and failure modes discovered during validation.

---

## 1. Why Unweighted / Platt-Calibrated GBDT Beats `class_weight="balanced"`

**Context:** Most public churn repositories enable `class_weight="balanced"` (or `SMOTE`) because churn rates sit between 12% (KKBox) and 26.5% (Telco).

**Decision:** Never use `class_weight="balanced"` for cost-sensitive retention targeting without explicit probability recalibration; prefer unweighted LightGBM or validation-fitted Platt scaling.

**Why:** Up-weighting minority events by $\frac{1 - \bar{y}}{\bar{y}}$ shifts predicted probabilities from the true posterior $P(Y=1 \mid X)$ to a prior-shifted odds scale. When downstream campaign targeting relies on a dollar-based Expected Net Benefit threshold:
$$p^* = \frac{C_{\text{offer}} + C_{\text{contact}}}{r_{\text{save}}(V - C_{\text{offer}}) + C_{\text{offer}}}$$
inflated probabilities trigger massive over-targeting of non-churners ("sure things"), subsidizing customers who would have renewed anyway.

---

## 2. Strict 60 / 20 / 20 Train / Validation / Test Isolation

**Context:** Tuning a classification cutoff on the same test split used to report campaign profit leaks the empirical noise of the test set into the decision boundary.

**Decision:** Partition every dataset 60% train / 20% validation / 20% test with ID-disjoint verification:
1. **Train (60%)** fits classifiers, survival models, and uplift meta-learners.
2. **Validation (20%)** audits Expected Calibration Error (ECE), fits post-hoc Platt calibrators, selects the winning model/meta-learner, and locks the empirical profit-maximizing cutoff.
3. **Test (20%)** is scored **once** to report ROC-AUC, PR-AUC, ECE, campaign net profit, 2,000-resample 90% bootstrap intervals, and the 144-cell stress test.

---

## 3. Out-of-Core DuckDB Point-in-Time SQL for KKBox Relational Logs

**Context:** In relational subscription data (`transactions_v2.csv` + `user_logs_v2.csv` in WSDM KKBox), raw logs often contain events after the prediction snapshot date (for instance, March 2017 cancellations inside `transactions_v2.csv`). Naive `GROUP BY msno` aggregations leak future cancellations directly into features, producing fake 0.99+ AUCs that collapse in production.

**Decision:** Perform all multi-table rolling-window aggregations (`7d / 30d / 90d` hours, completion rates, engagement decay slopes, auto-renew switches) inside DuckDB CTEs gated by `WHERE transaction_date <= cutoff_int` and `WHERE date <= cutoff_int`, enforced by an automated poisoning unit test (`test_duckdb_kkbox_point_in_time_anti_leakage`).

---

## 4. Linking CoxPH Survival Analysis Directly Into Retention Economics

**Context:** Most churn + survival repos treat survival curves as a detached EDA chart while still plugging a static `V = $500` constant into their ROI calculator.

**Decision:** Compute each active customer's conditional 36-month discounted remaining CLV from the fitted Cox Proportional Hazards model:
$$\text{CLV}_i = m_i \cdot g \sum_{h=1}^{36} \frac{\left(S_0(\tau_i + h) / S_0(\tau_i)\right)^{\exp(\eta_i)}}{(1 + d)^h}$$
and compare **Static-$V$ threshold targeting** against **Dynamic Survival-CLV targeting** ($\widehat{\text{ENB}}(p_i, \text{CLV}_i) > 0$). High-ARPU, medium-risk subscribers often merit outreach far ahead of low-ARPU, high-risk promotional users.

---

## 5. Collinearity-Aware Grouped Permutation Importance + Additivity-Grouped TreeSHAP

**Context:** Single-column permutation importance underestimates correlated pairs when shuffled independently or produces artifacts on impossible combinations (`tenure_months` vs `TotalCharges`; `hours_30d` vs `hours_90d`). Meanwhile, raw one-hot TreeSHAP splits categorical impact across dummy columns.

**Decision:**
- Permute domain-correlated blocks *jointly* to measure true signal block importance.
- Leverage exact SHAP additivity ($\phi_{\text{parent}} = \sum_{k \in \text{dummies}} \phi_k$) to report clean customer-level domain drivers.

---

## 6. Real RCT Data (Hillstrom 64,000 Customers) for Uplift Instead of Simulated Coin Flips

**Context:** Simulating `treatment ~ Bernoulli(0.4)` independently of outcomes on an observational churn table creates zero true treatment effect ($\tau(x) \equiv 0$), meaning any uplift model fit on it is fitting pure noise.

**Decision:** Keep observational churn modeling (Telco / KKBox) honest about what observational data can and cannot prove, and benchmark **S-Learner, T-Learner, and X-Learner** causal uplift models on Kevin Hillstrom's real **64,000-customer Randomized Controlled Trial**, validating Qini curves and empirical subgroup lift against ground-truth randomized control arms.
