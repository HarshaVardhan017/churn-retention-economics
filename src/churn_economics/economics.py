"""Cost-sensitive profit thresholding, dynamic CLV targeting, bootstrap CIs, and 144-cell stress test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from churn_economics.config import EconomicsConfig


def customer_campaign_payoff(
    y_true: np.ndarray,
    customer_value: np.ndarray | float,
    offer_cost: float,
    save_rate: float,
    contact_cost: float = 0.0,
) -> np.ndarray:
    """Expected net cash-flow per targeted customer conditional on true churn outcome `y_true`.

    - True churner (y_true == 1): saved with probability `save_rate`, yielding
      `save_rate * (V_i - offer_cost) - contact_cost`.
    - True non-churner (y_true == 0): would have stayed anyway, redeems offer credit,
      yielding `-offer_cost - contact_cost`.
    """
    y = np.asarray(y_true, dtype=float)
    v = np.asarray(customer_value, dtype=float)
    payoff_if_churner = save_rate * (v - offer_cost) - contact_cost
    payoff_if_retainer = -offer_cost - contact_cost
    return np.where(y == 1.0, payoff_if_churner, payoff_if_retainer)


def expected_net_benefit(
    y_prob: np.ndarray,
    customer_value: np.ndarray | float,
    offer_cost: float,
    save_rate: float,
    contact_cost: float = 0.0,
) -> np.ndarray:
    """Ex-ante predicted Expected Net Benefit ENB(p_i, V_i) for targeting customer i."""
    p = np.asarray(y_prob, dtype=float)
    v = np.asarray(customer_value, dtype=float)
    return p * save_rate * (v - offer_cost) - (1.0 - p) * offer_cost - contact_cost


def sweep_profit_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cfg: EconomicsConfig,
    customer_value: np.ndarray | float | None = None,
    n_grid: int = 199,
) -> tuple[pd.DataFrame, float]:
    """Sweep probability cutoffs on validation set to find empirical profit-maximizing threshold."""
    v = cfg.customer_value if customer_value is None else customer_value
    payoffs = customer_campaign_payoff(
        y_true=y_true,
        customer_value=v,
        offer_cost=cfg.offer_cost,
        save_rate=cfg.save_rate,
        contact_cost=cfg.contact_cost,
    )
    thresholds = np.linspace(0.01, 0.99, n_grid)
    rows = []
    n = len(y_true)
    for t in thresholds:
        targeted = y_prob >= t
        profit = float(np.sum(payoffs[targeted]))
        rows.append(
            {
                "threshold": float(t),
                "total_profit": profit,
                "profit_per_customer": profit / max(n, 1),
                "targeted_count": int(np.sum(targeted)),
                "targeted_share": float(np.mean(targeted)),
            }
        )
    curve_df = pd.DataFrame(rows)
    best_idx = int(curve_df["total_profit"].idxmax())
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    return curve_df, best_threshold


@dataclass
class CampaignTestEvaluation:
    threshold_used: float
    bayes_threshold: float
    n_test: int
    targeted_share: float
    precision_at_threshold: float
    recall_at_threshold: float
    model_profit: float
    model_profit_ci: tuple[float, float]
    blanket_profit: float
    blanket_profit_ci: tuple[float, float]
    swing_vs_blanket: float
    swing_ci: tuple[float, float]
    profit_per_customer: float
    dynamic_clv_policy_profit: float | None = None
    dynamic_clv_static_threshold_profit: float | None = None


def evaluate_campaign_on_test(
    y_test: np.ndarray,
    p_test: np.ndarray,
    locked_val_threshold: float,
    cfg: EconomicsConfig,
    individual_clv: np.ndarray | None = None,
) -> CampaignTestEvaluation:
    """Score the held-out test set ONCE using the validation-locked cutoff + 2,000 bootstrap CIs."""
    y_test = np.asarray(y_test, dtype=int)
    p_test = np.asarray(p_test, dtype=float)
    n = len(y_test)

    payoffs = customer_campaign_payoff(
        y_true=y_test,
        customer_value=cfg.customer_value,
        offer_cost=cfg.offer_cost,
        save_rate=cfg.save_rate,
        contact_cost=cfg.contact_cost,
    )
    targeted = p_test >= locked_val_threshold
    tp = int(np.sum((targeted == 1) & (y_test == 1)))
    precision = tp / max(int(np.sum(targeted)), 1)
    recall = tp / max(int(np.sum(y_test == 1)), 1)

    model_profit = float(np.sum(payoffs[targeted]))
    blanket_profit = float(np.sum(payoffs))
    swing = model_profit - blanket_profit

    # Bootstrap 90% confidence intervals on test set
    rng = np.random.default_rng(cfg.random_state)
    alpha = (1.0 - cfg.ci_level) / 2.0
    lo_q, hi_q = 100.0 * alpha, 100.0 * (1.0 - alpha)

    boot_model = np.empty(cfg.bootstrap_n, dtype=float)
    boot_blanket = np.empty(cfg.bootstrap_n, dtype=float)
    boot_swing = np.empty(cfg.bootstrap_n, dtype=float)

    for b in range(cfg.bootstrap_n):
        idx = rng.integers(0, n, size=n)
        t_b = targeted[idx]
        pay_b = payoffs[idx]
        m_p = float(np.sum(pay_b[t_b]))
        bl_p = float(np.sum(pay_b))
        boot_model[b] = m_p
        boot_blanket[b] = bl_p
        boot_swing[b] = m_p - bl_p

    dyn_profit = None
    dyn_vs_static_cutoff_profit = None
    if individual_clv is not None:
        clv_vec = np.asarray(individual_clv, dtype=float)
        hetero_payoffs = customer_campaign_payoff(
            y_true=y_test,
            customer_value=clv_vec,
            offer_cost=cfg.offer_cost,
            save_rate=cfg.save_rate,
            contact_cost=cfg.contact_cost,
        )
        # Policy A: target whenever customer-specific ENB(p_i, CLV_i) > 0
        enb_i = expected_net_benefit(
            y_prob=p_test,
            customer_value=clv_vec,
            offer_cost=cfg.offer_cost,
            save_rate=cfg.save_rate,
            contact_cost=cfg.contact_cost,
        )
        dyn_profit = float(np.sum(hetero_payoffs[enb_i > 0.0]))
        # Policy B: apply uniform churn probability threshold (ignoring CLV heterogeneity) under same heterogeneous values
        mean_clv = float(np.mean(clv_vec))
        denom = cfg.save_rate * (mean_clv - cfg.offer_cost) + cfg.offer_cost
        uniform_t = (cfg.offer_cost + cfg.contact_cost) / max(denom, 1e-6)
        dyn_vs_static_cutoff_profit = float(np.sum(hetero_payoffs[p_test >= uniform_t]))

    return CampaignTestEvaluation(
        threshold_used=float(locked_val_threshold),
        bayes_threshold=cfg.bayes_optimal_threshold,
        n_test=n,
        targeted_share=float(np.mean(targeted)),
        precision_at_threshold=float(precision),
        recall_at_threshold=float(recall),
        model_profit=model_profit,
        model_profit_ci=(float(np.percentile(boot_model, lo_q)), float(np.percentile(boot_model, hi_q))),
        blanket_profit=blanket_profit,
        blanket_profit_ci=(float(np.percentile(boot_blanket, lo_q)), float(np.percentile(boot_blanket, hi_q))),
        swing_vs_blanket=swing,
        swing_ci=(float(np.percentile(boot_swing, lo_q)), float(np.percentile(boot_swing, hi_q))),
        profit_per_customer=model_profit / max(n, 1),
        dynamic_clv_policy_profit=dyn_profit,
        dynamic_clv_static_threshold_profit=dyn_vs_static_cutoff_profit,
    )


def run_144_cell_sensitivity(
    y_test: np.ndarray,
    p_test: np.ndarray,
    locked_threshold: float,
    cfg: EconomicsConfig,
    adapt_bayes_threshold: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Stress-test retention campaign profit across 12 x 12 = 144 (offer_cost, save_rate) pairs.

    mirrors ChurnGuard's sensitivity audit: fixes the shipped threshold (or uses Bayes-optimal
    cutoff if `adapt_bayes_threshold=True`) and evaluates how often the model is profitable
    and how often it beats a blanket campaign.
    """
    rows = []
    profitable_cells = 0
    beats_blanket_cells = 0
    total_cells = 0

    for c_offer in cfg.offer_cost_grid:
        for r_save in cfg.save_rate_grid:
            total_cells += 1
            payoffs = customer_campaign_payoff(
                y_true=y_test,
                customer_value=cfg.customer_value,
                offer_cost=c_offer,
                save_rate=r_save,
                contact_cost=cfg.contact_cost,
            )
            if adapt_bayes_threshold:
                denom = r_save * (cfg.customer_value - c_offer) + c_offer
                t_use = (c_offer + cfg.contact_cost) / denom if denom > 0 else 1.0
            else:
                t_use = locked_threshold

            targeted = p_test >= t_use
            m_prof = float(np.sum(payoffs[targeted]))
            b_prof = float(np.sum(payoffs))
            if m_prof > 0:
                profitable_cells += 1
            if m_prof > b_prof:
                beats_blanket_cells += 1

            rows.append(
                {
                    "offer_cost": float(c_offer),
                    "save_rate": float(r_save),
                    "model_profit": m_prof,
                    "blanket_profit": b_prof,
                    "swing_vs_blanket": m_prof - b_prof,
                }
            )

    summary = {
        "total_cells": total_cells,
        "profitable_cells": profitable_cells,
        "losing_cells": total_cells - profitable_cells,
        "beats_blanket_cells": beats_blanket_cells,
    }
    return pd.DataFrame(rows), summary
