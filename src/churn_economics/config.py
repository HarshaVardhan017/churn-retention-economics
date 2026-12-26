"""Central configuration for splits, retention economics, survival CLV, and paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def figures_dir(self) -> Path:
        return self.root / "reports" / "figures"

    @property
    def metrics_dir(self) -> Path:
        return self.root / "reports" / "metrics"

    def ensure(self) -> "ProjectPaths":
        for d in (self.raw_dir, self.processed_dir, self.figures_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self


@dataclass(frozen=True)
class SplitConfig:
    """Strict 60 / 20 / 20 train / validation / test protocol.

    - train (60%): fit model weights and survival estimators
    - val   (20%): select model family, fit probability calibrator, tune profit threshold
    - test  (20%): scored ONCE for final metrics and bootstrap intervals
    """

    train_frac: float = 0.60
    val_frac: float = 0.20
    test_frac: float = 0.20
    random_state: int = 42


@dataclass(frozen=True)
class EconomicsConfig:
    """Unit economics of a customer retention intervention.

    Cash-flow model when targeting a customer with churn probability `p`:
    - Outreach cost `contact_cost` is incurred for every targeted customer.
    - If the customer would NOT have churned (1 - p), they redeem the offer anyway
      (subsidy / cannibalization of "sure things"), costing `offer_cost`.
    - If the customer WOULD have churned (p):
        * With probability `save_rate`, the offer retains them: net gain is
          `customer_value - offer_cost`.
        * With probability `1 - save_rate`, they still churn without redeeming the
          renewal credit (net gain 0 beyond `contact_cost`).

    Expected Net Benefit:
        ENB(p) = p * save_rate * (V - C_offer) - (1 - p) * C_offer - C_contact
    """

    customer_value: float = 500.0
    offer_cost: float = 50.0
    contact_cost: float = 0.0
    save_rate: float = 0.30
    monthly_discount_rate: float = 0.01
    clv_horizon_months: int = 36
    gross_margin: float = 0.75
    bootstrap_n: int = 2000
    ci_level: float = 0.90
    random_state: int = 42

    # 12 x 12 = 144-cell stress-test grid across offer cost and save rate
    offer_cost_grid: tuple[float, ...] = (
        25.0, 35.0, 45.0, 50.0, 60.0, 75.0, 85.0, 100.0, 110.0, 125.0, 140.0, 150.0
    )
    save_rate_grid: tuple[float, ...] = (
        0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60
    )

    @property
    def bayes_optimal_threshold(self) -> float:
        """Theoretical profit-maximizing probability cutoff assuming calibrated p."""
        denom = self.save_rate * (self.customer_value - self.offer_cost) + self.offer_cost
        if denom <= 0:
            return 1.0
        p_star = (self.offer_cost + self.contact_cost) / denom
        return float(min(max(p_star, 0.0), 1.0))
