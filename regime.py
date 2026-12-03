"""Market regime detection based on rolling realized volatility and drawdown."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class RegimeState:
    label: str  # LOW_VOL_TREND | NORMAL | HIGH_VOL_STRESS
    annualized_vol: float
    risk_aversion_mult: float
    max_weight_cap: float


class RegimeDetector:
    """Classifies equity market regimes to adapt portfolio risk budgets."""

    def __init__(self, window: int = 21) -> None:
        self.window = window

    def detect(self, returns: np.ndarray) -> RegimeState:
        """Estimate current market regime from equal-weight index returns."""
        index_ret = np.mean(returns[-self.window :], axis=1)
        ann_vol = float(np.std(index_ret) * np.sqrt(252))
        cum_curve = np.cumprod(1.0 + index_ret)
        drawdown = float(np.min(cum_curve / np.maximum.accumulate(cum_curve) - 1.0))

        if ann_vol > 0.24 or drawdown < -0.08:
            return RegimeState(
                label="HIGH_VOL_STRESS",
                annualized_vol=ann_vol,
                risk_aversion_mult=1.8,
                max_weight_cap=0.22,
            )
        if ann_vol < 0.13 and drawdown > -0.03:
            return RegimeState(
                label="LOW_VOL_TREND",
                annualized_vol=ann_vol,
                risk_aversion_mult=0.85,
                max_weight_cap=0.35,
            )
        return RegimeState(
            label="NORMAL",
            annualized_vol=ann_vol,
            risk_aversion_mult=1.0,
            max_weight_cap=0.30,
        )
