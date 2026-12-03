"""Portfolio-level multi-step trading timeline optimizer."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class TimelineAction:
    step: int
    ticker: str
    action: str  # BUY, SELL, REBUY, RESELL, HOLD
    target_weight: float
    delta_weight: float


class PortfolioTimelineOptimizer:
    """Generates coordinated BUY/SELL/REBUY/RESELL schedules across a portfolio."""

    def __init__(
        self,
        risk_aversion: float = 3.0,
        turnover_penalty: float = 0.002,
        max_weight: float = 0.35,
        trade_threshold: float = 0.015,
    ) -> None:
        self.risk_aversion = risk_aversion
        self.turnover_penalty = turnover_penalty
        self.max_weight = max_weight
        self.trade_threshold = trade_threshold

    def _project_simplex(self, w: np.ndarray) -> np.ndarray:
        w = np.clip(w, 0.0, self.max_weight)
        total = float(np.sum(w))
        if total <= 1e-12:
            return np.ones_like(w) / len(w)
        return w / total

    def _optimize_step(
        self,
        mu: np.ndarray,
        cov: np.ndarray,
        prev_w: np.ndarray,
        n_iters: int = 80,
        lr: float = 0.15,
    ) -> np.ndarray:
        w = prev_w.copy()
        for _ in range(n_iters):
            grad = (
                mu
                - 2.0 * self.risk_aversion * (cov @ w)
                - 2.0 * self.turnover_penalty * (w - prev_w)
            )
            w = self._project_simplex(w + lr * grad)
        return w

    def generate_timeline(
        self,
        tickers: list[str],
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        initial_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[TimelineAction]]:
        """Build a multi-step portfolio execution timeline."""
        horizon, n_assets = expected_returns.shape
        w_prev = (
            initial_weights.copy()
            if initial_weights is not None
            else np.ones(n_assets) / n_assets
        )
        weight_path = np.zeros((horizon, n_assets))
        actions: list[TimelineAction] = []
        prior_actions: dict[str, str] = {}

        for step in range(horizon):
            w_next = self._optimize_step(expected_returns[step], cov_matrix, w_prev)
            weight_path[step] = w_next

            for i, ticker in enumerate(tickers):
                delta = float(w_next[i] - w_prev[i])
                if delta > self.trade_threshold:
                    action = "REBUY" if prior_actions.get(ticker) in {"SELL", "RESELL"} else "BUY"
                    prior_actions[ticker] = action
                elif delta < -self.trade_threshold:
                    action = "RESELL" if prior_actions.get(ticker) in {"BUY", "REBUY"} else "SELL"
                    prior_actions[ticker] = action
                else:
                    action = "HOLD"

                actions.append(
                    TimelineAction(
                        step=step + 1,
                        ticker=ticker,
                        action=action,
                        target_weight=float(w_next[i]),
                        delta_weight=delta,
                    )
                )
            w_prev = w_next

        return weight_path, actions
