"""Autonomous world-news and macroeconomic catalyst scoring module."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class CatalystEvent:
    headline: str
    affected_tickers: list[str]
    sentiment: float  # [-1.0, 1.0]
    confidence: float  # [0.0, 1.0]


class CatalystAgent:
    """Translates macro/news events into return adjustments for the timeline."""

    def __init__(self, impact_scale: float = 0.004) -> None:
        self.impact_scale = impact_scale

    def fetch_recent_events(self) -> list[CatalystEvent]:
        """Placeholder feed of institutional macro & sector catalysts."""
        return [
            CatalystEvent(
                headline="Fed signals steady rate path; mega-cap tech guidance beats",
                affected_tickers=["AAPL", "MSFT", "NVDA"],
                sentiment=0.65,
                confidence=0.80,
            ),
            CatalystEvent(
                headline="Industrial supply chain easing supports Dow industrials",
                affected_tickers=["CAT", "JPM"],
                sentiment=0.35,
                confidence=0.70,
            ),
            CatalystEvent(
                headline="Energy input costs rise modestly on global shipping delays",
                affected_tickers=["WMT", "CAT"],
                sentiment=-0.25,
                confidence=0.65,
            ),
        ]

    def compute_adjustments(
        self, tickers: list[str], horizon: int, events: list[CatalystEvent] | None = None
    ) -> np.ndarray:
        """Compute decaying per-step return adjustments of shape (horizon, N)."""
        events = events if events is not None else self.fetch_recent_events()
        adj = np.zeros((horizon, len(tickers)))
        ticker_idx = {t: i for i, t in enumerate(tickers)}

        for ev in events:
            delta = self.impact_scale * ev.sentiment * ev.confidence
            for t in ev.affected_tickers:
                if t in ticker_idx:
                    idx = ticker_idx[t]
                    for step in range(horizon):
                        adj[step, idx] += delta * (0.7 ** step)
        return adj
