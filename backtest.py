"""Rolling walk-forward verification for the trading timeline engine."""

from __future__ import annotations
import numpy as np

from catalyst_agent import CatalystAgent
from forecaster import TimeSeriesForecaster
from regime import RegimeDetector
from timeline_optimizer import PortfolioTimelineOptimizer

# Institutional large-cap universe (S&P 500, Dow Jones, NASDAQ)
UNIVERSE = ["AAPL", "MSFT", "NVDA", "JPM", "CAT", "WMT"]


def simulate_market_returns(
    n_days: int = 280, n_assets: int = len(UNIVERSE), seed: int = 42
) -> np.ndarray:
    """Generate correlated NYSE/NASDAQ-style daily equity returns."""
    rng = np.random.default_rng(seed)
    market_factor = rng.normal(0.0004, 0.0095, size=(n_days, 1))
    betas = np.array([1.15, 1.05, 1.45, 0.95, 1.00, 0.65])[:n_assets]
    idio = rng.normal(0.0, 0.008, size=(n_days, n_assets))
    returns = market_factor * betas + idio
    for t in range(1, n_days):
        returns[t] += 0.08 * returns[t - 1]
    return returns


def max_drawdown(daily_returns: np.ndarray) -> float:
    curve = np.cumprod(1.0 + daily_returns)
    peak = np.maximum.accumulate(curve)
    return float(np.min(curve / peak - 1.0))


def main() -> None:
    returns = simulate_market_returns()
    lookback = 200
    horizon = 5
    tx_cost_bps = 5.0 / 10_000.0  # 5 bps institutional execution cost

    forecaster = TimeSeriesForecaster(lags=5)
    catalyst = CatalystAgent()
    regime_detector = RegimeDetector(window=21)

    w_curr = np.ones(len(UNIVERSE)) / len(UNIVERSE)
    w_eq = np.ones(len(UNIVERSE)) / len(UNIVERSE)
    strat_returns = []
    bench_returns = []
    latest_actions = []

    for t in range(lookback, len(returns)):
        hist = returns[t - lookback : t]
        regime = regime_detector.detect(hist)
        optimizer = PortfolioTimelineOptimizer(
            risk_aversion=3.0 * regime.risk_aversion_mult,
            max_weight=regime.max_weight_cap,
        )

        mu_hat, cov_hat = forecaster.forecast(hist, horizon=horizon)
        mu_adj = mu_hat + catalyst.compute_adjustments(UNIVERSE, horizon=horizon)
        weight_path, actions = optimizer.generate_timeline(
            UNIVERSE, mu_adj, cov_hat, initial_weights=w_curr
        )

        w_next = weight_path[0]
        turnover = float(np.sum(np.abs(w_next - w_curr)))
        realized = float(np.dot(returns[t], w_next)) - tx_cost_bps * turnover
        strat_returns.append(realized)
        bench_returns.append(float(np.dot(returns[t], w_eq)))
        w_curr = w_next
        latest_actions = actions

    strat_arr = np.array(strat_returns)
    bench_arr = np.array(bench_returns)

    print("=== Latest 5-Step Portfolio Trading Timeline ===")
    for step in range(1, horizon + 1):
        step_actions = [a for a in latest_actions if a.step == step and a.action != "HOLD"]
        summary = ", ".join(
            f"{a.ticker}: {a.action} -> {a.target_weight:.1%}" for a in step_actions
        ) or "HOLD all positions"
        print(f"Day +{step}: {summary}")

    sharpe_opt = np.mean(strat_arr) / (np.std(strat_arr) + 1e-9) * np.sqrt(252)
    sharpe_eq = np.mean(bench_arr) / (np.std(bench_arr) + 1e-9) * np.sqrt(252)

    print(f"\n=== Rolling Walk-Forward Verification ({len(strat_arr)} Trading Days) ===")
    print(
        f"Timeline Engine | Return: {(np.prod(1 + strat_arr) - 1):.2%} | "
        f"Sharpe: {sharpe_opt:.2f} | Max DD: {max_drawdown(strat_arr):.2%}"
    )
    print(
        f"Equal-Weight    | Return: {(np.prod(1 + bench_arr) - 1):.2%} | "
        f"Sharpe: {sharpe_eq:.2f} | Max DD: {max_drawdown(bench_arr):.2%}"
    )


if __name__ == "__main__":
    main()
