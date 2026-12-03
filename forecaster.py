"""Multi-horizon time-series forecaster for large-cap equity portfolios."""

from __future__ import annotations
import numpy as np


class TimeSeriesForecaster:
    """Combines AR(p) ridge regression with short-term mean reversion."""

    def __init__(self, lags: int = 5, ridge_alpha: float = 1e-2) -> None:
        self.lags = lags
        self.ridge_alpha = ridge_alpha

    def _fit_ar(self, series: np.ndarray) -> np.ndarray:
        n = len(series)
        if n <= self.lags + 2:
            return np.zeros(self.lags + 1)
        X = np.column_stack(
            [np.ones(n - self.lags)]
            + [series[self.lags - k : n - k] for k in range(1, self.lags + 1)]
        )
        y = series[self.lags :]
        reg = self.ridge_alpha * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        return np.linalg.solve(X.T @ X + reg, X.T @ y)

    def forecast(
        self, returns: np.ndarray, horizon: int = 5
    ) -> tuple[np.ndarray, np.ndarray]:
        """Forecast multi-step expected returns and sample covariance.

        Args:
            returns: Array of shape (T, N) with historical daily returns.
            horizon: Number of future steps to forecast.

        Returns:
            expected_returns: Array of shape (horizon, N).
            cov_matrix: Regularized covariance matrix of shape (N, N).
        """
        t_len, n_assets = returns.shape
        preds = np.zeros((horizon, n_assets))

        for j in range(n_assets):
            series = returns[:, j].copy()
            coeffs = self._fit_ar(series)
            window = list(series[-self.lags :])
            for step in range(horizon):
                feats = np.array([1.0] + window[-self.lags :][::-1])
                ar_pred = float(np.dot(coeffs, feats))
                # Blend with mild mean-reversion damping over longer horizons
                damped = ar_pred * (0.85 ** step)
                preds[step, j] = np.clip(damped, -0.05, 0.05)
                window.append(preds[step, j])

        cov = np.cov(returns, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        # Shrinkage toward diagonal for numerical stability
        diag = np.diag(np.diag(cov))
        cov_reg = 0.85 * cov + 0.15 * diag + 1e-6 * np.eye(n_assets)
        return preds, cov_reg
