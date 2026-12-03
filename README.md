# Quantitative Market Forecasting & Trading Timeline Engine

An institutional-style systematic prototype that forecasts market trajectories across **S&P 500, Dow Jones, and NASDAQ** equities and generates **forward-looking trading timelines**—scheduling when to `BUY`, `SELL`, `REBUY`, and `RESELL` while coordinating positions across an entire portfolio.

## Architecture

- **Time-Series Forecaster (`src/forecaster.py`)**: NumPy multi-horizon AR(p) ridge-regression forecaster with shrinkage-regularized covariance estimation.
- **Market Regime Detector (`src/regime.py`)**: Classifies rolling realized volatility and drawdown into `LOW_VOL_TREND`, `NORMAL`, and `HIGH_VOL_STRESS` regimes to dynamically adjust risk aversion and position caps.
- **Portfolio Timeline Optimizer (`src/timeline_optimizer.py`)**: Constructs multi-step execution schedules across large-cap equities, accounting for cross-stock covariance, turnover penalties, and position limits.
- **Autonomous Catalyst Agent (`src/catalyst_agent.py`)**: Processes global news and macroeconomic headlines to apply decaying sentiment/risk adjustments to upcoming trading windows.
- **C++17 Risk Kernel (`src/fast_cov.cpp`)**: High-performance C++17 EWMA covariance and marginal risk contribution (MRC) engine.
- **Walk-Forward Verification (`src/backtest.py`)**: Rolling walk-forward backtest with 5 bps transaction costs, Sharpe ratio, and max drawdown tracking vs. an equal-weight benchmark.

## Quick Start

```bash
pip install -r requirements.txt
python3 src/backtest.py
```

Build and run the C++17 EWMA risk kernel:

```bash
g++ -O3 -std=c++17 src/fast_cov.cpp -o fast_cov && ./fast_cov
```
