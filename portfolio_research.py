
"""
Multi-asset return forecasting and portfolio optimisation.

This experiment compares classical machine learning and deep learning
models for daily return prediction across nine US sector ETFs.

Predictions are generated using purged walk-forward validation and
combined with EWMA covariance estimates to construct constrained
mean-variance portfolios with transaction cost penalties.

Portfolio performance is evaluated against equal-weight, minimum-
variance and SPY buy-and-hold benchmarks.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from model import (
    walk_forward_ml,
    r2_score,
    information_coefficient,
    panel_walk_forward_splits,
    cross_sectional_ic,
    sharpe_ratio
)

from features import load_panel, prepare_dataset
from neural_models import walk_forward_mlp
from risk import ewma_covariance
from backtest import portfolio_backtest


# ============================================================
# 1. Data preparation
# ============================================================

Path("results").mkdir(exist_ok=True)

# Load the development dataset containing nine sector ETFs and SPY.
panel = load_panel("data/multi_asset.csv")

# Construct causal features and forward open-to-open return targets.
dataset, feature_cols = prepare_dataset(panel)

X = dataset[feature_cols].to_numpy()
y = dataset["tradable_return"].to_numpy()

# Split observations chronologically by trading date rather than
# individual asset. The two-day purge prevents training labels
# from using prices observed during the testing period.
splits = panel_walk_forward_splits(
    dataset, n_splits=5, embargo=2
)


# ============================================================
# 2. Model configuration
# ============================================================

# Each model is paired with a Boolean indicating whether its
# input features should be standardised.
# Linear models use scaling; tree-based models do not require it.

models = {
    "OLS": (
        LinearRegression(), True
    ),

    "Ridge": (
        Ridge(alpha=10), True
    ),

    "Random Forest": (
        RandomForestRegressor(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=100,
            random_state=42,
            n_jobs=-1
        ), False
    ),

    "Gradient Boosting": (
        GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=3,
            min_samples_leaf=100,
            random_state=42
        ), False
    )
}


# ============================================================
# 3. Walk-forward return forecasting
# ============================================================

model_predictions = {}

# Refit each model on expanding historical training windows.
# Feature scaling, where applicable, is fitted exclusively on
# the training observations within each fold.

for name, (estimator, scale) in models.items():
    print("Training:", name, flush=True)

    model_predictions[name] = walk_forward_ml(
        X, y, splits, estimator, scale=scale
    )

# Train a PyTorch multilayer perceptron using the same
# walk-forward splits for a comparable evaluation.
model_predictions["MLP"] = walk_forward_mlp(
    X, y, splits
)


# ============================================================
# 4. Predictive performance evaluation
# ============================================================

results = {}

for name, preds in model_predictions.items():

    # Exclude the initial training period, for which no
    # out-of-sample predictions are generated.
    valid = np.isfinite(preds)

    # Calculate daily cross-sectional Spearman correlations
    # between predicted and realised asset returns.
    daily_ic = cross_sectional_ic(
        preds, y, dataset.index
    )

    results[name] = {
        # Squared-error performance relative to the
        # realised evaluation-sample mean.
        "R2": r2_score(y[valid], preds[valid]),

        # Pearson correlation across out-of-sample observations.
        "IC": information_coefficient(
            preds[valid], y[valid]
        ),

        # Fraction of evaluated dates with defined Rank IC.
        # Constant cross-sectional predictions produce undefined
        # rank correlations.
        "Rank IC coverage": daily_ic.notna().mean(),

        "Mean Rank IC": daily_ic.mean(),

        "Rank IC std": daily_ic.std(),

        # Proportion of valid trading dates with positive
        # cross-sectional predictive correlation.
        "Positive Rank IC fraction": (
            daily_ic.dropna() > 0
        ).mean()
    }

results_df = pd.DataFrame(results).T

print(results_df.round(6).to_string())

results_df.to_csv("results/return_forecasting.csv")


# ============================================================
# 5. Dynamic covariance estimation
# ============================================================

# Convert opening prices from panel format into a date-by-asset
# matrix. SPY is reserved as a market benchmark and is excluded
# from the investable sector ETF universe.
open_prices = panel["Open"].unstack("Ticker")

asset_prices = open_prices.drop(columns="SPY")

# Historical open-to-open returns observable by each signal date.
historical_returns = asset_prices.pct_change().dropna()

# Estimate time-varying daily covariance matrices using
# an exponentially weighted second-moment estimator.
# The default decay factor is 0.94.
covariances = ewma_covariance(historical_returns)


# ============================================================
# 6. Construct cross-sectional prediction matrices
# ============================================================

# Reshape realised returns into a matrix with trading dates
# as rows and individual sector ETFs as columns.
actual_matrix = dataset["tradable_return"].unstack(
    "Ticker"
)

prediction_matrices = {}

# Apply the same transformation to each model's forecasts.
# Remove dates without a complete cross-sectional prediction.
for name, preds in model_predictions.items():

    prediction_matrices[name] = pd.Series(
        preds, index=dataset.index
    ).unstack("Ticker").dropna()

# Establish a common out-of-sample evaluation period.
dates = prediction_matrices["OLS"].index

# Ensure that the asset ordering agrees with the ordering
# used in the covariance matrices.
actual_matrix = actual_matrix.loc[
    dates, asset_prices.columns
]

print("Return matrix:", actual_matrix.shape)


# ============================================================
# 7. Machine learning portfolio backtesting
# ============================================================

performances = {}
portfolio_weights = {}

for name, preds in prediction_matrices.items():

    print("Backtesting:", name, flush=True)

    # Align predictions with the common evaluation dates
    # and covariance matrix asset ordering.
    preds = preds.loc[
        dates, asset_prices.columns
    ]

    # Construct daily portfolios through constrained
    # mean-variance optimisation.
    #
    # Objective:
    #   maximise expected return minus risk and turnover penalties.
    #
    # Constraints:
    #   - Long-only positions
    #   - Fully invested portfolio
    #   - Maximum individual asset weight of 30%
    #
    # Transaction costs are charged at 5 basis points per
    # unit of turnover, including initial portfolio entry.

    performance, weights = portfolio_backtest(
        preds,
        actual_matrix,
        covariances,
        risk_aversion=10,
        cost_bps=5,
        max_weight=0.30
    )

    performances[name] = performance
    portfolio_weights[name] = weights


# ============================================================
# 8. Equal-weight benchmark
# ============================================================

# Rebalance to equal allocations across all nine sector ETFs.
# This benchmark isolates the contribution of portfolio
# optimisation relative to naive diversification.

performance_ew, weights_ew = portfolio_backtest(
    prediction_matrices["OLS"].loc[
        dates, asset_prices.columns
    ],
    actual_matrix,
    covariances,
    cost_bps=5,
    strategy="equal_weight"
)

performances["Equal Weight"] = performance_ew
portfolio_weights["Equal Weight"] = weights_ew


# ============================================================
# 9. SPY buy-and-hold benchmark
# ============================================================

# Use the same executable return horizon as the sector portfolios.
# A signal generated on date t corresponds to a holding period
# from the opening price on t+1 to the opening price on t+2.

spy_returns = (
    open_prices["SPY"].shift(-2)
    / open_prices["SPY"].shift(-1) - 1
).loc[dates]

# Buy-and-hold incurs an initial entry cost but no subsequent
# rebalancing costs. Terminal liquidation costs are excluded.

spy_costs = np.zeros(len(dates))
spy_costs[0] = 5 / 10000

spy_turnover = np.zeros(len(dates))
spy_turnover[0] = 1

performances["SPY"] = pd.DataFrame({
    "gross_return": spy_returns.to_numpy(),
    "transaction_cost": spy_costs,
    "net_return": spy_returns.to_numpy() - spy_costs,
    "turnover": spy_turnover
}, index=dates)


# ============================================================
# 10. Minimum-variance benchmark
# ============================================================

# Set expected returns to zero to isolate the contribution
# of covariance estimation and risk-based asset allocation.
# Retain the same constraints and transaction cost penalty
# as the machine learning portfolios.

zero_predictions = pd.DataFrame(
    0.0,
    index=dates,
    columns=asset_prices.columns
)

performance_mv, weights_mv = portfolio_backtest(
    zero_predictions,
    actual_matrix,
    covariances,
    risk_aversion=10,
    cost_bps=5,
    max_weight=0.30
)

performances["Minimum Variance"] = performance_mv
portfolio_weights["Minimum Variance"] = weights_mv


# ============================================================
# 11. Portfolio performance evaluation
# ============================================================

portfolio_results = {}

for name, performance in performances.items():

    # All performance metrics are calculated using returns
    # after the assumed proportional transaction costs.
    returns = performance["net_return"]

    # Compound daily returns to obtain portfolio wealth,
    # assuming an initial investment value of one.
    equity = (1 + returns).cumprod()

    # Include initial capital when calculating historical peaks.
    running_max = equity.cummax().clip(lower=1.0)

    drawdown = equity / running_max - 1

    portfolio_results[name] = {
        # Arithmetic annualised mean return.
        "Annualised mean": returns.mean() * 252,

        # Compound annual growth rate.
        "CAGR": equity.iloc[-1] ** (
            252 / len(returns)
        ) - 1,

        # Annualised sample standard deviation of daily returns.
        "Annualised volatility": (
            returns.std() * np.sqrt(252)
        ),

        # Annualised Sharpe ratio assuming a zero risk-free rate.
        "Sharpe": sharpe_ratio(
            returns.to_numpy(), 252
        ),

        # Largest percentage decline from a previous wealth peak.
        "Max drawdown": drawdown.min(),

        # Average daily absolute change in portfolio allocation,
        # accounting for weight drift between rebalances.
        "Daily turnover": performance["turnover"].mean(),

        # Cumulative compounded return over the evaluation period.
        "Total return": equity.iloc[-1] - 1
    }

portfolio_results_df = pd.DataFrame(
    portfolio_results
).T

print(portfolio_results_df.round(6).to_string())


# ============================================================
# 12. Export research results
# ============================================================

# Save daily performance histories for subsequent analysis
# and visualisation.
for name, performance in performances.items():
    filename = name.lower().replace(" ", "_")

    performance.to_csv(
        f"results/{filename}_performance.csv"
    )

# Save portfolio allocations for examining diversification,
# concentration and changes in asset exposure.
for name, weights in portfolio_weights.items():
    filename = name.lower().replace(" ", "_")

    weights.to_csv(
        f"results/{filename}_weights.csv"
    )

# Save out-of-sample predictions so that robustness experiments
# can be conducted without retraining the forecasting models.
for name, preds in prediction_matrices.items():
    filename = name.lower().replace(" ", "_")

    preds.to_csv(
        f"results/{filename}_predictions.csv"
    )

# Export the aggregate portfolio performance comparison.
portfolio_results_df.to_csv(
    "results/portfolio_summary.csv"
)
