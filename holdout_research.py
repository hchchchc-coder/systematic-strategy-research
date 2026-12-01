
"""
Independent holdout evaluation of multi-asset trading strategies.

Models are trained using the 2005-2025 development dataset
and evaluated on previously reserved 2026 observations.

Model configurations and portfolio optimisation parameters
are fixed before holdout evaluation. No hyperparameter tuning
or model selection is performed using holdout observations.

Both predictive accuracy and transaction-cost-adjusted
portfolio performance are evaluated.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.preprocessing import StandardScaler

from features import load_panel, prepare_dataset
from neural_models import fit_mlp

from model import (
    r2_score,
    information_coefficient,
    cross_sectional_ic,
    sharpe_ratio
)

from risk import ewma_covariance
from backtest import portfolio_backtest


# ============================================================
# 1. Development and holdout data preparation
# ============================================================

development_panel = load_panel(
    "data/multi_asset.csv"
)

holdout_panel = load_panel(
    "data/holdout.csv"
)

# Combine historical market observations before constructing
# features so that rolling indicators are available from
# the beginning of the holdout period.
#
# This provides historical context without fitting models
# on holdout observations.
combined_panel = pd.concat([
    development_panel,
    holdout_panel
]).sort_index()

dataset, feature_cols = prepare_dataset(
    combined_panel
)

dates = dataset.index.get_level_values("Date")

# The holdout period begins in January 2026.
cutoff = pd.Timestamp("2026-01-01")

development_dates = dates[
    dates < cutoff
].unique().sort_values()

# Exclude the final two development signal dates because
# their forward open-to-open targets may require prices
# observed during the holdout period.
last_training_date = development_dates[-3]

train_mask = dates <= last_training_date
test_mask = dates >= cutoff

# Construct separate training and holdout feature matrices.
X_train = dataset.loc[
    train_mask, feature_cols
].to_numpy()

y_train = dataset.loc[
    train_mask, "tradable_return"
].to_numpy()

X_test = dataset.loc[
    test_mask, feature_cols
].to_numpy()

y_test = dataset.loc[
    test_mask, "tradable_return"
].to_numpy()

# Report dataset dimensions and temporal boundaries
# for transparency and reproducibility.
print("Training shape:", X_train.shape)
print("Holdout shape:", X_test.shape)

print("Last training signal date:",
      dates[train_mask].max())

print("First holdout signal date:",
      dates[test_mask].min())

print("Last holdout signal date:",
      dates[test_mask].max())


# ============================================================
# 2. Frozen model configurations
# ============================================================

# Retain the same model configurations used during the
# development-period experiments.
#
# Each estimator is paired with a Boolean indicating
# whether feature standardisation is required.

models = {
    "OLS": (
        LinearRegression(),
        True
    ),

    "Ridge": (
        Ridge(alpha=10),
        True
    ),

    "Random Forest": (
        RandomForestRegressor(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=100,
            random_state=42,
            n_jobs=-1
        ),
        False
    ),

    "Gradient Boosting": (
        GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=3,
            min_samples_leaf=100,
            random_state=42
        ),
        False
    )
}


# ============================================================
# 3. Model training and holdout inference
# ============================================================

predictions = {}

# Unlike the development-period walk-forward experiment,
# each model is fitted once using the complete eligible
# development dataset.
#
# Fitted model parameters remain unchanged throughout
# the holdout period.

for name, (model, scale) in models.items():

    print("Training:", name, flush=True)

    # Fit standardisation parameters exclusively on the
    # development dataset to prevent information leakage.
    if scale:
        scaler = StandardScaler()

        X_tr = scaler.fit_transform(X_train)
        X_te = scaler.transform(X_test)

    else:
        X_tr = X_train
        X_te = X_test

    model.fit(X_tr, y_train)

    predictions[name] = model.predict(X_te)


# Train the PyTorch neural network using the same development
# data and its existing architecture and training configuration.
print("Training: MLP", flush=True)

predictions["MLP"] = fit_mlp(
    X_train, y_train, X_test
)


# ============================================================
# 4. Holdout predictive performance
# ============================================================

test_index = dataset.index[test_mask]

prediction_results = {}

for name, preds in predictions.items():

    # Calculate daily Spearman rank correlations across
    # the investable sector ETF universe.
    daily_ic = cross_sectional_ic(
        preds, y_test, test_index
    )

    prediction_results[name] = {
        # Coefficient of determination relative to the
        # realised holdout-sample mean.
        "R2": r2_score(y_test, preds),

        # Pooled Pearson information coefficient.
        "IC": information_coefficient(
            preds, y_test
        ),

        # Average daily cross-sectional rank correlation.
        "Mean Rank IC": daily_ic.mean(),

        # Fraction of dates with defined rank correlations.
        "Rank IC coverage": daily_ic.notna().mean()
    }

prediction_summary = pd.DataFrame(
    prediction_results
).T

print("\nHoldout prediction results:")

print(prediction_summary.round(6).to_string())


# ============================================================
# 5. Dynamic covariance estimation
# ============================================================

# Reshape opening prices into a date-by-asset matrix.
open_prices = combined_panel[
    "Open"
].unstack("Ticker")

# Exclude the broad-market benchmark from the
# investable asset universe.
asset_prices = open_prices.drop(
    columns="SPY"
)

# Initialise covariance estimates using historical data
# and update them sequentially as new returns become known.
#
# Unlike the fitted return forecasting models, the EWMA
# covariance estimates continue to adapt throughout the
# holdout period using contemporaneously available data.
covariances = ewma_covariance(
    asset_prices.pct_change().dropna()
)


# ============================================================
# 6. Cross-sectional portfolio inputs
# ============================================================

# Convert realised holdout returns into a date-by-asset matrix.
actual_matrix = pd.Series(
    y_test,
    index=test_index
).unstack("Ticker")

# Match the asset ordering used by the covariance estimator.
actual_matrix = actual_matrix[
    asset_prices.columns
]

test_dates = actual_matrix.index

prediction_matrices = {}

# Reshape model predictions into aligned daily
# cross-sectional return vectors.
for name, preds in predictions.items():

    prediction_matrices[name] = pd.Series(
        preds,
        index=test_index
    ).unstack("Ticker")[asset_prices.columns]


# Include a risk-only benchmark by setting expected
# asset returns to zero.
#
# This isolates the contribution of covariance-based
# allocation and transaction cost penalties.
prediction_matrices["Minimum Variance"] = (
    pd.DataFrame(
        0.0,
        index=test_dates,
        columns=asset_prices.columns
    )
)


# ============================================================
# 7. Holdout portfolio backtesting
# ============================================================

performances = {}
portfolio_weights = {}

# Evaluate all model-driven portfolios and the minimum-
# variance benchmark using identical portfolio constraints.
#
# Parameters are retained from the development experiments:
#   - Risk aversion: 10
#   - Transaction cost: 5 basis points
#   - Maximum individual allocation: 30%
#   - Long-only and fully invested portfolios
#
# Each portfolio begins the holdout experiment from cash.

for name, preds in prediction_matrices.items():

    print("Backtesting:", name, flush=True)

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

# Rebalance daily to equal allocations across all nine
# sector ETFs, using the same transaction cost assumption.

performance_ew, weights_ew = portfolio_backtest(
    prediction_matrices["OLS"],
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

# Match the executable open-to-open holding periods
# used by the optimised portfolios.
spy_returns = (
    open_prices["SPY"].shift(-2)
    / open_prices["SPY"].shift(-1)
    - 1
).loc[test_dates]

# Include the initial cost of establishing market exposure.
# No subsequent rebalancing or terminal liquidation costs
# are charged.

spy_costs = np.zeros(len(test_dates))
spy_costs[0] = 5 / 10000

spy_turnover = np.zeros(len(test_dates))
spy_turnover[0] = 1

performances["SPY"] = pd.DataFrame({
    "gross_return": spy_returns.to_numpy(),
    "transaction_cost": spy_costs,
    "net_return": spy_returns.to_numpy() - spy_costs,
    "turnover": spy_turnover
}, index=test_dates)

# Verify that all five model-driven portfolios and
# three benchmark portfolios have been recorded.
print("Saved strategies:", list(performances.keys()))

assert len(performances) == 8


# ============================================================
# 10. Holdout portfolio performance evaluation
# ============================================================

portfolio_results = {}

for name, performance in performances.items():

    # Evaluate portfolio returns after transaction costs.
    returns = performance["net_return"]

    # Calculate cumulative portfolio wealth.
    equity = (1 + returns).cumprod()

    # Include initial capital when calculating drawdowns.
    drawdown = (
        equity / equity.cummax().clip(lower=1)
        - 1
    )

    portfolio_results[name] = {
        # Arithmetic annualised mean return.
        "Annualised mean": returns.mean() * 252,

        # Annualised compounded growth rate.
        "CAGR": equity.iloc[-1] ** (
            252 / len(returns)
        ) - 1,

        # Annualised sample volatility.
        "Annualised volatility": (
            returns.std() * np.sqrt(252)
        ),

        # Risk-adjusted return assuming a zero risk-free rate.
        "Sharpe": sharpe_ratio(
            returns.to_numpy(), 252
        ),

        # Largest percentage decline from a historical peak.
        "Max drawdown": drawdown.min(),

        # Average daily turnover, accounting for weight drift.
        "Daily turnover": performance["turnover"].mean(),

        # Actual cumulative return over the holdout period.
        "Total return": equity.iloc[-1] - 1
    }

portfolio_summary = pd.DataFrame(
    portfolio_results
).T

print("\nHoldout portfolio results:")

print(portfolio_summary.round(6).to_string())


# ============================================================
# 11. Export independent holdout results
# ============================================================

# Store holdout results separately from development results
# to maintain a clear distinction between the experiments.
output_dir = Path("results/holdout")
output_dir.mkdir(parents=True, exist_ok=True)

# Export aggregate predictive and portfolio performance.
prediction_summary.to_csv(
    output_dir / "prediction_summary.csv"
)

portfolio_summary.to_csv(
    output_dir / "portfolio_summary.csv"
)

# Export daily portfolio performance histories.
for name, performance in performances.items():

    filename = name.lower().replace(" ", "_")

    performance.to_csv(
        output_dir / f"{filename}_performance.csv"
    )

# Export historical portfolio allocations.
for name, weights in portfolio_weights.items():

    filename = name.lower().replace(" ", "_")

    weights.to_csv(
        output_dir / f"{filename}_weights.csv"
    )
