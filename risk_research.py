
"""
Multi-asset volatility forecasting experiment.

Compares statistical and machine learning approaches to
forecasting future 20-day annualised realised volatility
across nine US sector ETFs.

Models are evaluated using purged walk-forward validation,
with a common out-of-sample evaluation period.

Forecast distribution diagnostics are included to investigate
extreme predictions and numerical stability.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge

from features import load_panel, prepare_risk_dataset

from model import (
    panel_walk_forward_splits,
    walk_forward_ml,
    r2_score,
    information_coefficient
)

from neural_models import walk_forward_mlp


# ============================================================
# 1. Data preparation
# ============================================================

Path("results").mkdir(exist_ok=True)

# Load the development dataset and construct risk features.
panel = load_panel("data/multi_asset.csv")

dataset, feature_cols = prepare_risk_dataset(panel)

X = dataset[feature_cols].to_numpy()
y = dataset["future_volatility_20"].to_numpy()

# The volatility target depends on opening prices up to
# 21 trading days after the signal date. Use a sufficiently
# large purge gap to prevent training targets from overlapping
# the testing period.
splits = panel_walk_forward_splits(
    dataset, n_splits=5, embargo=21
)


# ============================================================
# 2. Statistical volatility forecasts
# ============================================================

# Historical volatility assigns equal weight to squared
# returns within the most recent 20-day window.
#
# EWMA assigns exponentially decreasing weights to older
# observations, allowing faster adaptation to changing risk.
#
# Both forecasts are expressed in annualised volatility units.

predictions = {
    "Historical": dataset[
        "historical_volatility"
    ].to_numpy(),

    "EWMA": dataset[
        "ewma_volatility"
    ].to_numpy()
}


# ============================================================
# 3. Machine learning volatility forecasts
# ============================================================

# Predict log volatility rather than volatility directly.
#
# Transforming predictions back through the exponential
# function guarantees positive volatility forecasts for
# finite log predictions in exact arithmetic.
#
# This approach assumes strictly positive target values.

print("Training Ridge risk model", flush=True)

predictions["Ridge"] = walk_forward_ml(
    X, np.log(y), splits, Ridge(alpha=10)
)

# Convert predicted log volatility to annualised volatility.
predictions["Ridge"] = np.exp(
    predictions["Ridge"]
)

# Apply the same transformation to neural network predictions
# using an identical walk-forward validation scheme.
print("Training MLP risk model", flush=True)

predictions["MLP"] = np.exp(
    walk_forward_mlp(X, np.log(y), splits)
)


# ============================================================
# 4. Forecast performance evaluation
# ============================================================

# Restrict evaluation to the out-of-sample period defined
# by the Ridge predictions. All models use the same dates
# and asset observations for comparison.
valid = np.isfinite(predictions["Ridge"])

results = {}

for name, preds in predictions.items():

    p = preds[valid]
    actual = y[valid]

    results[name] = {
        # Coefficient of determination relative to the
        # realised evaluation-sample mean.
        "R2": r2_score(actual, p),

        # Root mean squared error penalises large forecasting
        # errors disproportionately.
        "RMSE": np.sqrt(
            np.mean((actual - p) ** 2)
        ),

        # Mean absolute error measures typical absolute
        # forecasting error and is less sensitive to outliers.
        "MAE": np.mean(np.abs(actual - p)),

        # Pearson correlation between predicted and
        # realised volatility.
        "IC": information_coefficient(p, actual)
    }

results_df = pd.DataFrame(results).T

print("\nVolatility forecasting results:")
print(results_df.round(6).to_string())

results_df.to_csv(
    "results/volatility_forecasting.csv"
)


# ============================================================
# 5. Forecast distribution diagnostics
# ============================================================

# Exponentiating predicted log volatility can amplify extreme
# positive predictions. Examine upper-tail quantiles to
# investigate this effect and identify unstable forecasts.
#
# These diagnostics are descriptive and are not used to
# retrospectively adjust model predictions.

quantiles = [0, 0.5, 0.95, 0.99, 0.999, 1]

quantile_results = {
    "Actual": np.quantile(y[valid], quantiles)
}

for name, preds in predictions.items():

    quantile_results[name] = np.quantile(
        preds[valid], quantiles
    )

quantile_df = pd.DataFrame(
    quantile_results,
    index=[
        "Minimum",
        "Median",
        "95th percentile",
        "99th percentile",
        "99.9th percentile",
        "Maximum"
    ]
).T

print("\nVolatility forecast distribution:")
print(quantile_df.round(6).to_string())

quantile_df.to_csv(
    "results/volatility_quantiles.csv"
)
