
"""
Transaction cost sensitivity analysis.

Investigates the robustness of portfolio performance under
different proportional transaction cost assumptions.

Portfolio allocations are recomputed at each cost level,
allowing the optimiser to adapt its trading behaviour.

Previously saved out-of-sample return predictions are reused
to avoid unnecessary model retraining.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from features import load_panel, prepare_dataset
from risk import ewma_covariance
from backtest import portfolio_backtest
from model import sharpe_ratio


# ============================================================
# 1. Data preparation and covariance estimation
# ============================================================

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

# Conduct sensitivity analysis exclusively on the
# development-period dataset.
panel = load_panel("data/multi_asset.csv")
dataset, _ = prepare_dataset(panel)

# Construct a date-by-asset opening price matrix.
# Exclude SPY from the investable sector ETF universe.
prices = panel["Open"].unstack("Ticker")
prices = prices.drop(columns="SPY")

# Estimate daily covariance matrices using historical
# open-to-open returns.
covariances = ewma_covariance(
    prices.pct_change().dropna()
)

# Construct a matrix of realised forward asset returns.
actual_matrix = dataset[
    "tradable_return"
].unstack("Ticker")


# ============================================================
# 2. Load previously generated return forecasts
# ============================================================

# Evaluate the two ensemble models, the neural network,
# and a risk-only benchmark.
#
# Saved predictions were generated using purged
# walk-forward validation in portfolio_research.py.

models = {
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
    "MLP": "mlp"
}

predictions = {}

for name, filename in models.items():

    preds = pd.read_csv(
        f"results/{filename}_predictions.csv",
        index_col=0,
        parse_dates=True
    )

    # Exclude dates without complete asset predictions.
    predictions[name] = preds.dropna()

# Establish a common out-of-sample evaluation period.
dates = predictions["Gradient Boosting"].index

# Align realised returns with prediction dates and
# the asset ordering used by the covariance matrices.
actual_matrix = actual_matrix.loc[
    dates, prices.columns
]

# Include transaction-cost-penalised minimum-variance
# optimisation as a benchmark without return forecasts.
predictions["Minimum Variance"] = pd.DataFrame(
    0.0,
    index=dates,
    columns=prices.columns
)


# ============================================================
# 3. Transaction cost sensitivity experiment
# ============================================================

# Evaluate a range of proportional trading costs:
#
#   0 bps: frictionless theoretical benchmark
#   1 bps: low-cost execution assumption
#   5 bps: baseline research assumption
#  10 bps: higher-cost execution assumption
#  20 bps: transaction cost stress scenario

cost_levels = [0, 1, 5, 10, 20]

records = []

for cost in cost_levels:

    for name, preds in predictions.items():

        print(
            f"Testing {name}, cost = {cost} bps",
            flush=True
        )

        # Ensure consistent dates and asset ordering
        # across all portfolio strategies.
        preds = preds.loc[dates, prices.columns]

        # Recompute optimal portfolio allocations at each
        # transaction cost level.
        #
        # Transaction costs enter both the optimisation
        # objective and realised net return calculations.
        #
        # Risk aversion and allocation constraints remain
        # unchanged to isolate the effect of trading costs.

        performance, _ = portfolio_backtest(
            preds,
            actual_matrix,
            covariances,
            risk_aversion=10,
            cost_bps=cost,
            max_weight=0.30
        )

        returns = performance["net_return"]

        # Record risk-adjusted performance, annualised
        # arithmetic returns and average daily turnover.
        records.append({
            "Model": name,

            "Cost (bps)": cost,

            "Sharpe": sharpe_ratio(
                returns.to_numpy(), 252
            ),

            "Annualised mean": returns.mean() * 252,

            "Turnover": performance["turnover"].mean()
        })


# ============================================================
# 4. Export and summarise experimental results
# ============================================================

results = pd.DataFrame(records)

results.to_csv(
    "results/cost_sensitivity.csv",
    index=False
)

# Reshape results to compare Sharpe ratios across models
# and transaction cost assumptions.
sharpe_table = results.pivot(
    index="Cost (bps)",
    columns="Model",
    values="Sharpe"
)

print(sharpe_table.round(4))


# ============================================================
# 5. Visualise transaction cost sensitivity
# ============================================================

# Plot changes in risk-adjusted performance as the
# assumed transaction cost increases.
#
# Sharpe ratios need not decrease monotonically because
# higher transaction cost penalties also change optimal
# portfolio allocations and trading behaviour.

sharpe_table.plot(
    marker="o",
    figsize=(10, 6)
)

plt.title("Transaction Cost Sensitivity")
plt.ylabel("Sharpe Ratio")
plt.xlabel("Transaction Cost (bps)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "figures/cost_sensitivity.png",
    dpi=200
)

plt.close()
