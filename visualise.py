
"""
Visualisation of portfolio backtesting results.

Generates publication-ready figures summarising cumulative
portfolio wealth, drawdowns, risk-return characteristics,
Sharpe ratios and portfolio turnover.

Figures are generated from previously saved development-period
backtesting results without retraining the forecasting models
or repeating portfolio optimisation.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Load portfolio performance data
# ============================================================

results_dir = Path("results")
figures_dir = Path("figures")

figures_dir.mkdir(exist_ok=True)

performances = {}

# Preserve conventional model names and financial acronyms
# when converting filenames into figure labels.
display_names = {
    "ols": "OLS",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "mlp": "MLP",
    "minimum_variance": "Minimum Variance",
    "equal_weight": "Equal Weight",
    "spy": "SPY"
}

# Load previously saved daily portfolio performance histories.
# Holdout results are stored separately and are not included
# in these development-period figures.

for path in sorted(results_dir.glob("*_performance.csv")):

    key = path.stem.replace("_performance", "")

    name = display_names.get(
        key, key.replace("_", " ").title()
    )

    performances[name] = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True
    )


# ============================================================
# 2. Cumulative portfolio wealth
# ============================================================

# Compound daily net returns to obtain portfolio wealth.
#
# V(t) = product of (1 + r_net) through date t.
#
# All strategies begin with an initial investment value
# of one, allowing direct comparison of cumulative growth.

plt.figure(figsize=(12, 6))

for name, performance in performances.items():

    equity = (
        1 + performance["net_return"]
    ).cumprod()

    plt.plot(equity, label=name)

plt.title("Cumulative Portfolio Wealth")
plt.xlabel("Signal Date")
plt.ylabel("Portfolio Value (Initial = 1)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures_dir / "equity_curves.png",
    dpi=200
)

plt.close()


# ============================================================
# 3. Portfolio drawdowns
# ============================================================

# Drawdown measures the percentage decline in portfolio
# wealth relative to its previous historical maximum.
#
# Include the initial investment value when calculating
# running peaks to capture losses from initial capital.

plt.figure(figsize=(12, 6))

for name, performance in performances.items():

    equity = (
        1 + performance["net_return"]
    ).cumprod()

    drawdown = (
        equity / equity.cummax().clip(lower=1)
        - 1
    )

    plt.plot(drawdown, label=name)

plt.title("Portfolio Drawdowns")
plt.xlabel("Signal Date")
plt.ylabel("Drawdown")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures_dir / "drawdowns.png",
    dpi=200
)

plt.close()


# ============================================================
# 4. Annualised risk-return comparison
# ============================================================

# Load aggregate portfolio performance metrics calculated
# during the development-period backtest.

summary = pd.read_csv(
    results_dir / "portfolio_summary.csv",
    index_col=0
)

# Compare annualised arithmetic returns against annualised
# return volatility.
#
# Portfolios with higher returns and lower volatility occupy
# more favourable positions in this two-dimensional space.

plt.figure(figsize=(10, 7))

for name, row in summary.iterrows():

    x = row["Annualised volatility"]
    y = row["Annualised mean"]

    plt.scatter(x, y, s=70)

    plt.annotate(
        name,
        (x, y),
        xytext=(5, 5),
        textcoords="offset points"
    )

plt.title("Annualised Risk-Return Comparison")
plt.xlabel("Annualised Volatility")
plt.ylabel("Annualised Mean Return")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures_dir / "risk_return.png",
    dpi=200
)

plt.close()


# ============================================================
# 5. Sharpe ratio comparison
# ============================================================

# Compare annualised risk-adjusted performance across
# model-driven portfolios and benchmark strategies.
#
# Sharpe ratios are calculated from net returns under
# the assumption of a zero risk-free rate.

summary["Sharpe"].sort_values().plot(
    kind="barh",
    figsize=(10, 6)
)

plt.title("Portfolio Sharpe Ratios")
plt.xlabel("Sharpe Ratio")
plt.tight_layout()

plt.savefig(
    figures_dir / "sharpe_comparison.png",
    dpi=200
)

plt.close()


# ============================================================
# 6. Portfolio turnover comparison
# ============================================================

# Compare average daily trading activity across strategies.
#
# Turnover is measured as the L1 distance between target
# portfolio weights and drift-adjusted pre-trade weights.
#
# Higher turnover generally increases exposure to
# proportional transaction costs.

summary["Daily turnover"].sort_values().plot(
    kind="barh",
    figsize=(10, 6)
)

plt.title("Average Daily Portfolio Turnover")
plt.xlabel("Daily Turnover")
plt.tight_layout()

plt.savefig(
    figures_dir / "turnover.png",
    dpi=200
)

plt.close()


print("All five figures saved successfully.")
