
"""
Multi-asset portfolio backtesting.

Evaluates optimised and equal-weight portfolio strategies
using realised asset returns, dynamic covariance estimates
and proportional transaction costs.

Portfolio turnover accounts for changes in asset weights
caused by market movements between consecutive rebalances.
"""

import numpy as np
import pandas as pd

from portfolio import optimise_portfolio


def portfolio_backtest(
    predicted_returns,
    actual_returns,
    covariances,
    risk_aversion=10,
    cost_bps=5,
    max_weight=0.30,
    strategy="optimised"
):
    """
    Simulate a multi-asset portfolio over a historical period.

    Supports constrained mean-variance optimisation and
    daily equal-weight rebalancing.

    Parameters
    ----------
    predicted_returns : pandas.DataFrame
        Predicted daily asset returns, with signal dates
        as rows and individual assets as columns.

    actual_returns : pandas.DataFrame
        Realised forward asset returns aligned with the
        prediction dates and asset ordering.

    covariances : dict
        Mapping from signal dates to estimated daily
        covariance matrices. Matrix asset ordering must
        agree with the DataFrame column ordering.

    risk_aversion : float
        Coefficient controlling the portfolio variance penalty.

    cost_bps : float
        Proportional transaction cost in basis points per
        unit of portfolio turnover.

    max_weight : float
        Maximum individual asset allocation for the
        optimised strategy.

    strategy : str
        Portfolio construction method:
            "optimised": constrained mean-variance optimisation.
            "equal_weight": equal allocation across all assets.

    Returns
    -------
    performance : pandas.DataFrame
        Daily gross returns, transaction costs, net returns
        and portfolio turnover.

    weights_df : pandas.DataFrame
        Historical target portfolio weights for each asset.

    Notes
    -----
    The portfolio starts entirely in cash. Initial entry costs
    are included, while terminal liquidation costs are excluded.

    Forecasts and covariance estimates are generated using
    information available by the close of signal date t.
    Rebalancing is modelled at the next trading day's open,
    using the pre-trade portfolio weights at that open.

    The subsequent holding period ends at the following open.

    Transaction costs use a simplified additive return adjustment.
    Market impact, execution slippage and intraday execution
    dynamics are not explicitly modelled.
    """

    # --------------------------------------------------------
    # 1. Validate and initialise portfolio inputs
    # --------------------------------------------------------

    # Ensure predicted and realised returns refer to identical
    # dates and assets in the same order.
    if not predicted_returns.index.equals(actual_returns.index):
        raise ValueError("Dates are not aligned")

    if not predicted_returns.columns.equals(actual_returns.columns):
        raise ValueError("Assets are not aligned")

    dates = predicted_returns.index
    assets = predicted_returns.columns
    n = len(assets)

    # Start entirely in cash, with zero exposure to every asset.
    previous_weights = np.zeros(n)

    records = []
    weight_history = []

    # Convert transaction costs from basis points to decimals.
    cost = cost_bps / 10000

    # --------------------------------------------------------
    # 2. Sequential portfolio simulation
    # --------------------------------------------------------

    for date in dates:

        # Extract predicted returns for portfolio construction
        # and realised returns for subsequent performance evaluation.
        mu = predicted_returns.loc[date].to_numpy()
        r = actual_returns.loc[date].to_numpy()

        # ----------------------------------------------------
        # Portfolio allocation
        # ----------------------------------------------------

        if strategy == "equal_weight":

            # Rebalance to equal allocations across all assets.
            weights = np.ones(n) / n

        elif strategy == "optimised":

            # Retrieve the covariance estimate available
            # on the current signal date.
            sigma = covariances[date]

            # Determine target allocations by balancing predicted
            # returns, portfolio variance and transaction costs.
            #
            # The previous weights incorporate market-induced
            # drift from the preceding holding period.
            weights = optimise_portfolio(
                mu,
                sigma,
                previous_weights,
                risk_aversion=risk_aversion,
                cost_bps=cost_bps,
                max_weight=max_weight
            )

        else:
            raise ValueError("Unknown strategy")

        # ----------------------------------------------------
        # Transaction cost accounting
        # ----------------------------------------------------

        # Turnover is the L1 distance between the target
        # allocation and the pre-trade portfolio allocation.
        #
        # Both purchases and sales contribute to turnover.
        turnover = np.abs(
            weights - previous_weights
        ).sum()

        # Portfolio return before transaction costs:
        # r_portfolio = w.T @ r.
        gross_return = weights @ r

        # Proportional trading costs relative to portfolio value.
        transaction_cost = cost * turnover

        # Approximate net return after transaction costs.
        net_return = gross_return - transaction_cost

        # Record daily portfolio performance.
        records.append({
            "gross_return": gross_return,
            "transaction_cost": transaction_cost,
            "net_return": net_return,
            "turnover": turnover
        })

        # Store target weights at the beginning of the
        # holding period.
        weight_history.append(weights.copy())

        # ----------------------------------------------------
        # Portfolio weight drift
        # ----------------------------------------------------

        # Asset weights change naturally as individual assets
        # experience different returns.
        #
        # The post-return weight of asset i is:
        #
        # w_i_new = w_i * (1 + r_i) / (1 + r_portfolio).
        #
        # These drifted weights become the pre-trade allocation
        # for the next rebalance. This avoids understating
        # turnover by comparing consecutive target weights alone.
        #
        # The calculation abstracts from the funding mechanics
        # of transaction costs.

        previous_weights = (
            weights * (1 + r)
            / (1 + gross_return)
        )

    # --------------------------------------------------------
    # 3. Construct backtesting outputs
    # --------------------------------------------------------

    performance = pd.DataFrame(
        records, index=dates
    )

    weights_df = pd.DataFrame(
        weight_history,
        index=dates,
        columns=assets
    )

    return performance, weights_df
