
"""
Constrained portfolio optimisation with transaction costs.

Implements mean-variance portfolio construction with long-only
constraints, full investment, individual asset weight limits,
and proportional transaction cost penalties.

The non-smooth L1 turnover penalty is reformulated using
auxiliary variables, producing a differentiable convex
quadratic programming problem with linear constraints.

The resulting problem is solved using Sequential Least Squares
Quadratic Programming (SLSQP).
"""

import numpy as np
from scipy.optimize import minimize


def optimise_portfolio(
    mu,
    sigma,
    previous_weights,
    risk_aversion=10,
    cost_bps=5,
    max_weight=0.30
):
    """
    Construct a transaction-cost-aware mean-variance portfolio.

    The original optimisation problem is:

        maximise:
            w.T @ mu
            - (risk_aversion / 2) * w.T @ sigma @ w
            - cost * ||w - previous_weights||_1

        subject to:
            sum(w) = 1
            0 <= w_i <= max_weight

    To avoid the non-differentiability of the absolute-value
    turnover penalty, introduce auxiliary variables u satisfying:

        u_i >= w_i - previous_weights_i
        u_i >= previous_weights_i - w_i
        u_i >= 0

    The equivalent minimisation objective becomes:

        -w.T @ mu
        + (risk_aversion / 2) * w.T @ sigma @ w
        + cost * sum(u)

    Parameters
    ----------
    mu : numpy.ndarray
        Predicted daily asset returns of shape (n_assets,).

    sigma : numpy.ndarray
        Estimated daily covariance matrix of shape
        (n_assets, n_assets). Assumed symmetric and positive
        semidefinite.

    previous_weights : numpy.ndarray
        Portfolio weights immediately before rebalancing.

    risk_aversion : float
        Non-negative coefficient controlling the penalty
        associated with portfolio variance.

    cost_bps : float
        Non-negative transaction cost in basis points per
        unit of portfolio turnover.

    max_weight : float
        Maximum permitted allocation to an individual asset.
        Must allow a feasible fully invested portfolio.

    Returns
    -------
    numpy.ndarray
        Optimised portfolio weights of shape (n_assets,).

    Raises
    ------
    RuntimeError
        If the numerical optimisation fails to converge.

    Notes
    -----
    Expected returns and covariance estimates must use
    consistent time units.

    The optimisation problem is convex when the covariance
    matrix is positive semidefinite and risk aversion and
    transaction costs are non-negative.

    The implementation assumes correctly shaped, finite inputs.
    """

    n = len(mu)

    # Convert transaction costs from basis points to decimals.
    cost = cost_bps / 10000

    # --------------------------------------------------------
    # 1. Quadratic objective and analytical gradient
    # --------------------------------------------------------

    # The optimisation vector contains both portfolio weights
    # and auxiliary turnover variables:
    #
    # x = [w_1, ..., w_n, u_1, ..., u_n].

    def objective(x):
        w = x[:n]
        u = x[n:]

        return (
            -w @ mu
            + risk_aversion / 2 * (w @ sigma @ w)
            + cost * u.sum()
        )

    def gradient(x):
        w = x[:n]

        # Analytical derivatives:
        #
        # d(objective)/dw = -mu + risk_aversion * sigma @ w
        #
        # d(objective)/du = cost * ones(n)
        #
        # Providing the gradient avoids finite-difference
        # approximations during numerical optimisation.

        return np.concatenate([
            -mu + risk_aversion * sigma @ w,
            np.full(n, cost)
        ])

    # --------------------------------------------------------
    # 2. Linear equality and inequality constraints
    # --------------------------------------------------------

    constraints = [
        {
            # Full investment: sum(w) = 1.
            "type": "eq",
            "fun": lambda x: x[:n].sum() - 1,
            "jac": lambda x: np.concatenate([
                np.ones(n), np.zeros(n)
            ])
        },
        {
            # Auxiliary turnover constraint:
            # u >= w - previous_weights.
            "type": "ineq",
            "fun": lambda x: (
                x[n:] - x[:n] + previous_weights
            ),
            "jac": lambda x: np.hstack([
                -np.eye(n), np.eye(n)
            ])
        },
        {
            # Auxiliary turnover constraint:
            # u >= previous_weights - w.
            #
            # Together, these inequalities imply:
            # u >= abs(w - previous_weights).
            #
            # When transaction costs are positive, minimising
            # the objective forces equality at the optimum.
            "type": "ineq",
            "fun": lambda x: (
                x[n:] + x[:n] - previous_weights
            ),
            "jac": lambda x: np.hstack([
                np.eye(n), np.eye(n)
            ])
        }
    ]

    # --------------------------------------------------------
    # 3. Variable bounds
    # --------------------------------------------------------

    # Portfolio weights are non-negative and subject to
    # individual allocation limits.
    #
    # Auxiliary turnover variables are non-negative and
    # have no upper bound.

    bounds = (
        [(0, max_weight)] * n
        + [(0, None)] * n
    )

    # --------------------------------------------------------
    # 4. Feasible initialisation
    # --------------------------------------------------------

    # Initialise with an equal-weight portfolio.
    # This satisfies the full-investment and allocation
    # constraints whenever max_weight >= 1/n.

    w0 = np.ones(n) / n

    # Initialise auxiliary variables to satisfy both
    # turnover inequalities.
    u0 = np.abs(w0 - previous_weights)

    x0 = np.concatenate([w0, u0])

    # --------------------------------------------------------
    # 5. Numerical optimisation
    # --------------------------------------------------------

    # SLSQP supports differentiable objectives, equality
    # constraints, inequality constraints and variable bounds.
    #
    # Analytical objective gradients and constraint Jacobians
    # improve numerical efficiency and stability.

    result = minimize(
        objective,
        x0=x0,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 500,
            "ftol": 1e-10
        }
    )

    # Do not silently accept an unsuccessful optimisation.
    if not result.success:
        raise RuntimeError(result.message)

    # Return only the portfolio weights, excluding the
    # auxiliary variables used in the reformulation.
    return result.x[:n]
