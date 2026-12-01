
"""
Dynamic covariance estimation for portfolio risk management.

Implements an exponentially weighted moving average (EWMA)
estimator of daily asset return covariance matrices.

The resulting matrices are used in constrained mean-variance
portfolio optimisation to account for individual asset risk
and cross-asset dependencies.
"""

import numpy as np


def ewma_covariance(returns, decay=0.94, warmup=60):
    """
    Estimate time-varying covariance matrices using EWMA.

    Under the assumption of negligible daily expected returns,
    the covariance matrix is approximated by the second-moment
    matrix of asset returns.

    The recursive estimator is defined by:

        Sigma(t) = decay * Sigma(t-1)
                 + (1-decay) * r(t) * r(t).T

    where r(t) is the vector of observed asset returns.

    Parameters
    ----------
    returns : pandas.DataFrame
        Chronologically ordered daily asset returns, with
        trading dates as rows and individual assets as columns.

    decay : float
        Exponential decay factor. Larger values produce
        smoother covariance estimates, while smaller values
        allow faster adaptation to recent market movements.

    warmup : int
        Number of initial observations used to initialise
        the covariance estimator.

    Returns
    -------
    dict
        Mapping from trading dates to NumPy covariance
        matrices of shape (n_assets, n_assets).

    Notes
    -----
    Covariance matrices are expressed in daily units.

    The estimator is causal: each covariance matrix depends
    only on returns observed up to its corresponding date.

    For a decay factor between zero and one, the recursion
    preserves positive semidefiniteness.

    The input must contain at least 'warmup' complete,
    finite return observations.
    """
    values = returns.to_numpy()
    n_dates, n_assets = values.shape

    covariances = {}

    # Initialise the estimator using the empirical second-moment
    # matrix of the first 'warmup' daily return vectors.
    sigma = (
        values[:warmup].T @ values[:warmup]
    ) / warmup

    # The first covariance estimate becomes available only
    # after the complete initialisation window is observed.
    covariances[returns.index[warmup - 1]] = sigma.copy()

    # Recursively update the covariance matrix as new
    # daily return observations become available.
    for t in range(warmup, n_dates):
        r = values[t]

        # The outer product captures individual squared returns
        # on the diagonal and cross-asset return products
        # in the off-diagonal entries.
        sigma = (
            decay * sigma
            + (1 - decay) * np.outer(r, r)
        )

        # Store a separate snapshot for each trading date.
        covariances[returns.index[t]] = sigma.copy()

    return covariances
