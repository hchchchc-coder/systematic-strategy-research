import numpy as np

from portfolio import optimise_portfolio


def test_portfolio_constraints():
    n = 9

    mu = np.linspace(0, 0.002, n)
    sigma = np.eye(n) * 0.0001

    previous_weights = np.ones(n) / n

    weights = optimise_portfolio(
        mu, sigma, previous_weights
    )

    assert weights.shape == (n,)
    assert np.isclose(weights.sum(), 1)
    assert np.all(weights >= -1e-8)
    assert np.all(weights <= 0.30 + 1e-8)


def test_symmetric_portfolio():
    n = 9

    mu = np.zeros(n)
    sigma = np.eye(n) * 0.0001

    previous_weights = np.ones(n) / n

    weights = optimise_portfolio(
        mu,
        sigma,
        previous_weights,
        cost_bps=0
    )

    assert np.allclose(
        weights,
        np.ones(n) / n,
        atol=1e-5
    )


def test_transaction_cost_penalty():
    n = 9

    mu = np.linspace(0, 0.002, n)
    sigma = np.eye(n) * 0.0001

    previous_weights = np.ones(n) / n

    weights_low = optimise_portfolio(
        mu, sigma, previous_weights,
        cost_bps=0
    )

    weights_high = optimise_portfolio(
        mu, sigma, previous_weights,
        cost_bps=20
    )

    turnover_low = np.abs(
        weights_low - previous_weights
    ).sum()

    turnover_high = np.abs(
        weights_high - previous_weights
    ).sum()

    assert turnover_high <= turnover_low + 1e-8