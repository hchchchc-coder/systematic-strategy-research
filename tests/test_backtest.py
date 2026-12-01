import numpy as np
import pandas as pd

from backtest import portfolio_backtest


def test_backtest_returns():
    dates = pd.date_range(
        "2020-01-01", periods=3
    )

    actual = pd.DataFrame(
        [
            [0.02, 0.04],
            [0.01, -0.01],
            [-0.02, 0.04]
        ],
        index=dates,
        columns=["A", "B"]
    )

    predictions = actual * 0

    performance, weights = portfolio_backtest(
        predictions,
        actual,
        {},
        cost_bps=0,
        strategy="equal_weight"
    )

    expected = actual.mean(axis=1)

    assert np.allclose(
        performance["net_return"], expected
    )

    assert np.allclose(weights, 0.5)


def test_initial_transaction_cost():
    dates = pd.date_range(
        "2020-01-01", periods=3
    )

    actual = pd.DataFrame(
        0.0,
        index=dates,
        columns=["A", "B"]
    )

    performance, _ = portfolio_backtest(
        actual,
        actual,
        {},
        cost_bps=5,
        strategy="equal_weight"
    )

    assert np.isclose(
        performance["transaction_cost"].iloc[0],
        0.0005
    )

    assert np.allclose(
        performance["transaction_cost"].iloc[1:],
        0
    )


def test_weight_drift():
    dates = pd.date_range(
        "2020-01-01", periods=2
    )

    actual = pd.DataFrame(
        [[0.2, 0.0], [0.0, 0.0]],
        index=dates,
        columns=["A", "B"]
    )

    performance, _ = portfolio_backtest(
        actual * 0,
        actual,
        {},
        cost_bps=5,
        strategy="equal_weight"
    )

    drifted = np.array([0.6, 0.5]) / 1.1

    expected_turnover = np.abs(
        drifted - 0.5
    ).sum()

    assert np.isclose(
        performance["turnover"].iloc[1],
        expected_turnover
    )