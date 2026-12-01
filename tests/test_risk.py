import numpy as np
import pandas as pd

from risk import ewma_covariance


def generate_returns():
    rng = np.random.default_rng(42)

    return pd.DataFrame(
        rng.normal(0, 0.01, size=(200, 9)),
        index=pd.date_range(
            "2020-01-01", periods=200
        )
    )


def test_covariance_shape():
    returns = generate_returns()

    covariances = ewma_covariance(returns)

    assert len(covariances) == 141

    for sigma in covariances.values():
        assert sigma.shape == (9, 9)


def test_covariance_psd():
    returns = generate_returns()

    covariances = ewma_covariance(returns)

    for sigma in covariances.values():

        assert np.allclose(sigma, sigma.T)

        eigenvalues = np.linalg.eigvalsh(sigma)

        assert np.all(eigenvalues >= -1e-10)


def test_covariance_no_lookahead():
    returns = generate_returns()

    original = ewma_covariance(returns)

    modified = returns.copy()

    modified.iloc[-1] *= 100

    changed = ewma_covariance(modified)

    for date in list(original.keys())[:-1]:

        assert np.allclose(
            original[date],
            changed[date]
        )