
"""
Model validation, return forecasting and performance metrics.

Provides date-based purged walk-forward validation, a general
scikit-learn forecasting interface, and statistical metrics for
evaluating predictive and risk-adjusted portfolio performance.
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. Walk-forward validation
# ============================================================

def purged_walk_forward_splits(n_samples, n_splits, embargo):
    """
    Construct expanding-window walk-forward validation splits.

    Parameters
    ----------
    n_samples : int
        Total number of chronological observations.
    n_splits : int
        Number of out-of-sample evaluation folds.
    embargo : int
        Number of observations excluded between the training
        and testing windows to prevent overlapping target
        information.

    Returns
    -------
    list of tuples
        Each tuple contains training and testing index arrays.
    """
    fold_size = n_samples // (n_splits + 1)
    splits = []

    for k in range(1, n_splits + 1):
        test_start = k * fold_size

        # Include any remaining observations in the final fold.
        if k == n_splits:
            test_end = n_samples
        else:
            test_end = (k + 1) * fold_size

        # Purge observations near the train-test boundary.
        train_end = max(0, test_start - embargo)

        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)

        splits.append((train_idx, test_idx))

    return splits


def panel_walk_forward_splits(dataset, n_splits=5, embargo=2):
    """
    Construct chronological validation splits for multi-asset data.

    Splitting is performed at the trading-date level rather than
    the individual observation level. All assets observed on the
    same date therefore belong to the same partition within a fold.

    Parameters
    ----------
    dataset : pandas.DataFrame
        Panel dataset with a MultiIndex containing a Date level.
    n_splits : int
        Number of walk-forward evaluation folds.
    embargo : int
        Number of observed dates excluded between the training
        and testing periods.

    Returns
    -------
    list of tuples
        Training and testing row indices for each fold.
    """
    dates = dataset.index.get_level_values("Date")
    unique_dates = dates.unique().sort_values()

    # Generate validation folds over unique trading dates.
    date_splits = purged_walk_forward_splits(
        len(unique_dates), n_splits, embargo
    )

    splits = []

    # Map trading-date partitions back to panel row indices.
    for train, test in date_splits:
        train_dates = unique_dates[train]
        test_dates = unique_dates[test]

        train_idx = np.flatnonzero(dates.isin(train_dates))
        test_idx = np.flatnonzero(dates.isin(test_dates))

        splits.append((train_idx, test_idx))

    return splits


# ============================================================
# 2. Walk-forward machine learning
# ============================================================

def walk_forward_ml(X, y, splits, model, scale=True):
    """
    Generate out-of-sample machine learning predictions using
    expanding-window walk-forward validation.

    A fresh estimator is fitted independently within each fold.
    When feature scaling is enabled, the scaler is fitted only
    on training observations to prevent information leakage.

    Parameters
    ----------
    X : numpy.ndarray
        Feature matrix of shape (n_samples, n_features).
    y : numpy.ndarray
        Target vector of shape (n_samples,).
    splits : list of tuples
        Training and testing indices for each validation fold.
    model : scikit-learn estimator
        Regression model supporting fit and predict methods.
    scale : bool
        Whether to standardise input features.

    Returns
    -------
    numpy.ndarray
        Out-of-sample predictions aligned with the original
        observations. Unpredicted observations remain NaN.
    """
    predictions = np.full(len(y), np.nan)

    for train, test in splits:
        if len(train) == 0:
            continue

        X_train = X[train]
        X_test = X[test]

        # Estimate scaling parameters exclusively from the
        # training window and apply them to the testing window.
        if scale:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        # Clone the estimator to avoid carrying fitted model
        # state between validation folds.
        estimator = clone(model)
        estimator.fit(X_train, y[train])

        predictions[test] = estimator.predict(X_test)

    return predictions


# ============================================================
# 3. Statistical and financial performance metrics
# ============================================================

def r2_score(y_true, y_pred):
    """
    Calculate the coefficient of determination.

    R2 = 1 - residual sum of squares / total sum of squares.

    The reference forecast is the realised mean of the evaluation
    sample. A negative value indicates that the predictions have
    greater squared error than this constant reference.

    Returns zero when the realised targets have zero variance.
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0

    return 1 - ss_res / ss_tot


def information_coefficient(y_true, y_pred):
    """
    Calculate the Pearson information coefficient (IC).

    Measures linear correlation between predicted and realised
    values, with a theoretical range from -1 to 1.

    Positive values indicate positive predictive association.

    Returns zero by convention when either input has zero
    variance, for which Pearson correlation is undefined.
    """
    if np.var(y_true) == 0 or np.var(y_pred) == 0:
        return 0.0

    return np.corrcoef(y_true, y_pred)[0, 1]


def cross_sectional_ic(predictions, actual, index):
    """
    Calculate daily cross-sectional rank information coefficients.

    For each trading date, compute the Spearman rank correlation
    between predicted and realised asset returns. This measures
    the model's ability to rank assets by relative performance.

    Parameters
    ----------
    predictions : numpy.ndarray
        Predicted asset returns.
    actual : numpy.ndarray
        Realised asset returns.
    index : pandas.MultiIndex
        Panel index containing a Date level.

    Returns
    -------
    pandas.Series
        Daily rank information coefficients for dates with
        non-missing observations. Undefined correlations are
        represented by NaN.
    """
    df = pd.DataFrame({
        "prediction": predictions,
        "actual": actual
    }, index=index).dropna()

    def daily_correlation(g):
        # Rank correlation is undefined when predictions or
        # realised returns are constant across assets.
        if g["prediction"].nunique() < 2:
            return np.nan

        if g["actual"].nunique() < 2:
            return np.nan

        return g["prediction"].corr(
            g["actual"], method="spearman"
        )

    return df.groupby(level="Date").apply(
        daily_correlation
    )


def sharpe_ratio(returns, periods_per_year):
    """
    Calculate the annualised Sharpe ratio.

    Assumes a zero risk-free rate and uses the sample standard
    deviation of periodic returns.

    Sharpe = sqrt(periods_per_year) * mean(returns) / std(returns).

    Parameters
    ----------
    returns : numpy.ndarray
        Periodic portfolio returns, preferably net of costs.
    periods_per_year : int
        Annualisation factor, typically 252 for daily returns.

    Returns
    -------
    float
        Annualised Sharpe ratio. Returns zero by convention
        when fewer than two observations are available or
        the sample standard deviation is zero.
    """
    if len(returns) < 2:
        return 0.0

    std = np.std(returns, ddof=1)

    if std == 0:
        return 0.0

    return np.sqrt(periods_per_year) * np.mean(returns) / std
