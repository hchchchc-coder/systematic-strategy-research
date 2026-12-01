
"""
Feature engineering for multi-asset quantitative research.

Constructs asset-level technical indicators, market-relative
features, cross-sectional rankings, and forward-looking targets
for return and volatility forecasting.

Features are constructed using information available by the
close of each signal date. Prediction targets are aligned with
subsequent open-to-open holding periods.
"""

import numpy as np
import pandas as pd


def load_panel(path):
    """
    Load historical OHLCV data into a multi-asset panel.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a CSV file containing market data with
        two-level column headers.

    Returns
    -------
    pandas.DataFrame
        Chronologically sorted panel indexed by Date and Ticker,
        with market data fields as columns.
    """
    data = pd.read_csv(
        path,
        header=[0, 1],
        index_col=0,
        parse_dates=True
    )

    # Convert wide-format market data into long-format panel data.
    panel = data.stack(level=1)
    panel.index.names = ["Date", "Ticker"]

    return panel.sort_index()


# ============================================================
# 1. Individual asset feature engineering
# ============================================================

def build_asset_features(df):
    """
    Construct technical features and prediction targets for
    an individual asset.

    All predictive features use current or historical market
    observations. Forward-looking targets are constructed
    separately and excluded from the model input features.

    Parameters
    ----------
    df : pandas.DataFrame
        Chronologically ordered OHLCV data for one asset.

    Returns
    -------
    pandas.DataFrame
        Original market data augmented with technical indicators,
        historical risk estimates and prediction targets.
    """
    df = df.copy()

    close = df["Close"]
    open_price = df["Open"]
    volume = df["Volume"]

    # Daily close-to-close simple returns.
    df["return"] = close.pct_change()

    # --------------------------------------------------------
    # Momentum features
    # --------------------------------------------------------

    # Log price changes over multiple historical horizons.
    # Capture short-, medium- and longer-term price movements.
    for n in [1, 5, 10, 20, 60, 120]:
        df[f"momentum_{n}"] = np.log(
            close / close.shift(n)
        )

    # --------------------------------------------------------
    # Historical volatility features
    # --------------------------------------------------------

    # Rolling sample standard deviation of daily returns.
    # These features are expressed in daily volatility units.
    for n in [5, 20, 60]:
        df[f"volatility_{n}"] = (
            df["return"].rolling(n).std()
        )

    # --------------------------------------------------------
    # Trading volume features
    # --------------------------------------------------------

    # Standardise current volume relative to its recent history.
    # Positive values indicate unusually high trading activity.
    for n in [20, 60]:
        mean = volume.rolling(n).mean()
        std = volume.rolling(n).std()

        # Avoid division by zero in constant-volume windows.
        df[f"volume_zscore_{n}"] = (
            (volume - mean) / std.replace(0, np.nan)
        )

    # --------------------------------------------------------
    # Intraday and overnight price behaviour
    # --------------------------------------------------------

    # Price movement from the current open to the current close.
    df["intraday_return"] = close / open_price - 1

    # Price movement from the previous close to the current open.
    df["overnight_return"] = (
        open_price / close.shift(1) - 1
    )

    # Intraday trading range normalised by the opening price.
    df["price_range"] = (
        (df["High"] - df["Low"]) / open_price
    )

    # --------------------------------------------------------
    # Trend features
    # --------------------------------------------------------

    # Relative deviation from the historical moving average.
    # Positive values indicate prices above their recent average.
    for n in [20, 60]:
        df[f"trend_{n}"] = (
            close / close.rolling(n).mean() - 1
        )

    # --------------------------------------------------------
    # Forward-looking prediction targets
    # --------------------------------------------------------

    # Signals are generated after the close of trading date t.
    # The associated holding period begins at the next open
    # and ends at the following trading day's open.
    #
    # Target: Open(t+2) / Open(t+1) - 1.
    #
    # This avoids assuming execution at the closing price used
    # to construct the signal.
    df["tradable_return"] = (
        open_price.shift(-2)
        / open_price.shift(-1) - 1
    )

    # Annualised realised volatility over the next 20
    # executable holding periods.
    #
    # Calculated as the square root of 252 times the mean
    # of the next 20 squared open-to-open returns.
    #
    # The final required opening price occurs at t+21.
    # This longer target horizon requires a larger purge gap
    # during volatility model validation.
    df["future_volatility_20"] = np.sqrt(
        df["tradable_return"]
        .pow(2)
        .rolling(20)
        .mean()
        .shift(-19)
        * 252
    )

    # --------------------------------------------------------
    # Statistical risk estimators
    # --------------------------------------------------------

    # Historical open-to-open returns known by signal date t.
    open_returns = open_price.pct_change()

    # Annualised root mean square of the most recent
    # 20 open-to-open returns.
    df["historical_volatility"] = np.sqrt(
        open_returns.pow(2).rolling(20).mean() * 252
    )

    # Exponentially weighted moving average of squared returns.
    #
    # The daily second-moment recursion is:
    # v(t) = 0.94 * v(t-1) + 0.06 * r(t)^2.
    #
    # Recent observations receive greater weight, allowing
    # the estimator to adapt to changing market conditions.
    df["ewma_volatility"] = np.sqrt(
        open_returns.pow(2)
        .ewm(alpha=0.06, adjust=False, min_periods=20)
        .mean() * 252
    )

    return df


def build_features(panel):
    """
    Apply asset-level feature engineering independently to
    every ticker in the market panel.

    Independent processing prevents rolling windows and lagged
    observations from crossing asset boundaries.

    Parameters
    ----------
    panel : pandas.DataFrame
        Market data indexed by Date and Ticker.

    Returns
    -------
    pandas.DataFrame
        Sorted multi-asset panel containing engineered features
        and prediction targets.
    """
    parts = []

    for ticker, df in panel.groupby(level="Ticker"):
        df = df.sort_index()
        parts.append(build_asset_features(df))

    return pd.concat(parts).sort_index()


# ============================================================
# 2. Cross-sectional and market-relative features
# ============================================================

def build_cross_sectional_features(panel):
    """
    Construct features describing relative asset performance
    and prevailing market conditions.

    SPY is used as a broad-market reference but is excluded
    from the investable sector ETF universe.

    All cross-sectional comparisons are performed using
    observations from the same trading date.

    Parameters
    ----------
    panel : pandas.DataFrame
        Multi-asset panel containing asset-level features
        and SPY observations.

    Returns
    -------
    pandas.DataFrame
        Sector ETF panel augmented with market-relative
        momentum, cross-sectional ranks and market indicators.
    """
    df = panel.copy()

    # Extract broad-market observations indexed by date.
    market = df.xs("SPY", level="Ticker")

    # --------------------------------------------------------
    # Market-relative momentum
    # --------------------------------------------------------

    # Measure each asset's historical log return relative
    # to the broad equity market over the same horizon.
    for n in [5, 20, 60]:
        col = f"momentum_{n}"

        df[f"relative_momentum_{n}"] = (
            df[col] - df.index.get_level_values("Date").map(
                market[col]
            )
        )

    # SPY provides market information and a benchmark,
    # but is not included in the optimised portfolios.
    df = df.drop("SPY", level="Ticker")

    # --------------------------------------------------------
    # Cross-sectional percentile ranks
    # --------------------------------------------------------

    # Rank each asset relative to the other sector ETFs
    # observed on the same trading date.
    #
    # Percentile ranks provide scale-independent measures
    # of relative momentum and volatility.
    for col in [
        "momentum_5",
        "momentum_20",
        "momentum_60",
        "volatility_20"
    ]:
        df[f"rank_{col}"] = (
            df.groupby(level="Date")[col].rank(pct=True)
        )

    # --------------------------------------------------------
    # Broad-market conditions
    # --------------------------------------------------------

    # Include market momentum and volatility to provide
    # information about the prevailing market environment.
    for col in [
        "momentum_5",
        "momentum_20",
        "volatility_20"
    ]:
        df[f"market_{col}"] = (
            df.index.get_level_values("Date").map(market[col])
        )

    return df


# ============================================================
# 3. Return forecasting dataset
# ============================================================

def prepare_dataset(panel):
    """
    Prepare the supervised learning dataset for daily
    asset return forecasting.

    Raw market data, intermediate return calculations, future
    targets and dedicated risk estimators are excluded from
    the predictive feature set.

    Parameters
    ----------
    panel : pandas.DataFrame
        Historical market data indexed by Date and Ticker.

    Returns
    -------
    dataset : pandas.DataFrame
        Engineered features and the tradable_return target.
    feature_cols : list of str
        Names of the predictive feature columns.

    Notes
    -----
    The current configuration produces 26 predictive features.
    The historical and EWMA volatility estimators are excluded
    to preserve the original return forecasting specification.
    """
    df = build_features(panel)
    df = build_cross_sectional_features(df)

    # Explicitly exclude forward-looking targets from
    # the model inputs to prevent target leakage.
    excluded = [
        "Close", "High", "Low", "Open",
        "Volume", "return", "tradable_return",
        "future_volatility_20",
        "historical_volatility", "ewma_volatility"
    ]

    feature_cols = [
        col for col in df.columns
        if col not in excluded
    ]

    # Remove observations with incomplete rolling histories,
    # unavailable future targets or non-finite feature values.
    dataset = df[
        feature_cols + ["tradable_return"]
    ].replace([np.inf, -np.inf], np.nan).dropna()

    return dataset, feature_cols


# ============================================================
# 4. Volatility forecasting dataset
# ============================================================

def prepare_risk_dataset(panel):
    """
    Prepare the supervised learning dataset for forecasting
    future 20-day annualised realised volatility.

    Unlike the return forecasting dataset, this dataset includes
    historical and EWMA volatility estimates as predictive features.

    Parameters
    ----------
    panel : pandas.DataFrame
        Historical market data indexed by Date and Ticker.

    Returns
    -------
    dataset : pandas.DataFrame
        Engineered features and the future_volatility_20 target.
    feature_cols : list of str
        Names of the predictive feature columns.

    Notes
    -----
    The current configuration produces 28 predictive features.

    Since the target requires prices up to 21 trading days
    after the signal date, validation must use a sufficiently
    large purge gap.
    """
    df = build_features(panel)
    df = build_cross_sectional_features(df)

    # Both forward-looking targets must be excluded from
    # the predictive feature set.
    excluded = [
        "Close", "High", "Low", "Open",
        "Volume", "return", "tradable_return",
        "future_volatility_20"
    ]

    feature_cols = [
        col for col in df.columns
        if col not in excluded
    ]

    # Retain observations with complete features and
    # available forward-looking volatility targets.
    dataset = df[
        feature_cols + ["future_volatility_20"]
    ].replace([np.inf, -np.inf], np.nan).dropna()

    return dataset, feature_cols
