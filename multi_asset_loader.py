
"""
Historical market data acquisition.

Downloads daily OHLCV data for nine US sector ETFs and SPY
using Yahoo Finance through the yfinance library.

The downloaded data is separated into a development dataset
and a reserved holdout dataset for independent evaluation.

Raw market data is stored locally and excluded from Git
version control.
"""

from pathlib import Path

import yfinance as yf


# ============================================================
# 1. Asset universe
# ============================================================

# Select nine established US sector ETFs with sufficient
# historical coverage for the research period.
#
# SPY provides broad-market features and serves as a
# buy-and-hold benchmark. It is not included in the
# optimised sector portfolios.

tickers = [
    "XLB",  # Materials
    "XLE",  # Energy
    "XLF",  # Financials
    "XLI",  # Industrials
    "XLK",  # Technology
    "XLP",  # Consumer Staples
    "XLU",  # Utilities
    "XLV",  # Health Care
    "XLY",  # Consumer Discretionary
    "SPY"   # S&P 500 benchmark
]


# ============================================================
# 2. Download historical market data
# ============================================================

# Download daily open, high, low, close and volume observations.
#
# Adjusted prices account for corporate actions such as
# dividends and stock splits.
#
# Preserve two-level column headers to distinguish market
# data fields from individual asset tickers.
#
# The end date is exclusive.

data = yf.download(
    tickers,
    start="2005-01-01",
    end="2026-11-28",
    auto_adjust=True,
    group_by="column",
    multi_level_index=True
)


# ============================================================
# 3. Development and holdout separation
# ============================================================

# Development data is used for feature engineering,
# walk-forward validation, model comparison and portfolio
# strategy development.
development = data.loc[:"2025-12-31"]

# Reserve 2026 observations for final holdout evaluation.
# Model configurations and portfolio parameters are fixed
# before evaluating this dataset.
holdout = data.loc["2026-01-01":]


# ============================================================
# 4. Save local market datasets
# ============================================================

# Create the local data directory if it does not exist.
Path("data").mkdir(exist_ok=True)

# Preserve the original market data structure for subsequent
# loading and feature construction.
development.to_csv("data/multi_asset.csv")
holdout.to_csv("data/holdout.csv")


# ============================================================
# 5. Dataset diagnostics
# ============================================================

# Report dataset dimensions, date coverage and missing values
# to identify potential data acquisition problems.

for name, dataset in [
    ("Development", development),
    ("Holdout", holdout)
]:
    print(f"\n{name} dataset:")
    print("Shape:", dataset.shape)
    print("Start date:", dataset.index.min())
    print("End date:", dataset.index.max())
    print("Missing values:", dataset.isna().sum().sum())

print("\nMarket datasets saved successfully.")
