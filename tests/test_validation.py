import numpy as np
import pandas as pd

from model import (
    purged_walk_forward_splits,
    panel_walk_forward_splits
)


def test_walk_forward_no_overlap():
    splits = purged_walk_forward_splits(
        1000, n_splits=5, embargo=2
    )

    assert len(splits) == 5

    for train, test in splits:
        assert len(train) > 0
        assert len(test) > 0
        assert train.max() + 2 < test.min()

        assert len(
            np.intersect1d(train, test)
        ) == 0


def test_panel_date_separation():
    dates = pd.date_range(
        "2020-01-01", periods=300
    )

    tickers = ["A", "B", "C"]

    index = pd.MultiIndex.from_product(
        [dates, tickers],
        names=["Date", "Ticker"]
    )

    dataset = pd.DataFrame(
        {"feature": 0.0},
        index=index
    )

    splits = panel_walk_forward_splits(
        dataset, n_splits=5, embargo=2
    )

    for train, test in splits:
        train_dates = index[train].get_level_values("Date")
        test_dates = index[test].get_level_values("Date")

        assert train_dates.max() < test_dates.min()

        assert len(
            train_dates.intersection(test_dates)
        ) == 0

        assert len(train) % 3 == 0
        assert len(test) % 3 == 0