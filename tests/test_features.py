import numpy as np
import pandas as pd

from features import build_asset_features


def test_features_no_lookahead():
    rng = np.random.default_rng(42)

    close = 100 * np.cumprod(
        1 + rng.normal(0, 0.01, 300)
    )

    data = pd.DataFrame({
        "Close": close,
        "Open": close * 0.999,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Volume": rng.integers(
            1000, 10000, size=300
        ).astype(float)
    })

    original = build_asset_features(data)

    modified = data.copy()
    modified.iloc[250:] *= 2

    changed = build_asset_features(modified)

    features = [
        col for col in original.columns
        if col not in [
            "tradable_return",
            "future_volatility_20"
        ]
    ]

    pd.testing.assert_frame_equal(
        original[features].iloc[:250],
        changed[features].iloc[:250]
    )