"""
tests/conftest.py

Shared test fixtures: a small synthetic traffic export and canonical table (make_traffic, make_canonical), and
empty store events and holidays, so each test builds only the case it checks.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR / "data" / "feature_engineering"))


def make_traffic(store: str = "GB011054", days: int = 84, visits: float = 1000.0, conv: float = 0.30,
                 start: str = "2025-01-06") -> pd.DataFrame:
    """A clean store: a weekly shape (so no flatline), outgoing = ingoing, constant conversion."""
    dates = pd.date_range(start, periods=days, freq="D")
    v = visits + np.arange(days) % 7 * 10.0
    return pd.DataFrame({
        "store": store, "entity": store[:4], "date": dates,
        "visits_raw": v, "visits_out_raw": v, "transactions": np.round(v * conv),
    })


from data.io import bands  # noqa: E402

BANDS = bands()   # config/models.yaml `bands`, the one definition (C8)


def make_canonical(stores: tuple[str, ...] = ("GB011054",), start: str = "2024-01-01", days: int = 1100) -> pd.DataFrame:
    """A small canonical table: one row per store-day, every column family the design matrix handles.
    Each value encodes its own date (yyyymmdd), so tests can tell which row a value came from."""
    dates = pd.date_range(start, periods=days, freq="D")
    parts = []
    for s in stores:
        stamp = dates.strftime("%Y%m%d").astype(float)
        parts.append(pd.DataFrame({
            "store": s, "date": dates, "entity": s[:4], "country": s[:2].lower(),
            "visits_raw": 1000.0, "visits_out_raw": 1000.0, "transactions": 300.0, "visits": 1000.0,
            "state": "traded", "state_reason": "traded", "is_target": 1.0, "qflag_flatline": 0.0,
            "opening_date": pd.Timestamp(start), "aligned_date_1y": dates - pd.Timedelta(days=364),
            "aligned_date_2y": dates - pd.Timedelta(days=728), "weekday": dates.weekday,
            "lag_1y": 900.0, "lag_1y_alt": 910.0, "lag_1y_smooth": 905.0, "lag_1y_age": 364, "lag_1y_promo_active": 1.0,
            "lag_2y": 800.0, "lag_2y_alt": 810.0, "lag_2y_smooth": 805.0, "lag_2y_age": 728,
            "cal_1y_is_public_holiday": 1,
            "weekday_index_near": 1.1, "weekday_index_mid": 1.2, "weekday_index_far": 1.3,
            "week_index_near": 0.9, "week_index_mid": 0.8, "week_index_far": 0.7,
            "as_of_mean_28d": stamp, "as_of_mean_7d": stamp, "as_of_mean_91d": stamp, "as_of_mean_364d": stamp,
            "promo_active": 0,
        }))
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def canonical() -> pd.DataFrame:
    return make_canonical()


@pytest.fixture
def traffic() -> pd.DataFrame:
    return make_traffic()


@pytest.fixture
def no_events() -> pd.DataFrame:
    return pd.DataFrame({"store": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                         "store_closed_flag": pd.Series(dtype=int), "refurbishment_flag": pd.Series(dtype=int)})


@pytest.fixture
def no_holidays() -> pd.DataFrame:
    return pd.DataFrame({"country": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]")})
