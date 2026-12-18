"""
tests/test_f6_promotions.py

data/feature_engineering/f6_promotions.py: one row per day 2023-2028, values from the file, days not in the file as
no promotion, last year's promotion status, and a missing or broken file stopping the build.
"""
import numpy as np
import pandas as pd
import pytest
from dateutil.easter import easter

import f6_promotions as f6


def make_daily() -> pd.DataFrame:
    dates = pd.date_range(f6.SOURCE_START, f6.SOURCE_END)
    df = pd.DataFrame({"Date": dates, "promo_type": pd.Series(np.nan, index=range(len(dates)), dtype=object),
                       "Offer": pd.Series(np.nan, index=range(len(dates)), dtype=object), "Tier": np.nan})
    summer = dates.isin(pd.date_range("2025-07-01", "2025-07-14"))
    bargain = dates.isin(pd.date_range("2024-03-29", "2024-03-31"))  # Good Friday 2024 weekend
    winter = dates.isin(pd.date_range("2027-01-04", "2027-01-10"))   # a 2027 promotion (2027 read since 2026-11-30)
    df.loc[summer, ["promo_type", "Offer", "Tier"]] = ["Summer Sale", "Up to 50% off", 2]
    df.loc[bargain, ["promo_type", "Offer", "Tier"]] = ["Bargain Days", "Below 5EUR", 1]
    df.loc[winter, ["promo_type", "Offer", "Tier"]] = ["Winter Sale", "Selected styles 50% off", 2]
    return df


def make_aligned() -> pd.DataFrame:
    dates = pd.Series(pd.date_range(f6.START, f6.END))
    year = dates.dt.year
    d2e = (dates - year.map(lambda y: pd.Timestamp(easter(y)))).dt.days
    frames = []
    for c in ["dk", "es"]:
        out = pd.DataFrame({"country": c, "date": dates})
        for k, plain in [(1, 364), (2, 728)]:
            al = (year - k).map(lambda y: pd.Timestamp(easter(y))) + pd.to_timedelta(d2e, unit="D")
            out[f"aligned_date_{k}y"] = al.where(d2e.abs() <= 28, dates - pd.Timedelta(days=plain))
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def build(daily=None):
    return f6.build_promotions(make_daily() if daily is None else daily, make_aligned()).set_index("date")


def test_one_row_per_day_2023_to_2028():
    df = build()
    assert len(df) == len(pd.date_range(f6.START, f6.END)) and df.index.is_unique


def test_values_from_the_file():
    row = build().loc[pd.Timestamp("2025-07-05")]
    assert (row["promo_active"], row["promo_tier"], row["promo_offer"]) == (1, 2, "up_to_50_off")
    assert build().loc[pd.Timestamp("2024-03-30"), "promo_offer"] == "below_5eur"


def test_2027_promotions_come_from_the_file():
    row = build().loc[pd.Timestamp("2027-01-05")]
    assert (row["promo_active"], row["promo_tier"], row["promo_offer"]) == (1, 2, "selected_styles_50_off")


def test_days_without_a_promotion_in_the_file_2023_and_2028_are_no_promotion():
    df = build()
    for day in ["2023-07-05", "2027-07-05", "2028-01-05", "2028-12-31"]:
        row = df.loc[pd.Timestamp(day)]
        assert (row["promo_active"], row["promo_tier"], row["promo_offer"]) == (0, 0, "none")
    assert df.loc[pd.Timestamp("2028-01-05"), "lag_1y_promo_active"] == 1   # its lag_1y day is in the 2027 sale


def test_lag_day_promotion_status():
    df = build()
    row = df.loc[pd.Timestamp("2026-07-04")]          # its lag_1y day is Sat 2025-07-05, in the summer sale
    assert (row["promo_active"], row["lag_1y_promo_active"], row["lag_1y_promo_tier"]) == (0, 1, 2)
    gf = df.loc[pd.Timestamp("2025-04-18")]           # Good Friday 2025 -> Easter-aligned to Good Friday 2024
    assert (gf["lag_1y_promo_active"], gf["lag_1y_promo_tier"]) == (1, 1)
    assert df.loc[pd.Timestamp("2026-04-03"), "lag_2y_promo_tier"] == 1   # Good Friday 2026 -> 2024
    assert pd.isna(df.loc[pd.Timestamp("2023-06-01"), "lag_1y_promo_active"])  # source day in 2022: unknown


def test_missing_or_broken_source_stops_the_build():
    with pytest.raises(ValueError, match="missing 1"):
        build(make_daily().drop(index=10))
    broken = make_daily()
    broken.loc[broken["Date"] == "2025-07-05", "Tier"] = np.nan
    with pytest.raises(ValueError, match="Tier"):
        build(broken)
