"""
tests/test_f3_store_attributes.py

data/feature_engineering/f3_store_attributes.py: the store x day grid bounds, days since opening from the
opening date, constant attributes, panel stores only, and a closed store without a closing date stopping the build.
"""
import pandas as pd
import pytest

import f3_store_attributes as f3


def make_master() -> pd.DataFrame:
    return pd.DataFrame({
        "Entity": ["DK01", "ES01", "GB01"],
        "Store": ["DK011020", "ES011002", "GB011056"],
        "Store Status": ["Open", "Open", "Closed"],
        "LocationType": ["Street", " Mall", "Terminal"],
        "nSQM": [200, 150, 90],
        "gSQM": [0, 300, 120],
        "Latitude": [55.68, 40.42, 51.47],
        "Longitude": [12.57, -3.70, -0.45],
        "Opening date": pd.to_datetime(["2010-05-01", "2025-06-13", "2015-01-01"]),
        "Latest opening date": pd.to_datetime(["2019-04-15", "2025-06-13", "2015-01-01"]),
        "Closing date": pd.to_datetime([None, None, "2026-04-04"]),
    })


def build(stores=("DK011020", "ES011002", "GB011056")):
    return f3.build_store_attributes(make_master(), list(stores))


def test_grid_bounds():
    df = build()
    span = df.groupby("store")["date"].agg(["min", "max"])
    assert span.loc["DK011020"].tolist() == [pd.Timestamp("2023-01-01"), pd.Timestamp("2028-12-31")]
    assert span.loc["ES011002", "min"] == pd.Timestamp("2025-06-13")      # opened after 2023: starts at opening
    assert span.loc["GB011056", "max"] == pd.Timestamp("2026-04-04")      # closed: last trading day is the end
    assert not df.duplicated(["store", "date"]).any()


def test_days_since_opening_uses_opening_date_not_latest():
    df = build().set_index(["store", "date"])
    days = (pd.Timestamp("2023-01-01") - pd.Timestamp("2010-05-01")).days
    assert df.loc[("DK011020", pd.Timestamp("2023-01-01")), "days_since_opening"] == days
    assert df.loc[("ES011002", pd.Timestamp("2025-06-13")), "days_since_opening"] == 0


def test_attributes_constant_and_clean():
    df = build()
    assert (df.groupby("store")[["nsqm", "location_type", "latitude", "opening_date"]].nunique() == 1).all().all()
    assert set(df["location_type"].astype(str)) == {"street", "mall", "terminal"}
    assert set(df["country"]) == {"dk", "es", "gb"}
    assert "gsqm" not in df.columns


def test_only_panel_stores_and_all_of_them():
    assert set(build(["DK011020"])["store"]) == {"DK011020"}
    with pytest.raises(ValueError, match="XX011001"):
        build(["DK011020", "XX011001"])


def test_closed_store_without_closing_date_stops_the_build():
    m = make_master()
    m.loc[2, "Closing date"] = pd.NaT
    with pytest.raises(ValueError, match="GB011056"):
        f3.build_store_attributes(m, ["GB011056"])
