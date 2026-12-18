"""
tests/test_f2_calendar_events.py

data/feature_engineering/f2_calendar_events.py: the country x day grid, holidays shared by name, Easter checked
against the formula, bridge days, event distances, Black Friday, and the aligned last-year dates (weekday, Easter,
same calendar date on 23-31 December).
"""
import numpy as np
import pandas as pd
import pytest
from dateutil.easter import easter

import f2_calendar_events as f2


def make_calendar() -> pd.DataFrame:
    """Blank calendar with every expected column, Easter Sunday marked."""
    dates = pd.date_range(f2.START, f2.END)
    cal = pd.DataFrame({"Year": dates.year, "Week": dates.isocalendar().week.values, "Date": dates, "YearWeekKey": ""})
    cols = list(f2.NATIONAL_HOLIDAYS) + list(f2.REGIONAL_HOLIDAYS) + list(f2.SCHOOL_HOLIDAYS) + sorted(f2.REPLACED)
    cal = pd.concat([cal, pd.DataFrame(np.nan, index=cal.index, columns=cols)], axis=1)
    cal["christmas_eve"] = np.nan
    mark(cal, "easter_sunday", [pd.Timestamp(easter(y)) for y in range(2021, 2029)])
    return cal


def mark(cal: pd.DataFrame, col: str, dates) -> None:
    cal.loc[cal["Date"].isin(pd.to_datetime(dates)), col] = 1


def build(cal):
    df, _ = f2.build_calendar_events(cal)
    return df.set_index(["country", "date"])


def test_grid_covers_all_countries_and_years():
    df, _ = f2.build_calendar_events(make_calendar())
    assert len(df) == 5 * len(pd.date_range(f2.START, f2.END))
    assert not df.duplicated(["country", "date"]).any()
    assert df["date"].max() == pd.Timestamp("2028-12-31")
    assert df["iso_week"].between(1, 53).all()


def test_unmapped_or_missing_column_stops_the_build():
    cal = make_calendar()
    cal["new_mystery_flag"] = np.nan
    with pytest.raises(ValueError, match="new_mystery_flag"):
        f2.build_calendar_events(cal)
    with pytest.raises(ValueError, match="ferragosto_it"):
        f2.build_calendar_events(make_calendar().drop(columns="ferragosto_it"))


def test_easter_must_match_the_formula():
    cal = make_calendar()
    mark(cal, "easter_sunday", ["2026-04-12"])
    with pytest.raises(ValueError, match="easter_sunday"):
        f2.build_calendar_events(cal)


def test_holiday_names_are_shared_across_countries():
    cal = make_calendar()
    for c in ["epiphany_es", "epiphany_it", "epiphany_se"]:
        mark(cal, c, ["2026-01-06"])
    df = build(cal)
    for c in ["es", "it", "se"]:
        assert df.loc[(c, pd.Timestamp("2026-01-06")), "holiday_name"] == "epiphany"
    assert df.loc[("dk", pd.Timestamp("2026-01-06")), "is_public_holiday"] == 0


def test_christmas_eve_is_a_holiday_in_dk_and_an_event_elsewhere():
    cal = make_calendar()
    mark(cal, "christmas_eve", ["2026-12-24"])
    mark(cal, "christmas_eve_dk", ["2026-12-24"])
    df = build(cal)
    dk, es = df.loc[("dk", pd.Timestamp("2026-12-24"))], df.loc[("es", pd.Timestamp("2026-12-24"))]
    assert (dk["is_public_holiday"], dk["holiday_name"], dk["shopping_event"]) == (1, "christmas_eve", "christmas_eve")
    assert (es["is_public_holiday"], es["holiday_name"], es["shopping_event"]) == (0, "none", "christmas_eve")


def test_regional_holiday_is_named_but_not_national():
    cal = make_calendar()
    mark(cal, "Madrid_day_es", ["2026-05-02"])
    row = build(cal).loc[("es", pd.Timestamp("2026-05-02"))]
    assert (row["holiday_name"], row["is_public_holiday"], row["is_regional_holiday"]) == ("madrid_day", 0, 1)


def test_collision_keeps_the_first_listed_holiday():
    cal = make_calendar()
    mark(cal, "whitsun_second_dk", ["2028-06-05"])
    mark(cal, "constitution_day_dk", ["2028-06-05"])
    df, collisions = f2.build_calendar_events(cal)
    row = df.set_index(["country", "date"]).loc[("dk", pd.Timestamp("2028-06-05"))]
    assert row["holiday_name"] == "whit_monday"
    assert len(collisions["holiday collisions"]) == 1


def test_bridge_days():
    cal = make_calendar()
    mark(cal, "ascension_day_dk", ["2026-05-14"])  # Thursday
    mark(cal, "epiphany_es", ["2026-01-06"])       # Tuesday
    df = build(cal)
    assert df.loc[("dk", pd.Timestamp("2026-05-15")), "bridge_day"] == 1   # Friday after
    assert df.loc[("dk", pd.Timestamp("2026-05-13")), "day_before_holiday"] == 1
    assert df.loc[("es", pd.Timestamp("2026-01-05")), "bridge_day"] == 1   # Monday before
    assert df.loc[("es", pd.Timestamp("2026-01-07")), "bridge_day"] == 0   # Wednesday after: not a bridge


def test_distances_and_windows():
    df = build(make_calendar())
    dk = df.loc["dk"]
    assert dk.loc[pd.Timestamp("2026-04-05"), "days_to_easter"] == 0
    assert dk.loc[pd.Timestamp("2026-03-08"), "days_to_easter"] == -28
    assert pd.isna(dk.loc[pd.Timestamp("2026-03-07"), "days_to_easter"])
    assert dk.loc[pd.Timestamp("2026-11-19"), "days_to_christmas"] == -35
    assert pd.isna(dk.loc[pd.Timestamp("2027-01-01"), "days_to_christmas"])
    assert dk.loc[pd.Timestamp("2026-11-27"), "days_to_black_friday"] == 0


def test_black_friday_dates():
    expected = ["2021-11-26", "2022-11-25", "2023-11-24", "2024-11-29", "2025-11-28", "2026-11-27", "2027-11-26",
                "2028-11-24"]
    assert [f2.black_friday(y) for y in range(2021, 2029)] == list(pd.to_datetime(expected))


def test_aligned_dates_keep_the_weekday_and_follow_easter():
    df = build(make_calendar()).reset_index()
    outside_christmas = ~((df["date"].dt.month == 12) & (df["date"].dt.day >= 23))
    for k in (1, 2):
        d = df[outside_christmas]
        assert (d[f"aligned_date_{k}y"].dt.weekday == d["date"].dt.weekday).all()
    row = df[(df.country == "dk") & (df.date == pd.Timestamp("2026-04-03"))].iloc[0]  # Good Friday 2026
    assert row["aligned_date_1y"] == pd.Timestamp("2025-04-18")                     # Good Friday 2025
    assert row["aligned_date_2y"] == pd.Timestamp("2024-03-29")                     # Good Friday 2024
    far = df[(df.country == "dk") & (df.date == pd.Timestamp("2026-10-19"))].iloc[0]
    assert far["aligned_date_1y"] == pd.Timestamp("2026-10-19") - pd.Timedelta(days=364)


def test_aligned_calendar_says_what_last_years_day_was():
    # A fixed-date holiday moves weekday: on 2027-06-04 the lag day (2026-06-05) was the holiday,
    # on the holiday itself (2027-06-05) the lag day was the day after it
    cal = make_calendar()
    mark(cal, "constitution_day_dk", ["2025-06-05", "2026-06-05", "2027-06-05"])
    dk = build(cal).loc["dk"]
    before, day = dk.loc[pd.Timestamp("2027-06-04")], dk.loc[pd.Timestamp("2027-06-05")]
    assert (before["is_public_holiday"], before["cal_1y_is_public_holiday"], before["cal_1y_holiday_name"]) == \
        (0, 1, "constitution_day_dk")
    assert (day["is_public_holiday"], day["cal_1y_is_public_holiday"], day["cal_1y_day_after_holiday"]) == (1, 0, 1)
    assert dk.loc[pd.Timestamp("2027-06-03"), "cal_2y_is_public_holiday"] == 1   # 2025-06-05, 728 days back
    assert pd.isna(dk.loc[pd.Timestamp("2021-06-01"), "cal_1y_is_public_holiday"])   # aligned day before START
    assert dk["cal_1y_holiday_name"].dtype == "category"


def test_aligned_dates_keep_the_calendar_date_on_23_to_31_december():
    dk = build(make_calendar()).reset_index().query("country == 'dk'").set_index("date")
    assert dk.loc[pd.Timestamp("2026-12-24"), "aligned_date_1y"] == pd.Timestamp("2025-12-24")
    assert dk.loc[pd.Timestamp("2026-12-24"), "aligned_date_2y"] == pd.Timestamp("2024-12-24")
    assert dk.loc[pd.Timestamp("2026-12-31"), "aligned_date_1y"] == pd.Timestamp("2025-12-31")
    assert dk.loc[pd.Timestamp("2026-12-22"), "aligned_date_1y"] == pd.Timestamp("2026-12-22") - pd.Timedelta(days=364)
    assert dk.loc[pd.Timestamp("2027-01-01"), "aligned_date_1y"] == pd.Timestamp("2027-01-01") - pd.Timedelta(days=364)
