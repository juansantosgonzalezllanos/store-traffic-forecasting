"""
scripts/sample_calendar.py

Builds the sample calendar (raw/calendar/calendar.xlsx) from public holiday rules: the same sheets and the same
columns as the production calendar, one flag column per holiday, shopping event, school break or observance, with
1 on its days and empty elsewhere. Used by scripts/make_sample_data.py; runs alone too:

    python scripts/sample_calendar.py --out data/sample/raw/calendar/calendar.xlsx

Sources: fixed-date and Easter-based rules for Denmark, Spain, Italy, the UK and Sweden; UK bank holidays and their
substitute days from the `holidays` package. School breaks are typical national patterns, not official dates per
region (as in production, where future school breaks are projected from each region's rule).
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import holidays
import pandas as pd
from dateutil.easter import easter

START, END = date(2021, 1, 1), date(2028, 12, 31)
YEARS = range(START.year, END.year + 1)


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th weekday (0 = Monday) of a month; n = -1 is the last one."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def saturday_between(year: int, month: int, first: int) -> date:
    """The Saturday in a 7-day window starting on `first` (Swedish midsummer and All Saints' Day)."""
    d = date(year, month, first)
    return d + timedelta(days=(5 - d.weekday()) % 7)


def iso_week_days(year: int, week: int, n: int = 7) -> list[date]:
    monday = date.fromisocalendar(year, week, 1)
    return [monday + timedelta(days=i) for i in range(n)]


def span(a: date, b: date) -> list[date]:
    return [a + timedelta(days=i) for i in range((b - a).days + 1)]


def each_year(rule) -> list[date]:
    out = []
    for y in YEARS:
        r = rule(y)
        out.extend(r if isinstance(r, list) else [r])
    return out


def uk_bank_holidays() -> dict[str, list[date]]:
    """England and Wales / Scotland bank holidays by kind, with substitutes and one-off days."""
    ew = holidays.UK(subdiv="ENG", years=YEARS)
    sc = holidays.UK(subdiv="SCT", years=YEARS)
    kinds: dict[str, list[date]] = {"substitute": [], "one_off": [], "jan2_scotland": []}
    one_off_words = ("Jubilee", "Funeral", "Coronation")
    for d, name in sorted(ew.items()):
        if "observed" in name.lower():
            kinds["substitute"].append(d)
        elif any(w in name for w in one_off_words):
            kinds["one_off"].append(d)
    for d, name in sorted(sc.items()):
        if "2 January" in name or "New Year Holiday" in name:
            if d.month == 1 and d.day == 2:
                kinds["jan2_scotland"].append(d)
    return kinds


def build_columns() -> dict[str, list[date]]:
    """Column name -> its days, in the production calendar's column order."""
    uk = uk_bank_holidays()
    e = {y: easter(y) for y in YEARS}
    col: dict[str, list[date]] = {}
    for y in YEARS:   # Black Friday: the day after the 4th Thursday of November (production keeps the odd casing)
        col[f"{'black_friday' if y <= 2024 else 'black_Friday'}_{y}"] = [nth_weekday(y, 11, 3, 4) + timedelta(days=1)]
    col["christmas_eve"] = each_year(lambda y: date(y, 12, 24))
    col["first_christmas_day"] = each_year(lambda y: date(y, 12, 25))
    col["second_christmas_day_dk"] = each_year(lambda y: date(y, 12, 26))
    col["second_easter_day"] = each_year(lambda y: e[y] + timedelta(days=1))
    col["new_years_day"] = [date(y, 1, 1) for y in YEARS if y > START.year]
    col["new_years_eve"] = each_year(lambda y: date(y, 12, 31))
    col["ascension_day_dk"] = each_year(lambda y: e[y] + timedelta(days=39))
    col["great_prayer_day_dk"] = [e[y] + timedelta(days=26) for y in YEARS if y <= 2023]   # abolished from 2024
    col["whitsun_first_dk"] = each_year(lambda y: e[y] + timedelta(days=49))
    col["whitsun_second_dk"] = each_year(lambda y: e[y] + timedelta(days=50))
    col["constitution_day_dk"] = each_year(lambda y: date(y, 6, 5))
    col["mothers_day_dk"] = each_year(lambda y: nth_weekday(y, 5, 6, 2))
    col["fathers_day_dk"] = each_year(lambda y: date(y, 6, 5))
    for y in range(2023, END.year + 1):
        col[f"valentines_day_{y}"] = [date(y, 2, 14)]
    for y in range(2023, END.year + 1):
        col[f"halloween_day_{y}"] = [date(y, 10, 31)]
    col["easter_week"] = each_year(lambda y: span(e[y] - timedelta(days=6), e[y]))
    xmas_week = {y: date(y, 12, 24).isocalendar()[1] for y in YEARS}
    col["one_week_till_christmas"] = each_year(lambda y: iso_week_days(y, xmas_week[y] - 1))
    col["three_weeks_till_christmas"] = each_year(lambda y: iso_week_days(y, xmas_week[y] - 3))
    col["two_weeks_till_christmas"] = each_year(lambda y: iso_week_days(y, xmas_week[y] - 2))
    # Denmark
    col["school_summer_holiday_dk"] = each_year(lambda y: span(nth_weekday(y, 6, 5, -1) + timedelta(days=2),
                                                               nth_weekday(y, 8, 6, 2)))
    col["autumn_holiday_dk"] = each_year(lambda y: iso_week_days(y, 42))
    col["winter_holiday_dk"] = each_year(lambda y: iso_week_days(y, 7))
    # Spain
    col["epiphany_es"] = each_year(lambda y: date(y, 1, 6))
    col["labour_day_es"] = each_year(lambda y: date(y, 5, 1))
    col["assumption_blessed_virgin_mary_es"] = each_year(lambda y: date(y, 8, 15))
    col["all_saints_day_es"] = each_year(lambda y: date(y, 11, 1))
    col["constitutions_day_es"] = each_year(lambda y: date(y, 12, 6))
    col["immaculate_conception_es"] = each_year(lambda y: date(y, 12, 8))
    col["Madrid_day_es"] = each_year(lambda y: date(y, 5, 2))
    col["santiago_apostle_es"] = each_year(lambda y: date(y, 7, 25))
    col["national_catalonia_day_es"] = each_year(lambda y: date(y, 9, 11))
    col["fathers_day_es"] = each_year(lambda y: date(y, 3, 19))
    col["school_summer_holiday_es"] = each_year(lambda y: span(date(y, 6, 21), date(y, 9, 9)))
    col["mothers_day_es"] = each_year(lambda y: nth_weekday(y, 5, 6, 1))
    # Italy
    col["epiphany_it"] = each_year(lambda y: date(y, 1, 6))
    col["liberation_day_it"] = each_year(lambda y: date(y, 4, 25))
    col["labour_day_it"] = each_year(lambda y: date(y, 5, 1))
    col["republic_day_it"] = each_year(lambda y: date(y, 6, 2))
    col["ferragosto_it"] = each_year(lambda y: date(y, 8, 15))
    col["all_saints_day_it"] = each_year(lambda y: date(y, 11, 1))
    col["immaculate_conception_it"] = each_year(lambda y: date(y, 12, 8))
    col["second_christmas_day_it"] = each_year(lambda y: date(y, 12, 26))
    col["fathers_day_it"] = each_year(lambda y: date(y, 3, 19))
    col["sant_ambrogio_it"] = each_year(lambda y: date(y, 12, 7))
    col["st_peter_and_paul_it"] = each_year(lambda y: date(y, 6, 29))
    col["st_giovanni_it"] = each_year(lambda y: date(y, 6, 24))
    col["school_summer_holiday_it"] = each_year(lambda y: span(date(y, 6, 8), date(y, 9, 13)))
    col["mothers_day_it"] = each_year(lambda y: nth_weekday(y, 5, 6, 2))
    # United Kingdom
    col["second_january_scotland_gb"] = uk["jan2_scotland"] or [date(y, 1, 2) for y in YEARS if y > START.year]
    col["good_friday_gb"] = each_year(lambda y: e[y] - timedelta(days=2))
    col["early_may_bank_holiday_gb"] = [d for d, n in holidays.UK(subdiv="ENG", years=YEARS).items()
                                        if "May Day" in n and "observed" not in n.lower()]
    col["late_may_bank_holiday_gb"] = [d for d, n in holidays.UK(subdiv="ENG", years=YEARS).items()
                                       if "Spring Bank Holiday" in n and "observed" not in n.lower()]
    col["summer_bank_holiday_england_wales_gb"] = each_year(lambda y: nth_weekday(y, 8, 0, -1))
    col["summer_bank_holiday_scotland_gb"] = each_year(lambda y: nth_weekday(y, 8, 0, 1))
    col["second_christmas_day_gb"] = each_year(lambda y: date(y, 12, 26))
    col["st_andrews_gb"] = each_year(lambda y: date(y, 11, 30))
    col["school_summer_holiday_gb"] = each_year(lambda y: span(nth_weekday(y, 7, 0, 4), nth_weekday(y, 9, 0, 1)))
    col["autumn_holiday_gb"] = each_year(lambda y: iso_week_days(y, nth_weekday(y, 10, 0, -1).isocalendar()[1]))
    col["winter_holiday_gb"] = each_year(lambda y: iso_week_days(y, 7))
    col["mothers_day_gb"] = each_year(lambda y: e[y] - timedelta(days=21))
    # Sweden
    col["good_friday_se"] = each_year(lambda y: e[y] - timedelta(days=2))
    col["epiphany_se"] = each_year(lambda y: date(y, 1, 6))
    col["may_day_se"] = each_year(lambda y: date(y, 5, 1))
    col["national_day_se"] = each_year(lambda y: date(y, 6, 6))
    col["midsummer_day_se"] = each_year(lambda y: saturday_between(y, 6, 20))
    col["all_saints_day_se"] = each_year(lambda y: saturday_between(y, 10, 31))
    col["second_christmas_day_se"] = each_year(lambda y: date(y, 12, 26))
    col["school_summer_holiday_se"] = each_year(lambda y: span(nth_weekday(y, 6, 0, 2), nth_weekday(y, 8, 6, 3)))
    col["autumn_holiday_se"] = each_year(lambda y: iso_week_days(y, 44))
    col["winter_holiday_se"] = each_year(lambda y: iso_week_days(y, 9))
    col["mothers_day_se"] = each_year(lambda y: nth_weekday(y, 5, 6, -1))
    # Added later in production, so they sit at the end
    col["easter_sunday"] = each_year(lambda y: e[y])
    col["good_friday_dk"] = each_year(lambda y: e[y] - timedelta(days=2))
    col["good_friday_es"] = each_year(lambda y: e[y] - timedelta(days=2))
    col["maundy_thursday_dk"] = each_year(lambda y: e[y] - timedelta(days=3))
    col["christmas_eve_dk"] = each_year(lambda y: date(y, 12, 24))
    col["midsummer_eve_se"] = each_year(lambda y: saturday_between(y, 6, 20) - timedelta(days=1))
    col["ascension_day_se"] = each_year(lambda y: e[y] + timedelta(days=39))
    col["maundy_thursday_es"] = each_year(lambda y: e[y] - timedelta(days=3))
    col["one_off_bank_holiday_gb"] = uk["one_off"]
    col["national_day_es"] = each_year(lambda y: date(y, 10, 12))
    col["substitute_bank_holiday_gb"] = uk["substitute"]
    return col


def daily_calendar(columns: dict[str, list[date]]) -> pd.DataFrame:
    days = pd.date_range(START, END, freq="D")
    iso = days.isocalendar()
    df = pd.DataFrame({"Year": iso["year"].to_numpy(), "Week": iso["week"].to_numpy(), "Date": days,
                       "YearWeekKey": [f"{y}-{w}" for y, w in zip(iso["year"], iso["week"])]})
    flags = {}
    for name, ds in columns.items():
        on = pd.DatetimeIndex(pd.to_datetime(sorted(set(ds))))
        flags[name] = pd.Series(1.0, index=on).reindex(days).to_numpy()
    return pd.concat([df, pd.DataFrame(flags)], axis=1)


def weekly_calendar(daily: pd.DataFrame) -> pd.DataFrame:
    flags = [c for c in daily.columns if c not in ("Year", "Week", "Date", "YearWeekKey")]
    wk = daily.groupby(["Year", "Week"])[flags].max().reset_index()
    return wk.rename(columns={"Year": "year", "Week": "week"})


def holiday_rules(columns: dict[str, list[date]]) -> pd.DataFrame:
    """One row per column: its country and its dates per year, a readable record of the rules above."""
    rows = []
    for name, ds in columns.items():
        suffix = name.rsplit("_", 1)[-1]
        country = suffix.upper() if suffix in {"dk", "es", "it", "gb", "se"} else "Generic"
        by_year = {y: ", ".join(str(d) for d in sorted(ds) if d.year == y) or None for y in YEARS}
        rows.append({"Holiday Key": name, "Country": country, "Days": len(ds), **by_year})
    return pd.DataFrame(rows)


def write_calendar(out: Path) -> Path:
    columns = build_columns()
    daily = daily_calendar(columns)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        weekly_calendar(daily).to_excel(xw, sheet_name="Weekly Calendar", index=False)
        daily.to_excel(xw, sheet_name="Daily Calendar", index=False)
        holiday_rules(columns).to_excel(xw, sheet_name="Holiday Rules", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--out", type=Path, default=Path("data/sample/raw/calendar/calendar.xlsx"))
    print(f"Saved → {write_calendar(ap.parse_args().out)}")


if __name__ == "__main__":
    main()
