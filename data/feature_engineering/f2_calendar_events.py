"""
data/feature_engineering/f2_calendar_events.py

F2 calendar_events: calendar features known in advance, one row per country x
date, 2021-01-01 to 2028-12-31. Joins to F1 on (entity[:2].lower(), date).
Writes processed/features/calendar_events.parquet and a manifest row.

    python data/feature_engineering/f2_calendar_events.py

Decisions 2026-10-20 (docs/DECISIONS.md):
    weekday, iso_week, month, day_of_year   calendar position (iso_week is a plain int)
    is_public_holiday     national public holiday in that country
    is_regional_holiday   holiday in one region only (Madrid, Catalonia, Milan, Scotland...)
    holiday_name          categorical, harmonised across countries (epiphany_es/_it/_se -> epiphany)
    shopping_event        categorical, separate from holidays so both survive on the same day
    day_before_holiday, day_after_holiday, bridge_day   around national holidays
    school_holiday        summer / autumn / winter / none
    days_to_easter        date - Easter Sunday, within +-28 days, else null
    days_to_christmas     date - 24 Dec, within -35..+7, else null
    days_to_black_friday  date - Black Friday, within +-7, else null
    aligned_date_1y/_2y   source date for F5's lags: within +-28 days of Easter, last year's
                          (two years') date at the same days_to_easter (same weekday, since
                          Easter is always a Sunday); 23-31 Dec, the same calendar date a year
                          (two years) back; otherwise date - 364 (- 728), the same weekday.
                          Christmas added 2026-10-27 (Juan): around 24-26 and 31 Dec the date
                          matters more than the weekday (m0 WAPE on 23-31 Dec, days with last year's
                          value: 0.25 -> 0.17 Mid)
    cal_1y_*/cal_2y_*     the calendar of the aligned day (the day lag_1y/lag_2y come from): holiday,
                          holiday name, regional holiday, day before/after, bridge day, school holiday,
                          shopping event. Added 2026-10-30 (Juan): a model that starts from last year
                          must know whether last year's day was a holiday (m3 Far, days around a
                          holiday: +24% bias). Calendar, so known at any horizon: no lag gate. Null where
                          the aligned day is before START

Every calendar column must be in one of the mapping tables below. A new or
missing column stops the build, so a calendar edit forces a decision here.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from dateutil.easter import easter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.io import append_manifest, calendar_path, feature_path  # noqa: E402

FEATURE = "calendar_events"
CADENCE = "when calendar.xlsx changes"
COUNTRIES = ["dk", "es", "it", "gb", "se"]
START, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2028-12-31")
KEY_COLS = ["Year", "Week", "Date", "YearWeekKey"]

EASTER_WINDOW = 28
CHRISTMAS_WINDOW = (-35, 7)
CHRISTMAS_ALIGN = (-1, 7)   # days_to_christmas aligned by calendar date: 23-31 Dec
BLACK_FRIDAY_WINDOW = 7

# column -> (countries it applies to, harmonised name). Order sets priority
# when two holidays fall on the same country and day: first listed wins.
NATIONAL_HOLIDAYS: dict[str, tuple[list[str], str]] = {
    "first_christmas_day": (COUNTRIES, "christmas_day"),
    "new_years_day": (COUNTRIES, "new_year"),
    "easter_sunday": (COUNTRIES, "easter_sunday"),
    "second_easter_day": (COUNTRIES, "easter_monday"),
    "good_friday_dk": (["dk"], "good_friday"),
    "good_friday_es": (["es"], "good_friday"),
    "good_friday_gb": (["gb"], "good_friday"),
    "good_friday_se": (["se"], "good_friday"),
    "maundy_thursday_dk": (["dk"], "maundy_thursday"),
    "maundy_thursday_es": (["es"], "maundy_thursday"),
    "christmas_eve_dk": (["dk"], "christmas_eve"),
    "second_christmas_day_dk": (["dk"], "boxing_day"),
    "second_christmas_day_it": (["it"], "boxing_day"),
    "second_christmas_day_gb": (["gb"], "boxing_day"),
    "second_christmas_day_se": (["se"], "boxing_day"),
    "ascension_day_dk": (["dk"], "ascension"),
    "ascension_day_se": (["se"], "ascension"),
    "whitsun_first_dk": (["dk"], "whit_sunday"),
    "whitsun_second_dk": (["dk"], "whit_monday"),
    "great_prayer_day_dk": (["dk"], "great_prayer_day"),
    "constitution_day_dk": (["dk"], "constitution_day_dk"),
    "epiphany_es": (["es"], "epiphany"),
    "epiphany_it": (["it"], "epiphany"),
    "epiphany_se": (["se"], "epiphany"),
    "labour_day_es": (["es"], "may_day"),
    "labour_day_it": (["it"], "may_day"),
    "may_day_se": (["se"], "may_day"),
    "assumption_blessed_virgin_mary_es": (["es"], "assumption"),
    "ferragosto_it": (["it"], "assumption"),
    "all_saints_day_es": (["es"], "all_saints"),
    "all_saints_day_it": (["it"], "all_saints"),
    "all_saints_day_se": (["se"], "all_saints"),
    "immaculate_conception_es": (["es"], "immaculate_conception"),
    "immaculate_conception_it": (["it"], "immaculate_conception"),
    "constitutions_day_es": (["es"], "constitution_day_es"),
    "national_day_es": (["es"], "national_day_es"),
    "liberation_day_it": (["it"], "liberation_day_it"),
    "republic_day_it": (["it"], "republic_day_it"),
    "national_day_se": (["se"], "national_day_se"),
    "midsummer_eve_se": (["se"], "midsummer_eve"),
    "midsummer_day_se": (["se"], "midsummer_day"),
    "early_may_bank_holiday_gb": (["gb"], "early_may_bank_holiday"),
    "late_may_bank_holiday_gb": (["gb"], "late_may_bank_holiday"),
    "summer_bank_holiday_england_wales_gb": (["gb"], "summer_bank_holiday"),
    "one_off_bank_holiday_gb": (["gb"], "one_off_bank_holiday"),
    "substitute_bank_holiday_gb": (["gb"], "substitute_bank_holiday"),
}
# One region only: named, but the country as a whole is not on holiday
REGIONAL_HOLIDAYS: dict[str, tuple[list[str], str]] = {
    "Madrid_day_es": (["es"], "madrid_day"),
    "national_catalonia_day_es": (["es"], "catalonia_day"),
    "santiago_apostle_es": (["es"], "santiago_apostle"),
    "sant_ambrogio_it": (["it"], "sant_ambrogio"),
    "st_peter_and_paul_it": (["it"], "st_peter_and_paul"),
    "st_giovanni_it": (["it"], "st_giovanni"),
    "second_january_scotland_gb": (["gb"], "second_january_scotland"),
    "summer_bank_holiday_scotland_gb": (["gb"], "summer_bank_holiday_scotland"),
    "st_andrews_gb": (["gb"], "st_andrews"),
}
# Shopping events: column pattern (case-insensitive, year suffix allowed) -> name
SHOPPING_EVENTS: dict[str, tuple[list[str], str]] = {
    r"black_friday_\d{4}": (COUNTRIES, "black_friday"),
    r"christmas_eve": (COUNTRIES, "christmas_eve"),
    r"new_years_eve": (COUNTRIES, "new_years_eve"),
    r"valentines_day_\d{4}": (COUNTRIES, "valentines"),
    r"halloween_day_\d{4}": (COUNTRIES, "halloween"),
    **{rf"mothers_day_{c}": ([c], "mothers_day") for c in COUNTRIES},
    **{rf"fathers_day_{c}": ([c], "fathers_day") for c in ["dk", "es", "it"]},
}
SCHOOL_HOLIDAYS: dict[str, str] = {
    **{f"school_summer_holiday_{c}": "summer" for c in COUNTRIES},
    **{f"autumn_holiday_{c}": "autumn" for c in ["dk", "gb", "se"]},
    **{f"winter_holiday_{c}": "winter" for c in ["dk", "gb", "se"]},
}
# Superseded by the distance columns
REPLACED = {"easter_week", "one_week_till_christmas", "two_weeks_till_christmas", "three_weeks_till_christmas"}

# The aligned day's calendar, as cal_1y_<col> / cal_2y_<col>
ALIGNED_CALENDAR = ["is_public_holiday", "is_regional_holiday", "holiday_name", "shopping_event",
                    "day_before_holiday", "day_after_holiday", "bridge_day", "school_holiday"]

OUTPUT_COLS = ["country", "date", "weekday", "iso_week", "month", "day_of_year",
               "is_public_holiday", "is_regional_holiday", "holiday_name", "shopping_event",
               "day_before_holiday", "day_after_holiday", "bridge_day", "school_holiday",
               "days_to_easter", "days_to_christmas", "days_to_black_friday",
               "aligned_date_1y", "aligned_date_2y",
               *[f"cal_{k}_{c}" for k in ("1y", "2y") for c in ALIGNED_CALENDAR]]


# ── loading and mapping ───────────────────────────────────────────────────────

def load_calendar() -> pd.DataFrame:
    cal = pd.read_excel(calendar_path(), sheet_name="Daily Calendar")
    cal["Date"] = pd.to_datetime(cal["Date"])
    return cal


def classify_columns(columns: list[str]) -> dict[str, list[str]]:
    """Assign each calendar flag column to a group; stop on anything unmapped or missing."""
    flags = [c for c in columns if c not in KEY_COLS]
    groups: dict[str, list[str]] = {"national": [], "regional": [], "shopping": [], "school": [], "replaced": []}
    unmapped = []
    for c in flags:
        if c in NATIONAL_HOLIDAYS:
            groups["national"].append(c)
        elif c in REGIONAL_HOLIDAYS:
            groups["regional"].append(c)
        elif any(re.fullmatch(p, c, re.I) for p in SHOPPING_EVENTS):
            groups["shopping"].append(c)
        elif c in SCHOOL_HOLIDAYS:
            groups["school"].append(c)
        elif c in REPLACED:
            groups["replaced"].append(c)
        else:
            unmapped.append(c)
    expected = set(NATIONAL_HOLIDAYS) | set(REGIONAL_HOLIDAYS) | set(SCHOOL_HOLIDAYS) | REPLACED
    missing = sorted(expected - set(flags))
    if unmapped or missing:
        raise ValueError(f"Calendar columns changed. Unmapped: {unmapped}. Missing: {missing}. "
                         "Update the mapping tables in f2_calendar_events.py.")
    return groups


def marked(cal: pd.DataFrame, col: str) -> pd.Series:
    v = cal[col]
    return v.notna() & v.ne("") & v.ne(0)


def long_flags(cal: pd.DataFrame, cols: list[str], table: dict, name_col: str) -> pd.DataFrame:
    """country x date x name for every marked day, in table priority order."""
    rows = []
    patterns = list(table)
    for col in cols:
        key = next(p for p in patterns if p == col or re.fullmatch(p, col, re.I))
        countries, name = table[key]
        dates = cal.loc[marked(cal, col), "Date"]
        rows += [(c, d, name, patterns.index(key)) for d in dates for c in countries]
    return pd.DataFrame(rows, columns=["country", "date", name_col, "priority"])


def first_by_priority(flags: pd.DataFrame, name_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    flags = flags.sort_values(["country", "date", "priority"])
    dup = flags.duplicated(["country", "date"], keep=False)
    collisions = flags[dup].groupby(["country", "date"])[name_col].agg(" + ".join).reset_index()
    return flags.drop_duplicates(["country", "date"])[["country", "date", name_col]], collisions


# ── event distances and alignment ─────────────────────────────────────────────

def easter_sunday(years: pd.Series) -> pd.Series:
    return years.map({y: pd.Timestamp(easter(y)) for y in years.unique()})


def black_friday(year: int) -> pd.Timestamp:
    nov1 = pd.Timestamp(year, 11, 1)
    thanksgiving = nov1 + pd.Timedelta(days=(3 - nov1.weekday()) % 7 + 21)  # 4th Thursday
    return thanksgiving + pd.Timedelta(days=1)


def windowed(days: pd.Series, lo: int, hi: int) -> pd.Series:
    return days.where(days.between(lo, hi)).astype("Int16")


def add_distances(df: pd.DataFrame) -> pd.DataFrame:
    year = df["date"].dt.year
    d2e = (df["date"] - easter_sunday(year)).dt.days
    df["days_to_easter"] = windowed(d2e, -EASTER_WINDOW, EASTER_WINDOW)
    xmas = pd.to_datetime(year.astype(str) + "-12-24")
    d2x = (df["date"] - xmas).dt.days
    df["days_to_christmas"] = windowed(d2x, *CHRISTMAS_WINDOW)
    bf = year.map({y: black_friday(y) for y in year.unique()})
    df["days_to_black_friday"] = windowed((df["date"] - bf).dt.days, -BLACK_FRIDAY_WINDOW, BLACK_FRIDAY_WINDOW)

    near_easter = d2e.abs() <= EASTER_WINDOW
    near_christmas = d2x.between(*CHRISTMAS_ALIGN)
    for k, plain in [(1, 364), (2, 728)]:
        aligned = (df["date"] - pd.Timedelta(days=plain)).where(~near_christmas, df["date"] - pd.DateOffset(years=k))
        easter_aligned = easter_sunday(year - k) + pd.to_timedelta(d2e, unit="D")
        df[f"aligned_date_{k}y"] = aligned.where(~near_easter, easter_aligned)
    return df


def add_around_holidays(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["country", "date"]).reset_index(drop=True)
    hol = df["is_public_holiday"].astype(bool)
    by = df.groupby("country")["is_public_holiday"]
    nxt = by.shift(-1).fillna(0).astype(bool)
    prv = by.shift(1).fillna(0).astype(bool)
    df["day_before_holiday"] = (nxt & ~hol).astype("int8")
    df["day_after_holiday"] = (prv & ~hol).astype("int8")
    # Puente: a Monday before a Tuesday holiday, or a Friday after a Thursday holiday
    df["bridge_day"] = (~hol & (((df["weekday"] == 0) & nxt) | ((df["weekday"] == 4) & prv))).astype("int8")
    return df


def add_aligned_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """The calendar of each row's aligned day (what lag_1y / lag_2y were on), from the same table."""
    for k in ("1y", "2y"):
        src = df[["country", "date", *ALIGNED_CALENDAR]].rename(
            columns={"date": f"aligned_date_{k}", **{c: f"cal_{k}_{c}" for c in ALIGNED_CALENDAR}})
        df = df.merge(src, on=["country", f"aligned_date_{k}"], how="left")
        for c in ALIGNED_CALENDAR:   # keep the dtype; before START the aligned day is unknown (null)
            col = f"cal_{k}_{c}"
            df[col] = df[col].astype(df[c].dtype) if df[c].dtype == "category" else df[col].astype("Int8")
    return df


# ── build ─────────────────────────────────────────────────────────────────────

def build_calendar_events(cal: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    groups = classify_columns(list(cal.columns))
    cal = cal[cal["Date"].between(START, END)]

    grid = pd.MultiIndex.from_product([COUNTRIES, pd.date_range(START, END)], names=["country", "date"])
    df = grid.to_frame(index=False)
    df["weekday"] = df["date"].dt.weekday.astype("int8")
    df["iso_week"] = df["date"].dt.isocalendar().week.astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")
    df["day_of_year"] = df["date"].dt.dayofyear.astype("int16")

    national = long_flags(cal, groups["national"], NATIONAL_HOLIDAYS, "holiday_name")
    regional = long_flags(cal, groups["regional"], REGIONAL_HOLIDAYS, "holiday_name")
    regional["priority"] += len(NATIONAL_HOLIDAYS)  # national names win over regional ones
    holidays, hol_coll = first_by_priority(pd.concat([f for f in (national, regional) if len(f)]), "holiday_name")
    events, ev_coll = first_by_priority(long_flags(cal, groups["shopping"], SHOPPING_EVENTS, "shopping_event"),
                                        "shopping_event")

    df = df.merge(holidays, on=["country", "date"], how="left").merge(events, on=["country", "date"], how="left")
    keys = df.set_index(["country", "date"]).index
    df["is_public_holiday"] = keys.isin(national.set_index(["country", "date"]).index).astype("int8")
    regional_day = keys.isin(regional.set_index(["country", "date"]).index)
    df["is_regional_holiday"] = (regional_day & (df["is_public_holiday"] == 0)).astype("int8")

    school = pd.concat([pd.DataFrame({"country": c[-2:], "date": cal.loc[marked(cal, c), "Date"],
                                      "school_holiday": SCHOOL_HOLIDAYS[c]})
                        for c in groups["school"]])
    df = df.merge(school.drop_duplicates(["country", "date"]), on=["country", "date"], how="left")
    for c in ["holiday_name", "shopping_event", "school_holiday"]:
        df[c] = df[c].fillna("none").astype("category")

    df = add_aligned_calendar(add_around_holidays(add_distances(df)))
    check_easter(cal)
    return df[OUTPUT_COLS], {"holiday collisions": hol_coll, "shopping-event collisions": ev_coll}


def check_easter(cal: pd.DataFrame) -> None:
    """The calendar's Easter Sunday must agree with the computed one."""
    flagged = set(cal.loc[marked(cal, "easter_sunday"), "Date"])
    computed = {pd.Timestamp(easter(y)) for y in cal["Date"].dt.year.unique()}
    if flagged != computed:
        raise ValueError(f"calendar easter_sunday disagrees with the computed dates: {sorted(flagged ^ computed)}")


# ── reporting ─────────────────────────────────────────────────────────────────

def summarise(df: pd.DataFrame, collisions: dict[str, pd.DataFrame]) -> None:
    print(f"Rows: {len(df):,} | countries: {df['country'].nunique()} | "
          f"{df['date'].min().date()} to {df['date'].max().date()}\n")
    print("National public holidays per country and year:")
    per_year = df.pivot_table(index="country", columns=df["date"].dt.year, values="is_public_holiday", aggfunc="sum")
    print(per_year.to_string(), "\n")
    print("Regional holidays per country (all years):", df.groupby("country")["is_regional_holiday"].sum().to_dict())
    print("Shopping events:", df.loc[df["shopping_event"] != "none", "shopping_event"].value_counts().to_dict())
    print("School holiday days per country:", df[df["school_holiday"] != "none"].groupby("country").size().to_dict())
    print(f"holiday_name levels: {df['holiday_name'].nunique()} | bridge days: {int(df['bridge_day'].sum())}\n")
    for label, c in collisions.items():
        print(f"{label}: {len(c)}")
        if len(c):
            print(c.to_string(index=False))


def main() -> None:
    cal = load_calendar()
    df, collisions = build_calendar_events(cal)
    summarise(df, collisions)
    out = feature_path(FEATURE)
    df.to_parquet(out, index=False)
    manifest = append_manifest(FEATURE, df, [calendar_path()], CADENCE)
    print(f"\nSaved → {out}\nManifest → {manifest}")


if __name__ == "__main__":
    main()
