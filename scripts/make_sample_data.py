"""
scripts/make_sample_data.py

Builds the synthetic sample: every raw file the pipeline reads, in the production format, for JSG Inc, a fictional
retailer with 62 measured stores in five markets (DK01, ES01, GB01, IT01, SE01). Writes to DATA_ROOT/raw/
(default data/sample/raw/); deterministic for a given --seed.

    python scripts/make_sample_data.py            # rebuild data/sample/raw/ (seed 7)
    python scripts/make_sample_data.py --seed 11  # another draw of the same story

What it writes (formats as in production, see docs/sample-data.md):
    raw/operational/operational_traffic_transactions.xlsx   daily traffic in/out and transactions per store (BI export)
    raw/store_master/StoreMasterData.xlsx                   store master with its report banner
    raw/store_master/ValidTrafficStoreList.xlsx             the measured-store panel
    raw/store_master/StoreEvents.parquet                    open/closed and refurbishment calendar (built from the master)
    raw/calendar/calendar.xlsx                              public holidays, shopping events, school breaks
    raw/calendar/disruptions.xlsx                           outside events (strikes, storms, floods, a power cut)
    raw/promotions/Instore promotions.xlsx                  the promotion calendar, 2024-2027
    raw/benchmark_index/benchmark_index.xlsx, raw/weather/weather.xlsx, raw/campaigns/campaign_calendar.xlsx
                                                            sources tested and not used (listed in the inventory)

How the traffic is made: store level x country weekday shape x a store's own year shape (partly pooled toward its
country) x December, Easter, Black Friday and holiday effects x promotions x a market trend x noise. The stores carry
the cases the cleaning rules and the store lists in data/feature_engineering/f1_operational_clean.py were written for:
broken and dark counters, a faulty outgoing sensor, history that starts after a long gap, flatlines, impossible days,
sensor outages, closures with closing-down sales, new stores, refurbishments, Sunday habits and disruptions. Nothing
in it comes from a real company's data.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from sample_calendar import write_calendar  # noqa: E402

DATA_START, DATA_END = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-12-15")
PRINTED = pd.Timestamp("2026-12-16")          # the store master's print date (one day after the traffic extract)
COUNTRY = {"DK01": "dk", "ES01": "es", "GB01": "gb", "IT01": "it", "SE01": "se"}

# Weekday shape (Mon..Sun) and month shape per country: plausible retail patterns, chosen for the sample
WEEKDAY = {
    "dk": [0.92, 0.90, 0.91, 0.93, 1.08, 1.24, 1.02], "es": [0.86, 0.84, 0.85, 0.88, 1.02, 1.36, 1.19],
    "gb": [0.89, 0.85, 0.86, 0.88, 1.02, 1.55, 0.95], "it": [0.85, 0.83, 0.84, 0.86, 0.95, 1.40, 1.27],
    "se": [0.88, 0.88, 0.90, 0.95, 1.08, 1.30, 1.01],
}
MONTH = {
    "dk": [0.82, 0.92, 0.85, 0.96, 0.92, 0.92, 1.08, 1.08, 0.88, 1.02, 1.08, 1.18],
    "es": [0.98, 0.95, 0.90, 0.95, 0.86, 0.86, 0.92, 0.95, 0.98, 1.00, 1.12, 1.25],
    "gb": [0.86, 0.98, 0.88, 0.94, 0.86, 0.82, 0.94, 1.02, 0.94, 1.04, 1.14, 1.25],
    "it": [0.92, 0.94, 0.95, 0.96, 0.86, 0.85, 0.90, 0.88, 1.00, 1.05, 1.13, 1.24],
    "se": [0.88, 0.98, 0.92, 1.00, 0.92, 0.98, 0.90, 0.96, 0.90, 1.08, 1.06, 1.17],
}
LEVEL = {"dk": 650, "es": 1150, "gb": 1100, "it": 1100, "se": 720}
CONVERSION = 0.32
# Market trend: yearly level change per market (a slow drift, with a fall in GB during 2025)
TREND = {"dk": [-0.05, -0.05, -0.04, 0.0], "es": [0.0, -0.01, -0.03, -0.04], "gb": [0.02, 0.01, -0.12, -0.03],
         "it": [0.0, 0.01, 0.0, -0.06], "se": [-0.02, -0.03, -0.01, -0.02]}

# Holidays: (calendar column, countries, share of stores closed, traffic if open). Closures repeat every year
HOLIDAY_RULES = [
    ("first_christmas_day", "dk es gb it se", 1.00, 1.0), ("new_years_day", "dk es gb it se", 0.97, 0.6),
    ("easter_sunday", "dk gb se", 0.95, 0.7), ("easter_sunday", "es it", 0.60, 0.8),
    ("christmas_eve_dk", "dk", 0.15, 0.55), ("second_christmas_day_dk", "dk", 0.30, 0.9),
    ("second_christmas_day_gb", "gb", 0.0, 1.35), ("second_christmas_day_it", "it", 0.25, 0.9),
    ("second_christmas_day_se", "se", 0.0, 1.2), ("second_easter_day", "dk se", 0.5, 0.9),
    ("second_easter_day", "gb", 0.0, 1.1), ("second_easter_day", "it", 0.2, 0.85),
    ("good_friday_dk", "dk", 0.7, 0.8), ("good_friday_se", "se", 0.4, 0.8), ("good_friday_gb", "gb", 0.0, 1.05),
    ("good_friday_es", "es", 0.6, 0.85), ("maundy_thursday_dk", "dk", 0.2, 1.1), ("maundy_thursday_es", "es", 0.5, 0.9),
    ("ascension_day_dk", "dk", 0.3, 0.9), ("ascension_day_se", "se", 0.1, 0.9), ("whitsun_first_dk", "dk", 0.6, 0.8),
    ("whitsun_second_dk", "dk", 0.3, 0.9), ("great_prayer_day_dk", "dk", 0.4, 0.9),
    ("constitution_day_dk", "dk", 0.2, 0.8), ("epiphany_es", "es", 0.6, 0.85), ("epiphany_it", "it", 0.1, 1.0),
    ("epiphany_se", "se", 0.0, 0.95), ("labour_day_es", "es", 0.8, 0.8), ("labour_day_it", "it", 0.7, 0.8),
    ("may_day_se", "se", 0.1, 0.9), ("assumption_blessed_virgin_mary_es", "es", 0.5, 0.85),
    ("ferragosto_it", "it", 0.3, 0.75), ("all_saints_day_es", "es", 0.5, 0.9), ("all_saints_day_it", "it", 0.1, 1.05),
    ("all_saints_day_se", "se", 0.0, 0.95), ("constitutions_day_es", "es", 0.3, 1.1),
    ("immaculate_conception_es", "es", 0.3, 1.1), ("immaculate_conception_it", "it", 0.0, 1.2),
    ("national_day_es", "es", 0.5, 0.95), ("liberation_day_it", "it", 0.2, 0.95), ("republic_day_it", "it", 0.2, 0.95),
    ("national_day_se", "se", 0.1, 0.9), ("midsummer_eve_se", "se", 0.7, 0.6), ("midsummer_day_se", "se", 0.3, 0.8),
    ("early_may_bank_holiday_gb", "gb", 0.0, 1.05), ("late_may_bank_holiday_gb", "gb", 0.0, 1.05),
    ("summer_bank_holiday_england_wales_gb", "gb", 0.0, 1.05), ("substitute_bank_holiday_gb", "gb", 0.0, 1.1),
    ("one_off_bank_holiday_gb", "gb", 0.3, 0.8),
]

CITIES = {  # city, postal code, latitude, longitude (public geography; store names below are invented)
    "DK01": [("København K", "1160", 55.679, 12.570), ("Aarhus C", "8000", 56.157, 10.210),
             ("Odense C", "5000", 55.396, 10.388), ("Aalborg", "9000", 57.048, 9.921), ("Kolding", "6000", 55.490, 9.472),
             ("Roskilde", "4000", 55.642, 12.080), ("Vejle", "7100", 55.709, 9.536), ("Herning", "7400", 56.136, 8.976)],
    "ES01": [("Madrid", "28013", 40.418, -3.705), ("Madrid", "28020", 40.452, -3.693), ("Barcelona", "08002", 41.383, 2.176),
             ("Barcelona", "08019", 41.410, 2.218), ("Valencia", "46002", 39.470, -0.376), ("Valencia", "46015", 39.481, -0.392),
             ("Sevilla", "41004", 37.389, -5.994), ("Málaga", "29015", 36.720, -4.421), ("Bilbao", "48001", 43.263, -2.935),
             ("Zaragoza", "50001", 41.652, -0.881), ("Alicante", "3001", 38.345, -0.481), ("Palma", "7001", 39.570, 2.650),
             ("Granada", "18001", 37.177, -3.598), ("Murcia", "30001", 37.983, -1.130)],
    "GB01": [("London", "W1D 3QF", 51.513, -0.134), ("London", "SE1 9SG", 51.504, -0.087), ("London", "E20 1EJ", 51.543, -0.008),
             ("London", "W12 7GF", 51.507, -0.221), ("Manchester", "M1 1AD", 53.481, -2.240), ("Birmingham", "B2 4BF", 52.479, -1.898),
             ("Leeds", "LS1 6HT", 53.798, -1.543), ("Glasgow", "G1 2AA", 55.861, -4.251), ("Edinburgh", "EH1 1BQ", 55.953, -3.189),
             ("Bristol", "BS1 3BX", 51.455, -2.592), ("Liverpool", "L1 8JQ", 53.405, -2.983), ("Newcastle", "NE1 7RU", 54.975, -1.613),
             ("Brighton", "BN1 1HQ", 50.823, -0.141), ("Cambridge", "CB2 3ET", 52.205, 0.120), ("Oxford", "OX1 1PT", 51.752, -1.258),
             ("Nottingham", "NG1 2GP", 52.953, -1.150), ("Cardiff", "CF10 1EF", 51.481, -3.177), ("Sheffield", "S1 2HE", 53.381, -1.470),
             ("York", "YO1 8RB", 53.959, -1.081), ("Reading", "RG1 2AG", 51.455, -0.971)],
    "IT01": [("Roma", "00186", 41.900, 12.474), ("Roma", "00144", 41.835, 12.468), ("Milano", "20121", 45.468, 9.188),
             ("Milano", "20146", 45.459, 9.141), ("Torino", "10121", 45.068, 7.683), ("Bologna", "40121", 44.497, 11.343),
             ("Firenze", "50122", 43.771, 11.256), ("Napoli", "80133", 40.840, 14.252), ("Venezia", "30124", 45.437, 12.334),
             ("Verona", "37121", 45.442, 10.995), ("Genova", "16121", 44.408, 8.934), ("Palermo", "90133", 38.116, 13.361),
             ("Bari", "70121", 41.126, 16.869), ("Padova", "35122", 45.407, 11.876)],
    "SE01": [("Stockholm", "111 52", 59.333, 18.065), ("Stockholm", "169 79", 59.372, 18.004), ("Göteborg", "411 03", 57.706, 11.968),
             ("Malmö", "211 20", 55.605, 13.003), ("Uppsala", "753 20", 59.858, 17.639), ("Lund", "222 21", 55.704, 13.191)],
}
DESCRIPTOR = {"Street": ["Centre", "Old Town", "High Street", "Market Square", "Harbour Front", "Riverside", "Cathedral Quarter",
                         "Arcade", "Station Road", "Main Street"],
              "Mall": ["Shopping Centre", "Galleria", "Retail Park", "City Mall", "Plaza", "Parkside", "North Mall"],
              "Terminal": ["Central Station", "Airport"]}


@dataclass
class Store:
    store: str
    entity: str
    city: str
    postal: str
    lat: float
    lon: float
    location_type: str
    nsqm: int
    opening: pd.Timestamp
    closing: pd.Timestamp | None = None
    status: str = "Open"
    renovation: tuple[pd.Timestamp, pd.Timestamp] | None = None
    sensor_from: pd.Timestamp | None = None    # traffic counter installed later than the store opened
    cases: list[str] = field(default_factory=list)
    name: str = ""

    @property
    def country(self) -> str:
        return COUNTRY[self.entity]


# ── stores ────────────────────────────────────────────────────────────────────

def make_stores(rng: np.random.Generator) -> list[Store]:
    """62 measured stores. Store ids keep the production shape: entity code + store number."""
    plan = {"DK01": ["Street"] * 5 + ["Mall"] * 3, "ES01": ["Street"] * 6 + ["Mall"] * 7 + ["Terminal"],
            "GB01": ["Street"] * 11 + ["Mall"] * 8 + ["Terminal"], "IT01": ["Street"] * 7 + ["Mall"] * 6 + ["Terminal"],
            "SE01": ["Street"] * 2 + ["Mall"] * 4}
    stores = []
    for entity, types in plan.items():
        for i, (lt, (city, postal, lat, lon)) in enumerate(zip(types, CITIES[entity])):
            opening = pd.Timestamp("2009-01-01") + pd.Timedelta(days=int(rng.integers(0, 365 * 13)))
            s = Store(store=f"{entity}{1001 + i}", entity=entity, city=city, postal=postal,
                      lat=round(lat + rng.normal(0, 0.006), 6), lon=round(lon + rng.normal(0, 0.006), 6),
                      location_type=lt, nsqm=int(np.clip(rng.normal(205, 55), 90, 460)), opening=opening)
            used = {x.name for x in stores}
            for d in rng.permutation(DESCRIPTOR[lt]):
                if f"{city} {d}" not in used:
                    s.name = f"{city} {d}"
                    break
            stores.append(s)
    by = {s.store: s for s in stores}

    def case(sid: str, tag: str) -> Store:
        by[sid].cases.append(tag)
        return by[sid]

    # Closures: three DK stores in early 2026 (the stores left gain part of their visitors), one GB, one small ES
    for sid, day in [("DK011002", "2026-02-28"), ("DK011005", "2026-03-07"), ("DK011007", "2026-03-31"),
                     ("GB011014", "2025-06-30"), ("ES011006", "2026-10-23")]:
        s = case(sid, "closed")
        s.closing, s.status = pd.Timestamp(day), "Closed"
    by["ES011006"].nsqm = 110                       # a small store: about 2% of its market's traffic
    # New stores: opened after the data starts (pre-opening days with the counter running)
    for sid, day in [("IT011014", "2024-03-15"), ("GB011007", "2025-02-14"), ("ES011013", "2025-05-09"),
                     ("SE011006", "2024-10-04")]:
        case(sid, "new").opening = pd.Timestamp(day)
    # Counters installed in autumn 2024 in older GB stores: traffic only from then
    for sid in ["GB011015", "GB011016", "GB011018", "GB011020"]:
        case(sid, "late_sensor").sensor_from = pd.Timestamp("2024-10-14") + pd.Timedelta(days=int(rng.integers(0, 30)))
    # Refurbishments (closed for a few weeks, or trading through)
    for sid, a, b in [("DK011004", "2024-01-08", "2024-02-02"), ("ES011003", "2025-02-03", "2025-02-21"),
                      ("GB011012", "2023-09-04", "2023-09-29"), ("IT011006", "2024-06-03", "2024-06-21"),
                      ("SE011002", "2025-08-18", "2025-09-05")]:
        case(sid, "refurb").renovation = (pd.Timestamp(a), pd.Timestamp(b))
    # The store-list cases (EXCLUDED_STORES, HISTORY_START, INOUT_EXEMPT in f1_operational_clean.py)
    for sid, tag in [("ES011012", "both_sensors_undercount"), ("GB011017", "dark_then_back"),
                     ("IT011009", "dark_since_june"), ("IT011011", "dark_since_november"),
                     ("IT011013", "broken_counter"), ("GB011019", "failing_sensor"),
                     ("IT011004", "history_gap_long"), ("GB011006", "history_gap"), ("IT011002", "history_gap"),
                     ("DK011003", "faulty_outgoing"), ("GB011003", "in_undercount"), ("ES011014", "no_data_aug_oct"),
                     ("GB011008", "inout_drift"), ("SE011003", "inout_drift"), ("ES011010", "flatline"),
                     ("GB011011", "flatline"), ("IT011007", "sensor_outages"), ("ES011004", "sensor_outages"), ("GB011010", "sensor_outages"),
                     ("IT011010", "week_missing")]:
        case(sid, tag)
    # Sunday habits: Spain closes most Sundays (several stores stop opening after 2023), some DK stores every other Sunday
    for s in stores:
        if s.entity == "ES01" and s.location_type != "Terminal":
            s.cases.append("sunday_es_open" if s.store in ("ES011002", "ES011008", "ES011011") else "sunday_es")
    for sid in ["ES011005", "ES011009"]:
        case(sid, "sunday_stop_2024")
    for sid in ["DK011001", "DK011006"]:
        case(sid, "sunday_biweekly")
    tourist = {"ES011012", "ES011011", "IT011008", "IT011009", "ES011008", "GB011013"}
    for sid in tourist:
        case(sid, "tourist")
    return stores


# ── daily traffic ─────────────────────────────────────────────────────────────

def smooth_year(rng: np.random.Generator, doy: np.ndarray, amp: float, waves: int = 3) -> np.ndarray:
    """A store's own departure from its country's year shape: a few random yearly waves."""
    t = 2 * np.pi * doy / 365.25
    out = np.zeros_like(t, dtype=float)
    for k in range(1, waves + 1):
        out += rng.normal(0, amp / k) * np.sin(k * t) + rng.normal(0, amp / k) * np.cos(k * t)
    return out


def month_curve(country: str, dates: pd.DatetimeIndex) -> np.ndarray:
    """The country's month shape, interpolated to days (mid-month anchors, wrapped around the year)."""
    m = np.array(MONTH[country])
    anchors = np.concatenate([[m[-1]], m, [m[0]]])
    x = np.concatenate([[-15.2], np.arange(12) * 30.44 + 15.2, [380.5]])
    return np.interp(dates.dayofyear.to_numpy(), x, anchors)


def event_multiplier(dates: pd.DatetimeIndex, country: str, location_type: str) -> np.ndarray:
    """December, Easter, Black Friday and early-January effects (closures on holidays are handled apart)."""
    mult = np.ones(len(dates))
    for y in sorted(set(dates.year)):
        xmas = pd.Timestamp(y, 12, 24)
        d = (dates - xmas).days.to_numpy()
        ramp = np.where((d >= -24) & (d <= -1), 1 + 0.55 * ((d + 25) / 24) ** 2, 1.0)
        ramp = np.where(d == -1, 1.75, ramp)                            # 23 December
        ramp = np.where(d == 0, {"dk": 0.6, "se": 0.55, "gb": 1.25}.get(country, 0.85), ramp)
        ramp = np.where((d >= 3) & (d <= 6), 1.25, ramp)                 # 27-30 December: gift cards, returns
        ramp = np.where(d == 7, 0.65, ramp)                              # 31 December
        mult *= ramp
        jan = (dates - pd.Timestamp(y, 1, 1)).days.to_numpy()
        mult *= np.where((jan >= 7) & (jan <= 24), 0.88, 1.0)            # the January lull
        e = pd.Timestamp(easter(y))
        de = (dates - e).days.to_numpy()
        holy = {"es": 1.18, "it": 1.12}.get(country, 1.06)
        mult *= np.where((de >= -9) & (de <= -3), holy, 1.0)             # the week before Easter
        mult *= np.where((de >= 2) & (de <= 8), 1.05 if country in ("dk", "se", "gb") else 0.96, 1.0)
        bf = pd.Timestamp(y, 11, 1) + pd.offsets.Week(weekday=3) * 4 + pd.Timedelta(days=1)
        db = (dates - bf).days.to_numpy()
        bf_lift = np.select([db == 0, (db >= 1) & (db <= 2), db == 3, (db >= -6) & (db <= -1)], [1.55, 1.18, 1.12, 1.04], 1.0)
        mult *= bf_lift
        if location_type == "Terminal":
            mult *= np.where(dates.month.isin([7, 8]), 1.12, 1.0)
    return mult


def promotion_days() -> pd.DataFrame:
    """The sample promotion calendar (names, offers and tiers invented): Date, promo_type, Offer, Tier."""
    rows = []
    for y in [2024, 2025, 2026, 2027]:
        bf = pd.Timestamp(y, 11, 1) + pd.offsets.Week(weekday=3) * 4 + pd.Timedelta(days=1)
        e = pd.Timestamp(easter(y))
        plan = [(pd.Timestamp(y, 1, 3), 13, "Winter Sale", "Up to 50% off", 2),
                (pd.Timestamp(y, 3, 7) if y % 2 else pd.Timestamp(y, 3, 14), 10, "Spring Refresh", "3 for 2", 1),
                (e - pd.Timedelta(days=12), 9, "Easter Treats", "Below 5 EUR", 1),
                (pd.Timestamp(y, 6, 20), 16, "Summer Party" if y < 2026 else "Summer Fun", "Up to 30% off", 2),
                (pd.Timestamp(y, 8, 22), 10, "Back to School", "2 for 1", 1),
                (pd.Timestamp(y, 10, 16), 7, "Halloween Week", "Below 5 EUR", 1),
                (bf - pd.Timedelta(days=3), 8, "Black Week" if y != 2025 else "Black Weeks", "Up to 40% off", 1),
                (pd.Timestamp(y, 12, 27), 5, "Boxing Days", "Up to 50% off", 2)]
        if y == 2027:                       # only what is confirmed so far: winter and spring
            plan = plan[:2]
        for start, n, name, offer, tier in plan:
            for d in pd.date_range(start, periods=n):
                if d.year == y:
                    rows.append((d, name, offer, tier))
    df = pd.DataFrame(rows, columns=["Date", "promo_type", "Offer", "Tier"]).drop_duplicates("Date", keep="last")
    return df


def holiday_table(cal: pd.DataFrame) -> dict[str, pd.DatetimeIndex]:
    return {c: pd.DatetimeIndex(cal.loc[cal[c].notna(), "Date"]) for c in cal.columns if c not in
            ("Year", "Week", "Date", "YearWeekKey")}


def simulate(stores: list[Store], cal: pd.DataFrame, promos: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range(DATA_START, DATA_END, freq="D")
    n = len(dates)
    hol = holiday_table(cal)
    promo = promos.set_index("Date")["Tier"].reindex(dates).fillna(0).to_numpy()
    promo_lift = np.select([promo == 1, promo == 2], [1.10, 1.03], 1.0)
    year_idx = (dates.year - DATA_START.year).to_numpy()
    shocks = {c: np.exp(rng.normal(0, 0.035, n)) for c in WEEKDAY}       # weather and the like, shared by a market
    month_trend = {}
    for c, tr in TREND.items():                                           # yearly trend, interpolated to days
        yearly = np.cumprod([1.0] + [1 + t for t in tr])
        frac = (dates - DATA_START).days.to_numpy() / 365.25
        month_trend[c] = np.interp(frac, np.arange(len(yearly)), yearly)
    closing_days = {s.store: s.closing for s in stores if s.closing is not None}
    frames = []
    for s in stores:
        c = s.country
        level = LEVEL[c] * np.exp(rng.normal(0, 0.30)) * {"Street": 1.0, "Mall": 1.12, "Terminal": 1.45}[s.location_type]
        level *= (s.nsqm / 205) ** 0.25
        wd = np.array(WEEKDAY[c]) * np.exp(rng.normal(0, 0.03, 7))
        if s.location_type == "Mall":
            wd[5:] *= 1.05
        wd /= wd.mean()
        shape = month_curve(c, dates) * np.exp(smooth_year(rng, dates.dayofyear.to_numpy(), 0.04))
        if "tourist" in s.cases:
            shape *= 1 + 0.22 * np.exp(-0.5 * ((dates.dayofyear.to_numpy() - 205) / 28) ** 2)
        drift = np.exp(rng.normal(0, 0.025) * (dates - DATA_START).days.to_numpy() / 365.25)
        ar = np.zeros(n)
        e = rng.normal(0, 0.03, n)
        for i in range(1, n):
            ar[i] = 0.85 * ar[i - 1] + e[i]
        v = (level * wd[dates.weekday] * shape * event_multiplier(dates, c, s.location_type) * promo_lift
             * month_trend[c] * drift * shocks[c] * np.exp(ar + rng.normal(0, 0.08, n)))
        # The DK stores left after the 2026 closures gain part of the visitors (the trend the model cannot see)
        if s.entity == "DK01" and s.store not in closing_days:
            for cd in [closing_days[x] for x in closing_days if x.startswith("DK01")]:
                v *= np.where(dates > cd, 1.035, 1.0)
        open_ = np.ones(n, bool)
        if c == "gb":
            v *= np.where(dates.weekday == 6, 0.92, 1.0)                 # shorter Sunday hours
        for col, countries, share, factor in HOLIDAY_RULES:
            if c not in countries.split() or col not in hol:
                continue
            on = dates.isin(hol[col])
            closes = rng.random() < share
            if closes:
                open_ &= ~on
            else:
                v = np.where(on, v * factor, v)
        sunday = dates.weekday == 6
        if "sunday_es" in s.cases:
            seasonal = dates.month.isin([7, 8]) & (s.location_type == "Mall")
            december = (dates.month == 12) & (dates.day >= 6)
            open_ &= ~(sunday & ~seasonal & ~december)
        if "sunday_stop_2024" in s.cases:
            open_ &= ~(sunday & (dates >= "2024-01-01"))
        if "sunday_biweekly" in s.cases:
            open_ &= ~(sunday & ((dates.isocalendar().week.to_numpy() % 2) == 1))
        visits = v.copy()
        conv = CONVERSION * np.exp(rng.normal(0, 0.12)) * np.where(dates.month == 12, 1.08, 1.0)
        tx = visits * conv * np.exp(rng.normal(0, 0.06, n))
        out = visits * np.exp(rng.normal(0, 0.011, n))
        visits[~open_] = np.nan
        tx[~open_] = 0
        out[~open_] = np.nan
        df = pd.DataFrame({"date": dates, "store": s.store, "entity": s.entity, "visits": visits, "transactions": tx,
                           "out": out, "open": open_})
        frames.append(apply_store_cases(df, s, rng))
    return pd.concat(frames, ignore_index=True)


def apply_store_cases(df: pd.DataFrame, s: Store, rng: np.random.Generator) -> pd.DataFrame:
    """The store's life (opening, closure, refurbishment) and the data problems it carries."""
    d = df["date"]
    v, tx, out = df["visits"].to_numpy(), df["transactions"].to_numpy(), df["out"].to_numpy()
    n = len(df)
    keep = np.ones(n, bool)

    def dark(mask, tx_too: bool = False):
        v[mask], out[mask] = np.nan, np.nan
        if tx_too:
            tx[mask] = np.nan

    if s.opening > DATA_START:                     # set-up days: counter running, staff only, no sales
        pre = (d >= s.opening - pd.Timedelta(days=6)) & (d < s.opening)
        v[pre] = rng.integers(25, 90, pre.sum())
        out[pre], tx[pre] = v[pre], 0
        keep &= (d >= s.opening - pd.Timedelta(days=6)).to_numpy()
        age = (d - s.opening).dt.days.to_numpy()
        spike = np.where(age >= 0, 1 + 1.4 * np.exp(-np.clip(age, 0, None) / 12), 1.0)   # the opening spike
        v *= spike
        tx *= spike
        out *= spike
    if s.closing is not None:
        last7 = ((d > s.closing - pd.Timedelta(days=7)) & (d <= s.closing)).to_numpy()
        for a in (v, tx, out):
            a[last7] *= 1.25                       # closing-down sales
        after = (d > s.closing).to_numpy()
        stub = (d > s.closing) & (d <= s.closing + pd.Timedelta(days=2))
        v[stub], out[stub], tx[stub] = rng.integers(4, 14, stub.sum()), np.nan, 0
        keep &= ~(after & ~stub.to_numpy())
    if s.renovation is not None:
        a, b = s.renovation
        ren = ((d >= a) & (d <= b)).to_numpy()
        if s.store.startswith(("ES", "IT")):       # traded through the works, at a lower level
            for x in (v, tx, out):
                x[ren] *= 0.7
        else:
            dark(ren)
            tx[ren] = 0
    if s.sensor_from is not None:
        dark((d < s.sensor_from).to_numpy())
    tags = set(s.cases)
    if "both_sensors_undercount" in tags:          # in and out undercount alike: invisible to the in/out check
        m = (d >= "2025-05-12").to_numpy()
        v[m] *= 0.40
        out[m] *= 0.40
    if "dark_then_back" in tags:
        dark(((d >= "2026-07-21") & (d <= "2026-11-22")).to_numpy())
    if "dark_since_june" in tags:
        dark((d >= "2026-06-25").to_numpy())
    if "dark_since_november" in tags:
        dark((d >= "2026-11-14").to_numpy(), tx_too=True)
    if "broken_counter" in tags:                   # about 70 visits a day, sales normal
        m = (d >= "2026-09-18").to_numpy()
        v[m] = rng.normal(70, 12, m.sum()).clip(30)
        out[m] = v[m] * rng.normal(1, 0.02, m.sum())
    if "failing_sensor" in tags:                   # partly failing: about -45% over the last weeks
        m = (d >= "2026-10-05").to_numpy()
        v[m] *= 0.55
        out[m] *= 0.55
    if "history_gap_long" in tags:                 # 54 days in early 2023, then nothing until late July 2024
        dark(((d >= "2023-02-24") & (d < "2024-07-29")).to_numpy())
    if "history_gap" in tags:
        start = pd.Timestamp("2024-02-20") if s.store.startswith("GB") else pd.Timestamp("2024-01-25")
        dark(((d >= start - pd.Timedelta(days=150 if s.store.startswith("GB") else 135)) & (d < start)).to_numpy())
    if "in_undercount" in tags:                    # the in-sensor counts about two thirds; out and sales are normal
        m = ((d >= "2023-03-01") & (d <= "2025-02-28")).to_numpy()
        v[m] *= rng.normal(0.67, 0.03, m.sum())
    if "faulty_outgoing" in tags:                  # the outgoing sensor reads far off; ingoing is fine
        m = (d >= "2023-06-01").to_numpy()
        out[m] *= rng.normal(0.62, 0.08, m.sum())
    if "no_data_aug_oct" in tags:
        dark(((d >= "2024-08-12") & (d <= "2024-10-27")).to_numpy())
    if "inout_drift" in tags:                      # in and out disagree for a few weeks
        for start in rng.choice(pd.date_range("2023-03-01", "2026-09-01", freq="D"), 2, replace=False):
            m = ((d >= start) & (d < pd.Timestamp(start) + pd.Timedelta(days=int(rng.integers(10, 30))))).to_numpy()
            out[m] *= rng.normal(1.22, 0.05, m.sum())
    if "flatline" in tags:                         # the same count repeated on 3-4 days
        for start in rng.choice(np.where(np.isfinite(v))[0][100:-100], 3, replace=False):
            k = int(rng.integers(3, 5))
            v[start:start + k] = v[start]
            out[start:start + k] = v[start]
    if "sensor_outages" in tags:                   # runs of a few days at a tenth of the level while the store trades
        for start in rng.choice(np.where(np.isfinite(v))[0][60:-60], 4, replace=False):
            k = int(rng.integers(1, 6))
            v[start:start + k] *= 0.11
            out[start:start + k] *= 0.11
            tx[start:start + k] *= 0.30
    if "week_missing" in tags:                     # a week missing from the export, then back
        dark(((d >= "2026-09-16") & (d <= "2026-09-21")).to_numpy())
    # Scattered days across all stores: zero with sales, fewer visits than sales, dropouts, a day the store did not
    # open (staff only, no sales) and a quiet day with sales just as low (real demand: road works, a local event)
    ok = np.where(np.isfinite(v) & (tx > 0))[0]
    if len(ok) > 50:
        for i in rng.choice(ok, int(rng.integers(0, 3)), replace=False):
            v[i], out[i], tx[i] = rng.integers(6, 19), np.nan, 0
        for i in rng.choice(ok, int(rng.integers(0, 3)), replace=False):
            v[i] *= 0.16
            out[i] *= 0.16
            tx[i] *= 0.17
        for i in rng.choice(ok, 1 if rng.random() < 0.5 else 0, replace=False):
            v[i] = 0
        for i in rng.choice(ok, 1 if rng.random() < 0.4 else 0, replace=False):
            v[i] = tx[i] * 0.8
        for i in rng.choice(ok, int(rng.integers(2, 10)), replace=False):
            k = int(rng.integers(1, 4))
            v[i:i + k], out[i:i + k] = np.nan, np.nan
    df = df.assign(visits=v, transactions=tx, out=out)
    return df[keep]


def apply_disruptions(traffic: pd.DataFrame, events: pd.DataFrame, impacts: dict[str, float]) -> pd.DataFrame:
    t = traffic.copy()
    for e in events.itertuples():
        if e.status != "Observed":
            continue
        hit = t["date"].between(e.date_from, e.date_to) & (t["entity"] == e.entity)
        if isinstance(e.stores, str) and e.stores:
            hit &= t["store"].isin([x.strip() for x in e.stores.split(",")])
        f = impacts.get(e.event_id, 1.0)
        for col in ("visits", "out", "transactions"):
            t.loc[hit, col] *= f
    return t


# ── disruptions ───────────────────────────────────────────────────────────────

def disruption_events(stores: list[Store]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Invented outside events (with one real-world-like nationwide power cut); impact = traffic factor."""
    by_city = {}
    for s in stores:
        by_city.setdefault((s.entity, s.city), []).append(s.store)
    rows = [  # entity, from, to, cause, description, scope, area, impact, use_in_model, status, adjust
        ("GB01", "2023-01-05", "2023-01-07", "Transport strike", "National rail strike", "Entity", "", 0.97, "", "Observed", None),
        ("ES01", "2023-01-17", "2023-01-19", "Snow / cold", "Cold wave warning, central regions", "Region", "Comunidad de Madrid", 0.80, "", "Observed", None),
        ("IT01", "2023-03-03", "2023-03-03", "General strike", "Nationwide general strike", "Entity", "", 0.84, "Y", "Observed", None),
        ("DK01", "2023-04-03", "2023-04-03", "Storm", "Storm warning", "Entity", "", 0.93, "", "Observed", None),
        ("SE01", "2023-08-07", "2023-08-08", "Heavy rain", "Heavy rain, west coast", "City", "Göteborg", 0.70, "Y", "Observed", None),
        ("GB01", "2023-10-21", "2023-10-21", "Storm", "Named storm, Scotland", "Region", "Scotland", 0.72, "Y", "Observed", None),
        ("IT01", "2023-11-17", "2023-11-17", "General strike", "General strike, centre and south", "Entity", "", 0.86, "Y", "Observed", None),
        ("ES01", "2024-02-26", "2024-02-26", "Protest / unrest", "Farmers' protest, city centre", "City", "Madrid", 0.90, "", "Observed", None),
        ("GB01", "2024-07-19", "2024-07-19", "Power outage", "Card payment outage", "Entity", "", 0.96, "", "Observed", None),
        ("IT01", "2024-10-18", "2024-10-19", "Flooding", "Flooding, Emilia-Romagna", "Region", "Emilia-Romagna", 0.55, "Y", "Observed", None),
        ("ES01", "2024-10-30", "2024-11-03", "Flooding", "Flash floods, Valencia region", "Region", "Comunitat Valenciana", 0.45, "Y", "Observed", None),
        ("IT01", "2024-11-29", "2024-11-29", "General strike", "Nationwide general strike", "Entity", "", 0.85, "Y", "Observed", None),
        ("GB01", "2025-01-24", "2025-01-24", "Storm", "Red wind warning, Scotland", "Region", "Scotland", 0.60, "Y", "Observed", None),
        ("SE01", "2025-02-05", "2025-02-05", "Snow / cold", "Heavy snow, Stockholm", "City", "Stockholm", 0.85, "", "Observed", None),
        ("ES01", "2025-04-28", "2025-04-28", "Power outage", "Nationwide power cut", "Entity", "", 0.35, "Y", "Observed", None),
        ("DK01", "2025-07-02", "2025-07-03", "Heat", "Heat wave", "Entity", "", 0.95, "", "Observed", None),
        ("GB01", "2025-09-12", "2025-09-12", "Transport strike", "Underground strike, London", "City", "London", 0.93, "", "Observed", None),
        ("IT01", "2025-10-03", "2025-10-03", "General strike", "Nationwide general strike", "Entity", "", 0.83, "Y", "Observed", None),
        ("ES01", "2026-03-10", "2026-03-11", "Heavy rain", "Heavy rain, Andalucía", "Region", "Andalucía", 0.82, "", "Observed", None),
        ("IT01", "2026-06-20", "2026-06-20", "Transport strike", "National transport strike", "Entity", "", 0.98, "", "Observed", None),
        ("GB01", "2026-11-06", "2026-11-06", "Storm", "Storm, north of England", "Region", "North West England", 0.88, "", "Observed", None),
        ("IT01", "2027-01-23", "2027-01-23", "General strike", "Announced nationwide general strike", "Entity", "", 1.0, "", "Announced", -0.12),
        ("ES01", "2027-02-11", "2027-02-11", "Transport strike", "Announced regional transport strike", "Region", "Cataluña", 1.0, "", "Announced", None),
    ]
    region_of = {s.store: region(s) for s in stores}
    events, impacts = [], {}
    for i, (ent, a, b, cause, desc, scope, area, imp, use, status, adjust) in enumerate(rows, 1):
        eid = f"DIS-{i:04d}"
        if scope == "Region":
            listed = sorted(x for x in region_of if x.startswith(ent) and region_of[x] == area)
        elif scope == "City":
            listed = sorted(by_city.get((ent, area), []))
        else:
            listed = []
        events.append({"event_id": eid, "entity": ent, "date_from": pd.Timestamp(a), "date_to": pd.Timestamp(b),
                       "cause": cause, "description": desc, "scope": scope, "area": area or None,
                       "stores": ", ".join(listed) or None, "status": status, "use_in_model": use or None,
                       "adjust": adjust, "source": "Sample data (invented event)", "note": None})
        impacts[eid] = imp
    return pd.DataFrame(events), impacts


def region(s: Store) -> str | None:
    """The same postal-code-to-region rule as data/sources/build_disruptions.py, for the sample's own events."""
    sys.path.insert(0, str(REPO))
    from data.sources.build_disruptions import region_of
    return region_of(s.entity, s.postal)


# ── writers ───────────────────────────────────────────────────────────────────

def write_operational(traffic: pd.DataFrame, path: Path) -> None:
    """The BI export: DAX-style bracketed headers, one row per store-day with traffic or sales."""
    t = traffic[traffic["visits"].notna() | (traffic["transactions"].fillna(0) > 0)].copy()
    t = t.sort_values(["date", "store"])
    iso = t["date"].dt.isocalendar()
    out = pd.DataFrame({
        "[ISO Year]": iso["year"].astype(int).to_numpy(), "[Year]": t["date"].dt.year.to_numpy(),
        "[Month Number]": t["date"].dt.month.to_numpy(), "[ISO Week]": iso["week"].astype(int).to_numpy(),
        "[YearWeek]": (iso["year"] * 100 + iso["week"]).astype(int).to_numpy(),
        "[Day of Week]": t["date"].dt.isocalendar()["day"].astype(int).to_numpy(), "[Date]": t["date"].dt.date.to_numpy(),
        "Geography[Store Number]": t["store"].to_numpy(), "Geography[Entity]": t["entity"].to_numpy(),
        "[visits]": t["visits"].round().to_numpy(), "[transactions]": t["transactions"].round().to_numpy(),
        "[Sum of outgoing_visits]": t["out"].round().to_numpy(),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        out.to_excel(xw, sheet_name="Data", index=False)


def master_rows(stores: list[Store], rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for s in stores:
        mall = s.name if s.location_type == "Mall" else None
        rows.append({"Entity": s.entity, "Store": s.store, "StoreName": s.name, "Ownership": "O&O",
                     "Opening date": s.opening, "nSQM": s.nsqm, "gSQM": int(s.nsqm * rng.uniform(1.15, 1.45)),
                     "Store Status": s.status, "Store address": f"Unit {int(rng.integers(1, 120))}, {s.name}",
                     "StoreCity": s.city, "PostalCode": s.postal, "LocationType": s.location_type, "MallName": mall,
                     "Renovation start": s.renovation[0] if s.renovation else None,
                     "Renovation end": s.renovation[1] if s.renovation else None,
                     "Closing date": s.closing, "Latest opening date": s.renovation[1] + pd.Timedelta(days=1)
                     if s.renovation else s.opening,
                     "Sunday hours": "Closed" if any(c.startswith("sunday_") for c in s.cases) else "11-17",
                     "Monday hours": None, "Saturday hours": "10-19", "Latitude": s.lat, "Longitude": s.lon,
                     "Brand": "JSG Inc"})
    # Rows the pipeline must leave out: no counter, franchise, cancelled and recoded, pipeline projects
    extra = [("DK01", "DK011020", "København North Mall", "O&O", "2016-05-12", "Open", "Mall", "København N", "2200"),
             ("ES01", "ES011030", "CANCELLED Madrid Norte", "O&O", None, "Cancelled", "Mall", "Madrid", "28050"),
             ("ES01", "ES011031", "Madrid Norte", "O&O", "2026-11-20", "Open", "Mall", "Madrid", "28050"),
             ("GB01", "GB011040", "Leeds Station Arcade", "O&O", "2014-03-01", "Closed", "Street", "Leeds", "LS1 4DY"),
             ("IT01", "IT011030", "Torino Porta Nord", "Franchise", "2018-09-21", "Open", "Mall", "Torino", "10126"),
             ("SE01", "SE011020", "Malmö South Mall", "O&O", "2027-03-01", "Committed", "Mall", "Malmö", "215 32"),
             ("NO01", "NO011001", "Oslo Centre", "O&O", "2012-06-01", "Open", "Street", "Oslo", "0154")]
    for ent, sid, name, own, opening, status, lt, city, postal in extra:
        rows.append({"Entity": ent, "Store": sid, "StoreName": name, "Ownership": own,
                     "Opening date": pd.Timestamp(opening) if opening else None, "nSQM": int(rng.integers(140, 260)),
                     "gSQM": int(rng.integers(170, 320)), "Store Status": status, "StoreCity": city,
                     "PostalCode": postal, "LocationType": lt,
                     "Closing date": pd.Timestamp("2022-01-15") if status == "Closed" else None, "Brand": "JSG Inc"})
    return pd.DataFrame(rows)


def write_master(stores: list[Store], path: Path, rng: np.random.Generator) -> None:
    """The HQ report export: a banner with the print date above the header, which moves between extracts."""
    df = master_rows(stores, rng)
    banner = pd.DataFrame([[None], ["Report: Store master data"], [f"Printed: {PRINTED.date()} 06:00"], [None], [None]])
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        banner.to_excel(xw, sheet_name="Store master data - HQ", index=False, header=False)
        df.to_excel(xw, sheet_name="Store master data - HQ", index=False, startrow=5)


def write_panel(stores: list[Store], path: Path) -> None:
    cells = pd.DataFrame({0: ["Store List", *sorted(s.store for s in stores)]})
    cells.to_excel(path, index=False, header=False)


def write_disruptions(events: pd.DataFrame, path: Path) -> None:
    computed = ["days", "days_measured", "impact_avg", "impact_worst", "worst_date", "visits_lost", "suggested",
                "overlaps_with", "suggested_adjust", "suggested_from"]
    ev = events.assign(**{c: None for c in computed})
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        ev.to_excel(xw, sheet_name="Events", index=False)
        pd.DataFrame([["Disruptions: days outside events kept stores from trading normally"],
                      ["Filled and measured by data/sources/build_disruptions.py"]]).to_excel(
            xw, sheet_name="ReadMe", index=False, header=False)


def write_promotions(promos: pd.DataFrame, path: Path) -> None:
    days = pd.DataFrame({"Date": pd.date_range("2024-01-01", "2027-12-31")})
    d = days.merge(promos, on="Date", how="left")
    iso = d["Date"].dt.isocalendar()
    daily = pd.DataFrame({"Date": d["Date"], "Year": iso["year"].astype(int), "Week": iso["week"].astype(int),
                          "YearWeek": (iso["year"] * 100 + iso["week"]).astype(int),
                          "Weekday": d["Date"].dt.day_name().str[:3], "promo_type": d["promo_type"],
                          "Offer": d["Offer"], "Tier": d["Tier"]})
    weekly = (daily.groupby(["Year", "Week", "YearWeek"])
              .agg(promo_type=("promo_type", "first"), Offer=("Offer", "first"), Tier=("Tier", "max")).reset_index())
    weekly = pd.concat([pd.DataFrame({"Year": 2023, "Week": range(1, 53), "YearWeek": [202300 + w for w in range(1, 53)]}),
                        weekly], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        weekly.to_excel(xw, sheet_name="Weekly", index=False)
        daily.to_excel(xw, sheet_name="Daily", index=False)


def write_not_used(traffic: pd.DataFrame, raw: Path, rng: np.random.Generator) -> None:
    """Sources tested and not used as features, kept so the inventory lists them: a benchmark footfall index,
    weather and a campaign calendar (all synthetic)."""
    t = traffic.dropna(subset=["visits"])
    wk = t.assign(week=t["date"].dt.isocalendar()["week"].astype(int), year=t["date"].dt.year)
    with pd.ExcelWriter(raw / "benchmark_index" / "benchmark_index.xlsx", engine="openpyxl") as xw:
        for ent in ["IT01", "ES01", "GB01", "SE01"]:
            g = wk[wk["entity"] == ent].groupby(["week", "year"])["visits"].sum().unstack()
            idx = (g / g.loc[3] * np.exp(rng.normal(0, 0.03, g.shape))).round(4)
            idx.reset_index().to_excel(xw, sheet_name=ent[:2], index=False)
    days = pd.date_range(DATA_START, DATA_END)
    weather = pd.concat([pd.DataFrame({"date": days, "country": c.upper(),
                                       "temp_mean": np.round(10 + 9 * np.sin(2 * np.pi * (days.dayofyear - 110) / 365)
                                                             + rng.normal(0, 3, len(days)), 1),
                                       "precip_mm": np.round(rng.gamma(0.6, 3.0, len(days)), 1)})
                         for c in WEEKDAY])
    weather.to_excel(raw / "weather" / "weather.xlsx", index=False)
    camp = pd.DataFrame({"Date": days, "Year": days.isocalendar()["year"].to_numpy(),
                         "Week": days.isocalendar()["week"].to_numpy(),
                         "slot": (days.isocalendar()["week"].to_numpy() - 1) // 4 % 12 + 1})
    camp.to_excel(raw / "campaigns" / "campaign_calendar.xlsx", index=False)


def build_store_events(root: Path) -> None:
    """StoreEvents.parquet from the master, with the pipeline's own builder (as run_monthly does)."""
    env = {**os.environ, "DATA_ROOT": str(root)}
    subprocess.run([sys.executable, str(REPO / "data" / "sources" / "build_store_events.py")], check=True, env=env,
                   cwd=REPO, stdout=subprocess.DEVNULL)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--root", type=Path, default=Path(os.getenv("DATA_ROOT") or REPO / "data" / "sample"),
                    help="data root; raw files go to <root>/raw/ (default DATA_ROOT or data/sample)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    raw = args.root / "raw"
    for sub in ["operational", "store_master", "calendar", "promotions", "benchmark_index", "weather", "campaigns"]:
        (raw / sub).mkdir(parents=True, exist_ok=True)

    cal_path = write_calendar(raw / "calendar" / "calendar.xlsx")
    cal = pd.read_excel(cal_path, sheet_name="Daily Calendar")
    stores = make_stores(rng)
    promos = promotion_days()
    traffic = simulate(stores, cal, promos, rng)
    events, impacts = disruption_events(stores)
    traffic = apply_disruptions(traffic, events, impacts)

    write_operational(traffic, raw / "operational" / "operational_traffic_transactions.xlsx")
    write_master(stores, raw / "store_master" / "StoreMasterData.xlsx", rng)
    write_panel(stores, raw / "store_master" / "ValidTrafficStoreList.xlsx")
    write_disruptions(events, raw / "calendar" / "disruptions.xlsx")
    write_promotions(promos, raw / "promotions" / "Instore promotions.xlsx")
    write_not_used(traffic, raw, rng)
    events_file = raw / "store_master" / "StoreEvents.parquet"
    if events_file.exists():
        events_file.unlink()                      # a fresh sample starts a fresh store calendar
    build_store_events(args.root)

    n = traffic["visits"].notna().sum()
    print(f"JSG Inc sample (seed {args.seed}): {len(stores)} stores, {traffic['date'].min().date()} to "
          f"{traffic['date'].max().date()}, {n:,} store-days with traffic, {len(events)} disruption events")
    print(f"Raw files → {raw}")


if __name__ == "__main__":
    main()
