"""
data/feature_engineering/f1_operational_clean.py

F1 operational_clean: the operational export (visits in/out, transactions)
with the target cleaned and labelled. One row per panel store per day, from the
store's first traffic day to the extract end (closed stores stop at their last
traffic day). Writes processed/features/operational_clean.parquet and a manifest row.

    python data/feature_engineering/f1_operational_clean.py

Label, never modify or drop (rules agreed 2026-09-08 and 2026-10-19, docs/DECISIONS.md):
    visits_raw, visits_out_raw, transactions   as exported, untouched
    visits      visits_raw where is_target = 1, else null
    state       traded / closed / unobserved
    state_reason  first matching rule, in this order:
        store_closed    after the Closing date (StoreEvents)
        pre_opening     before the master's Opening date: set-up days with the
                        counter running but almost no sales (agreed 2026-10-21)
        before_history_start  before the store's HISTORY_START: a short stretch of data
                        stranded before a long gap (agreed 2026-10-27)
        refurb         recorded refurbishment day (StoreEvents)
        holiday_closed  no row on a public holiday, or a no-sales day on one
        missing         no row, not a holiday (unobserved)
        no_sales        transactions 0 or missing and visits implausibly low:
                        the store did not trade
        excluded_store  store on the broken-sensor list
        closing_down    the last CLOSING_DOWN_DAYS days up to the Closing date of a store that closed for good:
                        closing-down sales (last week +23% vs its entity, median of 8 closures; agreed 2026-11-25)
        disruption      a day an outside event (strike, storm, flood, power cut) kept the store from
                        trading normally: raw/calendar/disruptions.xlsx, rows marked use_in_model = Y,
                        the listed stores or every store of the entity (agreed 2026-11-20)
        zero_with_tx, lt_tx, flatline        family 1, impossibility
        inout_div                            family 2, |in - out| / in > 10%
        low_run, low_level                   family 3, sensor outage, or at most
                                             MIN_VISITS visits (staff in the store)
        low_demand      visits low but conversion normal: real demand, kept
        ok
    is_target   1 for ok and low_demand
    closes_sundays  1 if the store traded on fewer than 10% of Sundays in the 52 weeks
                up to that day (agreed 2026-10-19; as of each day, not of the extract's
                end, since 2026-12-16, C5). Missing Sundays stay `unobserved`; the flag
                tells the model and the forecast grid the store does not trade them
    qflag_*     1 where each quality rule fires, regardless of precedence
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.io import (  # noqa: E402
    append_manifest, calendar_path, disruptions_path, feature_path, load_operational, load_panel_stores,
    load_store_master, operational_path, panel_path, split_list, store_events_path, store_master_path,
)

FEATURE = "operational_clean"
CADENCE = "daily, with each traffic extract"

# Store lists (2026-10-19). Each entry needs a reason.
EXCLUDED_STORES = {
    "ES011012": "both sensors undercount from 2025-05 (conversion 0.30 -> 0.74), invisible to the in/out check",
    # No traffic and no transactions in the export since mid-2026, master still Open: probably broken counters
    # (Juan, 2026-11-19: out of the sample for now; back in when data returns or the master closes them).
    # IT011010 back in 2026-11-25 (Juan): the 2026-11-25 export has its traffic from 2026-09-22, only a week missing.
    # GB011017 stays out until it has about 4 weeks of data again (traffic back 2026-11-23 after 4 months dark: too
    # little to set its recent level, and a replaced counter may have moved it)
    "GB011017": "no data 2026-07-21 to 2026-11-22 (master Open); out until ~4 weeks of data again",
    "IT011009": "no data since 2026-06-25 (master Open), probably broken counter",
    # Juan, 2026-12-17: same case as IT011009, out until its data returns or the master closes it
    "IT011011": "no traffic and no transactions since 2026-11-14 (master Open)",
    # Kept on 2026-12-10 (review fix B3), excluded 2026-12-17 (Juan): three months without a valid day
    "IT011013": "broken counter since 2026-09-18: about 70 visits a day against ~1,350 before, sales normal; out until "
               "it is fixed",
    # Review fix B3 (Juan, 2026-12-09): found by the B2 level-shift check; already left out of the reporting for weeks.
    "GB011019": "-45% like-for-like over 8 weeks to 2026-12-01 (GB -2%) on days labelled clean: partly failing sensor "
               "suspected; back in when its level is trustworthy again",
}
# History starts after a long gap (2026-10-27, Juan). Rule that produced the list: a gap of
# more than 90 days in the target days, followed by at least 2 years of clean data. Kept as
# an explicit list so a store's history start does not move silently as data grows.
HISTORY_START = {
    "IT011004": ("2024-07-29", "53 days in Jan-Feb 2023, then no data for 521 days"),
    "GB011006": ("2024-02-20", "263 days in 2023, then no data for 150 days"),
    "IT011002": ("2024-01-25", "249 days in 2023, then no data for 135 days"),
}
INOUT_EXEMPT = {
    "DK011003": "outgoing sensor faulty; ingoing stable against transactions",
}

INOUT_MAX_GAP = 0.10        # family 2, matches the reporting criterion
FLATLINE_MIN_RUN = 3        # identical non-zero ingoing on >= 3 consecutive days
LEVEL_RATIO = 0.20          # family 3: visits < 0.20 x median of previous same-weekday days
MIN_VISITS = 20             # family 3: at most this many ingoing visits is staff, never a target (2026-10-23)
LEVEL_WINDOW, LEVEL_MIN_OBS = 8, 4
CONV_WINDOW, CONV_MIN_OBS = 28, 7
CONV_BAND = (0.5, 2.0)      # low day kept as real demand if conversion within this x the store's recent median
LOW_RUN_MIN = 2
SUNDAY_WINDOW_WEEKS = 52
SUNDAY_MAX_OPEN_SHARE = 0.10
SUNDAY_MIN_OBS = 8          # fewer Sundays than this in the window: too new to say

# Calendar holiday columns end in a country suffix (_dk, _es, ...). Keyed by country,
# the first two letters of the entity, so new entities (IT02, ES02, ...) need no change.
COUNTRIES = ["dk", "es", "it", "gb", "se"]
GENERIC_HOLIDAYS = ["first_christmas_day", "new_years_day", "second_easter_day", "easter_sunday"]
# Country columns that mark breaks or observances, not days when shops close
NOT_A_CLOSURE = re.compile(r"^(school_|autumn_holiday|winter_holiday|mothers_day|fathers_day)", re.I)

TARGET_REASONS = {"ok", "low_demand"}
# Closing-down week (Juan, 2026-11-25; experiments/step7_closing_stores.py): until their last week closing stores
# move like their entity, then run +23% (median; DK +21% to +71%)
CLOSING_DOWN_DAYS = 7
QFLAGS = ["qflag_lt_tx", "qflag_zero_with_tx", "qflag_flatline", "qflag_inout_div", "qflag_low_level", "qflag_low_run"]
OUTPUT_COLS = ["store", "entity", "date", "visits_raw", "visits_out_raw", "transactions", "visits",
               "state", "state_reason", "is_target", "closes_sundays", *QFLAGS]


# ── loading ───────────────────────────────────────────────────────────────────

def load_events() -> pd.DataFrame:
    return pd.read_parquet(store_events_path(), columns=["store", "date", "store_closed_flag", "refurbishment_flag"])


def load_disruptions(path: Path | None = None) -> pd.DataFrame:
    """The events marked use_in_model = Y in the disruptions file (filled by people, measured by
    data/sources/build_disruptions.py): event_id, entity, date_from, date_to, stores (list, empty = whole entity)."""
    d = pd.read_excel(path or disruptions_path(), sheet_name="Events")
    d = d[d["use_in_model"].astype(str).str.strip().str.upper() == "Y"].copy()
    d["date_from"], d["date_to"] = pd.to_datetime(d["date_from"]), pd.to_datetime(d["date_to"])
    d["stores"] = d["stores"].map(split_list)   # "," or ";" as in build_disruptions and adjustments (D4)
    outside = np.array([any(s[:4] != e for s in st) for e, st in zip(d["entity"], d["stores"])], dtype=bool)
    bad = d[(d["date_to"] < d["date_from"]).to_numpy() | d["date_from"].isna().to_numpy() | outside]
    if len(bad):
        raise ValueError(f"Disruptions: bad dates or stores outside their entity in {bad['event_id'].tolist()}")
    return d[["event_id", "entity", "date_from", "date_to", "stores"]].reset_index(drop=True)


def disruption_mask(df: pd.DataFrame, disruptions: pd.DataFrame) -> pd.Series:
    """True on the store-days a marked event covers: its listed stores, or every store of its entity."""
    whole, listed = set(), set()
    for e in disruptions.itertuples():
        for d in pd.date_range(e.date_from, e.date_to):
            if e.stores:
                listed.update((s, d) for s in e.stores)
            else:
                whole.add((e.entity, d))
    hit = pd.MultiIndex.from_arrays([df["entity"], df["date"]]).isin(list(whole)) if whole else np.zeros(len(df), bool)
    hit |= pd.MultiIndex.from_arrays([df["store"], df["date"]]).isin(list(listed)) if listed else False
    return pd.Series(hit, index=df.index)


def holiday_dates(calendar: pd.DataFrame) -> pd.DataFrame:
    """country x date for public holidays, used only to name closures."""
    calendar = calendar.assign(Date=pd.to_datetime(calendar["Date"]))
    frames = []
    for country in COUNTRIES:
        cols = [c for c in calendar.columns if c in GENERIC_HOLIDAYS
                or (c.lower().endswith(f"_{country}") and not NOT_A_CLOSURE.match(c))]
        marked = calendar[cols].notna() & calendar[cols].ne(0)
        frames.append(pd.DataFrame({"country": country, "date": calendar.loc[marked.any(axis=1), "Date"]}))
    return pd.concat(frames, ignore_index=True).drop_duplicates()


# ── spine ─────────────────────────────────────────────────────────────────────

def build_spine(traffic: pd.DataFrame, events: pd.DataFrame, stores: list[str]) -> pd.DataFrame:
    traffic = traffic[traffic["store"].isin(stores)]
    end = traffic["date"].max()
    first = traffic.groupby("store")["date"].min()
    frames = [pd.DataFrame({"store": s, "date": pd.date_range(d, end, freq="D")}) for s, d in first.items()]
    spine = pd.concat(frames, ignore_index=True)
    spine["entity"] = spine["store"].str[:4]
    spine = spine.merge(traffic.drop(columns="entity"), on=["store", "date"], how="left")
    spine = spine.merge(events, on=["store", "date"], how="left")
    flags = ["store_closed_flag", "refurbishment_flag"]
    spine[flags] = spine[flags].fillna(0).astype(bool)
    # StoreEvents ends on the store master's print date, and the traffic extract can be newer. A closure is permanent
    # (date > Closing date), so a store closed on StoreEvents' last day stays closed after it (2026-11-19: 7 stores
    # closed since spring got empty rows on the 2 days past the master's date)
    events_end = events["date"].max()
    closed_at_end = events.loc[events["date"] == events_end].set_index("store")["store_closed_flag"].astype(bool)
    after = spine["date"] > events_end
    spine.loc[after, "store_closed_flag"] = spine.loc[after, "store"].map(closed_at_end).fillna(False).to_numpy(bool)
    # A closed store has nothing to observe after its last traffic day
    last = spine["store"].map(traffic.groupby("store")["date"].max())
    spine = spine[~(spine["store_closed_flag"] & (spine["date"] > last))]
    return spine.sort_values(["store", "date"]).reset_index(drop=True)


def closing_days(events: pd.DataFrame) -> pd.Series:
    """store -> Closing date (its last trading day) for stores closed for good: closed on StoreEvents' last day.
    The Closing date is the last day before the final closed run."""
    if events.empty:
        return pd.Series(dtype="datetime64[ns]")
    end = events["date"].max()
    shut = set(events.loc[(events["date"] == end) & (events["store_closed_flag"] == 1), "store"])
    open_days = events[events["store"].isin(shut) & (events["store_closed_flag"] == 0)]
    return open_days.groupby("store")["date"].max()


def closing_down_mask(df: pd.DataFrame, closing: pd.Series, days: int = CLOSING_DOWN_DAYS) -> pd.Series:
    """True on a closing store's last `days` days up to and including its Closing date."""
    last = pd.to_datetime(df["store"].map(closing))
    return (df["date"] <= last) & (df["date"] > last - pd.Timedelta(days=days))


# ── rules ─────────────────────────────────────────────────────────────────────

def flag_lt_tx(df: pd.DataFrame) -> pd.Series:
    return (df["visits_raw"] > 0) & (df["visits_raw"] < df["transactions"])


def flag_zero_with_tx(df: pd.DataFrame) -> pd.Series:
    return (df["visits_raw"] == 0) & (df["transactions"] > 0)


def flag_flatline(df: pd.DataFrame, min_run: int = FLATLINE_MIN_RUN) -> pd.Series:
    v, store, date = df["visits_raw"], df["store"], df["date"]
    repeat = (v > 0) & v.eq(v.groupby(store).shift()) & date.diff().dt.days.eq(1) & store.eq(store.shift())
    run_id = (~repeat).cumsum()
    return v.notna() & run_id.map(run_id.value_counts()).ge(min_run)


def flag_inout_div(df: pd.DataFrame, max_gap: float = INOUT_MAX_GAP,
                   exempt: frozenset[str] = frozenset(INOUT_EXEMPT)) -> pd.Series:
    vin, vout = df["visits_raw"], df["visits_out_raw"]
    gap = (vin - vout).abs() / vin.where(vin > 0)
    dead_in = (vin == 0) & (vout > 0)  # gap undefined, but the ingoing sensor is clearly not counting
    return (gap.gt(max_gap) | dead_in) & ~df["store"].isin(exempt)


def assess_level(df: pd.DataFrame, candidate: pd.Series, fault: pd.Series) -> pd.Series:
    """Family 3 and no-sales, strictly past-only.

    For each candidate row (has traffic, not closed or refurb) compare visits to
    the median of the previous LEVEL_WINDOW clean same-weekday days, and its
    conversion to the median of the previous CONV_WINDOW clean days. Only days
    that end up 'ok' enter either history, so an outage cannot drag the
    reference down. Returns per row: '', no_sales, fault, ok, low_demand, low_level.
    """
    vin = df["visits_raw"].to_numpy(float)
    tx = df["transactions"].to_numpy(float)
    wd = df["date"].dt.weekday.to_numpy()
    cand, flt = candidate.to_numpy(bool), fault.to_numpy(bool)
    out = np.full(len(df), "", dtype=object)
    lo, hi = CONV_BAND

    for idx in df.groupby("store", sort=False).indices.values():
        hist: dict[int, list[float]] = {d: [] for d in range(7)}
        convs: list[float] = []
        for i in idx:  # rows are sorted by store, date
            if not cand[i]:
                continue
            h = hist[wd[i]]
            med = np.median(h[-LEVEL_WINDOW:]) if len(h) >= LEVEL_MIN_OBS else np.nan
            low = not np.isnan(med) and vin[i] < LEVEL_RATIO * med
            # Absolute floor (2026-10-23): a handful of visits is staff, not demand. Needed
            # because early 2023 and Sunday-light stores have no reference level yet
            staff = vin[i] <= MIN_VISITS
            no_tx = np.isnan(tx[i]) or tx[i] == 0
            # Without a reference level, only a recorded zero says the store did not trade
            if no_tx and (low or staff or (np.isnan(med) and tx[i] == 0)):
                out[i] = "no_sales"
            elif flt[i]:
                out[i] = "fault"
            elif staff:
                out[i] = "low_level"
            elif not low:
                out[i] = "ok"
            else:
                ref = np.median(convs[-CONV_WINDOW:]) if len(convs) >= CONV_MIN_OBS else np.nan
                conv = tx[i] / vin[i] if vin[i] > 0 else np.inf
                out[i] = "low_demand" if not np.isnan(ref) and lo * ref <= conv <= hi * ref else "low_level"
            if out[i] == "ok":
                h.append(vin[i])
                if vin[i] > 0 and tx[i] > 0:
                    convs.append(tx[i] / vin[i])
    return pd.Series(out, index=df.index)


def flag_runs(df: pd.DataFrame, flag: pd.Series, min_run: int = LOW_RUN_MIN) -> pd.Series:
    """True where `flag` is part of a run of >= min_run consecutive calendar days in a store."""
    f = df.loc[flag, ["store", "date"]]
    if f.empty:
        return pd.Series(False, index=df.index)
    new = f["store"].ne(f["store"].shift()) | f["date"].diff().dt.days.ne(1)
    run_id = new.cumsum()
    long = run_id.map(run_id.value_counts()).ge(min_run)
    return pd.Series(False, index=df.index).mask(flag, long.reindex(df.index, fill_value=False)).astype(bool)


def flag_closes_sundays(df: pd.DataFrame) -> pd.Series:
    """Per row, 1 if by that day the store had traded on < SUNDAY_MAX_OPEN_SHARE of its recent Sundays.

    Looks at the SUNDAY_WINDOW_WEEKS up to the row's own date, so it follows a store that changes its habit (several
    ES stores stopped Sunday opening after 2023) and never sees later days (C5, 2026-12-16). Sundays the store could
    not trade for a known reason (closed, refurb, holiday) are left out.
    """
    known_shut = df["state_reason"].isin(["store_closed", "pre_opening", "refurb", "holiday_closed"])
    sunday = (df["date"].dt.weekday == 6) & ~known_shut

    def recent(flag: pd.Series) -> pd.Series:   # the spine has one row per day, so a window of rows is one of days
        days = flag.astype(float).groupby(df["store"]).rolling(7 * SUNDAY_WINDOW_WEEKS, min_periods=1)
        return days.sum().droplevel(0)

    n, opened = recent(sunday), recent(sunday & df["visits_raw"].notna())
    return ((n >= SUNDAY_MIN_OBS) & (opened / n < SUNDAY_MAX_OPEN_SHARE)).astype("int8")


# ── state ─────────────────────────────────────────────────────────────────────

def build_operational_clean(traffic: pd.DataFrame, events: pd.DataFrame, holidays: pd.DataFrame, stores: list[str],
                            opening: pd.Series | None = None, disruptions: pd.DataFrame | None = None) -> pd.DataFrame:
    """`opening`: store -> master Opening date. Days before it are pre_opening.
    `disruptions`: load_disruptions() rows; their days are labelled `disruption`."""
    df = build_spine(traffic, events, stores)
    has_row = df["visits_raw"].notna()
    opening_date = (pd.to_datetime(df["store"].map(opening)) if opening is not None
                    else pd.Series(pd.NaT, index=df.index))
    pre_opening = df["date"] < opening_date
    start = pd.to_datetime(df["store"].map({s: d for s, (d, _) in HISTORY_START.items()}))
    before_start = df["date"] < start
    country = df["entity"].str[:2].str.lower()
    holiday = pd.MultiIndex.from_arrays([country, df["date"]]).isin(holidays.set_index(["country", "date"]).index)
    excluded = df["store"].isin(EXCLUDED_STORES)
    disrupted = disruption_mask(df, disruptions) if disruptions is not None and len(disruptions) else \
        pd.Series(False, index=df.index)
    closing = closing_down_mask(df, closing_days(events))

    df["qflag_lt_tx"] = flag_lt_tx(df)
    df["qflag_zero_with_tx"] = flag_zero_with_tx(df)
    df["qflag_flatline"] = flag_flatline(df)
    df["qflag_inout_div"] = flag_inout_div(df)

    # Set-up days and stranded early data must not enter the level history either
    candidate = has_row & ~df["store_closed_flag"] & ~df["refurbishment_flag"] & ~pre_opening & ~before_start
    # A disrupted or closing-down day must not become the reference level later days are judged against
    sensor = df[["qflag_lt_tx", "qflag_zero_with_tx", "qflag_flatline", "qflag_inout_div"]].any(axis=1)
    fault = excluded | disrupted | closing | sensor
    level = assess_level(df, candidate, fault)
    low = level.eq("low_level")
    df["qflag_low_run"] = flag_runs(df, low)
    df["qflag_low_level"] = low & ~df["qflag_low_run"]

    rules = [  # (condition, state, reason): first match wins
        (df["store_closed_flag"], "closed", "store_closed"),
        (pre_opening, "closed", "pre_opening"),
        (before_start & has_row, "traded", "before_history_start"),
        (before_start, "unobserved", "before_history_start"),
        (df["refurbishment_flag"] & has_row, "traded", "refurb"),
        (df["refurbishment_flag"], "closed", "refurb"),
        (~has_row & holiday, "closed", "holiday_closed"),
        (~has_row, "unobserved", "missing"),
        (level.eq("no_sales") & holiday, "closed", "holiday_closed"),
        (level.eq("no_sales"), "closed", "no_sales"),
        (excluded, "traded", "excluded_store"),
        (closing, "traded", "closing_down"),     # after no_sales: a day the store did not open stays closed
        (disrupted, "traded", "disruption"),   # after no_sales: a store that did not open stays closed
        (df["qflag_zero_with_tx"], "traded", "zero_with_tx"),
        (df["qflag_lt_tx"], "traded", "lt_tx"),
        (df["qflag_flatline"], "traded", "flatline"),
        (df["qflag_inout_div"], "traded", "inout_div"),
        (df["qflag_low_run"], "traded", "low_run"),
        (df["qflag_low_level"], "traded", "low_level"),
        (level.eq("low_demand"), "traded", "low_demand"),
    ]
    conds = [c.to_numpy(bool) for c, _, _ in rules]
    df["state"] = np.select(conds, [s for _, s, _ in rules], default="traded")
    df["state_reason"] = np.select(conds, [r for _, _, r in rules], default="ok")
    df["is_target"] = df["state_reason"].isin(TARGET_REASONS).astype("int8")
    df["visits"] = df["visits_raw"].where(df["is_target"] == 1)
    df["closes_sundays"] = flag_closes_sundays(df)
    df[QFLAGS] = df[QFLAGS].astype("int8")
    return df[OUTPUT_COLS]


# ── reporting ─────────────────────────────────────────────────────────────────

def summarise(df: pd.DataFrame) -> None:
    observed = df["visits_raw"].notna()
    print(f"Rows: {len(df):,} | stores: {df['store'].nunique()} | "
          f"{df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Rows with traffic: {int(observed.sum()):,} | target: {int(df['is_target'].sum()):,} "
          f"| non-target share of rows with traffic: {1 - df.loc[observed, 'is_target'].mean():.2%}\n")
    by = df.groupby(["state", "state_reason"]).agg(rows=("store", "size"), with_traffic=("visits_raw", "count"))
    by["share_of_traffic_rows"] = (by["with_traffic"] / observed.sum()).map("{:.2%}".format)
    print(by.to_string(), "\n")
    per_store = 1 - df[observed].groupby("store")["is_target"].mean()
    print("Highest non-target share per store:")
    print(per_store.sort_values(ascending=False).head(10).map("{:.1%}".format).to_string(), "\n")
    today = df[df["date"] == df["date"].max()]
    sunday_stores = sorted(today.loc[today["closes_sundays"] == 1, "store"])
    print(f"closes_sundays = 1 on the last day: {len(sunday_stores)} stores: {', '.join(sunday_stores)}\n")
    miss = df[df["state_reason"] == "missing"]
    print("Unobserved (missing) rows by entity and weekday, stores that close on Sundays split out:")
    print(pd.crosstab([miss["entity"], miss["closes_sundays"]], miss["date"].dt.day_name()).to_string())


def main() -> None:
    stores = load_panel_stores()
    traffic = load_operational()
    calendar = pd.read_excel(calendar_path(), sheet_name="Daily Calendar")
    opening = load_store_master().set_index("Store")["Opening date"]
    disruptions = load_disruptions()
    df = build_operational_clean(traffic, load_events(), holiday_dates(calendar), stores, opening, disruptions)
    summarise(df)
    n = int((df["state_reason"] == "disruption").sum())
    print(f"Disruptions: {len(disruptions)} events marked Y, {n:,} store-days labelled")
    c = df[df["state_reason"] == "closing_down"]
    print(f"Closing down: {c['store'].nunique()} stores, {len(c)} store-days labelled")

    out = feature_path(FEATURE)
    df.to_parquet(out, index=False)
    sources = [operational_path(), panel_path(), store_events_path(), calendar_path(), store_master_path(),
               disruptions_path()]
    manifest = append_manifest(FEATURE, df, sources, CADENCE)
    print(f"\nSaved → {out}\nManifest → {manifest}")


if __name__ == "__main__":
    main()
