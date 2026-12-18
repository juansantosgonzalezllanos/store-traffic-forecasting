"""
tests/test_f1_operational_clean.py

data/feature_engineering/f1_operational_clean.py: raw values never modified, the three rule families and the
staff floor, closures and refurbishments from store events, disruptions, history starts, excluded stores, the
closes_sundays flag and holidays.
"""
import numpy as np
import pandas as pd
import pytest

import f1_operational_clean as f1
from conftest import make_traffic

STORE = "GB011054"


def build(traffic, events, holidays, stores=(STORE,)):
    return f1.build_operational_clean(traffic, events, holidays, list(stores)).set_index("date")


def day(traffic, i):
    return traffic["date"].iloc[i]


def test_clean_store_is_all_target(traffic, no_events, no_holidays):
    out = build(traffic, no_events, no_holidays)
    assert (out["state_reason"] == "ok").all()
    assert out["visits"].equals(out["visits_raw"])


def test_raw_values_never_modified(traffic, no_events, no_holidays):
    traffic.loc[10, "visits_raw"] = 5  # will be nulled by a rule
    out = build(traffic, no_events, no_holidays)
    assert out["visits_raw"].tolist() == traffic["visits_raw"].tolist()
    assert pd.isna(out.loc[day(traffic, 10), "visits"])


def test_family1_impossibility(traffic, no_events, no_holidays):
    traffic.loc[50, ["visits_raw", "visits_out_raw"]] = 200  # fewer visits than 300 transactions
    traffic.loc[51, ["visits_raw", "visits_out_raw"]] = [0, 0]
    out = build(traffic, no_events, no_holidays)
    assert out.loc[day(traffic, 50), "state_reason"] == "lt_tx"
    assert out.loc[day(traffic, 51), "state_reason"] == "zero_with_tx"
    assert out.loc[day(traffic, 50), "is_target"] == 0


def test_flatline_needs_three_identical_days():
    t = make_traffic()
    t.loc[20:21, ["visits_raw", "visits_out_raw"]] = 777.0  # 2 days: not a flatline
    t.loc[40:42, ["visits_raw", "visits_out_raw"]] = 888.0  # 3 days: flatline
    flat = f1.flag_flatline(t)
    assert not flat.iloc[20:22].any()
    assert flat.iloc[40:43].all()
    assert flat.sum() == 3


def test_family2_uses_ingoing_denominator_and_exemption(traffic, no_events, no_holidays):
    traffic.loc[30, ["visits_raw", "visits_out_raw"]] = [1000, 1110]  # 11% of ingoing
    traffic.loc[31, ["visits_raw", "visits_out_raw"]] = [1000, 1090]  # 9%
    dk = make_traffic("DK011003")
    dk.loc[30, "visits_out_raw"] = 1500
    out = f1.build_operational_clean(pd.concat([traffic, dk]), no_events, no_holidays, [STORE, "DK011003"])
    gb, dko = out[out.store == STORE].set_index("date"), out[out.store == "DK011003"].set_index("date")
    assert gb.loc[day(traffic, 30), "state_reason"] == "inout_div"
    assert gb.loc[day(traffic, 31), "state_reason"] == "ok"
    assert dko.loc[day(dk, 30), "state_reason"] == "ok"


def test_family3_outage_vs_real_low_demand(traffic, no_events, no_holidays):
    traffic.loc[60, ["visits_raw", "visits_out_raw", "transactions"]] = [100, 100, 90]  # conversion 0.90: sensor fault
    traffic.loc[61, ["visits_raw", "visits_out_raw", "transactions"]] = [100, 100, 30]  # conversion 0.30: real low day
    out = build(traffic, no_events, no_holidays)
    assert out.loc[day(traffic, 60), "state_reason"] == "low_level"
    assert out.loc[day(traffic, 61), "state_reason"] == "low_demand"
    assert out.loc[day(traffic, 61), "is_target"] == 1


def test_staff_floor_needs_no_reference_level(no_events, no_holidays):
    # Day 2 has no same-weekday history, so only the absolute floor can catch it
    t = make_traffic()
    t.loc[2, ["visits_raw", "visits_out_raw", "transactions"]] = [3, 3, float("nan")]
    t.loc[3, ["visits_raw", "visits_out_raw", "transactions"]] = [4, 4, 3]  # a few visits and a sale: still staff
    t.loc[4, ["visits_raw", "visits_out_raw", "transactions"]] = [21, 21, 10]  # just above the floor: kept
    out = build(t, no_events, no_holidays)
    assert out.loc[day(t, 2), "state_reason"] == "no_sales"
    assert out.loc[day(t, 3), "state_reason"] == "low_level"
    assert out.loc[day(t, 2), "is_target"] == 0 and out.loc[day(t, 3), "is_target"] == 0
    assert out.loc[day(t, 4), "is_target"] == 1


def test_family3_consecutive_outages_are_a_run(traffic, no_events, no_holidays):
    traffic.loc[60:62, ["visits_raw", "visits_out_raw", "transactions"]] = [[100, 100, 90], [110, 110, 90],
                                                                            [120, 120, 90]]
    out = build(traffic, no_events, no_holidays)
    assert (out["state_reason"].iloc[60:63] == "low_run").all()


def test_no_sales_and_holiday_closure(traffic, no_events):
    traffic.loc[70, ["visits_raw", "visits_out_raw", "transactions"]] = [8, 8, 0]
    traffic.loc[71, ["visits_raw", "visits_out_raw", "transactions"]] = [8, 8, 0]
    traffic = traffic.drop(index=[72, 73])  # no rows
    holidays = pd.DataFrame({"country": "gb", "date": [day(make_traffic(), 71), day(make_traffic(), 72)]})
    out = build(traffic, no_events, holidays)
    full = make_traffic()
    assert out.loc[day(full, 70), ["state", "state_reason"]].tolist() == ["closed", "no_sales"]
    assert out.loc[day(full, 71), ["state", "state_reason"]].tolist() == ["closed", "holiday_closed"]
    assert out.loc[day(full, 72), ["state", "state_reason"]].tolist() == ["closed", "holiday_closed"]
    assert out.loc[day(full, 73), ["state", "state_reason"]].tolist() == ["unobserved", "missing"]


def test_store_events_closed_and_refurb(traffic, no_holidays):
    events = pd.DataFrame({"store": STORE, "date": traffic["date"],
                           "store_closed_flag": (traffic.index >= 80).astype(int),
                           "refurbishment_flag": traffic.index.isin([40, 41]).astype(int)})
    traffic = traffic[traffic.index != 83]  # last traffic day 82: closed rows after it are dropped
    out = build(traffic, events, no_holidays)
    assert (out["state_reason"].iloc[80:] == "store_closed").all()
    assert out.index.max() == day(make_traffic(), 82)
    assert out.loc[day(make_traffic(), 40), ["state", "state_reason", "is_target"]].tolist() == ["traded", "refurb", 0]


def test_a_closed_store_stays_closed_after_store_events_end(no_holidays):
    # StoreEvents ends on the master's print date (day 59); traffic runs to day 83. Store A closed on day 40 and stopped
    # trading; store B is open and trades on. A must get no rows after its last traffic day, B keeps all of them
    a, b = make_traffic("GB011054"), make_traffic("GB011055")
    a = a[a.index <= 40]
    events = pd.concat([pd.DataFrame({"store": s, "date": make_traffic()["date"].iloc[:60],
                                      "store_closed_flag": (np.arange(60) > 40).astype(int) if s == "GB011054" else 0,
                                      "refurbishment_flag": 0}) for s in ("GB011054", "GB011055")])
    out = f1.build_operational_clean(pd.concat([a, b]), events, no_holidays, ["GB011054", "GB011055"])
    assert out.loc[out["store"] == "GB011054", "date"].max() == day(make_traffic(), 40)
    assert len(out[out["store"] == "GB011055"]) == len(b)
    assert (out.groupby("store")["date"].diff().dropna().dt.days == 1).all()


def test_the_last_week_before_closing_is_labelled_closing_down(no_holidays):
    # A closes for good after day 40 (its Closing date); B closed days 20-25 only (temporary): no closing week for B
    a, b = make_traffic("GB011054"), make_traffic("GB011055")
    a = a[a.index <= 40]
    a.loc[38, "transactions"] = 0
    a.loc[38, ["visits_raw", "visits_out_raw"]] = 5   # a day it did not open stays no_sales
    n = len(make_traffic())
    events = pd.concat([pd.DataFrame({"store": "GB011054", "date": make_traffic()["date"],
                                      "store_closed_flag": (np.arange(n) > 40).astype(int), "refurbishment_flag": 0}),
                        pd.DataFrame({"store": "GB011055", "date": make_traffic()["date"],
                                      "store_closed_flag": ((np.arange(n) >= 20) & (np.arange(n) <= 25)).astype(int),
                                      "refurbishment_flag": 0})])
    out = f1.build_operational_clean(pd.concat([a, b]), events, no_holidays, ["GB011054", "GB011055"])
    ga = out[out["store"] == "GB011054"].set_index("date")["state_reason"]
    days = make_traffic()["date"]
    assert (ga.loc[days.iloc[34]:days.iloc[40]].drop(days.iloc[38]) == "closing_down").all()   # days 34-40
    assert ga.loc[days.iloc[38]] == "no_sales" and ga.loc[days.iloc[33]] == "ok"
    assert (out.loc[out["store"] == "GB011055", "state_reason"] != "closing_down").all()
    assert f1.closing_days(events).to_dict() == {"GB011054": days.iloc[40]}


def disruption(entity: str, d: pd.Timestamp, stores: list[str] | None = None) -> pd.DataFrame:
    return pd.DataFrame([{"event_id": "DIS-0001", "entity": entity, "date_from": d, "date_to": d,
                          "stores": stores or []}])


def test_disruption_day_is_labelled_for_the_whole_entity_only(traffic, no_events, no_holidays):
    d = day(traffic, 30)
    other = make_traffic(store="DK011020")
    out = f1.build_operational_clean(pd.concat([traffic, other]), no_events, no_holidays, [STORE, "DK011020"],
                                     disruptions=disruption("GB01", d))
    gb, dk = (out[out["store"] == s].set_index("date") for s in (STORE, "DK011020"))
    assert gb.loc[d, ["state", "state_reason", "is_target"]].tolist() == ["traded", "disruption", 0]
    assert pd.isna(gb.loc[d, "visits"]) and gb.loc[d, "visits_raw"] == traffic["visits_raw"].iloc[30]   # raw kept
    assert (gb.drop(index=d)["state_reason"] == "ok").all()
    assert (dk["state_reason"] == "ok").all()   # another entity, same day: untouched


def test_disruption_with_listed_stores_labels_only_them(traffic, no_events, no_holidays):
    d = day(traffic, 30)
    other = make_traffic(store="GB011055")
    out = f1.build_operational_clean(pd.concat([traffic, other]), no_events, no_holidays, [STORE, "GB011055"],
                                     disruptions=disruption("GB01", d, ["GB011055"]))
    reason = out.set_index(["store", "date"])["state_reason"]
    assert reason[("GB011055", d)] == "disruption" and reason[(STORE, d)] == "ok"


def test_a_store_that_did_not_trade_on_a_disruption_day_stays_closed(traffic, no_events, no_holidays):
    traffic.loc[30, ["visits_raw", "visits_out_raw", "transactions"]] = [5, 5, 0]
    d = day(traffic, 30)
    out = f1.build_operational_clean(traffic, no_events, no_holidays, [STORE],
                                     disruptions=disruption("GB01", d)).set_index("date")
    assert out.loc[d, ["state", "state_reason"]].tolist() == ["closed", "no_sales"]


def test_load_disruptions_reads_only_the_marked_rows(tmp_path):
    rows = pd.DataFrame({"event_id": ["DIS-0001", "DIS-0002", "DIS-0003"], "entity": ["ES01", "IT01", "GB01"],
                         "date_from": pd.to_datetime(["2026-11-11", "2026-11-12", "2026-11-13"]),
                         "date_to": pd.to_datetime(["2026-11-11", "2026-11-12", "2026-11-13"]),
                         "stores": [None, "IT011024, IT011014", None], "use_in_model": ["Y", " y", None]})
    rows.to_excel(tmp_path / "d.xlsx", sheet_name="Events", index=False)
    d = f1.load_disruptions(tmp_path / "d.xlsx")
    assert d["event_id"].tolist() == ["DIS-0001", "DIS-0002"]
    assert d["stores"].tolist() == [[], ["IT011024", "IT011014"]]


def test_pre_opening_days_are_closed(traffic, no_events, no_holidays):
    opening = pd.Series({STORE: day(traffic, 5)})
    out = f1.build_operational_clean(traffic, no_events, no_holidays, [STORE], opening).set_index("date")
    assert (out["state_reason"].iloc[:5] == "pre_opening").all()
    assert (out["state"].iloc[:5] == "closed").all() and out["visits"].iloc[:5].isna().all()
    assert out.loc[day(traffic, 5), "state_reason"] == "ok"


def test_days_before_history_start_are_labelled_not_dropped(traffic, no_events, no_holidays, monkeypatch):
    monkeypatch.setitem(f1.HISTORY_START, STORE, (str(day(traffic, 20).date()), "test"))
    traffic = traffic.drop(index=range(10, 20))   # data, then a gap, then data again
    out = build(traffic, no_events, no_holidays)
    early = out[out.index < day(make_traffic(), 20)]
    assert (early["state_reason"] == "before_history_start").all() and (early["is_target"] == 0).all()
    assert early["visits"].isna().all() and early["visits_raw"].notna().sum() == 10   # raw kept
    assert out.loc[day(make_traffic(), 20), "state_reason"] == "ok"


def test_excluded_store(no_events, no_holidays):
    t = make_traffic("ES011012")
    out = f1.build_operational_clean(t, no_events, no_holidays, ["ES011012"])
    assert (out["state_reason"] == "excluded_store").all()
    assert out["visits"].isna().all()


def test_store_not_in_panel_is_dropped(traffic, no_events, no_holidays):
    other = make_traffic("GB011057")
    out = f1.build_operational_clean(pd.concat([traffic, other]), no_events, no_holidays, [STORE])
    assert set(out["store"]) == {STORE}


def test_closes_sundays(no_events, no_holidays):
    shut = make_traffic("ES011019", days=420)
    shut = shut[shut["date"].dt.weekday != 6]  # never trades on Sundays
    dec = make_traffic("ES011018", days=420)
    sundays = dec.index[dec["date"].dt.weekday == 6]
    dec = dec.drop(index=sundays[4:])  # trades only the first 4 Sundays, then stops
    open_ = make_traffic("ES011020", days=420)
    out = f1.build_operational_clean(pd.concat([shut, dec, open_]), no_events, no_holidays,
                                     ["ES011019", "ES011018", "ES011020"])
    flag = out.groupby("store")["closes_sundays"]
    assert flag.last().to_dict() == {"ES011019": 1, "ES011018": 1, "ES011020": 0}   # ES011018: its 4 are over a year old
    assert flag.first().eq(0).all()                                  # fewer than SUNDAY_MIN_OBS Sundays: too new to say
    assert (out.loc[(out.store == "ES011019") & (out.date.dt.weekday == 6), "state_reason"] == "missing").all()


def test_holiday_dates_skip_observances():
    cal = pd.DataFrame({"Date": pd.to_datetime(["2025-12-25", "2025-03-30", "2025-07-01"]),
                        "first_christmas_day": [1, None, None], "mothers_day_gb": [None, 1, None],
                        "school_summer_holiday_gb": [None, None, 1]})
    gb = f1.holiday_dates(cal).query("country == 'gb'")["date"].tolist()
    assert gb == [pd.Timestamp("2025-12-25")]


def test_new_entity_in_same_country_gets_its_holidays(no_events):
    t = make_traffic("IT021001").drop(index=[72])
    holidays = pd.DataFrame({"country": "it", "date": [day(make_traffic(), 72)]})
    out = f1.build_operational_clean(t, no_events, holidays, ["IT021001"]).set_index("date")
    assert out.loc[day(make_traffic(), 72), "state_reason"] == "holiday_closed"


def test_the_export_is_read_whatever_the_column_case(tmp_path):
    """2026-12-09: the right Power BI workspace exports `visits` / `transactions` in lowercase, the other one
    `Visits` / `Transactions`; both must give the same columns, header found below the title rows."""
    from data.io import _OP_RENAME, find_header, rename_columns
    path = tmp_path / "export.xlsx"
    rows = [["Geography[Ownership]", "100", None, None, None, None], [None] * 6,
            ["Date", "Geography[Store Number]", "Geography[Entity]", "visits", "transactions",
             "Sum of outgoing_visits"],
            ["2026/12/01", "DK011020", "DK01", 900, 300, 905]]
    pd.DataFrame(rows).to_excel(path, sheet_name="Data", header=False, index=False)
    assert find_header(path, "Data", {"Date", "Visits"}) == 2
    df = rename_columns(pd.read_excel(path, sheet_name="Data", header=2), _OP_RENAME)
    assert list(df.columns) == ["date", "store", "entity", "visits_raw", "transactions", "visits_out_raw"]


def test_the_dax_query_export_is_read_like_the_power_bi_one(tmp_path, monkeypatch):
    """2026-12-16: exported from a DAX query the sheet is Sheet3, the header is the first row and the measures come in
    brackets ([visits]); the loader finds the sheet by its columns and gives the same table."""
    import data.io as io
    values = [["2026/12/01", "DK011020", "DK01", 900, 300, 905], ["2026/12/01", "NO011002", "NO01", 500, 100, 505]]
    geo = ["Geography[Store Number]", "Geography[Entity]"]
    layouts = {"power_bi": ("Data", [["title"] + [None] * 5, [None] * 6,
                                     ["Date", *geo, "Visits", "Transactions", "Sum of outgoing_visits"]]),
               "dax": ("Sheet3", [["[Date]", *geo, "[visits]", "[transactions]", "[Sum of outgoing_visits]"]])}
    tables = {}
    for name, (sheet, top) in layouts.items():
        path = tmp_path / f"{name}.xlsx"
        with pd.ExcelWriter(path) as xw:
            pd.DataFrame([["notes"]]).to_excel(xw, sheet_name="About", header=False, index=False)
            pd.DataFrame(top + values).to_excel(xw, sheet_name=sheet, header=False, index=False)
        monkeypatch.setattr(io, "operational_path", lambda p=path: p)
        tables[name] = io.load_operational()
    pd.testing.assert_frame_equal(tables["dax"], tables["power_bi"])
    assert tables["dax"]["visits_raw"].tolist() == [900] and tables["dax"]["store"].tolist() == ["DK011020"]


def test_an_export_without_the_columns_stops_and_names_its_sheets(tmp_path):
    from data.io import find_sheet
    path = tmp_path / "wrong.xlsx"
    pd.DataFrame([["a", "b"]]).to_excel(path, sheet_name="Other", header=False, index=False)
    with pytest.raises(ValueError, match="Other"):
        find_sheet(path, {"Date", "Visits"})
