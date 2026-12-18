"""
tests/test_adjustments.py

modelling/adjustments.py and its Excel columns: announced disruptions adjust the forecast after the model, on the
event's stores and forecast days only, the stronger event on overlaps, the model's forecast untouched.
"""
import pandas as pd
import pytest

from modelling.adjustments import load_events, store_day_adjustments
from modelling.forecast_report import daily_values, level_tables

DATA_END = pd.Timestamp("2026-11-24")


def store_day() -> pd.DataFrame:
    days = pd.date_range(DATA_END + pd.Timedelta(days=1), "2026-12-31")
    return pd.concat([pd.DataFrame({"store": s, "entity": s[:4], "date": days, "yhat": 100.0, "band": "near"})
                      for s in ("IT011006", "IT011007", "GB011054", "GB011055")], ignore_index=True)


def events(*rows) -> pd.DataFrame:
    base = {"event_id": "DIS-0001", "entity": "IT01", "date_from": pd.Timestamp("2026-12-03"),
            "date_to": pd.Timestamp("2026-12-04"), "cause": "General strike", "stores": None, "adjust": -0.10}
    return pd.DataFrame([base | r for r in rows])


def test_entity_event_hits_every_store_of_the_entity_on_its_days_only():
    sd = store_day()
    adj = store_day_adjustments(events({}), sd)
    assert set(adj["store"]) == {"IT011006", "IT011007"}
    assert set(adj["date"]) == {pd.Timestamp("2026-12-03"), pd.Timestamp("2026-12-04")}
    assert (adj["adjustment"] == -10).all() and (adj["adjustment_type"] == "General strike (DIS-0001)").all()
    assert (sd["yhat"] == 100).all()                                  # the model's forecast is not changed


def test_listed_stores_only_and_days_before_the_forecast_ignored():
    ev = events({"entity": "GB01", "stores": "GB011055", "cause": "Flooding",
                 "date_from": pd.Timestamp("2026-11-20"), "date_to": pd.Timestamp("2026-11-26")})
    adj = store_day_adjustments(ev, store_day())
    assert set(adj["store"]) == {"GB011055"}
    assert adj["date"].min() == DATA_END + pd.Timedelta(days=1) and len(adj) == 2


def test_overlapping_events_take_the_stronger_one_not_both():
    ev = events({}, {"event_id": "DIS-0002", "date_from": pd.Timestamp("2026-12-04"),
                     "date_to": pd.Timestamp("2026-12-04"), "adjust": -0.25})
    adj = store_day_adjustments(ev, store_day()).set_index(["store", "date"])
    assert adj.loc[("IT011006", pd.Timestamp("2026-12-04")), "adjustment"] == -25
    assert adj.loc[("IT011006", pd.Timestamp("2026-12-03")), "adjustment"] == -10
    assert len(adj) == 4


@pytest.mark.parametrize("bad", [{"adjust": -12}, {"scope": "Region", "stores": None}])
def test_wrong_adjust_rows_are_refused(tmp_path, bad):
    row = {"event_id": "DIS-0001", "entity": "GB01", "date_from": "2026-12-17", "date_to": "2026-12-18",
           "cause": "Transport strike", "scope": "Entity", "stores": None, "status": "Announced", "adjust": -0.05}
    path = tmp_path / "disruptions.xlsx"
    pd.DataFrame([row | bad]).to_excel(path, sheet_name="Events", index=False)
    with pytest.raises(ValueError):
        load_events(path)


def test_excel_keeps_the_model_visits_next_to_the_adjusted_ones():
    sd = store_day()
    hist = pd.DataFrame({"store": "IT011006", "entity": "IT01", "date": pd.date_range("2025-11-01", DATA_END),
                         "visits_raw": 90.0, "visits": 90.0, "is_target": 1})
    adj = store_day_adjustments(events({}), sd)
    v = daily_values(sd, hist, DATA_END, adj)
    start, end = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31")
    tabs = {lv: level_tables(v, lv, start, end) for lv in ("Total", "Entity", "Store")}
    d = tabs["Entity"]["Entity Daily"].set_index(["entity", "date"])
    it = d.loc[("IT01", pd.Timestamp("2026-12-03"))]
    assert (it["visits"], it["adjusted_visits"], it["adjustment"]) == (200, 180, -20)
    assert it["adjustment_type"] == "General strike (DIS-0001)"
    assert d.loc[("GB01", pd.Timestamp("2026-12-03")), "adjustment_type"] == ""
    m = tabs["Total"]["Total Monthly"].set_index("month").loc["2026-12"]
    assert m["adjustment"] == -40 and m["visits"] + m["adjustment"] == m["adjusted_visits"]
    for view in ("Monthly", "Daily"):                                  # levels still add up, both columns
        for col in ("visits", "adjusted_visits"):
            assert tabs["Total"][f"Total {view}"][col].sum() == tabs["Store"][f"Store {view}"][col].sum()
    dec3 = tabs["Total"]["Total Daily"].set_index("date").loc[pd.Timestamp("2026-12-03")]
    assert dec3["change"] == pytest.approx(380 / 90 - 1)               # change is read on adjusted_visits
