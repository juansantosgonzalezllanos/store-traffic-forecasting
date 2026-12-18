"""
tests/test_build_disruptions.py

data/sources/build_disruptions.py: the checks on what people fill, the usual level, the measured impact.
"""
import numpy as np
import pandas as pd
import pytest

from data.sources import build_disruptions as bd

STORES = pd.DataFrame({"store": ["GB011054", "GB011055", "GB011056", "DK011020", "ES011001", "IT011006", "SE011013"],
                       "entity": ["GB01", "GB01", "GB01", "DK01", "ES01", "IT01", "SE01"],
                       "city": ["London", "London", "Leeds", "Aarhus", "Madrid", "Milano", "Malmö"],
                       "region": ["Greater London", "Greater London", "Yorkshire and the Humber", None,
                                  "Comunidad de Madrid", "Lombardia", "Skåne län"]})
EVENT_DAY = pd.Timestamp("2025-03-12")


def event(**kw) -> dict:
    return {"event_id": "DIS-0001", "entity": "GB01", "date_from": EVENT_DAY, "date_to": EVENT_DAY,
            "cause": "Transport strike", "description": "", "scope": "Entity", "area": "", "stores": "",
            "status": "Observed", "use_in_model": "", "source": "", "note": "", **kw}


def f1_frame(drop: dict[str, float]) -> pd.DataFrame:
    """Six weeks of 100 visits a day per store; on EVENT_DAY the stores in `drop` get that share fewer."""
    dates = pd.date_range("2025-02-01", EVENT_DAY + pd.Timedelta(days=7))
    rows = [{"store": s, "entity": s[:4], "date": d, "visits_raw": 100.0 * (1 - drop.get(s, 0) * (d == EVENT_DAY)),
             "is_target": 1, "state_reason": "ok"} for s in STORES["store"] for d in dates]
    return pd.DataFrame(rows)


def test_region_events_get_their_stores_from_the_area():
    ev = bd.check_and_fill(pd.DataFrame([event(scope="Region", area="Greater London")]), STORES)
    assert ev.loc[0, "stores"] == "GB011054, GB011055"
    ev = bd.check_and_fill(pd.DataFrame([event(scope="City", area="leeds")]), STORES)   # case and accents ignored
    assert ev.loc[0, "stores"] == "GB011056"


@pytest.mark.parametrize("bad", [{"cause": "Alien landing"}, {"entity": "FR01"}, {"stores": "GB011054"},
                                 {"scope": "Region", "area": "Scotland"}, {"scope": "City", "stores": "DK011020"},
                                 {"date_to": EVENT_DAY - pd.Timedelta(days=1)}, {"use_in_model": "maybe"},
                                 {"adjust": 1.5}, {"adjust": "about ten"}])
def test_wrong_rows_are_refused(bad):
    with pytest.raises(ValueError):
        bd.check_and_fill(pd.DataFrame([event(**bad)]), STORES)


def test_repeated_event_ids_are_refused():
    with pytest.raises(ValueError):
        bd.check_and_fill(pd.DataFrame([event(), event()]), STORES)


def test_usual_level_is_the_previous_clean_same_weekdays_only():
    f1 = f1_frame({"GB011054": 0.5})
    f1.loc[(f1["store"] == "GB011054") & (f1["date"] == EVENT_DAY), ["is_target", "state_reason"]] = [0, "disruption"]
    sd = bd.store_days(f1).set_index(["store", "date"])
    assert sd.loc[("GB011054", EVENT_DAY), "v"] == 50 and sd.loc[("GB011054", EVENT_DAY), "usual"] == 100
    # a week later the disrupted day is not part of the usual level
    assert sd.loc[("GB011054", EVENT_DAY + pd.Timedelta(days=7)), "usual"] == 100


def test_impact_against_the_other_entities_and_against_the_other_stores():
    sd = bd.store_days(f1_frame({"GB011054": 0.3, "GB011055": 0.3, "GB011056": 0.3}))
    whole = bd.check_and_fill(pd.DataFrame([event()]), STORES)
    d = bd.measure(whole, sd, set()).iloc[0]
    assert d["impact"] == pytest.approx(-0.3) and d["visits_lost"] == 90 and d["compared_with"] == "other entities"
    sd = bd.store_days(f1_frame({"GB011054": 0.4, "GB011055": 0.4}))
    london = bd.check_and_fill(pd.DataFrame([event(scope="Region", area="Greater London")]), STORES)
    d = bd.measure(london, sd, set()).iloc[0]
    assert d["impact"] == pytest.approx(-0.4) and d["stores_measured"] == 2
    assert d["compared_with"] == "other stores in the entity"


def test_a_day_without_comparison_is_not_measurable_instead_of_a_crash():
    """D1: only GB has data, so an entity-wide GB event has no other entity to compare with."""
    f1 = f1_frame({"GB011054": 0.3})
    sd = bd.store_days(f1[f1["entity"] == "GB01"])
    d = bd.measure(bd.check_and_fill(pd.DataFrame([event()]), STORES), sd, set()).iloc[0]
    assert d["compared_with"] == "none that day: not measurable" and np.isnan(d["impact"]) and d["stores_measured"] == 3


def test_suggestion_never_changes_the_decision():
    sd = bd.store_days(f1_frame({"GB011054": 0.5, "GB011055": 0.5, "GB011056": 0.5}))
    ev = bd.check_and_fill(pd.DataFrame([event(), event(event_id="DIS-0002", entity="DK01", use_in_model="Y")]),
                           STORES)
    out = bd.summarise(ev, bd.measure(ev, sd, set()), tail=-0.2).set_index("event_id")
    assert out.loc["DIS-0001", ["suggested", "use_in_model"]].tolist() == ["Y", ""]
    assert out.loc["DIS-0002", ["suggested", "use_in_model"]].tolist() == ["", "Y"]
    assert np.isclose(out.loc["DIS-0001", "impact_avg"], -0.5)


def past_and_announced() -> pd.DataFrame:
    """Observed IT general strikes (3 national, -10/-20/-30%), one later than the announced events, plus two GB
    general strikes and the announced events of step 7e."""
    d = pd.Timestamp
    obs = [("DIS-0001", "IT01", d("2024-01-05"), -0.10), ("DIS-0002", "IT01", d("2024-06-05"), -0.20),
           ("DIS-0003", "IT01", d("2025-01-05"), -0.30), ("DIS-0004", "IT01", d("2027-01-05"), +0.50),
           ("DIS-0005", "GB01", d("2024-03-05"), -0.40), ("DIS-0006", "GB01", d("2024-04-05"), -0.40)]
    rows = [{"event_id": i, "entity": e, "date_from": day, "date_to": day, "cause": "General strike",
             "scope": "Entity", "status": "Observed", "impact_avg": imp} for i, e, day, imp in obs]
    ann = [("DIS-0101", "IT01", "General strike", "Entity"), ("DIS-0102", "SE01", "General strike", "Entity"),
           ("DIS-0103", "GB01", "Transport strike", "Region"), ("DIS-0104", "IT01", "General strike", "City")]
    rows += [{"event_id": i, "entity": e, "date_from": d("2026-12-04"), "date_to": d("2026-12-04"), "cause": c,
              "scope": s, "status": "Announced", "impact_avg": np.nan} for i, e, c, s in ann]
    return pd.DataFrame(rows)


def test_announced_events_get_the_median_of_earlier_comparable_events():
    out = bd.suggest_adjust(past_and_announced()).set_index("event_id")
    assert out.loc["DIS-0101", "suggested_adjust"] == pytest.approx(-0.20)   # IT, earlier only (not the +50% of 2027)
    assert "IT01 general strike, national: 3 past events" in out.loc["DIS-0101", "suggested_from"]
    assert out.loc["DIS-0102", "suggested_adjust"] == pytest.approx(-0.30)   # no SE history: any entity (5 events)
    assert "any entity" in out.loc["DIS-0102", "suggested_from"]
    assert out.loc["DIS-0103", "suggested_adjust"] == 0                       # transport strikes: never suggested
    assert out.loc["DIS-0104", "suggested_adjust"] == 0                       # local: no local general strikes
    assert np.isnan(out.loc["DIS-0001", "suggested_adjust"])                   # observed events get no suggestion


def test_announced_events_already_in_the_data_are_flagged():
    ev = past_and_announced()
    assert bd.announced_in_data(ev, pd.Timestamp("2026-12-04")) == ["DIS-0101", "DIS-0102", "DIS-0103", "DIS-0104"]
    assert bd.announced_in_data(ev, pd.Timestamp("2026-12-03")) == []
