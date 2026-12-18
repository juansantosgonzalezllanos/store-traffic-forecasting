"""
tests/test_forecast_report.py

The business Excel: actual to the data end then forecast, last year by weekday or calendar date, like-for-like
only on store-days clean in both years, levels that add up, partial periods named.
"""
import numpy as np
import pandas as pd
import pytest
import yaml

from modelling.forecast_report import (build_report, daily_values, level_days, level_tables, lfl_pairs,
                                       period_end)

DATA_END = pd.Timestamp("2027-01-10")


def history_and_forecast():
    """Two stores (one per entity), actuals 2025-01-01 .. DATA_END, forecast to 2028-03-15. Every actual day 100
    visits, every forecast day 110."""
    days = pd.date_range("2025-01-01", DATA_END)
    hist = pd.concat([pd.DataFrame({"store": s, "entity": s[:4], "date": days, "visits_raw": 100.0, "visits": 100.0,
                                    "is_target": 1}) for s in ("ES011001", "DK011020")], ignore_index=True)
    fut = pd.date_range(DATA_END + pd.Timedelta(days=1), "2028-03-15")
    sd = pd.concat([pd.DataFrame({"store": s, "entity": s[:4], "date": fut, "yhat": 110.0, "band": "mid"})
                    for s in ("ES011001", "DK011020")], ignore_index=True)
    return hist, sd


def test_actual_up_to_the_data_end_then_forecast():
    hist, sd = history_and_forecast()
    v = daily_values(sd, hist, DATA_END)
    assert (v.loc[v["date"] <= DATA_END, "source"] == "actual").all()
    assert (v.loc[v["date"] > DATA_END, "value"] == 110).all()
    assert len(v) == len(hist) + len(sd)


def test_lfl_needs_a_clean_day_in_both_years():
    hist, sd = history_and_forecast()
    for d in ("2026-03-02", "2026-06-10"):                       # two days that are not clean
        hist.loc[(hist["store"] == "ES011001") & (hist["date"] == d), ["is_target", "visits"]] = [0, np.nan]
    p = lfl_pairs(daily_values(sd, hist, DATA_END)).set_index(["store", "date"])
    assert ("ES011001", pd.Timestamp("2026-06-10")) not in p.index                  # this year's day not clean
    assert ("ES011001", pd.Timestamp("2026-06-11")) in p.index
    assert ("ES011001", pd.Timestamp("2027-03-01")) not in p.index                  # last year's day (03-02) not clean
    assert p.loc[("ES011001", pd.Timestamp("2027-03-02")), "lfl"] == 110            # forecast vs a clean actual
    assert ("ES011001", pd.Timestamp("2028-02-01")) not in p.index                  # last year is a forecast: no LfL


def test_levels_add_up_and_last_year_by_calendar_and_weekday():
    hist, sd = history_and_forecast()
    v = daily_values(sd, hist, DATA_END)
    start, end = pd.Timestamp("2027-01-01"), pd.Timestamp("2028-03-15")
    tabs = {lv: level_tables(v, lv, start, end) for lv in ("Total", "Entity", "Store")}
    for view in ("Monthly", "Weekly", "Daily"):
        assert tabs["Total"][f"Total {view}"]["visits"].sum() == tabs["Entity"][f"Entity {view}"]["visits"].sum() \
            == tabs["Store"][f"Store {view}"]["visits"].sum()
    m = tabs["Total"]["Total Monthly"].set_index("month")
    assert m.loc["2027-02", "last_year"] == 2 * 100 * 28        # calendar: February 2026, actual
    assert m.loc["2028-02", "last_year"] == 2 * 110 * 28        # February 2027 (28 days) for the 29 of 2028
    assert m.loc["2028-02", "visits"] == 2 * 110 * 29
    assert m.loc["2027-01", "source"] == "actual + forecast" and m.loc["2027-01", "horizon"] == "mid"
    d = tabs["Total"]["Total Daily"].set_index("date")
    assert d.loc[pd.Timestamp("2027-06-01"), "last_year"] == 200   # 364 days back: 2026-06-02, actual
    assert d.loc[pd.Timestamp("2027-06-01"), "lfl"] == pytest.approx(0.10)


def test_summary_names_partial_periods():
    hist, sd = history_and_forecast()
    v = daily_values(sd, hist, DATA_END)
    s = level_tables(v, "Total", pd.Timestamp("2027-01-01"), pd.Timestamp("2028-03-15"))["Total Summary"]
    fy = s[s["level"] == "full year"].set_index("year")
    assert fy.loc["2027", "note"] == "" and fy.loc["2028", "note"] == "to 15 Mar 2028"
    assert set(s.loc[s["year"] == "2027", "period"]) == {"2027 FY", "2027 P1", "2027 P2", "2027 P3", "2027 Q1",
                                                          "2027 Q2", "2027 Q3", "2027 Q4"}
    assert fy.loc["2027", "actual_share"] == pytest.approx(1000 / (1000 + 355 * 110))   # 1-10 Jan actual
    assert period_end("2027 P2") == pd.Timestamp("2027-08-31") and period_end("2028 Q1") == pd.Timestamp("2028-03-31")


def test_store_level_keeps_closed_stores_last_year_out_of_its_own_rows():
    hist, sd = history_and_forecast()
    sd = sd[sd["store"] != "DK011020"]                     # DK011020 closed at the data end
    v = daily_values(sd, hist, DATA_END)
    ld = level_days(v, "Store")
    assert ld.loc[ld["store"] == "DK011020", "date"].max() == DATA_END
    ent = level_tables(v, "Entity", pd.Timestamp("2027-01-01"), pd.Timestamp("2028-03-15"))["Entity Monthly"]
    dk = ent[(ent["entity"] == "DK01") & (ent["month"] == "2027-01")].iloc[0]
    assert dk["visits"] == 10 * 100 and dk["last_year"] == 31 * 100   # the entity's change counts the closure


def test_excluded_stores_are_out_of_the_actuals_too():
    """C6: a store excluded from the forecast is out of both years, so change compares the same stores."""
    hist, sd = history_and_forecast()
    sd = sd[sd["store"] != "DK011020"]                     # DK011020 excluded: traffic, no forecast
    v = daily_values(sd, hist, DATA_END, excluded=["DK011020"])
    assert "DK011020" not in set(v["store"])
    tot = level_tables(v, "Total", pd.Timestamp("2027-01-01"), pd.Timestamp("2028-03-15"))["Total Monthly"]
    feb = tot[tot["month"] == "2027-02"].iloc[0]
    assert feb["last_year"] == 28 * 100 and feb["change"] == pytest.approx(0.10)   # ES011001 alone, 110 vs 100


def test_an_empty_table_writes(tmp_path):
    """D5: a tab with no rows used to stop the Excel on int(nan)."""
    from modelling.forecast_report import write_excel
    write_excel({"About": pd.DataFrame({"item": ["Run"], "value": ["x"]}), "Empty": pd.DataFrame({"visits": []})},
                tmp_path / "t.xlsx")
    assert (tmp_path / "t.xlsx").exists()


def test_the_workbook_has_every_tab(tmp_path):
    hist, sd = history_and_forecast()
    meta = {"run_id": "test", "model": "production", "forecast_date": str(DATA_END.date()),
            "data_end": str(DATA_END.date()), "first_day": "2027-01-11", "last_day": "2028-03-15", "stores": 2,
            "checks": {"promotions_known_to": "2026-12-31",
                       "level_correction": {"factors": {"ES01": {"factor": 1.02}}}},
            "excluded_stores": {"GB011017": "no data for 4 months"}}
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(meta))
    sd.to_parquet(tmp_path / "store_day.parquet")
    path = build_report(tmp_path, hist)
    sheets = pd.read_excel(path, sheet_name=None)
    assert list(sheets) == ["About"] + [f"{lv} {v}" for lv in ("Total", "Entity", "Store")
                                        for v in ("Summary", "Monthly", "Weekly", "Daily")]
    assert "entity" not in sheets["Total Monthly"] and "stores" not in sheets["Store Monthly"]
    about = sheets["About"].set_index("item")["value"]
    assert about["Left out GB011017"] == "no data for 4 months" and about["Stores left out"].startswith("1:")
