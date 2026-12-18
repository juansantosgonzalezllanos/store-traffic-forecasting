"""
tests/test_reliability.py

Reliability ranges: percentiles of actual / forecast per level, grain and band; short periods left out; the Excel's
low/high keep actual days fixed and give each band's forecast part its own range.
"""
import numpy as np
import pandas as pd
import pytest

from modelling.backtest import load_config
from modelling.forecast_report import daily_values, level_tables
from modelling.reliability import lookup, range_table

CFG = {"coverage": 0.8, "from_forecast_date": "2025-04-30", "min_days": {"day": 1, "week": 4, "month": 14}}


def backtest(ratios: list[float]) -> pd.DataFrame:
    """One store, one Mid month per forecast date; actual = ratio x forecast on every day."""
    rows = []
    for i, r in enumerate(ratios):
        o = pd.Timestamp("2025-04-30") + pd.offsets.MonthEnd(i)
        days = pd.date_range(o + pd.offsets.MonthBegin(1) + pd.DateOffset(months=1), periods=28)
        rows.append(pd.DataFrame({"store": "ES011001", "forecast_date": o, "date": days, "band": "mid",
                                  "yhat": 100.0, "visits": 100.0 * r, "is_target": 1}))
    return pd.concat(rows, ignore_index=True)


def test_percentiles_of_actual_over_forecast():
    ratios = [0.90, 0.95, 1.00, 1.02, 1.05, 1.10, 0.97, 1.01, 0.99, 1.03, 0.92]
    t = range_table(backtest(ratios), CFG)
    m = t[(t["level"] == "Entity") & (t["grain"] == "month") & (t["band"] == "mid")].iloc[0]
    assert m["low"] == pytest.approx(np.quantile(ratios, 0.1), abs=1e-4)
    assert m["high"] == pytest.approx(np.quantile(ratios, 0.9), abs=1e-4)
    assert m["periods"] == len(ratios)
    assert lookup(t, "Entity", "month")["mid"] == (m["low"], m["high"])


def test_short_periods_and_early_forecast_dates_are_left_out():
    bt = backtest([1.0, 1.0])
    early = bt.assign(forecast_date=pd.Timestamp("2025-01-31"), visits=500.0)   # before from_forecast_date
    short = bt.iloc[:10].assign(forecast_date=pd.Timestamp("2025-09-30"), visits=500.0)   # 10 days: not a month
    t = range_table(pd.concat([bt, early, short]), CFG)
    m = t[(t["level"] == "Total") & (t["grain"] == "month")].iloc[0]
    assert m["high"] == pytest.approx(1.0) and m["periods"] == 2
    d = t[(t["level"] == "Total") & (t["grain"] == "day")].iloc[0]
    assert d["periods"] == 2 * 28 + 10   # the short stretch still counts as days


def test_excel_bounds_keep_actuals_fixed_and_range_each_band():
    days = pd.date_range("2027-01-01", "2027-01-31")
    hist = pd.DataFrame({"store": "ES011001", "entity": "ES01", "date": days[:10], "visits_raw": 100.0,
                         "visits": 100.0, "is_target": 1})
    sd = pd.DataFrame({"store": "ES011001", "entity": "ES01", "date": days[10:], "yhat": 100.0,
                       "band": ["near"] * 11 + ["mid"] * 10})
    v = daily_values(sd, hist, pd.Timestamp("2027-01-10"))
    ranges = pd.DataFrame([{"level": lv, "grain": g, "band": b, "low": lo, "high": hi, "periods": 9}
                           for lv in ("Total", "Entity", "Store") for g in ("day", "week", "month")
                           for b, lo, hi in [("near", 0.9, 1.1), ("mid", 0.8, 1.2), ("far", 0.7, 1.3)]])
    m = level_tables(v, "Entity", days[0], days[-1], ranges)["Entity Monthly"].iloc[0]
    assert m["visits"] == 3100
    assert m["low"] == 1000 + 1100 * 0.9 + 1000 * 0.8 and m["high"] == 1000 + 1100 * 1.1 + 1000 * 1.2
    d = level_tables(v, "Entity", days[0], days[-1], ranges)["Entity Daily"].set_index("date")
    assert np.isnan(d.loc[days[0], "low"])                     # an actual day has no range
    assert d.loc[days[20], "low"] == 90 and d.loc[days[20], "high"] == 110   # last Near day
    assert d.loc[days[21], "low"] == 80 and d.loc[days[21], "high"] == 120   # first Mid day
    assert np.isnan(level_tables(v, "Entity", days[0], days[-1])["Entity Monthly"].iloc[0]["low"])   # no ranges


def test_the_config_block():
    rel = load_config()["reliability"]
    assert rel["coverage"] == 0.8 and str(rel["from_forecast_date"]) == "2025-04-30"
    assert rel["min_days"] == {"day": 1, "week": 4, "month": 14}
