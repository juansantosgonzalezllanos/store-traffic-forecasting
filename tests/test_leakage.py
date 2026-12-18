"""
tests/test_leakage.py

Past-only checks: a day's label must not depend on anything after that day, and a
backtest model must not see anything after its forecast date.
"""

import numpy as np
import pandas as pd

import f1_operational_clean as f1
import f2_calendar_events
import f5_lags
from conftest import BANDS, make_traffic
from modelling.backtest import run_forecast_date
from modelling.design_matrix import NEVER_INPUTS, forecast_frame, training_frame
from modelling.interface import ForecastModel

CUT = 60


def labels(traffic, events, holidays):
    return f1.build_operational_clean(traffic, events, holidays, ["GB011054"])["state_reason"].iloc[:CUT + 1].tolist()


def test_family3_ignores_the_future(no_events, no_holidays):
    rng = np.random.default_rng(0)
    base = make_traffic(days=120)
    base["visits_raw"] = base["visits_out_raw"] = rng.integers(800, 1200, len(base)).astype(float)
    base["transactions"] = np.round(base["visits_raw"] * 0.3)
    base.loc[[30, 45, CUT], ["visits_raw", "visits_out_raw"]] = 50.0  # outages up to the cut

    future = base.copy()
    later = future.index > CUT
    future.loc[later, ["visits_raw", "visits_out_raw"]] = 10.0  # a collapse after the cut
    future.loc[later, "transactions"] = 0.0

    assert labels(base, no_events, no_holidays) == labels(future, no_events, no_holidays)


def test_closes_sundays_ignores_the_future(no_events, no_holidays):
    # C5: a store that stops opening on Sundays after the cut is not flagged before it
    base = make_traffic("ES011019", days=800)
    sundays = base["date"].dt.weekday == 6
    stops = base[~(sundays & (base.index > 400))]
    a, b = (f1.build_operational_clean(t, no_events, no_holidays, ["ES011019"])["closes_sundays"] for t in (base, stops))
    assert a.eq(0).all() and b.iloc[:401].eq(0).all() and b.iloc[-1] == 1


def test_closes_sundays_comes_from_the_forecast_date(canonical):
    o = pd.Timestamp("2025-06-30")
    c = canonical.assign(closes_sundays=(canonical["date"] > o).astype("int8"))   # the habit changes the day after
    assert forecast_frame(c, o, BANDS, ["GB011054"])["closes_sundays"].eq(0).all()


class Spy(ForecastModel):
    """Records what fit saw, and checks predict never gets a same-day fact."""

    def fit(self, history, forecast_date):
        self.seen_until = history["date"].max()
        return self

    def predict(self, frame):
        assert not set(frame.columns) & set(NEVER_INPUTS)
        return pd.DataFrame({"yhat": 1.0, "source": "model"}, index=frame.index)


def test_fit_sees_nothing_after_the_forecast_date(canonical):
    o = pd.Timestamp("2025-06-30")
    spy = Spy()
    run_forecast_date(spy, canonical, o, BANDS, canonical["date"].max(), None)
    assert spy.seen_until == o


def test_frame_ignores_what_happens_after_the_forecast_date(canonical):
    # Same-day facts and as_of_* values of later rows change; the frame must not
    o = pd.Timestamp("2025-06-30")
    later = canonical.copy()
    after = later["date"] > o
    later.loc[after, ["visits", "visits_raw", "transactions", "is_target"]] = -1
    later.loc[after, [c for c in later.columns if c.startswith("as_of_")]] = -1
    pd.testing.assert_frame_equal(forecast_frame(canonical, o, BANDS, ["GB011054"]),
                                  forecast_frame(later, o, BANDS, ["GB011054"]))


def lag_canonical(visits: pd.Series, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """A one-store canonical whose lag and as_of columns come from F5 itself, on F2's real alignment."""
    f1 = pd.DataFrame({"store": "GB011054", "date": dates, "visits": visits.to_numpy(),
                       "transactions": visits.to_numpy() * 0.3,
                       "state": "traded", "is_target": 1})
    f2 = f2_calendar_events.add_distances(pd.DataFrame({"date": dates})).assign(country="gb")
    lags = f5_lags.build_lags(f1, f2[["country", "date", "aligned_date_1y", "aligned_date_2y"]],
                              f1[["store", "date"]].assign(country="gb"))
    out = lags.merge(f1[["store", "date", "visits", "is_target"]], on=["store", "date"]).assign(entity="GB01")
    for p in ("weekday_index", "week_index"):
        for b in BANDS:
            out[f"{p}_{b}"] = 1.0
    return out


def test_gated_lags_never_read_a_day_after_the_forecast_date():
    # End to end: F5 built from F1, then gated. Changing every visit after o must not change any input,
    # at forecast dates next to Easter and Christmas (aligned days closer or further than 364 days)
    dates = pd.date_range("2022-01-03", "2026-12-31")
    rng = np.random.default_rng(1)
    visits = pd.Series(rng.uniform(500, 1500, len(dates)), index=dates)
    for o in pd.to_datetime(["2025-03-25", "2025-03-31", "2025-12-10", "2025-12-31", "2026-03-20"]):
        later = visits.where(visits.index <= o, visits * 7)
        a = forecast_frame(lag_canonical(visits, dates), o, BANDS, ["GB011054"])
        b = forecast_frame(lag_canonical(later, dates), o, BANDS, ["GB011054"])
        pd.testing.assert_frame_equal(a, b)
        assert a["lag_1y_smooth"].notna().any() and a["lag_2y_smooth"].notna().any()


def test_training_rows_ignore_what_happens_after_the_forecast_date(canonical):
    # The global models' training rows (labels and inputs) must not change with anything after o
    o = pd.Timestamp("2025-06-30")
    later = canonical.copy()
    after = later["date"] > o
    later.loc[after, ["visits", "visits_raw", "transactions", "is_target"]] = -1
    later.loc[after, [c for c in later.columns if c.startswith(("as_of_", "lag_"))]] = -1
    pd.testing.assert_frame_equal(training_frame(canonical, o, BANDS), training_frame(later, o, BANDS))
