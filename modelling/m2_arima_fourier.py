"""
modelling/m2_arima_fourier.py

m2: the second statistical benchmark. One model per store, on log(visits), in two steps:

    1 regression  log(visits) on inputs known in advance, fitted on the store's target days only
                  (closed and faulty days never teach it anything):
                      yearly      intercept + K sine/cosine pairs over the year (smooth, learned shape)
                      weekday     6 weekday dummies, plus weekday x 2 yearly waves so the weekday
                                  pattern drifts through the year, plus a December x weekday set
                      easter      each day from Palm Sunday to Easter Monday, and weeks around it
                      christmas   the weeks before 24 Dec, and each day 23-31 Dec
                      black friday, holidays (one effect per holiday name), the day before/after a
                                  holiday, bridge days, regional holidays, shopping events, school
                                  holidays, promotions
                  holiday_as_sunday: on a public holiday the weekday inputs say "Sunday", so a
                  holiday's own effect is learned relative to a Sunday, whatever weekday it falls on
                  (a weekday holiday is busier than a normal weekday; applied on top of a Saturday,
                  that was +90%)
    2 ARIMA       on what the regression leaves (target days; other days are 0, "no surprise"),
                  AutoARIMA with d = arima_d: the latest run above or below normal carries forward

Forecast = exp(regression + ARIMA) x a per-store bias factor learned in-sample. No trend term, so
nothing runs away over 18 months. Not fitted (m0 fallback): stores with fewer than min_history_days (730
in config, 2026-10-28: m2 learns one effect per event, so it needs to have seen each one twice; with one
year of history it lost to m0, Mid 0.221 vs 0.134), and
stores without min_days_per_month target days in every calendar month (2026-10-28): the yearly waves
are free wherever the year was never observed, and ES011014 (no data mid-Aug to Oct) forecast 10^61 there.

Design chosen in experiments/m2_design.py (3 rounds, 2026-10-27/28, docs/DECISIONS.md). Two-step, not a
joint ARIMA with inputs: better on every band, ~7x faster, and no gap filling needed. Inputs come only
through the data contract: calendar and promotion columns of the history rows (fit) and of the frame
(predict).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from data.io import horizon_days
from modelling.interface import ForecastModel, as_prediction

MAX_H = horizon_days()   # config/models.yaml `bands`: Far's last day
EPOCH = pd.Timestamp("2000-01-01")
# Holidays that already have their own inputs (the Easter and Christmas days)
NAMED_ELSEWHERE = {"none", "good_friday", "easter_sunday", "easter_monday", "christmas_day", "boxing_day"}
GROUPS = {   # input name prefix -> driver shown in components()
    "intercept": "yearly", "sin": "yearly", "cos": "yearly",
    "wd": "weekday", "dec_": "weekday",
    "easter_": "easter", "xmas_": "christmas", "bf_": "black_friday",
    "hol_": "holidays", "shop_": "holidays", "school_": "school_holidays", "promo_": "promotions",
}
CALENDAR_COLS = ["date", "is_public_holiday", "is_regional_holiday", "holiday_name", "shopping_event",
                 "day_before_holiday", "day_after_holiday", "bridge_day", "school_holiday",
                 "days_to_easter", "days_to_christmas", "days_to_black_friday", "promo_active", "promo_tier"]


def window(x: pd.Series, lo: int, hi: int) -> np.ndarray:
    return x.between(lo, hi).fillna(False).to_numpy(float)


def design(cal: pd.DataFrame, K: int = 10, weekday_waves: int = 2, december_weekday: bool = True,
           holiday_as_sunday: bool = True) -> pd.DataFrame:
    """The inputs for each day in cal (date + F2 calendar + F6 promotion columns). All known in advance."""
    d = pd.to_datetime(cal["date"])
    t = ((d - EPOCH).dt.days / 365.25).to_numpy()
    X = {"intercept": np.ones(len(cal))}
    for k in range(1, K + 1):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * t)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * t)
    wd = d.dt.weekday.to_numpy()
    if holiday_as_sunday:
        wd = np.where(cal["is_public_holiday"].fillna(0).to_numpy() > 0, 6, wd)
    december = (d.dt.month == 12).to_numpy()
    for w in range(1, 7):
        X[f"wd{w}"] = (wd == w).astype(float)
        for k in range(1, weekday_waves + 1):
            X[f"wd{w}_sin{k}"] = (wd == w) * np.sin(2 * np.pi * k * t)
            X[f"wd{w}_cos{k}"] = (wd == w) * np.cos(2 * np.pi * k * t)
        if december_weekday:
            X[f"dec_wd{w}"] = ((wd == w) & december).astype(float)

    e = cal["days_to_easter"].astype(float)
    x = cal["days_to_christmas"].astype(float)
    b = cal["days_to_black_friday"].astype(float)
    for k in range(-7, 2):                       # Palm Sunday week to Easter Monday, day by day
        X[f"easter_{k}"] = (e == k).to_numpy(float)
    for lo, hi in [(-28, -22), (-21, -15), (-14, -8), (2, 7), (8, 14), (15, 21), (22, 28)]:
        X[f"easter_{lo}_{hi}"] = window(e, lo, hi)
    for lo, hi in [(-35, -29), (-28, -22), (-21, -15), (-14, -8), (-7, -2)]:
        X[f"xmas_{lo}_{hi}"] = window(x, lo, hi)
    for k in range(-1, 8):                       # 23-31 Dec, day by day
        X[f"xmas_{k}"] = (x == k).to_numpy(float)
    X["bf_before"], X["bf_day"] = window(b, -7, -1), (b == 0).to_numpy(float)
    X["bf_weekend"], X["bf_after"] = window(b, 1, 3), window(b, 4, 7)

    for n in sorted(set(cal["holiday_name"].dropna()) - NAMED_ELSEWHERE):
        X[f"hol_{n}"] = (cal["holiday_name"] == n).to_numpy(float)
    for c in ["is_regional_holiday", "day_before_holiday", "day_after_holiday", "bridge_day"]:
        X[f"hol_{c}"] = cal[c].fillna(0).astype(float).to_numpy()
    for s in ["halloween", "valentines", "mothers_day", "fathers_day"]:
        X[f"shop_{s}"] = (cal["shopping_event"] == s).to_numpy(float)
    for s in ["summer", "autumn", "winter"]:
        X[f"school_{s}"] = (cal["school_holiday"] == s).to_numpy(float)
    X["promo_active"] = cal["promo_active"].fillna(0).astype(float).to_numpy()
    X["promo_tier1"] = (cal["promo_tier"] == 1).to_numpy(float)
    return pd.DataFrame(X, index=cal.index)


def driver(col: str) -> str:
    return next(g for p, g in GROUPS.items() if col.startswith(p))


def fit_store(days: pd.DatetimeIndex, y: np.ndarray, X: pd.DataFrame, ridge_weekday_waves: float,
              arima_d: int | None) -> dict:
    """Two-step fit for one store. y = log(visits), NaN on non-target days; X = design() on the same days."""
    from statsforecast.models import AutoARIMA

    obs = ~np.isnan(y)
    # Inputs never active on a trading day cannot be learned; they get no effect
    keep = [c for c in X.columns if c == "intercept" or X.loc[obs, c].abs().sum() > 0]
    Xk = X[keep].to_numpy()
    penalty = np.array([ridge_weekday_waves if "_sin" in c or "_cos" in c else 0.0 for c in keep])
    A = Xk[obs]
    beta = np.linalg.lstsq(A.T @ A + np.diag(penalty), A.T @ y[obs], rcond=None)[0]
    regression = Xk @ beta
    leftover = np.where(obs, y - regression, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arima = AutoARIMA(d=arima_d) if arima_d is not None else AutoARIMA()
        arima.fit(leftover)
        path = arima.predict(MAX_H)["mean"]
        fitted = np.nan_to_num(arima.predict_in_sample()["fitted"])   # the first day has no in-sample fit
    factor = np.exp(y[obs]).sum() / np.exp(regression[obs] + fitted[obs]).sum()
    order = arima.model_["arma"]
    return {"beta": pd.Series(beta, index=keep), "path": path, "factor": factor,
            "arima": f"ARIMA({order[0]},{order[5]},{order[1]})",
            "history": pd.DataFrame({"date": days, "log_visits": y, "regression": regression, "arima": fitted})}


class ArimaFourier(ForecastModel):
    name = "arima_fourier"

    def _design(self, cal: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        return design(cal, K=p.get("waves", 10), weekday_waves=p.get("weekday_waves", 2),
                      december_weekday=p.get("december_weekday", True),
                      holiday_as_sunday=p.get("holiday_as_sunday", True))

    def fit(self, history: pd.DataFrame, forecast_date: pd.Timestamp) -> ArimaFourier:
        o = pd.Timestamp(forecast_date)
        h = history[history["date"] <= o]
        target = h[h["is_target"] == 1]
        first = target.groupby("store")["date"].min()
        # Required (C7): a missing key must stop, not fall back to a gate other than the agreed one
        gate = self.params["min_history_days"]
        per_month = (target.groupby(["store", target["date"].dt.month]).size().unstack(fill_value=0)
                     .reindex(columns=range(1, 13), fill_value=0))
        covered = (per_month >= self.params["min_days_per_month"]).all(axis=1)
        stores = [s for s, f in first.items() if (o - f).days + 1 >= gate and covered.get(s, False)]
        jobs, by_store = [], h.groupby("store")
        for s in stores:
            rows = by_store.get_group(s).set_index("date").sort_index().loc[first[s]:]
            days = pd.date_range(first[s], o, freq="D")
            rows = rows.reindex(days)   # calendar for a day without a row is not needed: it is not a target day
            y = np.log(rows["visits"].where(rows["is_target"] == 1).astype(float)).to_numpy()
            cal = rows.reset_index(names="date")[CALENDAR_COLS]
            jobs.append((s, days, y, self._design(cal)))
        fits = Parallel(n_jobs=self.params.get("n_jobs", -1))(
            delayed(fit_store)(days, y, X, self.params.get("ridge_weekday_waves", 5.0), self.params.get("arima_d", 1))
            for _, days, y, X in jobs)
        self.forecast_date_ = o
        self.fits_ = {s: f for (s, *_), f in zip(jobs, fits)}
        return self

    def components(self, frame: pd.DataFrame, detail: bool = False) -> pd.DataFrame:
        """Each driver's contribution (log scale) for every row of a fitted store, plus the forecast:
        yhat = exp(sum of drivers + arima) x factor. Rows may be future days (the frame) or past days of
        the history (the in-sample fit); detail=True gives every single input instead of driver groups."""
        parts = []
        for s, rows in frame.groupby("store", sort=False):
            f = self.fits_.get(s)
            if f is None:
                continue
            X = self._design(rows[CALENDAR_COLS]).reindex(columns=f["beta"].index, fill_value=0.0)
            contrib = X * f["beta"]
            out = contrib.copy() if detail else contrib.T.groupby(contrib.columns.map(driver)).sum().T
            h = (rows["date"] - self.forecast_date_).dt.days.to_numpy()
            if h.max() > MAX_H:   # the ARIMA path ends there: never repeat its last step silently (C8)
                raise ValueError(f"{s}: asked for {h.max()} days ahead, the horizon is {MAX_H}")
            past = f["history"].set_index("date")["arima"].reindex(rows["date"]).to_numpy()
            out["arima"] = np.where(h >= 1, f["path"][np.clip(h, 1, MAX_H) - 1], past)
            out["factor"] = f["factor"]
            out["yhat"] = np.exp(out.drop(columns="factor").sum(axis=1)) * f["factor"]
            parts.append(out.assign(store=s, date=rows["date"].to_numpy()))
        return pd.concat(parts) if parts else pd.DataFrame(columns=["store", "date", "yhat"])

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        yhat = (self.components(frame)["yhat"].reindex(frame.index) if self.fits_
                else pd.Series(np.nan, index=frame.index))
        return as_prediction(yhat, frame.index)
