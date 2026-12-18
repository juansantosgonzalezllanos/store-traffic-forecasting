"""
modelling/m1_mstl_ets.py

m1: the first statistical benchmark. One model per store, fitted on that store's own series only:

    series   log(visits) per day, from the store's first target day to the forecast date o.
             Non-target days (closed, sensor faults, refurbishments) are filled inside the model
             only; the dataset is never changed. Gaps longer than 28 days (2026-10-27, Juan) take
             the same days 52 weeks earlier (else later), moved by the level difference around the
             gap, so a long sensor outage does not become a flat stretch in the yearly shape. The
             rest take the same weekday's last known value (then the next known one; a weekday
             that never traded, such as Sunday at a store closed on Sundays, is interpolated)
    MSTL     splits the series into a seasonal shape (season_length) plus what is left. What is
             left is forecast with AutoETS, damped trend only, so a store's trend flattens out
             instead of running on for 18 months.
             One 364-day season (52 weeks), no separate weekly one (2026-10-27): it holds the
             weekdays too, and how they change through the year (December Saturdays). A separate
             weekly season drifts, and its last week was repeated for 18 months (Mid WAPE 0.183
             vs 0.154 on 3 forecast dates; experiments/m1_weekly_window.py)
    shape    target day d takes the shape of source day d - 364 (d - 728 beyond a year), as plain
             MSTL does. With align (2026-10-27, Juan), some days take F2's aligned source day
             instead (the rule m0's lag_1y uses), the first one known on o (last year's, else
             two years'):
                 christmas  23-31 Dec: the same calendar date in an earlier year. In use
                 easter     within +-28 days of Easter: the same distance to an earlier Easter.
                            Not used: the shape averages all past years at each position, so it
                            holds a blurred Easter bump, and aligning made Easter worse (within
                            10 days of Easter, on m1's own days in the full backtest before the
                            Christmas and gap changes: Mid 0.195 -> 0.211, Far 0.158 -> 0.200)
    scale    back to visits with exp(), times a per-store bias correction learned in-sample:
             sum(visits) / sum(exp(fitted)) over the store's target days up to o
    gate     stores with fewer than min_history_days from their first target day to o are not
             fitted; yhat stays NaN and the backtest falls back to seasonal-naive

The yearly shape needs a year of history (hence the gate); with one to two years it is close to
"last year's shape, smoothed". Holidays other than the aligned ones are m2's job.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsforecast.models import AutoETS
from statsforecast.mstl import mstl

from data.feature_engineering.f2_calendar_events import CHRISTMAS_ALIGN, add_distances
from data.io import horizon_days
from modelling.interface import ForecastModel, as_prediction

SEASON_LENGTH = 364   # 52 weeks, so the yearly shape keeps weekdays aligned, as m0 does
MIN_HISTORY_DAYS = 365
MAX_H = horizon_days()   # config/models.yaml `bands`: Far's last day
LONG_GAP = 28           # gaps longer than this are filled from another year (2026-10-27, Juan)
LEVEL_WINDOW = 56       # days either side of a long gap used to measure the level difference
MIN_LEVEL_PAIRS = 7


def fill_from_other_year(y: pd.Series) -> pd.Series:
    """Fill gaps longer than LONG_GAP days with the same days 52 weeks earlier (else 52 weeks later),
    moved by the level difference between the two years around the gap. Only observed days are
    copied; a flat repeat of last week would put a fake flat stretch into the yearly shape."""
    miss = y.isna()
    run = (miss != miss.shift()).cumsum()
    run_len = miss.groupby(run).transform("sum")
    out = y.copy()
    for _, days in y[miss & (run_len > LONG_GAP)].groupby(run[miss & (run_len > LONG_GAP)]):
        gap = days.index
        window = pd.Timedelta(days=LEVEL_WINDOW)
        around = y.index[(y.index >= gap[0] - window) & (y.index <= gap[-1] + window)]
        for shift in (SEASON_LENGTH, -SEASON_LENGTH):
            todo = gap[out.reindex(gap).isna()]
            if todo.empty:
                break
            # Level difference: observed days next to the gap vs the same days in the source year
            diff = (y.reindex(around) - y.reindex(around - pd.Timedelta(days=shift)).to_numpy()).dropna()
            offset = diff.median() if len(diff) >= MIN_LEVEL_PAIRS else 0.0
            out.loc[todo] = y.reindex(todo - pd.Timedelta(days=shift)).to_numpy() + offset
    return out


def fill_gaps(y: pd.Series) -> pd.Series:
    """Fill a store's missing days inside the model only: long gaps from another year, the rest
    with the same weekday's last known value."""
    filled = fill_from_other_year(y)
    filled = filled.groupby(filled.index.weekday).ffill()
    filled = filled.fillna(filled.groupby(filled.index.weekday).bfill())
    return filled.interpolate(limit_direction="both")


def store_series(history: pd.DataFrame, forecast_date: pd.Timestamp, min_days: int) -> pd.DataFrame:
    """One row per store x day from its first target day to o, for stores with at least min_days:
    y = log(visits) with gaps filled, observed = the day was a target day."""
    o = pd.Timestamp(forecast_date)
    clean = history.loc[(history["is_target"] == 1) & (history["date"] <= o), ["store", "date", "visits"]]
    parts = []
    for store, g in clean.groupby("store"):
        days = pd.date_range(g["date"].min(), o, freq="D")
        if len(days) < min_days:
            continue
        y = np.log(g.set_index("date")["visits"].astype(float)).reindex(days)
        parts.append(pd.DataFrame({"unique_id": store, "ds": days, "y": fill_gaps(y).to_numpy(),
                                   "observed": y.notna().to_numpy()}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["unique_id", "ds", "y", "observed"])


def aligned_sources(days: pd.DatetimeIndex, align: list[str]) -> list[tuple[pd.Series, pd.Series]]:
    """(candidate source day, applies) pairs, in rising priority: two years back before one year."""
    cal = add_distances(pd.DataFrame({"date": days}))
    applies = np.zeros(len(days), dtype=bool)
    if "easter" in align:
        applies |= cal["days_to_easter"].notna().to_numpy(dtype=bool)
    if "christmas" in align:
        applies |= cal["days_to_christmas"].between(*CHRISTMAS_ALIGN).fillna(False).to_numpy(dtype=bool)
    return [(cal[f"aligned_date_{k}y"], applies) for k in (2, 1)]


def shape_sources(days: pd.DatetimeIndex, o: pd.Timestamp, start: pd.Timestamp,
                  candidates: list[tuple[pd.Series, pd.Series]]) -> pd.DatetimeIndex:
    """The training day whose shape each target day takes: plain d - 364k, unless an aligned
    source applies and was known on o."""
    h = (days - o).days.to_numpy()
    src = pd.Series(days - pd.to_timedelta(SEASON_LENGTH * np.ceil(h / SEASON_LENGTH), unit="D"))
    for cand, applies in candidates:
        ok = applies & (cand >= start).to_numpy() & (cand <= o).to_numpy()
        src = src.where(~ok, cand)
    return pd.DatetimeIndex(src)


def fit_store(y: np.ndarray, season_length: int, ets_model: str, damped: bool) -> dict:
    """In-sample shape, and the damped-trend ETS fit and forecast of what the shape leaves (the level)."""
    shape = mstl(y, season_length)["seasonal"].to_numpy()
    ets = AutoETS(model=ets_model, damped=damped).fit(y - shape)
    m = ets.model_
    # par = alpha, beta, gamma, phi, initial states; the last state row holds the final level and slope
    return {"shape": shape, "level": ets.predict(MAX_H)["mean"], "fitted": ets.predict_in_sample()["fitted"],
            "method": m["method"], "alpha": m["par"][0], "beta": m["par"][1], "phi": m["par"][3],
            "slope": m["states"][-1][1] if m["states"].shape[1] > 1 else 0.0}


class MstlEts(ForecastModel):
    name = "mstl_ets"

    def fit(self, history: pd.DataFrame, forecast_date: pd.Timestamp) -> MstlEts:
        o = pd.Timestamp(forecast_date)
        series = store_series(history, o, self.params.get("min_history_days", MIN_HISTORY_DAYS))
        self.forecast_ = pd.DataFrame(columns=["store", "date", "yhat"])
        self.bias_factor_ = pd.Series(dtype=float, name="factor")
        if series.empty:
            return self

        stores = list(series.groupby("unique_id", sort=False))
        fits = Parallel(n_jobs=self.params.get("n_jobs", -1))(
            delayed(fit_store)(g["y"].to_numpy(), self.params.get("season_length", SEASON_LENGTH),
                               self.params.get("ets_model", "ZZN"), self.params.get("damped", True))
            for _, g in stores)

        days = pd.date_range(o + pd.Timedelta(days=1), periods=MAX_H, freq="D")
        candidates = aligned_sources(days, self.params.get("align", []))
        parts, factors = [], {}
        for (store, g), f in zip(stores, fits):
            shape = pd.Series(f["shape"], index=pd.DatetimeIndex(g["ds"]))
            # Bias correction on the days the store really traded, never on the filled ones
            obs = g["observed"].to_numpy(dtype=bool)
            factors[store] = np.exp(g["y"].to_numpy()[obs]).sum() / np.exp((f["shape"] + f["fitted"])[obs]).sum()
            src = shape_sources(days, o, shape.index[0], candidates)
            parts.append(pd.DataFrame({
                "store": store, "date": np.concatenate([g["ds"].to_numpy(), days.to_numpy()]),
                "part": ["history"] * len(g) + ["forecast"] * len(days),
                "log_visits": np.where(obs, g["y"].to_numpy(), np.nan).tolist() + [np.nan] * len(days),
                "filled": (~obs).tolist() + [False] * len(days),
                "shape": np.concatenate([f["shape"], shape.reindex(src).to_numpy()]),
                "level": np.concatenate([f["fitted"], f["level"]]),
                "shape_source": np.concatenate([g["ds"].to_numpy(), src.to_numpy()]),
            }))
        self.bias_factor_ = pd.Series(factors, name="factor")
        self.ets_ = pd.DataFrame([{k: f[k] for k in ("method", "alpha", "beta", "phi", "slope")} for f in fits],
                                 index=[s for s, _ in stores]).rename_axis("store")
        self.components_ = pd.concat(parts, ignore_index=True)
        fc = self.components_[self.components_["part"] == "forecast"]
        self.forecast_ = pd.DataFrame({"store": fc["store"], "date": fc["date"],
                                       "yhat": np.exp(fc["level"] + fc["shape"]) * fc["store"].map(self.bias_factor_)})
        return self

    def components(self, store: str | None = None) -> pd.DataFrame:
        """What each forecast (and in-sample fit) is made of, per store and day, in log and in visits:
        log forecast = level + shape; visits = exp(level + shape) x bias factor."""
        c = self.components_ if store is None else self.components_[self.components_["store"] == store]
        factor = c["store"].map(self.bias_factor_)
        return c.assign(factor=factor,
                        level_visits=np.exp(c["level"]) * factor,
                        shape_pct=np.exp(c["shape"]) - 1,
                        yhat=np.exp(c["level"] + c["shape"]) * factor)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        yhat = frame[["store", "date"]].merge(self.forecast_, on=["store", "date"], how="left")["yhat"]
        return as_prediction(yhat, frame.index)
