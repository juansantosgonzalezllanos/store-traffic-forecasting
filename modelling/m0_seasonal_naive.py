"""
modelling/m0_seasonal_naive.py

m0: the floor every other model must beat, and their fallback where they cannot forecast.
Forecast = clean visits on the comparable day of an earlier year:

    lag_1y → lag_1y_alt → lag_2y → lag_2y_alt   first one the design matrix left usable for h
    level_country   no usable lag (stores whose data starts late, gaps): the store's recent level
                    on the forecast date o, moved the way its country moved from the same window
                    to the target day d, k years earlier (k = 1 if h <= 364, else 2, so both ends
                    are known on o). The move is the median over the country's stores of
                    visits(d - 364k) / as_of_mean_28d(o - 364k), at least 3 stores. Decided
                    2026-10-26 (Juan): a plain level copied Nov-Dec peaks onto the next year
    level           no country move either: recent level x the store's weekday index (1.0 if none)

source says which one was used; yhat is NaN only when the store had no recent level either.
fit() learns only the country moves, from history dated <= o.
"""

from __future__ import annotations

import pandas as pd

from data.io import horizon_days
from modelling.interface import ForecastModel

DEFAULT_LAGS = ["lag_1y", "lag_1y_alt", "lag_2y", "lag_2y_alt"]
DEFAULT_LEVEL = ["as_of_mean_28d", "as_of_mean_91d", "as_of_mean_364d", "as_of_mean_7d"]
YEAR_DAYS = 364         # whole weeks, so d - 364k is the same weekday
MOVE_BASE = "as_of_mean_28d"
MIN_STORES = 3
MAX_H = horizon_days()   # config/models.yaml `bands`: Far's last day


def country_moves(history: pd.DataFrame, forecast_date: pd.Timestamp, min_stores: int = MIN_STORES) -> pd.DataFrame:
    """Per country, k and source day D = d - 364k: median store move from the window ending o - 364k to D."""
    o = pd.Timestamp(forecast_date)
    clean = history.loc[history["is_target"] == 1, ["store", "country", "date", "visits"]]
    parts = []
    for k in (1, 2):
        base_day = o - pd.Timedelta(days=YEAR_DAYS * k)
        base = history.loc[history["date"] == base_day, ["store", MOVE_BASE]].dropna()
        last = min(o, base_day + pd.Timedelta(days=MAX_H))
        days = clean[(clean["date"] > base_day) & (clean["date"] <= last)].merge(base, on="store")
        days["move"] = days["visits"] / days[MOVE_BASE]
        agg = days.groupby(["country", "date"])["move"].agg(["median", "size"]).reset_index()
        parts.append(agg[agg["size"] >= min_stores].assign(k=k)[["country", "k", "date", "median"]])
    return pd.concat(parts, ignore_index=True).rename(columns={"date": "source_date", "median": "move"})


class SeasonalNaive(ForecastModel):
    name = "seasonal_naive"

    def fit(self, history: pd.DataFrame, forecast_date: pd.Timestamp) -> SeasonalNaive:
        self.moves_ = country_moves(history, forecast_date, self.params.get("min_stores", MIN_STORES))
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame({"yhat": float("nan"), "source": pd.NA}, index=frame.index).astype({"source": "object"})
        for col in self.params.get("lags", DEFAULT_LAGS):
            take = out["yhat"].isna() & frame[col].notna()
            out.loc[take, "yhat"] = frame.loc[take, col].astype(float)
            out.loc[take, "source"] = col
        level = pd.concat([frame[c] for c in self.params.get("level", DEFAULT_LEVEL)], axis=1).bfill(axis=1).iloc[:, 0]
        move = self._move(frame)
        take = out["yhat"].isna() & level.notna() & move.notna()
        out.loc[take, "yhat"] = level[take] * move[take]
        out.loc[take, "source"] = "level_country"
        take = out["yhat"].isna() & level.notna()
        out.loc[take, "yhat"] = level[take] * frame.loc[take, "weekday_index"].fillna(1.0)
        out.loc[take, "source"] = "level"
        return out

    def _move(self, frame: pd.DataFrame) -> pd.Series:
        moves = getattr(self, "moves_", None)
        if moves is None or moves.empty or "country" not in frame:
            return pd.Series(float("nan"), index=frame.index)
        k = (frame["h"] > YEAR_DAYS).astype(int) + 1
        keys = pd.DataFrame({"country": frame["country"], "k": k,
                             "source_date": frame["date"] - pd.to_timedelta(YEAR_DAYS * k, unit="D")})
        return keys.merge(moves, on=["country", "k", "source_date"], how="left")["move"].set_axis(frame.index)
