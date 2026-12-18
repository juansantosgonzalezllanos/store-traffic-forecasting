"""
modelling/combine.py

The production forecast: our models combined per band and type of day.
    near, mid   m5 XGBoost; on Easter ±7 and public holidays the 50/50 average of m5 and m2 ARIMA-Fourier
                (plan step 6, recipe G, Juan 2026-11-19)
    far         m5, m2 and m3 Ridge, a third each, on every day (Juan 2026-11-25; was the m5/m2 average)
Why (experiments/step6_combine.py, docs/DECISIONS.md §7): on the store-days m2 forecasts itself, the m5/m2 average loses
to m5 on ordinary Near/Mid days but wins on public holidays (Mid entity-day 0.154 -> 0.116) and Easter (0.086 ->
0.079). Picking a model per type of day did not hold up beyond these two types (the picks changed from year to year).
Far, on the data to 2026-11-18: the thirds beat the m5/m2 average on the headline (entity-day 0.0748 vs 0.0801), on
the days known at step 6 (0.0677 vs 0.0704), on public holidays and Easter, and were never > 0.002 worse on any
forecast date; m3 alone loses on public holidays.

Each member's gaps are filled by seasonal-naive before averaging, as in the members' own backtests, so where m2
cannot model a store (< 2 years of data) the average takes last year's same day for its share.

Config, block `production` in config/models.yaml:
    members        models combined, by config name; the first is the main model
    weights        per band, each member's share where the rule says blend (sum 1; a member not named has 0)
    blend_on       per band: "all", or a list of day types: easter (|days_to_easter| <= easter_window),
                   public_holiday (is_public_holiday = 1, except 23-31 Dec: Christmas stays with the main
                   model, which is better there, Mid 0.0886 vs 0.0913); a band not listed takes the main model
    easter_window  days either side of Easter Sunday
Output columns: yhat, source ("model" where every member used counts its own model, the main member's "naive:<basis>"
where all fell back, else "part_naive"), rule (main / blend), and yhat_<member> for every member.

Backtest from the members' saved runs (minutes; the members' forecasts exactly as backtested; a refit should match,
the members being deterministic, but that has not been run):
    python modelling/backtest.py --model production --from-runs
    python modelling/backtest.py --model production --from-runs xgboost=2026-11-23_1024 arima_fourier=2026-11-20_1120
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from modelling.design_matrix import KEYS
from modelling.interface import ForecastModel

DAY_TYPES = ("easter", "public_holiday")
CALENDAR = ["days_to_easter", "is_public_holiday"]


class Combination(ForecastModel):
    name = "production"
    needs_config = True   # backtest.make_model passes the whole config, to build the members

    def __init__(self, members: list[str], weights: dict[str, dict[str, float]],
                 blend_on: dict[str, str | list[str]], easter_window: int = 7, config: dict | None = None) -> None:
        super().__init__(members=members, weights=weights, blend_on=blend_on, easter_window=easter_window)
        for band, rule in blend_on.items():
            if rule != "all" and not set(rule) <= set(DAY_TYPES):
                raise ValueError(f"blend_on[{band}]: 'all' or a list of {DAY_TYPES}")
            w = weights.get(band)
            if not w or not set(w) <= set(members) or min(w.values()) < 0 or abs(sum(w.values()) - 1) > 1e-6:
                raise ValueError(f"weights[{band}] must name members only, be >= 0 and sum to 1")
        self.members, self.weights, self.blend_on, self.easter_window = members, weights, blend_on, easter_window
        self.config = config
        self.members_: dict[str, ForecastModel] | None = None
        self.fallback_: ForecastModel | None = None

    def _build(self) -> None:
        from modelling.backtest import FALLBACK, make_model   # backtest imports this module by name
        if self.config is None:
            raise ValueError("Combination needs the model config to build its members")
        self.members_ = {m: make_model(m, self.config) for m in self.members}
        self.fallback_ = make_model(FALLBACK, self.config)

    def fit(self, history: pd.DataFrame, forecast_date: pd.Timestamp) -> Combination:
        if self.members_ is None:
            self._build()
        for m in self.members_.values():
            m.fit(history, forecast_date)
        self.fallback_.fit(history, forecast_date)
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        from modelling.backtest import with_fallback
        naive = self.fallback_.predict(frame)
        return self.combine({n: with_fallback(m.predict(frame), naive) for n, m in self.members_.items()}, frame)

    def blend_mask(self, frame: pd.DataFrame) -> np.ndarray:
        """True where the row takes the weighted average, False where it takes the main model."""
        out = np.zeros(len(frame), bool)
        for band, rule in self.blend_on.items():
            in_band = (frame["band"] == band).to_numpy()
            if rule == "all":
                out |= in_band
                continue
            day = np.zeros(len(frame), bool)
            if "easter" in rule:
                day |= (frame["days_to_easter"].astype(float).abs() <= self.easter_window).to_numpy()
            if "public_holiday" in rule:   # Christmas (23-31 Dec, holidays included) stays with the main model
                christmas = (frame["date"].dt.month == 12) & (frame["date"].dt.day >= 23)
                day |= ((frame["is_public_holiday"].astype(float) == 1) & ~christmas).to_numpy()
            out |= in_band & day
        return out

    def weight_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        """Rows x members: each row's blend weights from its band (0 for a band without blending)."""
        w = np.zeros((len(frame), len(self.members)))
        band = frame["band"].to_numpy()
        for b, shares in self.weights.items():
            w[band == b] = [shares.get(m, 0.0) for m in self.members]
        return w

    def combine(self, preds: dict[str, pd.DataFrame], frame: pd.DataFrame) -> pd.DataFrame:
        """The recipe on the members' forecasts (yhat, source; gaps already filled by seasonal-naive), row-aligned
        with frame. Where a member has no forecast at all, the others carry the blend (weights rescaled)."""
        blend = self.blend_mask(frame)
        y = np.column_stack([preds[m]["yhat"].to_numpy(float) for m in self.members])
        w = self.weight_matrix(frame)
        has = ~np.isnan(y)
        share = (has * w).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mix = np.where(share > 0, np.nansum(y * w, axis=1) / share, np.nan)
        yhat = np.where(blend, mix, y[:, 0])

        # Source counts only the members the row uses: the main one, or those with a weight in the blend
        used = np.where(blend[:, None], w > 0, np.arange(len(self.members)) == 0)
        own = np.column_stack([(preds[m]["source"] == "model").to_numpy() for m in self.members])
        all_own = (own | ~used).all(axis=1)
        none_own = ~(own & used).any(axis=1)
        main_source = preds[self.members[0]]["source"].astype(object).to_numpy()
        source = np.select([all_own, none_own], ["model", main_source], "part_naive")

        out = pd.DataFrame({"yhat": yhat, "source": source, "rule": np.where(blend, "blend", "main")},
                           index=frame.index)
        for i, m in enumerate(self.members):
            out[f"yhat_{m}"] = y[:, i]
        return out

    def combine_saved_runs(self, run_dirs: dict[str, Path], calendar: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        """The backtest of the combination from the members' saved backtest runs: same rows, same forecasts as a
        refit. calendar: canonical's store, date, days_to_easter, is_public_holiday. Returns the predictions (the
        backtest's columns plus rule and yhat_<member>) and the members' common data end."""
        metas = {m: yaml.safe_load((Path(d) / "run.yaml").read_text(encoding="utf-8")) for m, d in run_dirs.items()}
        ends = {meta["data_end"] for meta in metas.values()}
        if len(ends) != 1:
            raise ValueError(f"Member runs must share the data end, got {ends}")
        runs = {m: pd.read_parquet(Path(d) / "predictions.parquet") for m, d in run_dirs.items()}
        base = runs[self.members[0]].sort_values(KEYS).reset_index(drop=True)
        preds = {}
        for m in self.members:
            r = base[KEYS].merge(runs[m][KEYS + ["yhat", "source"]], on=KEYS, how="left", validate="one_to_one",
                                 indicator=True)
            if len(runs[m]) != len(base) or (r["_merge"] != "both").any():
                raise ValueError(f"{m}'s run does not cover the same rows as {self.members[0]}'s")
            preds[m] = r[["yhat", "source"]]
        frame = base[KEYS].merge(calendar[["store", "date", *CALENDAR]], on=["store", "date"], how="left",
                                 validate="many_to_one")
        out = base[KEYS].join(self.combine(preds, frame)).join(base[["visits", "is_target"]])
        return out, ends.pop()
