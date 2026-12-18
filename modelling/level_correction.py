"""
modelling/level_correction.py

Level correction per entity after the model (plan step 7, Juan 2026-11-25: "better a bit optimistic", tailored per
entity, fuller where stores closed). Config block `level_correction` in config/models.yaml.

At forecast date o, per entity:
    evidence  the model's own earlier forecasts (made before o) of target days in (o - window_days, o], only those made
              at most max_ahead_days before the day they forecast (recent_forecasts, C3): with monthly runs the last ~3
              forecasts of each day, with daily runs up to 91, the same horizons either way
    raw       sum(actual) / sum(model forecast) on the evidence: how far the model has been running low or high
    factor    1 + shrink x (raw - 1), capped to 1 +- cap; up_only keeps it >= 1 (never lowers the forecast)
              shrink is shrink_after_closure where a store of the entity closed in (o - closure_days, o]: the stores
              left take part of the closed store's traffic, which the model cannot know (in
              production one market lost about a third of its measured stores in 2026; the sample's DK01 does the same)
    limit     after a closure the stores left cannot gain more than the closed stores had: the increase is at most
              closed share / (1 - closed share) of the entity's traffic (closed_shares)
    applied   to the rows of `bands`; yhat_model keeps the model's forecast, level_factor the factor used
Why these settings (experiments/step7_level_correction.py, saved production backtest, rule fixed before results):
a symmetric correction made every band worse (recent errors do not carry into the next months); up-only with half the
gap was about neutral (headline entity-day Near 0.0639 -> 0.0640, Mid 0.0646 -> 0.0648) and moved the bias toward 0;
Far, already high, got worse, so it was left out. A preference for optimism, not an accuracy gain.
Review fix C3 (Juan, 2026-12-10; experiments/c3_level_evidence.py on production backtest 2026-12-10_0026): the backtest
counted every earlier forecast of a day (~12, mostly made 4-10 months ahead) while production could only see its kept
runs, so production's factor was not the one approved. Now one rule in both: forecasts made at most 91 days ahead
(rule E). And the correction only where a store closed in the last year (shrink 0, shrink_after_closure 1): there the
stores left take traffic the model cannot know about (DK Mid 0.0887 -> 0.0869); elsewhere it mostly answered noise
(ES, IT, SE slightly worse). Headline entity-day: no correction Near 0.0638 / Mid 0.0650, rule E everywhere 0.0649 /
0.0656, rule E after closures only 0.0642 / 0.0650 (bias -0.2% / -0.6%).
Review fix C4 (Juan, 2026-12-14; experiments/c4_far_edge.py): applied to Far too. Stopping at Far made a step at the
Mid -> Far edge that the Excel showed as a drop (DK x1.08: Dec 2027 -12.9% vs a year earlier, Jan-May 2028 -5% to -11%;
with Far: -7.7%, then -4% to +3%); fading it over Mid's last weeks kept Far's drop, since Far is compared with a
corrected year. The backtest cannot separate them: no closure-driven factor on a date whose Far is scored.
The limit (Juan, 2026-12-16; experiments/c3_closure_size.py on production backtest 2026-12-16_2012): one small closure
switched on the whole gap (ES: one store, 2% of the traffic, would have raised Spain 3.4%). Headline entity-day Near /
Mid: no limit 0.0645 / 0.0650, at least 2% or 5% of the traffic closed 0.0640 / 0.0649, this limit 0.0640 / 0.0648. The
market with 17% of its traffic closed does not change. Thin evidence (one UK closure, 8 forecast dates): chosen because it follows the reason
for the correction and needs no threshold.

The backtest applies it per forecast date from the same run's earlier forecasts. The production forecast reads the
evidence (yhat_model, the uncorrected forecast) from the kept production runs, the forecasts the business actually got
(config `evidence: live`, Juan 2026-12-07, monthly runs), and from the model's latest backtest run only on entity-days
no live run has forecast: with the backtest alone, re-run 1-2 times a year, the window would empty ~3 months after its
data end and the correction would silently drop to 1.0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def closures(canonical: pd.DataFrame) -> pd.Series:
    """store -> its last day, for stores whose rows end before the last data day (closed for good)."""
    data_end = canonical.loc[canonical["visits_raw"].notna(), "date"].max()
    last = canonical.groupby("store")["date"].max()
    return last[last < data_end]


def closed_shares(canonical: pd.DataFrame, closed: pd.Series, days: int) -> pd.Series:
    """store -> its share of its entity's traffic before it closed: over its last `days` days with valid traffic, so
    only days before the closure count. A closed store that never had any is left out (share 0)."""
    valid = canonical.loc[canonical["visits"].notna(), ["store", "date", "visits"]]
    entity_day = valid.groupby([valid["store"].str[:4], "date"])["visits"].sum()
    shares = {}
    for store in closed.index:
        own = valid[valid["store"] == store].sort_values("date").tail(days)
        if len(own):
            shares[store] = own["visits"].sum() / entity_day.loc[store[:4]].reindex(own["date"]).sum()
    return pd.Series(shares, dtype=float)


def entity_factors(evidence: pd.DataFrame, o: pd.Timestamp, closed: pd.Series, shares: pd.Series, cfg: dict,
                   entities: list[str]) -> pd.DataFrame:
    """evidence: forecast_date, entity, date, yhat (the model's own), visits, target days only; closed: store -> last
    day (closures); shares: store -> share of its entity's traffic (closed_shares).
    Returns entity, factor, raw, shrink, closed_share, evidence_days (entity-days)."""
    o = pd.Timestamp(o)
    ev = evidence[(evidence["forecast_date"] < o) & (evidence["date"] <= o)
                  & (evidence["date"] > o - pd.Timedelta(days=cfg["window_days"]))]
    g = ev.groupby("entity").agg(visits=("visits", "sum"), yhat=("yhat", "sum"),
                                 evidence_days=("date", "nunique"))
    recent = closed[(closed > o - pd.Timedelta(days=cfg["closure_days"])) & (closed <= o)]
    after_closure = {str(s)[:4] for s in recent.index}
    rows = []
    for e in entities:
        has = e in g.index and g.loc[e, "yhat"] > 0
        raw = float(g.loc[e, "visits"] / g.loc[e, "yhat"]) if has else 1.0
        shrink = cfg["shrink_after_closure"] if e in after_closure else cfg["shrink"]
        lost = float(shares.reindex([s for s in recent.index if str(s)[:4] == e]).sum())
        f = float(np.clip(1 + shrink * (raw - 1), 1 - cfg["cap"], 1 + cfg["cap"]))
        if e in after_closure:   # the stores left can take at most what the closed ones had
            f = min(f, 1 + lost / (1 - lost)) if lost < 1 else f
        if cfg["up_only"]:
            f = max(f, 1.0)
        rows.append({"entity": e, "factor": round(f, 4), "raw": round(raw, 4), "shrink": shrink,
                     "closed_share": round(lost, 4),
                     "evidence_days": int(g.loc[e, "evidence_days"]) if has else 0})
    return pd.DataFrame(rows)


def recent_forecasts(evidence: pd.DataFrame, max_ahead_days: int) -> pd.DataFrame:
    """Only the forecasts made at most max_ahead_days before the day they forecast (C3): the same rule in the backtest
    and in production, whatever the number of runs kept or how often they are made."""
    return evidence[(evidence["date"] - evidence["forecast_date"]).dt.days <= max_ahead_days]


def apply(pred: pd.DataFrame, factors: pd.DataFrame, bands: list[str]) -> pd.DataFrame:
    """pred with entity and band columns: yhat_model (the model's), level_factor, yhat corrected on `bands`."""
    out = pred.copy()
    f = out["entity"].map(factors.set_index("entity")["factor"]).fillna(1.0)
    out["level_factor"] = np.where(out["band"].isin(bands), f, 1.0)
    out["yhat_model"] = out["yhat"]
    out["yhat"] = out["yhat_model"] * out["level_factor"]
    return out


def evidence_from(pred: pd.DataFrame) -> pd.DataFrame:
    """Entity-day evidence from backtest predictions: the model's own forecast (yhat_model when present)."""
    p = pred[pred["is_target"] == 1]
    own = "yhat_model" if "yhat_model" in p.columns else "yhat"
    p = p.assign(entity=p["store"].str[:4], yhat_own=p[own])
    return (p.groupby(["forecast_date", "entity", "date"], as_index=False)
            .agg(yhat=("yhat_own", "sum"), visits=("visits", "sum")))


def merge_evidence(live: pd.DataFrame, backtest: pd.DataFrame) -> pd.DataFrame:
    """Live first: the backtest's evidence only on entity-days no live run has forecast. Adds `source`."""
    if live.empty:
        return backtest.assign(source="backtest")
    covered = live[["entity", "date"]].drop_duplicates().assign(_live=True)
    bt = backtest.merge(covered, on=["entity", "date"], how="left")
    bt = bt[bt["_live"].isna()].drop(columns="_live")
    return pd.concat([live.assign(source="live"), bt.assign(source="backtest")], ignore_index=True)


def correct_backtest(pred: pd.DataFrame, canonical: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The correction at every forecast date of a backtest, from the same run's earlier forecasts.
    Returns the corrected predictions and the factor table (forecast_date, entity, factor, raw, ...)."""
    pred = pred.assign(entity=pred["store"].str[:4]) if "entity" not in pred.columns else pred
    evidence, closed = recent_forecasts(evidence_from(pred), cfg["max_ahead_days"]), closures(canonical)
    shares, entities = closed_shares(canonical, closed, cfg["window_days"]), sorted(pred["entity"].unique())
    parts, tables = [], []
    for o, rows in pred.groupby("forecast_date", sort=True):
        f = entity_factors(evidence, o, closed, shares, cfg, entities)
        parts.append(apply(rows, f, cfg["bands"]))
        tables.append(f.assign(forecast_date=o))
    return pd.concat(parts).sort_index(), pd.concat(tables, ignore_index=True)
