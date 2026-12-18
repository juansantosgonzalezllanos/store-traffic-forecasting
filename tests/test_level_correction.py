"""
tests/test_level_correction.py

The per-entity level correction: the factor from earlier forecasts only, a set share of the gap (all of it after a
closure, up to what the closed stores had), capped, never lowering; applied to the configured bands only, the model's
forecast kept.
"""
import pandas as pd
import pytest

from modelling.backtest import load_config
from modelling.level_correction import apply, closed_shares, closures, correct_backtest, entity_factors, recent_forecasts

CFG = {"window_days": 91, "max_ahead_days": 91, "shrink": 0.5, "shrink_after_closure": 1.0, "closure_days": 365,
       "cap": 0.10,
       "up_only": True, "bands": ["near", "mid"]}
O = pd.Timestamp("2026-06-30")
NO_CLOSURES = pd.Series(dtype="datetime64[ns]")


def evidence(entity: str, ratio: float, forecast_date="2026-05-31", days=("2026-06-10", "2026-06-20")) -> pd.DataFrame:
    """Entity-days whose actual is `ratio` x the model's forecast."""
    return pd.DataFrame({"forecast_date": pd.Timestamp(forecast_date), "entity": entity,
                         "date": pd.to_datetime(list(days)), "yhat": 1000.0, "visits": 1000.0 * ratio})


def factor(ev, entity, closed=NO_CLOSURES, cfg=CFG, share=0.2):
    """share: each closed store's share of the entity's traffic; 0.2 allows +25%, so the limit does not bind."""
    shares = pd.Series(share, index=closed.index, dtype=float)
    return entity_factors(ev, O, closed, shares, cfg, [entity]).set_index("entity").loc[entity]


def test_half_the_gap_up_only_and_capped():
    assert factor(evidence("ES01", 1.08), "ES01")["factor"] == pytest.approx(1.04)   # running 8% low: +4%
    assert factor(evidence("ES01", 0.90), "ES01")["factor"] == 1.0                    # running high: never lowered
    assert factor(evidence("ES01", 1.40), "ES01")["factor"] == pytest.approx(1.10)   # capped
    sym = {**CFG, "up_only": False}
    assert factor(evidence("ES01", 0.90), "ES01", cfg=sym)["factor"] == pytest.approx(0.95)


def test_the_full_gap_after_a_closure_in_the_entity_within_a_year():
    ev = evidence("DK01", 1.08)
    closed = pd.Series(pd.to_datetime(["2026-03-01"]), index=["DK011008"])
    assert factor(ev, "DK01", closed)["factor"] == pytest.approx(1.08)
    old = pd.Series(pd.to_datetime(["2025-05-01"]), index=["DK011008"])   # more than 365 days before o
    assert factor(ev, "DK01", old)["factor"] == pytest.approx(1.04)
    later = pd.Series(pd.to_datetime(["2026-08-01"]), index=["DK011008"])  # after o: not known yet
    assert factor(ev, "DK01", later)["factor"] == pytest.approx(1.04)


def test_only_earlier_forecasts_of_known_recent_days_count():
    ev = pd.concat([evidence("GB01", 1.08),
                    evidence("GB01", 2.0, forecast_date="2026-06-30"),                  # made on o: not earlier
                    evidence("GB01", 2.0, days=("2026-07-05",)),                         # after o
                    evidence("GB01", 2.0, days=("2026-03-01",))])                        # outside the 91 days
    f = factor(ev, "GB01")
    assert f["raw"] == pytest.approx(1.08) and f["evidence_days"] == 2
    assert factor(evidence("GB01", 1.0).iloc[:0], "GB01")["factor"] == 1.0              # no evidence: no change


def test_applied_to_near_and_mid_only_and_the_model_forecast_is_kept():
    pred = pd.DataFrame({"entity": "ES01", "band": ["near", "mid", "far"], "yhat": [100.0, 200.0, 300.0]})
    out = apply(pred, pd.DataFrame({"entity": ["ES01"], "factor": [1.04]}), CFG["bands"])
    assert out["yhat"].tolist() == pytest.approx([104, 208, 300])
    assert out["yhat_model"].tolist() == [100, 200, 300] and out["level_factor"].tolist() == [1.04, 1.04, 1.0]


def test_backtest_correction_uses_each_date_own_past():
    rows = []
    for o, day in [("2026-04-30", "2026-05-15"), ("2026-05-31", "2026-06-15")]:
        rows.append({"store": "ES011001", "entity": "ES01", "forecast_date": pd.Timestamp(o), "date": pd.Timestamp(day),
                     "h": 15, "band": "near", "yhat": 1000.0, "visits": 1100.0, "is_target": 1})
    pred = pd.DataFrame(rows)
    canonical = pd.DataFrame({"store": "ES011001", "date": pd.to_datetime(["2026-06-30"]), "visits_raw": [1.0],
                              "visits": [1.0]})
    out, table = correct_backtest(pred, canonical, CFG)
    f = table.set_index("forecast_date")["factor"]
    assert f[pd.Timestamp("2026-04-30")] == 1.0                     # nothing known before the first date
    assert f[pd.Timestamp("2026-05-31")] == pytest.approx(1.05)    # the first date's day 2026-05-15 ran 10% low
    assert out["yhat_model"].tolist() == [1000, 1000] and out["yhat"].tolist() == pytest.approx([1000, 1050])


def test_closures_are_stores_ending_before_the_data():
    c = pd.DataFrame({"store": ["A", "A", "B", "B"], "date": pd.to_datetime(["2026-01-01", "2026-03-01"] * 2),
                      "visits_raw": [1.0, None, 1.0, 1.0]})
    c.loc[1, "date"] = pd.Timestamp("2026-02-01")   # A's rows end 2026-02-01, the data runs to 2026-03-01
    assert closures(c).to_dict() == {"A": pd.Timestamp("2026-02-01")}


def test_the_increase_is_at_most_what_the_closed_stores_had():
    """2026-12-16: one store with 2% of Spain's traffic closed; the 3.4% the model ran low is not all its customers."""
    lc = load_config()["level_correction"]
    one = pd.Series(pd.to_datetime(["2026-03-01"]), index=["ES011006"])
    f = factor(evidence("ES01", 1.034), "ES01", one, cfg=lc, share=0.02)
    assert f["factor"] == pytest.approx(1 + 0.02 / 0.98, abs=1e-4) and f["closed_share"] == pytest.approx(0.02)
    assert factor(evidence("ES01", 1.01), "ES01", one, cfg=lc, share=0.02)["factor"] == pytest.approx(1.01)  # under it
    two = pd.Series(pd.to_datetime(["2026-03-01", "2026-04-01"]), index=["ES011006", "ES011040"])   # shares add up
    assert factor(evidence("ES01", 1.034), "ES01", two, cfg=lc, share=0.02)["factor"] == pytest.approx(1.034)
    assert factor(evidence("ES01", 1.034), "ES01", one, cfg=lc, share=0.0)["factor"] == 1.0   # it had no traffic


def test_closed_share_is_the_stores_part_of_its_entity_before_it_closed():
    days = pd.date_range("2026-01-01", periods=6)
    c = pd.concat([pd.DataFrame({"store": "ES011006", "date": days[:4], "visits": [500.0, 10.0, 10.0, None]}),
                   pd.DataFrame({"store": "ES011001", "date": days, "visits": [90.0, 90.0, 90.0, 90.0, 900.0, 900.0]}),
                   pd.DataFrame({"store": "IT011006", "date": days, "visits": 1000.0})])
    closed = pd.Series([days[3], days[3]], index=["ES011006", "ES011041"])
    # its last 2 days with traffic, 10 of 100: not day 1, not the days after it closed, not Italy; 077 never had any
    assert closed_shares(c, closed, days=2).to_dict() == pytest.approx({"ES011006": 0.1})


def test_the_config_block():
    lc = load_config()["level_correction"]
    assert lc["models"] == ["production"] and lc["bands"] == ["near", "mid", "far"] and lc["up_only"] is True
    assert lc["shrink"] == 0.0 and lc["shrink_after_closure"] == 1.0 and lc["window_days"] == 91
    assert lc["max_ahead_days"] == 91


def test_only_forecasts_made_at_most_91_days_ahead_count():
    """C3: a day's forecasts from far ahead (here 289 and 92 days) are left out, in the backtest and in production."""
    ev = pd.concat([evidence("DK01", 1.20, forecast_date="2025-08-31", days=("2026-06-15",)),   # 288 days ahead
                    evidence("DK01", 1.20, forecast_date="2026-03-15", days=("2026-06-15",)),   # 92 days ahead
                    evidence("DK01", 1.06, forecast_date="2026-03-16", days=("2026-06-15",)),   # 91 days ahead
                    evidence("DK01", 1.06, forecast_date="2026-05-31", days=("2026-06-15",))])
    kept = recent_forecasts(ev, 91)
    assert kept["forecast_date"].dt.strftime("%m-%d").tolist() == ["03-16", "05-31"]
    closed = pd.Series(pd.to_datetime(["2026-03-01"]), index=["DK011008"])
    assert factor(kept, "DK01", closed)["raw"] == pytest.approx(1.06)


def test_no_closure_no_correction_with_the_agreed_settings():
    """C3: shrink 0, so only an entity with a store closed in the last year is corrected (all of the gap)."""
    lc = load_config()["level_correction"]
    assert factor(evidence("IT01", 1.08), "IT01", cfg=lc)["factor"] == 1.0
    assert factor(evidence("IT01", 1.08), "IT01", cfg=lc)["raw"] == pytest.approx(1.08)   # still measured
    closed = pd.Series(pd.to_datetime(["2026-03-01"]), index=["DK011008"])
    assert factor(evidence("DK01", 1.08), "DK01", closed, cfg=lc)["factor"] == pytest.approx(1.08)
