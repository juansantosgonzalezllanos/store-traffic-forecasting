"""
tests/test_metrics.py

evaluation/metrics.py: WAPE, RMSE and bias, the leaderboard scoring only target days with a forecast, and entity
level summing the stores before scoring.
"""
import pandas as pd
import pytest

from evaluation.metrics import bias, leaderboard_rows, rmse, wape


def preds():
    o = pd.Timestamp("2025-01-31")
    return pd.DataFrame({
        "store": ["A", "B", "A", "B", "A"], "entity": ["GB01", "GB01", "GB01", "GB01", "GB01"],
        "date": pd.to_datetime(["2025-02-01"] * 2 + ["2025-02-02"] * 2 + ["2025-02-03"]),
        "forecast_date": o, "h": [1, 1, 2, 2, 3], "band": "near",
        "visits": [100.0, 200.0, 100.0, 200.0, 100.0], "is_target": [1.0, 1.0, 1.0, 1.0, 0.0],
        "yhat": [110.0, 180.0, 100.0, None, 999.0],
        "source": ["model", "model", "naive:lag_1y", None, "model"],
    })


def test_basic_metrics():
    a, f = pd.Series([100.0, 200.0]), pd.Series([110.0, 180.0])
    assert wape(a, f) == pytest.approx(30 / 300)
    assert bias(a, f) == pytest.approx(-10 / 300)
    assert rmse(a, f) == pytest.approx(((100 + 400) / 2) ** 0.5)


def test_leaderboard_scores_target_days_with_a_forecast_only():
    b = leaderboard_rows(preds(), "run", "m").set_index("level")
    store = b.loc["store"]
    assert store["wape"] == pytest.approx(30 / 400)          # non-target day and missing forecast left out
    assert store["target_days"] == 4 and store["coverage"] == pytest.approx(3 / 4)
    assert store["pct_naive"] == pytest.approx(1 / 3) and store["pct_level"] == 0


def test_entity_level_sums_stores_before_scoring():
    b = leaderboard_rows(preds(), "run", "m").set_index("level")
    # 2025-02-01: 300 vs 290; 2025-02-02: only A scored, 100 vs 100
    assert b.loc["entity", "wape"] == pytest.approx(10 / 400)
    assert b.loc["total", "wape"] == pytest.approx(10 / 400)
