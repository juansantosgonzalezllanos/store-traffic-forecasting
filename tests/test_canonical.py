"""
tests/test_canonical.py

data/canonical/build_canonical.py: history plus future rows, excluded stores without future rows, future Sundays
and always-closed holidays left out, every feature column joined, and the build stopping on duplicate keys, column
clashes or a stale feature.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "canonical"))
import build_canonical as bc  # noqa: E402

LAST = pd.Timestamp("2026-10-18")  # a Sunday


def frames():
    hist = pd.date_range("2026-10-01", LAST)
    fut = pd.date_range("2026-10-01", "2026-11-08")
    f1 = pd.concat([pd.DataFrame({"store": s, "entity": s[:4], "date": hist, "visits": 100.0, "visits_raw": 100.0,
                                  "transactions": 30.0, "is_target": 1, "state": "traded", "state_reason": "ok",
                                  "closes_sundays": c})
                    for s, c in [("ES011019", 1), ("GB011054", 0)]], ignore_index=True)
    # A pre-opening row: in F1, outside F3's grid
    f1 = pd.concat([f1, pd.DataFrame({"store": ["GB011054"], "entity": ["GB01"], "date": [pd.Timestamp("2026-09-30")],
                                      "visits": [float("nan")], "visits_raw": [12.0], "is_target": [0],
                                      "state": ["closed"],
                                      "state_reason": ["pre_opening"],
                                      "closes_sundays": [0]})], ignore_index=True)
    f3 = pd.concat([pd.DataFrame({"store": s, "entity": s[:4], "country": s[:2].lower(), "date": fut, "nsqm": 200.0})
                    for s in ["ES011019", "GB011054"]], ignore_index=True)
    all_days = pd.date_range("2026-09-01", "2026-12-31")
    f2 = pd.concat([pd.DataFrame({"country": c, "date": all_days, "weekday": all_days.weekday, "holiday_name": "none",
                                  "is_public_holiday": 0, "aligned_date_1y": all_days - pd.Timedelta(days=364),
                                  "aligned_date_2y": all_days - pd.Timedelta(days=728)})
                    for c in ["es", "gb"]])
    f4 = f3[["store", "date"]].assign(weekday_index_mid=1.0)
    f5 = f3[["store", "date"]].assign(lag_1y=90.0)
    f6 = pd.DataFrame({"date": all_days, "promo_active": 0})
    return f1, f2, f3, f4, f5, f6


def test_history_plus_future_rows():
    df = bc.build_canonical(*frames())
    gb = df[df.store == "GB011054"]
    assert gb.date.min() == pd.Timestamp("2026-09-30")   # F1's pre-opening row is kept
    assert gb.date.max() == pd.Timestamp("2026-11-08")   # F3's future rows are added
    assert not df.duplicated(["store", "date"]).any()
    assert pd.isna(gb.loc[gb.date == "2026-09-30", "nsqm"]).all()  # outside F3: no store facts


def test_excluded_store_keeps_history_but_has_no_future_rows(monkeypatch):
    monkeypatch.setattr(bc, "EXCLUDED_STORES", {"GB011054": "broken sensor"})
    df = bc.build_canonical(*frames())
    gb = df[df.store == "GB011054"]
    assert gb.date.max() == LAST
    assert gb.date.min() == pd.Timestamp("2026-09-30")
    assert df[df.store == "ES011019"].date.max() > LAST


def test_future_sundays_dropped_only_for_closes_sundays_stores():
    df = bc.build_canonical(*frames())
    es_sundays = df[(df.store == "ES011019") & (df.date.dt.weekday == 6)].date
    assert es_sundays.max() == LAST                       # history Sundays kept, future ones dropped
    gb_future_sundays = df[(df.store == "GB011054") & (df.date > LAST) & (df.date.dt.weekday == 6)]
    assert len(gb_future_sundays) == 3
    assert (df.loc[(df.store == "ES011019") & (df.date > LAST), "closes_sundays"] == 1).all()


def test_always_closed_holiday_left_out_of_the_future():
    hol = pd.DataFrame({"store": "GB011054", "date": pd.to_datetime(["2024-12-25", "2025-12-25", "2026-12-25",
                                                                     "2024-12-26", "2025-12-26", "2026-12-26"]),
                        "holiday_name": ["christmas_day"] * 3 + ["boxing_day"] * 3,
                        "state_reason": ["holiday_closed", "holiday_closed", None, "holiday_closed", "ok", None]})
    out = bc.drop_closed_holidays(hol, LAST)
    assert pd.Timestamp("2026-12-25") not in set(out.date)   # closed every past year: no forecast
    assert pd.Timestamp("2026-12-26") in set(out.date)       # open once: still forecast
    single = hol[hol.date != "2024-12-25"]                   # only one past year seen: not enough
    assert pd.Timestamp("2026-12-25") in set(bc.drop_closed_holidays(single, LAST).date)


def test_es_dk_future_sundays_follow_last_year():
    """Future Sundays of ES/DK stores are left out when the matching Sunday a year back (two where one year back
    is still in the future) the store did not trade; open last year, a holiday, or another entity: kept."""
    sun_ly, sun_2y = pd.Timestamp("2025-11-02"), pd.Timestamp("2024-11-03")    # Sundays, 364 / 728 days before near
    # far: one year back is 2026-11-01, itself in the future, so it reads two years back, 2025-11-02 (= sun_ly)
    near, far = pd.Timestamp("2026-11-01"), pd.Timestamp("2027-10-31")

    def rows(store, closed_ly, closed_2y, tx_ly=0.0, holiday_now=0):
        past = pd.DataFrame({"store": store, "date": [sun_2y, sun_ly],
                             "transactions": [0.0 if closed_2y else 40.0, tx_ly if closed_ly else 40.0],
                             "visits_raw": [float("nan") if closed_2y else 500.0, 5.0 if closed_ly else 500.0],
                             "state_reason": ["missing" if closed_2y else "ok", "no_sales" if closed_ly else "ok"]})
        fut = pd.DataFrame({"store": store, "date": [near, far], "transactions": float("nan"),
                            "visits_raw": float("nan"), "state_reason": None})
        d = pd.concat([past, fut], ignore_index=True)
        d["entity"], d["is_public_holiday"] = store[:4], [0, 0, holiday_now, 0]
        d["aligned_date_1y"] = d["date"] - pd.Timedelta(days=364)
        d["aligned_date_2y"] = d["date"] - pd.Timedelta(days=728)
        return d

    df = pd.concat([rows("ES011035", True, True), rows("DK011001", True, False), rows("DK011002", False, True),
                    rows("GB011028", True, True), rows("ES011020", True, True, holiday_now=1),
                    rows("ES011029", True, False, tx_ly=12.0)], ignore_index=True)
    out = bc.drop_sundays_closed_last_year(df, LAST)
    kept = set(zip(out.store, out.date))
    assert ("ES011035", near) not in kept and ("ES011035", far) not in kept   # far via the two-years-back day
    assert ("DK011001", near) not in kept and ("DK011001", far) not in kept   # DK too
    assert ("DK011002", near) in kept and ("DK011002", far) in kept           # traded on the day read: kept
    assert ("GB011028", near) in kept and ("GB011028", far) in kept           # GB: rule not used
    assert ("ES011020", near) in kept                                        # a holiday now: the holiday rule decides
    assert ("ES011029", near) in kept                                        # sales last year: it traded
    assert len(out[out.date <= LAST]) == len(df[df.date <= LAST])           # history never dropped


def test_all_feature_columns_arrive():
    df = bc.build_canonical(*frames())
    for col in ["visits", "visits_raw", "nsqm", "weekday", "weekday_index_mid", "lag_1y", "promo_active", "country",
                "entity"]:
        assert col in df.columns
    assert df["country"].notna().all() and df["weekday"].notna().all()


def test_duplicate_keys_or_missing_calendar_stop_the_build():
    f1, f2, f3, f4, f5, f6 = frames()
    with pytest.raises(ValueError, match="F5 is not unique"):
        bc.build_canonical(f1, f2, f3, f4, pd.concat([f5, f5.head(1)]), f6)
    with pytest.raises(ValueError, match="F6 has no match"):
        bc.build_canonical(f1, f2, f3, f4, f5, f6[f6.date != "2026-10-05"])


def test_column_clash_stops_the_build():
    f1, f2, f3, f4, f5, f6 = frames()
    with pytest.raises(ValueError, match="two features"):
        bc.build_canonical(f1, f2, f3, f4.assign(lag_1y=1.0), f5, f6)


def test_stale_feature_is_detected(tmp_path):
    old, new = tmp_path / "feature.parquet", tmp_path / "input.xlsx"
    old.write_text("x"), new.write_text("y")
    os.utime(old, (1_000, 1_000))
    os.utime(new, (2_000, 2_000))
    with pytest.raises(RuntimeError, match="older than"):
        bc.check_fresh({"feature": ["input"]}, path_of=lambda n: old, source_of=lambda n: new)
