"""
data/feature_engineering/f6_promotions.py

F6 promotions: in-store promotions per day, the same in all five countries.
One row per date, 2023-01-01 to 2028-12-31; joins on `date`.
Writes processed/features/promotions.parquet and a manifest row.

    python data/feature_engineering/f6_promotions.py

Decisions 2026-10-21 (Juan, docs/DECISIONS.md; evidence in experiments/promo_effect.py):
    promo_active     0/1
    promo_tier       0 none, 1, 2 (tier 1 +10.9% traffic, tier 2 +2.7%)
    promo_offer      the offer as a category (below_5eur, up_to_50_off, ...), or none
    lag_1y_promo_active / _tier, lag_2y_promo_active / _tier
                     promotion status of the day F5's lag_1y / lag_2y reads (F2 aligned
                     dates), so the model knows when last year's number was inflated
    Source: the `Daily` sheet of raw/promotions (2024-2027; 2027 added 2026-11-30, Juan:
    2027 will have promotions, entered in the file as the business confirms them). A day
    of the file without a promotion is "no promotion", a known value; so are 2023 (none
    held) and 2028 (outside the file). The `promo_type` names are not used: 23 names,
    renamed every year, with typos.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.io import append_manifest, feature_path, promotions_path  # noqa: E402

FEATURE = "promotions"
CADENCE = "when the promotions file changes"
START, END = pd.Timestamp("2023-01-01"), pd.Timestamp("2028-12-31")
SOURCE_START, SOURCE_END = pd.Timestamp("2024-01-01"), pd.Timestamp("2027-12-31")

OUTPUT_COLS = ["date", "promo_active", "promo_tier", "promo_offer",
               "lag_1y_promo_active", "lag_1y_promo_tier", "lag_2y_promo_active", "lag_2y_promo_tier"]


def load_daily() -> pd.DataFrame:
    df = pd.read_excel(promotions_path(), sheet_name="Daily")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def offer_category(offer: pd.Series) -> pd.Series:
    """'Up to 50% off' -> 'up_to_50_off'; the same wording always maps to the same level."""
    return offer.map(lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_"), na_action="ignore")


def daily_promotions(daily: pd.DataFrame) -> pd.DataFrame:
    days = pd.date_range(SOURCE_START, SOURCE_END)
    missing = days.difference(daily["Date"])
    if len(missing) or daily["Date"].duplicated().any():
        raise ValueError(f"Promotions Daily sheet must hold each day {SOURCE_START.date()}..{SOURCE_END.date()} once; "
                         f"missing {len(missing)}, duplicated {int(daily['Date'].duplicated().sum())}")
    d = daily[daily["Date"].between(SOURCE_START, SOURCE_END)]
    active = d["promo_type"].notna()
    if (active & d["Tier"].isna()).any():
        raise ValueError("A promotion day has no Tier")
    return pd.DataFrame({
        "date": d["Date"].to_numpy(),
        "promo_active": active.astype("int8").to_numpy(),
        "promo_tier": d["Tier"].where(active, 0).astype("int8").to_numpy(),
        "promo_offer": offer_category(d["Offer"].where(active)).fillna("none").to_numpy(),
    })


def full_range(promos: pd.DataFrame) -> pd.DataFrame:
    # Outside the file: no promotions in 2023 (none held) and in 2028 (none planned yet)
    out = pd.DataFrame({"date": pd.date_range(START, END)}).merge(promos, on="date", how="left")
    out["promo_active"] = out["promo_active"].fillna(0).astype("int8")
    out["promo_tier"] = out["promo_tier"].fillna(0).astype("int8")
    out["promo_offer"] = out["promo_offer"].fillna("none")
    return out


def add_lag_day_status(df: pd.DataFrame, aligned: pd.DataFrame) -> pd.DataFrame:
    """Promotion status of the days F5's lags read. Before 2023 it is unknown, so empty."""
    if aligned.groupby("date")[["aligned_date_1y", "aligned_date_2y"]].nunique().gt(1).any().any():
        raise ValueError("F2 aligned dates differ between countries; F6 assumes they do not")
    al = aligned.drop_duplicates("date")[["date", "aligned_date_1y", "aligned_date_2y"]]
    out = df.merge(al, on="date", how="left")
    status = df.set_index("date")[["promo_active", "promo_tier"]]
    for k in ("1y", "2y"):
        src = out[f"aligned_date_{k}"]
        for col in ("promo_active", "promo_tier"):
            out[f"lag_{k}_{col}"] = src.map(status[col]).astype("Int8")
    return out


def build_promotions(daily: pd.DataFrame, aligned: pd.DataFrame) -> pd.DataFrame:
    df = add_lag_day_status(full_range(daily_promotions(daily)), aligned)
    df["promo_offer"] = df["promo_offer"].astype("category")
    return df[OUTPUT_COLS]


def summarise(df: pd.DataFrame) -> None:
    print(f"Rows: {len(df):,} | {df['date'].min().date()} to {df['date'].max().date()}\n")
    by = df.groupby(df["date"].dt.year).agg(promo_days=("promo_active", "sum"),
                                             tier1=("promo_tier", lambda s: int((s == 1).sum())),
                                             tier2=("promo_tier", lambda s: int((s == 2).sum())),
                                             lag_1y_promo_days=("lag_1y_promo_active", "sum"))
    print(by.to_string(), "\n")
    print("promo_offer:", df.loc[df["promo_active"] == 1, "promo_offer"].value_counts().to_dict())


def main() -> None:
    aligned = pd.read_parquet(feature_path("calendar_events"),
                              columns=["country", "date", "aligned_date_1y", "aligned_date_2y"])
    df = build_promotions(load_daily(), aligned)
    summarise(df)
    out = feature_path(FEATURE)
    df.to_parquet(out, index=False)
    manifest = append_manifest(FEATURE, df, [promotions_path(), feature_path("calendar_events")], CADENCE)
    print(f"\nSaved → {out}\nManifest → {manifest}")


if __name__ == "__main__":
    main()
