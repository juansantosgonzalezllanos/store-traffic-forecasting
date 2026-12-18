"""
docs/generate_raw_inventory.py

Regenerates docs/RAW_DATA_INVENTORY.md from the files in raw/ (step 1: facts only,
no decisions). Rerun after every data refresh:

    python docs/generate_raw_inventory.py

Paths, header detection and the store master and panel loaders come from data/io.py, the same the pipeline uses.
"""

from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.io import (  # noqa: E402
    REPO_DIR, SCOPE, calendar_path, config_paths, find_header, find_sheet, load_panel_stores, load_store_master, operational_path,
    panel_path, rename_columns, data_root, store_events_path, store_master_path,
)

OUT_FILE = REPO_DIR / "docs" / "RAW_DATA_INVENTORY.md"

_lines: list[str] = []


def w(text: str = "") -> None:
    _lines.append(text)


# ── helpers ───────────────────────────────────────────────────────────────────
def size(path: Path) -> str:
    b = path.stat().st_size
    return f"{b / 1e6:.1f} MB" if b >= 1e6 else f"{b / 1e3:.0f} KB"


def colprofile(df: pd.DataFrame, maxlist: int = 6) -> None:
    n = len(df)
    w("| column | type | non-null | distinct | range or values |")
    w("|---|---|---|---|---|")
    for c in df.columns:
        s = df[c]
        nn = int(s.notna().sum())
        try:
            nu = int(s.nunique(dropna=True))
        except TypeError:
            nu = -1
        rng = ""
        if nn and pd.api.types.is_bool_dtype(s):
            rng = ", ".join(map(str, s.dropna().unique()))
        elif nn and pd.api.types.is_numeric_dtype(s):
            rng = f"{s.min():g} .. {s.max():g}"
        elif nn and pd.api.types.is_datetime64_any_dtype(s):
            rng = f"{s.min().date()} .. {s.max().date()}"
        elif nn:
            vals = [str(x) for x in s.dropna().unique()[:maxlist]]
            rng = ", ".join(vals) + (f", ... (+{nu - maxlist})" if nu > maxlist else "")
        rng = rng[:100].replace("|", "/")
        w(f"| `{c}` | {s.dtype} | {nn:,}/{n:,} | {nu:,} | {rng} |")
    w()


def table(df: pd.DataFrame) -> None:
    w("| " + " | ".join(map(str, df.columns)) + " |")
    w("|" + "---|" * len(df.columns))
    for _, r in df.iterrows():
        w("| " + " | ".join(str(v) for v in r.values) + " |")
    w()


# ── 1. operational ────────────────────────────────────────────────────────────
OP_RENAME = {
    "ISO Year": "iso_year", "Year": "year", "Month Number": "month", "ISO Week": "iso_week",
    "YearWeek": "yearweek", "Day of Week": "dow", "Date": "date",
    "Geography[Store Number]": "store", "Geography[Entity]": "entity",
    "Visits": "vin", "Transactions": "transactions", "Sum of outgoing_visits": "vout",
}


def load_full_export(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, str, int, list[str]]:
    """The whole export (data.io.load_operational keeps only in-scope rows with visits): all rows, the in-scope ones,
    the sheet, the header's row index and the columns as exported."""
    sheet, hdr = find_sheet(path, {"Date", "Visits"})
    df = pd.read_excel(path, sheet_name=sheet, header=hdr)
    original = [str(c) for c in df.columns]
    df = rename_columns(df, OP_RENAME)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"].notna() & df["store"].notna()].copy()
    for c in ["vin", "vout", "transactions"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, df[df["entity"].isin(SCOPE)].copy(), sheet, hdr, original


def section_operational(full: pd.DataFrame, d: pd.DataFrame, sheet: str, hdr: int, cols: list[str],
                        path: Path) -> None:
    w("## 1. Traffic and transactions")
    w()
    w(f"`raw/operational/{path.name}` | sheet `{sheet}` | {size(path)}")
    w()
    w("**Layout quirk:** the sheet name, the rows above the header and the column spelling change with how the export is "
      f"made. In this extract the header is at **row index {hdr}**; the loader finds sheet and header by the columns.")
    w()
    w("Columns as exported: `" + ", ".join(cols) + "`")
    w()
    w(f"The file holds **{len(full):,} rows across {full.entity.nunique()} entities**, "
      f"{full.date.min().date()} to {full.date.max().date()}. In scope: **{len(d):,} rows**.")
    w()
    colprofile(d)

    t = d[d.vin.notna()]
    w("### 1.1 Coverage of the three measures, in scope")
    w()
    w("| measure | non-null rows | % of in-scope rows | distinct stores |")
    w("|---|---|---|---|")
    for lab, c in [("Visits (ingoing)", "vin"), ("Outgoing visits", "vout"), ("Transactions", "transactions")]:
        s = d[d[c].notna()]
        w(f"| {lab} | {len(s):,} | {len(s) / len(d):.1%} | {s.store.nunique()} |")
    w()
    same = int((d.vin.notna() == d.vout.notna()).all())
    w("Ingoing and outgoing " + ("**always arrive together**." if same else "**do not always arrive together**."))
    w()

    w("### 1.2 By entity")
    w()
    w("| entity | rows | stores in file | stores with traffic | traffic rows | transaction rows | first traffic day "
      "| last traffic day |")
    w("|---|---|---|---|---|---|---|---|")
    for e in SCOPE:
        de, te = d[d.entity == e], t[t.entity == e]
        w(f"| **{e}** | {len(de):,} | {de.store.nunique()} | **{te.store.nunique()}** | {len(te):,} | "
          f"{int(de.transactions.notna().sum()):,} | {te.date.min().date()} | {te.date.max().date()} |")
    w(f"| **Total** | **{len(d):,}** | **{d.store.nunique()}** | **{t.store.nunique()}** | **{len(t):,}** | | | |")
    w()

    w("### 1.3 Value distributions where traffic exists")
    w()
    w("| measure | min | p1 | p25 | median | p75 | p99 | max | zeros |")
    w("|---|---|---|---|---|---|---|---|---|")
    for lab, c in [("ingoing", "vin"), ("outgoing", "vout"), ("transactions", "transactions")]:
        s = t[c].dropna()
        q = s.quantile([.01, .25, .5, .75, .99])
        w(f"| {lab} | {s.min():g} | {q[.01]:g} | {q[.25]:g} | {q[.5]:g} | {q[.75]:g} | {q[.99]:g} | {s.max():g} "
          f"| {int((s == 0).sum())} |")
    w()

    w("### 1.4 Ingoing versus outgoing")
    w()
    io = t[(t.vin > 0) | (t.vout > 0)]
    div = (io.vin - io.vout).abs() / ((io.vin + io.vout) / 2)
    w(f"Both present and non-zero on {len(io):,} store-days.")
    w()
    w("| percentile of \\|in-out\\| / average | value |")
    w("|---|---|")
    for p, lab in [(.5, "median"), (.75, "p75"), (.9, "p90"), (.95, "p95"), (.99, "p99")]:
        w(f"| {lab} | {div.quantile(p):.2%} |")
    w()

    w("### 1.5 Store history and gaps")
    w()
    g = t.groupby("store").date.agg(["min", "max", "count"])
    span_days = (g["max"] - g["min"]).dt.days + 1
    missing = int((span_days - g["count"]).sum())
    last = t.date.max()
    w(f"- **{len(g)} stores**, {len(t):,} traffic rows")
    years = span_days / 365.25
    w(f"- Span in years: min {years.min():.2f}, median {years.median():.2f}, max {years.max():.2f}")
    w(f"- Missing days inside each store's own span: **{missing:,}** ({missing / span_days.sum():.2%})")
    w(f"- Still reporting in the last 14 days: **{int((g['max'] > last - pd.Timedelta(days=14)).sum())} of {len(g)}**")
    w()
    yrs = span_days / 365.25
    buckets = pd.cut(yrs, [0, .5, 1, 2, 3, 99], labels=["under 6m", "6m to 1y", "1 to 2y", "2 to 3y", "3y+"],
                     right=False)
    w("| span | stores |")
    w("|---|---|")
    for k, v in buckets.value_counts().sort_index().items():
        w(f"| {k} | {v} |")
    w()

    w("### 1.6 Entities present in the file but out of scope")
    w()
    o = full[~full.entity.isin(SCOPE)]
    w("| entity | rows | stores | stores with traffic |")
    w("|---|---|---|---|")
    for e, ge in o.groupby("entity"):
        w(f"| {e} | {len(ge):,} | {ge.store.nunique()} | {ge[ge.vin.notna()].store.nunique()} |")
    w()


# ── 1.7 panel ─────────────────────────────────────────────────────────────────
def section_panel(d: pd.DataFrame, valid: list[str], path: Path) -> None:
    t = d[d.vin.notna() & d.store.isin(valid)]
    w("### 1.7 The valid-store panel")
    w()
    w(f"`raw/store_master/{path.name}` | {size(path)} | **{len(valid)} stores**, of which **{t.store.nunique()}** "
      "have traffic in this extract.")
    w()
    w("| entity | stores | traffic rows | first day | last day |")
    w("|---|---|---|---|---|")
    for e in SCOPE:
        te = t[t.entity == e]
        w(f"| {e} | {te.store.nunique()} | {len(te):,} | {te.date.min().date()} | {te.date.max().date()} |")
    w(f"| **Total** | **{t.store.nunique()}** | **{len(t):,}** | | |")
    w()
    missing = sorted(set(valid) - set(t.store))
    if missing:
        w(f"On the list but without traffic in this extract: {', '.join(missing)}")
        w()
    impossible = int(((t.vin < t.transactions) | ((t.vin == 0) & (t.transactions > 0))).sum())
    w("Days where ingoing < transactions or ingoing = 0 with transactions > 0: "
      f"**{impossible:,}** ({impossible / len(t):.2%}).")
    w()
    io = t[(t.vin > 0) | (t.vout > 0)].copy()
    io["over10"] = (io.vin - io.vout).abs() / ((io.vin + io.vout) / 2) > 0.10
    share = io.groupby("store").over10.mean().sort_values(ascending=False)
    w("Stores with the highest share of days where in and out differ by more than 10%:")
    w()
    w("| store | share of days |")
    w("|---|---|")
    for s, v in share.head(8).items():
        w(f"| {s} | {v:.1%} |")
    w()


# ── 2. store master ───────────────────────────────────────────────────────────
def printed_line(path: Path) -> str:
    """The master's "Printed: <date>" line, in the report title rows above the header."""
    banner = pd.read_excel(path, header=None, nrows=find_header(path, 0, {"Entity", "Store"}))
    return next((v for v in banner.values.ravel() if isinstance(v, str) and v.startswith("Printed")), "")


def section_store_master(sm: pd.DataFrame, path: Path, printed: str, valid: list[str]) -> None:
    w("## 2. Store master")
    w()
    w(f"`raw/store_master/{path.name}` | {size(path)} | {printed}")
    w()
    w(f"**{len(sm):,} stores, {sm.shape[1]} columns.** One row per store, static snapshot. Report title rows sit "
      "above the header (detected).")
    w()
    v = sm[sm["Store"].isin(valid)]
    w(f"### 2.1 The {len(valid)} panel stores")
    w()
    w(f"{len(v)} of {len(valid)} panel stores found in the master.")
    w()
    fields = [c for c in sm.columns if c not in {"Entity", "Store"}]
    filled = {c: int(v[c].notna().sum()) for c in fields}
    full = [c for c in fields if filled[c] == len(v)]
    w(f"Filled for all {len(v)} stores: " + ", ".join(f"`{c}`" for c in full))
    w()
    w("Partly or not filled: " + ", ".join(f"`{c}` ({filled[c]})" for c in fields if filled[c] < len(v)))
    w()
    for c in ["LocationType", "Store Status"]:
        if c in v:
            w(f"- `{c}`: " + ", ".join(f"{k} ({n})" for k, n in v[c].value_counts().items()))
    w()


# ── 3. store events ───────────────────────────────────────────────────────────
def section_store_events(d: pd.DataFrame, valid: list[str], path: Path) -> None:
    se = pd.read_parquet(path)
    w("## 3. Store events (derived file in raw/)")
    w()
    w(f"`raw/store_master/{path.name}` | {size(path)} | built by `data/sources/build_store_events.py` from the "
      "store master.")
    w("Closure comes from the master's Closing date and Store Status only (never opening hours); refurbishment days "
      "are carried forward between rebuilds.")
    w()
    w(f"**{len(se):,} rows, one per store per day**, {se.date.min().date()} to {se.date.max().date()}, "
      f"{se.store.nunique():,} stores.")
    w()
    p = se[se.store.isin(valid)]
    w(f"On the {len(valid)} panel stores: {len(p):,} store-days, "
      f"**{int(p.store_closed_flag.sum()):,}** flagged closed, "
      f"**{int(p.refurbishment_flag.sum()):,}** flagged refurbishment "
      f"({p[p.refurbishment_flag == 1].store.nunique()} stores).")
    w()
    t = d[d.vin.notna() & (d.vin > 0)][["store", "date"]]
    clash = t.merge(se[se.store_closed_flag == 1][["store", "date"]], on=["store", "date"])
    w(f"Consistency check: store-days with visits > 0 that are flagged closed: **{len(clash):,}** "
      f"({clash.store.nunique()} stores).")
    w()


# ── 4. calendar ───────────────────────────────────────────────────────────────
def section_calendar(path: Path) -> None:
    x = pd.ExcelFile(path)
    w("## 4. Calendar")
    w()
    w(f"`raw/calendar/{path.name}` | {size(path)} | sheets: " + ", ".join(f"`{s}`" for s in x.sheet_names))
    w()
    dc = pd.read_excel(path, sheet_name="Daily Calendar")
    keys = ["Year", "Week", "Date", "YearWeekKey"]
    flags = [c for c in dc.columns if c not in keys]
    dc["Date"] = pd.to_datetime(dc["Date"])
    w(f"### 4a. `Daily Calendar`: {len(dc):,} rows x {dc.shape[1]} columns, "
      f"{dc.Date.min().date()} to {dc.Date.max().date()}")
    w()
    w(f"Keys: {', '.join(f'`{k}`' for k in keys)}. {len(flags)} flag columns.")
    w()
    suffix = pd.Series([c.rsplit("_", 1)[-1] if c.rsplit("_", 1)[-1] in {"dk", "es", "it", "gb", "se"} else "generic"
                        for c in flags])
    w("| suffix | columns |")
    w("|---|---|")
    for k, v in suffix.value_counts().items():
        w(f"| {k} | {v} |")
    w()
    yearly = [c for c in flags if re.search(r"_20\d\d$", c)]
    w(f"Year-suffixed columns (one event split across years): {len(yearly)}, e.g. "
      + ", ".join(f"`{c}`" for c in yearly[:4]))
    w()
    if "Weekly Calendar" in x.sheet_names:
        wk = pd.read_excel(path, sheet_name="Weekly Calendar")
        w(f"### 4b. `Weekly Calendar`: {len(wk):,} rows x {wk.shape[1]} columns. Same flags by ISO week.")
        w()
    if "Holiday Rules" in x.sheet_names:
        hr = pd.read_excel(path, sheet_name="Holiday Rules")
        w(f"### 4c. `Holiday Rules`: {len(hr):,} rows x {hr.shape[1]} columns. Rule engine behind the flags.")
        w()
        for c in ["Rule Type", "Country"]:
            if c in hr:
                w(f"- `{c}`: " + ", ".join(f"{k} ({n})" for k, n in hr[c].value_counts().items()))
        if "Totals Match?" in hr:
            w("- Self-check `Totals Match?`: "
              + ", ".join(f"{k} ({n})" for k, n in hr["Totals Match?"].value_counts().items()))
        w()


# ── 5. promotions ─────────────────────────────────────────────────────────────
def section_promotions(pdir: Path) -> None:
    files = sorted(p for p in pdir.glob("*.xlsx") if not p.name.startswith("~"))
    w("## 5. In-store promotions")
    w()
    if not files:
        w("`raw/promotions/` holds no files.")
        w()
        return
    for path in files:
        x = pd.ExcelFile(path)
        w(f"`raw/promotions/{path.name}` | {size(path)} | sheets: " + ", ".join(f"`{s}`" for s in x.sheet_names))
        w()
        for s in x.sheet_names:
            df = pd.read_excel(path, sheet_name=s)
            if "Date" in df:
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            w(f"### Sheet `{s}`: {len(df):,} rows, columns: " + ", ".join(f"`{c}`" for c in df.columns))
            w()
            if "promo_type" in df:
                on = df[df.promo_type.notna()]
                w(f"Rows with a promotion: **{len(on):,} of {len(df):,}** ({len(on) / len(df):.0%}).")
                w()
                cols = [c for c in ["promo_type", "Offer", "Tier"] if c in df]
                summary = (on.groupby(cols, dropna=False).size().reset_index(name="rows")
                           .sort_values("rows", ascending=False))
                table(summary.head(10))
                if "Tier" in df:
                    tiers = df.Tier.value_counts(dropna=False).sort_index()
                    w("Tier: " + ", ".join(f"{k} ({n:,})" for k, n in tiers.items()))
                    w()
                if "Date" in df:
                    yr = on.groupby(on.Date.dt.year).size()
                    w("Promotion rows per year: " + ", ".join(f"{k}: {v}" for k, v in yr.items()))
                    w()


# ── 6. sources not used ───────────────────────────────────────────────────────
# Decided out in VARIABLE_DECISIONS.md, so only listed, never profiled
NOT_USED = {"campaigns": "campaign slot dropped", "weather": "under 0.2% of variance",
            "macro": "no future values / no signal",
            "benchmark_index": "no future values (an external footfall index, for reporting only)"}


def section_not_used(raw: dict[str, Path]) -> None:
    w("## 6. Sources not used")
    w()
    w("| folder | files | why not used |")
    w("|---|---|---|")
    for key, why in NOT_USED.items():
        p = raw.get(key)
        files = (sorted(f"{f.name} ({size(f)})" for f in p.iterdir() if f.is_file() and f.name != ".gitkeep")
                 if p and p.exists() else [])
        w(f"| `raw/{key}/` | {', '.join(files) or 'none'} | {why} |")
    w()


def section_absent(root: Path, raw: dict[str, Path]) -> None:
    w("## 7. Empty or absent")
    w()
    w("| path | state |")
    w("|---|---|")
    for key, p in raw.items():
        if not p.exists():
            w(f"| `raw/{key}/` | does not exist |")
        elif not [f for f in p.iterdir() if f.name != ".gitkeep"]:
            w(f"| `raw/{p.name}/` | exists, empty |")
    for p in sorted((root / "raw").iterdir()):
        if p.is_dir() and p not in raw.values():
            w(f"| `raw/{p.name}/` | exists but not in `config/paths.yaml` |")
    w()
    for sub in ["processed", "models", "outputs"]:
        files = ([f for f in (root / sub).rglob("*") if f.is_file() and f.name != ".gitkeep"]
                 if (root / sub).exists() else [])
        w(f"- `{sub}/`: {len(files)} files")
    w()


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    root = data_root()
    raw = {k: root / v for k, v in config_paths()["raw"].items()}
    full, d, sheet, hdr, cols = load_full_export(operational_path())
    valid = load_panel_stores()

    w("# Raw Data Inventory")
    w()
    w("Everything in `raw/`, exactly as it is. **Generated by `docs/generate_raw_inventory.py` on "
      f"{date.today()}**, not written by hand.")
    w(f"Traffic extract ends **{full.date.max().date()}**.")
    w()
    w("**This document makes no decisions.** Which variables we use is in `VARIABLE_DECISIONS.md`; why the pipeline "
      "is built as it is, in `DECISIONS.md`.")
    w()
    w(f"Scope: **{', '.join(SCOPE)}**. Figures in §1 cover every in-scope store with a sensor; §1.7 narrows to the "
      "valid-store panel.")
    w()
    w("| § | Source |")
    w("|---|---|")
    for n, s in enumerate(["Traffic, outgoing, transactions (+ panel)", "Store master", "Store events (derived)",
                           "Calendar",
                           "In-store promotions", "Sources not used", "Empty or absent"], 1):
        w(f"| {n} | {s} |")
    w()
    w("---")
    w()
    section_operational(full, d, sheet, hdr, cols, operational_path())
    section_panel(d, valid, panel_path())
    section_store_master(load_store_master(), store_master_path(), printed_line(store_master_path()), valid)
    section_store_events(d, valid, store_events_path())
    section_calendar(calendar_path())
    section_promotions(raw["promotions"])
    section_not_used(raw)
    section_absent(root, raw)

    OUT_FILE.write_text("\n".join(_lines), encoding="utf-8")
    print(f"Wrote {OUT_FILE} ({len(_lines)} lines)")


if __name__ == "__main__":
    main()
