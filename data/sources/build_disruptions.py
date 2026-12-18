"""
data/sources/build_disruptions.py

Keeps raw/calendar/disruptions.xlsx (agreed 2026-11-20, Juan): people fill the white columns of the Events sheet,
this script checks them and fills the rest. F1 then labels the days of the events marked use_in_model = Y.

    python data/sources/build_disruptions.py      # after editing the file, then rebuild F1 onward

Like build_store_events.py it runs before F1: F1 reads the stores it fills. It measures on the latest F1 and F2
builds, so an event on the newest days is measured once F1 holds them (run it again after the next rebuild).

People fill   event_id, entity, date_from, date_to, cause, description, scope (Entity / Region / City), area,
              stores (blank = every store of the entity), status (Observed / Announced), use_in_model (Y),
              adjust (the % applied to the forecast, modelling/adjustments.py; blank = none), source, note
Code fills    stores, for Region / City events left blank (from `area`, matched on the Stores sheet); and the grey
              columns: days, days_measured, impact_avg, impact_worst, worst_date, visits_lost, suggested, overlaps_with,
              suggested_adjust, suggested_from; the Days sheet (one row per event and day) and the Stores sheet
              (lookup: city, region, location type)
Impact        per store-day, usual = median of the store's previous 4 clean same-weekday days. Per event-day: the
              affected stores' visits / usual, against a comparison that was not hit: the entity's other stores when
              stores are listed, else the other four entities (median). impact = affected / comparison - 1;
              visits_lost = usual x comparison movement - actual. A disruption day F1 already labels is measured on
              its raw visits; it never enters a usual level
suggested     Y: observed, at most 10 days, impact_avg below the 5% tail of ordinary days. A hint; use_in_model is
              the decision and is never changed here
suggested_adjust  for Announced events (step 7e, Juan 2026-11-26): the median impact_avg of earlier observed events of
              the same entity, cause and reach (national = scope Entity, local = Region / City), else of the same cause
              and reach in any entity, at least 3 events; only for general strikes, floods and heavy rain, 0 for every
              other cause (experiments/step7e_announced.py: replayed on 178 past events, a suggestion beat no adjustment
              only for these three causes, and not overall). A hint; `adjust` is the decision and is never changed here
The file is rewritten in place; the previous version is kept as disruptions_backup.xlsx.
"""

from __future__ import annotations

import re
import shutil
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.io import disruptions_path, feature_path, load_panel_stores, load_store_master, split_list  # noqa: E402

ENTITIES = ["DK01", "ES01", "GB01", "IT01", "SE01"]
CAUSES = ["General strike", "Transport strike", "Transport closure", "Protest / unrest", "Storm", "Heavy rain",
          "Snow / cold", "Heat", "Flooding", "Power outage", "Other"]
SCOPES = ["Entity", "Region", "City"]
STATUSES = ["Observed", "Announced"]
FILLED = ["event_id", "entity", "date_from", "date_to", "cause", "description", "scope", "area", "stores", "status",
          "use_in_model", "adjust", "source", "note"]
COMPUTED = ["days", "days_measured", "impact_avg", "impact_worst", "worst_date", "visits_lost", "suggested",
            "overlaps_with", "suggested_adjust", "suggested_from"]
ADJUST_CAUSES = ["General strike", "Flooding", "Heavy rain"]   # the causes a suggestion helped for (step 7e)
ADJUST_MIN_EVENTS = 3
DAY_COLS = ["event_id", "entity", "date", "weekday", "public_holiday", "stores_measured", "visits", "expected_visits",
            "visits_lost", "change_vs_usual", "comparison_change", "impact", "compared_with"]
SUGGEST_MAX_DAYS = 10
USUAL_WEEKS, USUAL_MIN = 4, 3

# Region of a store from its postal code, named as people write them in `area`
ES_REGION = {  # province = first 2 digits of the 5-digit code (the master drops the leading zero)
    **dict.fromkeys(["04", "11", "14", "18", "21", "23", "29", "41"], "Andalucía"),
    **dict.fromkeys(["22", "44", "50"], "Aragón"), "33": "Asturias", "07": "Illes Balears",
    **dict.fromkeys(["35", "38"], "Canarias"), "39": "Cantabria",
    **dict.fromkeys(["05", "09", "24", "34", "37", "40", "42", "47", "49"], "Castilla y León"),
    **dict.fromkeys(["02", "13", "16", "19", "45"], "Castilla-La Mancha"),
    **dict.fromkeys(["08", "17", "25", "43"], "Cataluña"), **dict.fromkeys(["03", "12", "46"], "Comunitat Valenciana"),
    **dict.fromkeys(["06", "10"], "Extremadura"), **dict.fromkeys(["15", "27", "32", "36"], "Galicia"),
    "28": "Comunidad de Madrid", "30": "Región de Murcia", "31": "Navarra",
    **dict.fromkeys(["01", "20", "48"], "País Vasco"), "26": "La Rioja",
}
IT_REGION = {  # CAP first 2 digits (Mantova 46 is Lombardia, Rovigo 45 Veneto, Piacenza 29 Emilia-Romagna)
    **dict.fromkeys(["00", "01", "02", "03", "04"], "Lazio"), **dict.fromkeys(["05", "06"], "Umbria"),
    **dict.fromkeys(["07", "08", "09"], "Sardegna"), **dict.fromkeys(["10", "12", "13", "14", "15", "28"], "Piemonte"),
    "11": "Valle d'Aosta", **dict.fromkeys(["16", "17", "18", "19"], "Liguria"),
    **dict.fromkeys(["20", "21", "22", "23", "24", "25", "26", "27", "46"], "Lombardia"),
    **dict.fromkeys(["30", "31", "32", "35", "36", "37", "45"], "Veneto"),
    **dict.fromkeys(["33", "34"], "Friuli-Venezia Giulia"), **dict.fromkeys(["38", "39"], "Trentino-Alto Adige"),
    **dict.fromkeys(["29", "40", "41", "42", "43", "44", "47", "48"], "Emilia-Romagna"),
    **dict.fromkeys([str(i) for i in range(50, 60)], "Toscana"), **dict.fromkeys(["60", "61", "62", "63"], "Marche"),
    **dict.fromkeys(["64", "65", "66", "67"], "Abruzzo"),
    **dict.fromkeys(["70", "71", "72", "73", "74", "76"], "Puglia"),
    **dict.fromkeys(["75", "85"], "Basilicata"), **dict.fromkeys(["80", "81", "82", "83", "84"], "Campania"),
    "86": "Molise", **dict.fromkeys(["87", "88", "89"], "Calabria"),
    **dict.fromkeys([str(i) for i in range(90, 99)], "Sicilia"),
}
GB_REGION = {  # postcode area -> ONS region
    **dict.fromkeys(["E", "EC", "N", "NW", "SE", "SW", "W", "WC", "BR", "CR", "EN", "HA", "IG", "KT", "RM", "SM",
                     "TW", "UB"], "Greater London"),
    **dict.fromkeys(["BN", "CT", "DA", "GU", "HP", "ME", "MK", "OX", "PO", "RG", "RH", "SL", "SO", "TN"],
                    "South East England"),
    **dict.fromkeys(["BA", "BH", "BS", "DT", "EX", "GL", "PL", "SN", "SP", "TA", "TQ", "TR"], "South West England"),
    **dict.fromkeys(["AL", "CB", "CM", "CO", "IP", "LU", "NR", "PE", "SG", "SS"], "East of England"),
    **dict.fromkeys(["DE", "LE", "LN", "NG", "NN"], "East Midlands"),
    **dict.fromkeys(["B", "CV", "DY", "HR", "ST", "SY", "TF", "WR", "WS", "WV"], "West Midlands"),
    **dict.fromkeys(["BD", "DN", "HD", "HG", "HU", "HX", "LS", "S", "WF", "YO"], "Yorkshire and the Humber"),
    **dict.fromkeys(["BB", "BL", "CA", "CH", "CW", "FY", "L", "LA", "M", "OL", "PR", "SK", "WA", "WN"],
                    "North West England"),
    **dict.fromkeys(["DH", "DL", "NE", "SR", "TS"], "North East England"),
    **dict.fromkeys(["AB", "DD", "DG", "EH", "FK", "G", "HS", "IV", "KA", "KW", "KY", "ML", "PA", "PH", "TD", "ZE"],
                    "Scotland"),
    **dict.fromkeys(["CF", "LD", "LL", "NP", "SA"], "Wales"),
}
SE_REGION = {  # postal code first 2 digits -> län
    **dict.fromkeys([str(i) for i in range(10, 20)], "Stockholms län"),
    **dict.fromkeys([str(i) for i in range(20, 30)], "Skåne län"),
    **dict.fromkeys([str(i) for i in range(40, 48)], "Västra Götalands län"),
    **dict.fromkeys(["58", "59", "60", "61"], "Östergötlands län"), **dict.fromkeys(["74", "75"], "Uppsala län"),
    **dict.fromkeys(["80", "81", "82"], "Gävleborgs län"), **dict.fromkeys(["95", "96", "97", "98"], "Norrbottens län"),
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", s)


def region_of(entity: str, postal_code: str) -> str | None:
    code = re.sub(r"\.0$", "", str(postal_code).strip().upper())
    if entity in ("ES01", "IT01"):
        return (ES_REGION if entity == "ES01" else IT_REGION).get(code.replace(" ", "").zfill(5)[:2])
    if entity == "GB01":
        area = re.match(r"[A-Z]+", code)
        return GB_REGION.get(area.group(0)) if area else None
    if entity == "SE01":
        return SE_REGION.get(code.replace(" ", "")[:2])
    return None


def store_lookup(master: pd.DataFrame, panel: list[str]) -> pd.DataFrame:
    m = master[master["Store"].isin(panel)]
    out = pd.DataFrame({"store": m["Store"], "entity": m["Entity"], "name": m["StoreName"], "city": m["StoreCity"],
                        "region": [region_of(e, p) for e, p in zip(m["Entity"], m["PostalCode"])],
                        "location_type": m["LocationType"], "status": m["Store Status"],
                        "closing_date": m["Closing date"]})
    return out.sort_values("store").reset_index(drop=True)


def check_and_fill(ev: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Check what people filled; fill `stores` of Region / City events from `area`. Raises on anything wrong."""
    ev = ev.copy()
    for c in ["date_from", "date_to"]:
        ev[c] = pd.to_datetime(ev[c], errors="coerce")
    for c in ["use_in_model", "stores", "area", "scope", "status", "cause", "entity", "event_id"]:
        ev[c] = ev[c].fillna("").astype(str).str.strip()
    ev["use_in_model"] = ev["use_in_model"].str.upper()
    errors = []
    raw_adjust = ev["adjust"] if "adjust" in ev else pd.Series(np.nan, index=ev.index)   # added 2026-11-26
    ev["adjust"] = pd.to_numeric(raw_adjust, errors="coerce")
    typed = raw_adjust.notna() & (raw_adjust.astype(str).str.strip() != "")
    bad = ev.loc[(typed & ev["adjust"].isna()) | (ev["adjust"].abs() >= 1), "event_id"].tolist()
    if bad:
        errors.append(f"adjust must be a % between -100% and +100% (type -12% or -0.12): {bad}")
    dup = ev.loc[ev["event_id"].duplicated(keep=False) | (ev["event_id"] == ""), "event_id"]
    if len(dup):
        errors.append(f"event_id missing or repeated: {sorted(set(dup))}")
    checks = {"entity": ENTITIES, "cause": CAUSES, "scope": SCOPES, "status": STATUSES, "use_in_model": ["Y", ""]}
    for col, allowed in checks.items():
        bad = ev.loc[~ev[col].isin(allowed), "event_id"].tolist()
        if bad:
            errors.append(f"{col} not one of {allowed}: {bad}")
    bad = ev.loc[ev["date_from"].isna() | ev["date_to"].isna() | (ev["date_to"] < ev["date_from"]), "event_id"]
    if len(bad):
        errors.append(f"dates missing or date_to before date_from: {bad.tolist()}")
    known = dict(zip(stores["store"], stores["entity"]))
    for i, e in ev.iterrows():
        listed = split_list(e["stores"])
        if e["scope"] == "Entity" and listed:
            errors.append(f"{e['event_id']}: scope Entity means every store; leave stores blank or use Region / City")
        if e["scope"] in ("Region", "City") and not listed:
            names = {norm(a) for a in split_list(e["area"])}
            col = "region" if e["scope"] == "Region" else "city"
            s = stores[(stores["entity"] == e["entity"]) & stores[col].map(norm).isin(names)]
            if s.empty:
                errors.append(f"{e['event_id']}: no {e['entity']} store in {col} '{e['area']}' (see the Stores sheet)")
            listed = sorted(s["store"])
        wrong = [s for s in listed if known.get(s) != e["entity"]]
        if wrong:
            errors.append(f"{e['event_id']}: stores not in {e['entity']}: {wrong}")
        ev.at[i, "stores"] = ", ".join(listed)
    if errors:
        raise ValueError("disruptions.xlsx needs fixing:\n  " + "\n  ".join(errors))
    return ev


def store_days(f1: pd.DataFrame) -> pd.DataFrame:
    """Per store-day with a measurable count: visits and the usual level, the median of the store's previous
    USUAL_WEEKS clean same-weekday days (target days only, so no disruption day sets it)."""
    f1 = f1.sort_values(["store", "date"]).assign(weekday=lambda d: d["date"].dt.weekday)
    clean = f1[f1["is_target"] == 1][["store", "weekday", "date", "visits_raw"]].copy()
    clean["usual"] = clean.groupby(["store", "weekday"])["visits_raw"].transform(
        lambda s: s.rolling(USUAL_WEEKS, min_periods=USUAL_MIN).median())
    measurable = f1[(f1["is_target"] == 1) | (f1["state_reason"] == "disruption")].copy()
    measurable["v"] = measurable["visits_raw"]
    # The usual level as it stood the day before: the latest clean same-weekday reading strictly earlier
    out = pd.merge_asof(measurable.sort_values("date"),
                        clean[["store", "weekday", "date", "usual"]].sort_values("date"),
                        on="date", by=["store", "weekday"], allow_exact_matches=False)
    return out.dropna(subset=["v", "usual"])[["store", "entity", "date", "v", "usual"]]


def entity_ratios(sd: pd.DataFrame) -> pd.DataFrame:
    e = sd.groupby(["entity", "date"])[["v", "usual"]].sum()
    return (e["v"] / e["usual"]).unstack("entity")


def measure(ev: pd.DataFrame, sd: pd.DataFrame, holidays: set) -> pd.DataFrame:
    """One row per event and day: the affected stores against the comparison."""
    ratio = entity_ratios(sd)
    by_day = dict(tuple(sd.groupby("date")))
    rows = []
    for e in ev.itertuples():
        listed = split_list(e.stores)
        for d in pd.date_range(e.date_from, e.date_to):
            rec = {"event_id": e.event_id, "entity": e.entity, "date": d, "weekday": d.strftime("%a"),
                   "public_holiday": "Y" if (e.entity[:2].lower(), d) in holidays else ""}
            day = by_day.get(d)
            day = day[day["entity"] == e.entity] if day is not None else None
            a = (day[day["store"].isin(listed)] if listed else day) if day is not None else None
            if a is None or a.empty:
                rows.append(rec)
                continue
            if listed:
                c = day[~day["store"].isin(listed)]
                comp = c["v"].sum() / c["usual"].sum() if len(c) else np.nan
                basis = "other stores in the entity"
            else:
                comp = ratio.loc[d].drop(e.entity, errors="ignore").median() if d in ratio.index else np.nan
                basis = "other entities"
            if not np.isfinite(comp) or comp <= 0:
                # Review fix D1: no comparison that day (every store listed, or no other entity with data): the day
                # is reported as not measurable instead of stopping the run on round(NaN)
                rows.append(rec | {"stores_measured": len(a), "visits": round(a["v"].sum()),
                                   "compared_with": "none that day: not measurable"})
                continue
            expected = a["usual"].sum() * comp
            rec |= {"stores_measured": len(a), "visits": round(a["v"].sum()), "expected_visits": round(expected),
                    "visits_lost": round(expected - a["v"].sum()),
                    "change_vs_usual": a["v"].sum() / a["usual"].sum() - 1,
                    "comparison_change": comp - 1, "impact": (a["v"].sum() / a["usual"].sum()) / comp - 1,
                    "compared_with": basis}
            rows.append(rec)
    return pd.DataFrame(rows, columns=DAY_COLS)


def normal_spread(sd: pd.DataFrame, event_days: set, holidays: set) -> pd.Series:
    """Entity vs the other four on days with no listed event and no public holiday."""
    r = entity_ratios(sd)
    rel = (r / pd.DataFrame({e: r.drop(columns=e).median(axis=1) for e in r.columns}) - 1)
    rel = rel.rename_axis(index="date", columns="entity").stack().rename("rel").reset_index()
    keep = [(e, d) not in event_days and (e[:2].lower(), d) not in holidays for e, d in zip(rel["entity"], rel["date"])]
    return rel.loc[keep, "rel"]


def summarise(ev: pd.DataFrame, days: pd.DataFrame, tail: float) -> pd.DataFrame:
    m = days.dropna(subset=["impact"])
    g = m.groupby("event_id")
    worst = m.loc[g["impact"].idxmin(), ["event_id", "date", "impact"]].set_index("event_id")
    s = pd.DataFrame({"days_measured": g.size(), "impact_avg": g["impact"].mean(),
                      "visits_lost": g["visits_lost"].sum()})
    s = s.join(worst.rename(columns={"date": "worst_date", "impact": "impact_worst"}))
    ev = ev.drop(columns=[c for c in COMPUTED if c in ev], errors="ignore").join(s, on="event_id")
    ev["days"] = (ev["date_to"] - ev["date_from"]).dt.days + 1
    ev["days_measured"] = ev["days_measured"].fillna(0).astype(int)
    ev["suggested"] = np.where((ev["status"] == "Observed") & (ev["days"] <= SUGGEST_MAX_DAYS)
                               & (ev["impact_avg"] <= tail), "Y", "")
    ev["overlaps_with"] = [", ".join(ev.loc[(ev["entity"] == r.entity) & (ev["event_id"] != r.event_id)
                                            & (ev["date_from"] <= r.date_to) & (ev["date_to"] >= r.date_from),
                                            "event_id"]) for r in ev.itertuples()]
    ev = suggest_adjust(ev)
    return ev[FILLED + COMPUTED].sort_values(["date_from", "entity", "event_id"]).reset_index(drop=True)


def reach(scope: str) -> str:
    return "national" if scope == "Entity" else "local"


def suggest_adjust(ev: pd.DataFrame) -> pd.DataFrame:
    """suggested_adjust / suggested_from for Announced events, from observed events that ended before each starts:
    the median impact_avg of the same entity + cause + reach, else the same cause + reach in any entity (at least
    ADJUST_MIN_EVENTS). Causes outside ADJUST_CAUSES get 0: replayed on past events, no suggestion beat doing nothing
    for them (experiments/step7e_announced.py)."""
    ev = ev.assign(suggested_adjust=np.nan, suggested_from="", _reach=ev["scope"].map(reach))
    seen = ev[(ev["status"] == "Observed") & ev["impact_avg"].notna()]
    for i, e in ev[ev["status"] == "Announced"].iterrows():
        past = seen[(seen["date_to"] < e["date_from"]) & (seen["cause"] == e["cause"])
                    & (seen["_reach"] == e["_reach"])]
        what = f"{e['cause'].lower()}, {e['_reach']}"
        pools = [(past[past["entity"] == e["entity"]], f"{e['entity']} {what}"), (past, f"{what}, any entity")]
        pool, label = next(((p, lb) for p, lb in pools if len(p) >= ADJUST_MIN_EVENTS), pools[1])
        imp = pool["impact_avg"]
        stats = (f"{label}: {len(imp)} past events, median {imp.median():+.1%} (from {imp.min():+.1%} to "
                 f"{imp.max():+.1%})") if len(imp) else f"{label}: no past events measured"
        if e["cause"] not in ADJUST_CAUSES:
            ev.at[i, "suggested_adjust"] = 0.0
            ev.at[i, "suggested_from"] = f"No adjustment: past events of this cause did not beat none. {stats}"
        elif len(imp) < ADJUST_MIN_EVENTS:
            ev.at[i, "suggested_adjust"] = 0.0
            ev.at[i, "suggested_from"] = f"No adjustment: fewer than {ADJUST_MIN_EVENTS} past events. {stats}"
        else:
            ev.at[i, "suggested_adjust"] = round(float(imp.median()), 3)
            ev.at[i, "suggested_from"] = stats
    return ev.drop(columns="_reach")


def announced_in_data(ev: pd.DataFrame, data_end: pd.Timestamp) -> list[str]:
    """Announced events whose first day is already in the data: to check and set to Observed."""
    return ev.loc[(ev["status"] == "Announced") & (ev["date_from"] <= data_end), "event_id"].tolist()


def readme(q: pd.Series) -> pd.DataFrame:
    lines = [
        ["Disruptions: days our stores could not trade normally for an outside cause"],
        [""],
        ["What it is for", "Days of events marked use_in_model = Y are labelled 'disruption' in F1: not a training "
                           "target (raw counts kept), so they do not set a store's recent level or next year's "
                           "'same day last year'. Only past days are labelled. Events with an adjust % change the "
                           "forecast after the model (adjusted_visits in the forecast Excel; the model's own visits "
                           "are kept): fill adjust, run this script, then python modelling/adjustments.py --run "
                           "<run id> to apply it to a forecast run. Announced events are never a model input."],
        ["How to update", "Add or edit rows in Events (white columns only), save, close the file, then run "
                          "python data/sources/build_disruptions.py. It checks the rows, fills stores for Region / "
                          "City events and recomputes the grey columns and the Days and Stores sheets on the latest "
                          "data build. The previous version is kept as disruptions_backup.xlsx. Then rebuild F1 "
                          "onward. An event on the newest days is measured after the next data rebuild."],
        ["History", "2026-11-20: built from a research list of 233 events (severity scores replaced by impact "
                    "measured on our traffic; virus surges, air travel, events > 14 days and regions without a "
                    "store dropped)."],
        [""],
        ["Columns you fill (white)", ""],
        ["event_id", "DIS-#### , the next free number"],
        ["entity", ", ".join(ENTITIES)],
        ["date_from / date_to", "First and last day (the same date for a one-day event)"],
        ["cause", ", ".join(CAUSES)],
        ["description", "Short: what happened, where"],
        ["scope", "Entity (every store), Region or City"],
        ["area", "For Region / City: names as in the Stores sheet (region or city), separated by ;"],
        ["stores", "Store codes, separated by commas. Leave blank: Entity = every store; Region / City = filled "
                   "from area by the script"],
        ["status", "Observed (it happened) or Announced (planned)"],
        ["use_in_model", "Y = label these days in the model. Your decision; the script never changes it"],
        ["adjust", "The % to change the forecast by on the event's days and stores (-12% = 12% fewer visits); blank = "
                   "no adjustment. Your decision, usually for Announced events, guided by suggested_adjust; kept after "
                   "the event (compare it with impact_avg). The script never changes it"],
        ["source / note", "Link and anything worth keeping"],
        [""],
        ["Columns computed (grey)", ""],
        ["days / days_measured", "Calendar days of the event / days with traffic to measure"],
        ["impact_avg / impact_worst / worst_date", "Affected stores' visits vs their usual level (median of the "
                                                   "previous 4 clean same weekdays), relative to stores that were not "
                                                   "hit: the entity's other stores when stores are listed, else the "
                                                   "other four entities. -0.20 = 20% below what was expected"],
        ["visits_lost", "Expected visits minus actual, over the measured days"],
        ["suggested", f"Y when observed, at most {SUGGEST_MAX_DAYS} days and impact_avg below {q[0.05]:+.0%} (the "
                      "5% tail of ordinary days). A hint for use_in_model"],
        ["overlaps_with", "Other events in the same entity on overlapping days: they share the measured days"],
        ["suggested_adjust / suggested_from", "Announced events only: the median impact of earlier observed events of "
                                              "the same entity, cause and reach (national or local), else the same "
                                              "cause and reach in any entity, at least 3 events. Only for "
                                              f"{', '.join(c.lower() for c in ADJUST_CAUSES)}; 0 for other causes: "
                                              "replayed on 178 past events (2026-11-26), a suggestion beat no "
                                              "adjustment only for these three, and not overall. suggested_from "
                                              "says which events and their spread. A hint for adjust"],
        [""],
        ["How big is big?", f"On ordinary days (no event, no public holiday) an entity is between {q[0.05]:+.0%} and "
                            f"{q[0.95]:+.0%} of the other four 90% of the time ({q[0.10]:+.0%} / {q[0.90]:+.0%} "
                            "80% of the time). An impact inside that range cannot be told apart from noise."],
        ["Caution", "Public holidays (flagged in Days) and the Christmas-January turn weaken the measure. An event "
                    "on one or two stores is measured on those stores only, so it is far noisier."],
    ]
    return pd.DataFrame(lines)


def write(path: Path, ev: pd.DataFrame, days: pd.DataFrame, stores: pd.DataFrame, notes: pd.DataFrame) -> None:
    if path.exists():
        shutil.copy2(path, path.with_name("disruptions_backup.xlsx"))
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        ev.to_excel(xw, sheet_name="Events", index=False)
        notes.to_excel(xw, sheet_name="ReadMe", index=False, header=False)
        days.to_excel(xw, sheet_name="Days", index=False)
        stores.to_excel(xw, sheet_name="Stores", index=False)
    style(path)


def format_columns(ws: Worksheet, formats: dict[str, str]) -> None:
    """Number format per column name (the header is row 1)."""
    names = [c.value for c in ws[1]]
    for name, f in formats.items():
        for r in range(2, ws.max_row + 1):
            ws.cell(r, names.index(name) + 1).number_format = f


def style(path: Path) -> None:
    wb = load_workbook(path)
    grey, head = PatternFill("solid", fgColor="E7E6E6"), PatternFill("solid", fgColor="1F3864")
    for ws in wb.worksheets:
        if ws.title != "ReadMe":
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for c in ws[1]:
                c.font, c.fill = Font(bold=True, color="FFFFFF"), head
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(10, width + 2), 60)
    rd = wb["ReadMe"]
    rd["A1"].font = Font(bold=True, size=14)
    rd.column_dimensions["A"].width, rd.column_dimensions["B"].width = 38, 120
    for row in rd.iter_rows():
        if row[0].value and (len(row) < 2 or not row[1].value):
            row[0].font = Font(bold=True)
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ev = wb["Events"]
    names = [c.value for c in ev[1]]
    first_computed = names.index(COMPUTED[0])
    pct, date = "+0.0%;-0.0%", "yyyy-mm-dd"
    for row in ev.iter_rows(min_row=2, min_col=first_computed + 1):
        for c in row:
            c.fill = grey
    format_columns(ev, {"date_from": date, "date_to": date, "worst_date": date, "impact_avg": pct, "impact_worst": pct,
                        "visits_lost": "#,##0", "adjust": pct, "suggested_adjust": pct})
    for name, w in {"description": 45, "note": 50, "source": 30, "stores": 30, "area": 22,
                    "suggested_from": 60}.items():
        ev.column_dimensions[get_column_letter(names.index(name) + 1)].width = w
    lists = {"entity": ENTITIES, "cause": CAUSES, "scope": SCOPES, "status": STATUSES, "use_in_model": ["Y"]}
    for name, values in lists.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
        ev.add_data_validation(dv)
        col = get_column_letter(names.index(name) + 1)
        dv.add(f"{col}2:{col}2000")
    format_columns(wb["Days"], {"date": date, "change_vs_usual": pct, "comparison_change": pct, "impact": pct,
                                "visits": "#,##0", "expected_visits": "#,##0", "visits_lost": "#,##0"})
    format_columns(wb["Stores"], {"closing_date": date})
    wb.save(path)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    path = disruptions_path()
    ev = pd.read_excel(path, sheet_name="Events")
    if "adjust" not in ev:   # column added 2026-11-26 (step 7e)
        ev["adjust"] = np.nan
    missing = [c for c in FILLED if c not in ev]
    if missing:
        raise ValueError(f"Events sheet lacks columns {missing}")
    stores = store_lookup(load_store_master(), load_panel_stores())
    ev = check_and_fill(ev[FILLED], stores)

    if not feature_path("operational_clean").exists():   # a first run on new data: F1 is built after this step
        for c in COMPUTED:
            ev[c] = np.nan
        notes = pd.DataFrame([["Disruptions"], ["Checked; impact not measured yet: F1 does not exist. Run this script "
                                                "again after the first build of F1 and F2."]])
        write(path, ev, pd.DataFrame(columns=DAY_COLS), stores, notes)
        print(f"{len(ev)} events checked; not measured (no F1 yet). Saved → {path}")
        return

    f1 = pd.read_parquet(feature_path("operational_clean"),
                         columns=["store", "entity", "date", "visits_raw", "is_target", "state_reason"])
    cal = pd.read_parquet(feature_path("calendar_events"),
                          columns=["country", "date", "is_public_holiday"])
    holidays = set(zip(*cal.loc[cal["is_public_holiday"] == 1, ["country", "date"]].T.values))
    sd = store_days(f1)
    days = measure(ev, sd, holidays)
    event_days = {(r.entity, d) for r in ev.itertuples() for d in pd.date_range(r.date_from, r.date_to)}
    q = normal_spread(sd, event_days, holidays).quantile([0.05, 0.10, 0.90, 0.95])
    ev = summarise(ev, days, q[0.05])
    days = days.sort_values(["date", "entity", "event_id"])
    try:
        write(path, ev, days, stores, readme(q))
    except PermissionError:
        raise SystemExit(f"Cannot write {path}: close it in Excel and run again") from None

    marked = ev[ev["use_in_model"] == "Y"]
    print(f"{len(ev)} events ({(ev['status'] == 'Observed').sum()} observed, {(ev['status'] == 'Announced').sum()} "
          f"announced); use_in_model = Y: {len(marked)}; suggested: {(ev['suggested'] == 'Y').sum()}, of which not "
          f"marked: {((ev['suggested'] == 'Y') & (ev['use_in_model'] != 'Y')).sum()}")
    print(f"Ordinary-day spread, entity vs the other four: p5 {q[0.05]:+.1%}, p95 {q[0.95]:+.1%}")
    ann = ev[ev["status"] == "Announced"]
    for e in ann.itertuples():
        print(f"  {e.event_id} {e.entity} {e.date_from.date()} {e.cause}: suggested {e.suggested_adjust:+.1%}, "
              f"adjust {'-' if pd.isna(e.adjust) else f'{e.adjust:+.1%}'}")
    late = announced_in_data(ev, f1["date"].max())
    if late:
        print(f"WARNING Announced but already in the data (to {f1['date'].max().date()}): {', '.join(late)}. "
              "Check what happened and set status to Observed")
    print(f"Saved → {path} (previous version → disruptions_backup.xlsx)")


if __name__ == "__main__":
    main()
