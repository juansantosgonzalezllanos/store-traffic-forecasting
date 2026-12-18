"""
data/io.py

Shared loaders and paths for pipeline scripts. Import with the repo root on
sys.path: `from data.io import ...`.

- check_python(): stops on Python older than MIN_PYTHON (3.12), run when this module loads: every script does
- data_root(): DATA_ROOT from the environment or .env, else the bundled sample (data/sample/)
- raw_dir() / processed_dir() / output_dir() / models_dir(): folders from config/paths.yaml
- operational_path(), store_master_path(), panel_path(), store_events_path(), calendar_path(), disruptions_path(),
  promotions_path(), feature_path(name), canonical_path(): every input and table file, named only here (review fix F5)
- models_config() / bands() / horizon_days(): config/models.yaml, and its horizon bands (the one definition the
  whole pipeline reads, review fix C8, 2026-12-10)
- load_operational(): Power BI traffic export, in-scope entities, sheet and header detected
- find_sheet() / find_header() / rename_columns(): sheet, header row and column names matched by the column names,
  ignoring case and outer brackets (the export's spelling changes with how it is made: Visits / visits, 2026-12-09;
  [visits] on sheet Sheet3 from a DAX query, 2026-12-16)
- load_panel_stores(): ValidTrafficStoreList
- load_store_master(): StoreMasterData, header detected, date columns parsed
- append_manifest(): one row per build in processed/<folder>/_manifest.csv (features or canonical)
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # .env is optional, so python-dotenv is too
    load_dotenv = None

# A4 (Juan, 2026-12-08): shutil.rmtree(onexc=...) in modelling/runs.py exists only from 3.12; on 3.11 the archive
# step would fail every month with a TypeError
MIN_PYTHON = (3, 12)


def check_python(version: tuple = tuple(sys.version_info)) -> None:
    """Stop at once on a Python older than MIN_PYTHON, with what to do, instead of failing deep inside a run."""
    if tuple(version[:2]) < MIN_PYTHON:
        raise SystemExit(f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer is needed; this is "
                         f"{version[0]}.{version[1]}. Install it from python.org, then pip install -r requirements.txt")


check_python()

REPO_DIR = Path(__file__).resolve().parents[1]
SCOPE = ["DK01", "ES01", "SE01", "IT01", "GB01"]

OPERATIONAL_FILE = "operational_traffic_transactions.xlsx"
PANEL_FILE = "ValidTrafficStoreList.xlsx"
MASTER_FILE = "StoreMasterData.xlsx"
EVENTS_FILE = "StoreEvents.parquet"
CALENDAR_FILE = "calendar.xlsx"
DISRUPTIONS_FILE = "disruptions.xlsx"
PROMOTIONS_FILE = "Instore promotions.xlsx"
MANIFEST_FILE = "_manifest.csv"
MANIFEST_COLS = ["feature", "source_hash", "rows", "min_date", "max_date", "built_at", "expected_cadence"]

_OP_RENAME = {
    "Date": "date", "Geography[Store Number]": "store", "Geography[Entity]": "entity",
    "Visits": "visits_raw", "Sum of outgoing_visits": "visits_out_raw", "Transactions": "transactions",
}


# ── paths ─────────────────────────────────────────────────────────────────────

def data_root() -> Path:
    # Code and data live apart (production: code in git, data in a shared drive). Without DATA_ROOT the pipeline
    # runs on the bundled synthetic sample, whose raw files are built by scripts/make_sample_data.py
    if load_dotenv is not None:
        load_dotenv(REPO_DIR / ".env")
    root = Path(os.getenv("DATA_ROOT") or REPO_DIR / "data" / "sample")
    if not (root / "raw").is_dir():
        raise RuntimeError(f"No raw/ folder under {root}: run python scripts/make_sample_data.py, or set DATA_ROOT")
    return root


def config_paths() -> dict:
    with open(REPO_DIR / "config" / "paths.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def raw_dir(key: str) -> Path:
    return data_root() / config_paths()["raw"][key]


def made(path: Path) -> Path:
    """The folder, created if missing: a fresh checkout has raw/ only, and every step writes below these."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def processed_dir(key: str) -> Path:
    return made(data_root() / config_paths()["processed"][key])


def output_dir(key: str) -> Path:
    return made(data_root() / config_paths()["outputs"][key])


def models_dir() -> Path:
    return made(data_root() / config_paths()["models"])


def operational_path() -> Path:
    return raw_dir("operational") / OPERATIONAL_FILE


def store_master_path() -> Path:
    return raw_dir("store_master") / MASTER_FILE


def panel_path() -> Path:
    return raw_dir("store_master") / PANEL_FILE


def store_events_path() -> Path:
    return raw_dir("store_master") / EVENTS_FILE


def calendar_path() -> Path:
    return raw_dir("calendar") / CALENDAR_FILE


def disruptions_path() -> Path:
    return raw_dir("calendar") / DISRUPTIONS_FILE


def promotions_path() -> Path:
    return raw_dir("promotions") / PROMOTIONS_FILE


def feature_path(name: str) -> Path:
    return processed_dir("features") / f"{name}.parquet"


def canonical_path() -> Path:
    return processed_dir("canonical") / "canonical.parquet"


# ── model config and horizon bands ────────────────────────────────────────────

def models_config() -> dict:
    with open(REPO_DIR / "config" / "models.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def bands() -> dict[str, list[int]]:
    """Band name -> [first h, last h], in horizon order (near, mid, far)."""
    return models_config()["bands"]


def horizon_days() -> int:
    """How many days ahead the forecast goes: the last band's last day (548)."""
    return max(hi for _, hi in bands().values())


# ── loaders ───────────────────────────────────────────────────────────────────

def split_list(s: object) -> list[str]:
    """A list typed in one Excel cell ("ES011001, ES011002" or "ES011001; ES011002"): the items, trimmed; [] for empty.
    The one parser for the disruptions file's `stores` and `area` (review fix D4): F1, build_disruptions and
    adjustments must read the same cell the same way."""
    if s is None or (not isinstance(s, (list, tuple)) and pd.isna(s)):
        return []
    return [x.strip() for x in re.split(r"[;,]", str(s)) if x.strip()]


def plain_name(column: object) -> str:
    """A column name to compare: no outer spaces, brackets or case ([Date] -> date; Geography[Entity] keeps its own)."""
    name = str(column).strip().lower()
    return name[1:-1] if name.startswith("[") and name.endswith("]") else name


def find_header(path: Path | pd.ExcelFile, sheet: str | int, required: set[str], scan: int = 15) -> int:
    # Power BI and HQ exports carry title rows above the header, and their
    # number changes between extracts, so detect it
    probe = pd.read_excel(path, sheet_name=sheet, header=None, nrows=scan)
    need = {plain_name(r) for r in required}
    for i, row in probe.iterrows():
        if need <= {plain_name(c) for c in row if pd.notna(c)}:
            return int(i)
    raise ValueError(f"No header containing {sorted(required)} in sheet {sheet}")


def find_sheet(path: Path, required: set[str]) -> tuple[str, int]:
    """The first sheet with a header holding the required columns, and that header's row: a DAX query exported from
    Excel names its sheet Sheet1, Sheet2, ... (2026-12-16)."""
    with pd.ExcelFile(path) as book:
        for sheet in book.sheet_names:
            try:
                return str(sheet), find_header(book, sheet, required)
            except ValueError:
                continue
        raise ValueError(f"No sheet of {path.name} has the columns {sorted(required)} (sheets: {book.sheet_names})")


def rename_columns(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Rename by header text, ignoring case, outer spaces and brackets: `Visits`, `visits` (the right Power BI
    workspace, 2026-12-09) and `[visits]` (the DAX query, 2026-12-16) are the same column."""
    plain = {plain_name(k): v for k, v in mapping.items()}
    return df.rename(columns=lambda c: plain.get(plain_name(c), c))


def load_operational() -> pd.DataFrame:
    """In-scope traffic rows with ingoing visits: store, entity, date, visits_raw, visits_out_raw, transactions."""
    path = operational_path()
    sheet, header = find_sheet(path, {"Date", "Visits"})
    df = pd.read_excel(path, sheet_name=sheet, header=header)
    df = rename_columns(df, _OP_RENAME)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["visits_raw", "visits_out_raw", "transactions"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    keep = df["date"].notna() & df["store"].notna() & df["entity"].isin(SCOPE) & df["visits_raw"].notna()
    return df.loc[keep, list(_OP_RENAME.values())].reset_index(drop=True)


def load_store_master() -> pd.DataFrame:
    """HQ store master, one row per store; the report banner above the header moves, so detect it."""
    path = store_master_path()
    sheet = pd.ExcelFile(path).sheet_names[0]
    df = pd.read_excel(path, sheet_name=sheet, header=find_header(path, sheet, {"Entity", "Store"}))
    df.columns = [str(c).strip() for c in df.columns]
    df = df[df["Store"].notna()].copy()
    for col in ["Opening date", "Closing date", "Latest opening date", "Renovation start", "Renovation end"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df.reset_index(drop=True)


def load_panel_stores() -> list[str]:
    cells = pd.read_excel(panel_path(), header=None)[0].dropna().astype(str).str.strip()
    return sorted(c for c in cells if re.fullmatch(r"[A-Z]{2}\d{2}\d+", c))


# ── manifest ──────────────────────────────────────────────────────────────────

def source_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def append_manifest(feature: str, df: pd.DataFrame, sources: list[Path], cadence: str,
                    folder: str = "features") -> Path:
    path = processed_dir(folder) / MANIFEST_FILE
    row = pd.DataFrame([{
        "feature": feature,
        "source_hash": source_hash(sources),
        "rows": len(df),
        "min_date": df["date"].min().date(),
        "max_date": df["date"].max().date(),
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "expected_cadence": cadence,
    }], columns=MANIFEST_COLS)
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    return path
