"""
tests/test_io.py

data/io.py helpers: one parser for store lists typed in the disruptions file (review fix D4), and the config read as
UTF-8 (review fix D3).
"""

import pandas as pd
import yaml

from data.feature_engineering import f1_operational_clean as f1
from data.io import REPO_DIR, config_paths, models_config, split_list
from modelling import adjustments


def test_split_list_takes_commas_and_semicolons():
    assert split_list("GB011054, GB011055") == ["GB011054", "GB011055"]
    assert split_list("GB011054; GB011055 ;") == ["GB011054", "GB011055"]
    assert split_list("") == [] and split_list(None) == [] and split_list(float("nan")) == []


def test_f1_and_adjustments_read_a_hand_typed_cell_the_same(tmp_path):
    """D4: F1 used to split on "," only, so a hand-edited "A; B" labelled no store at all."""
    path = tmp_path / "disruptions.xlsx"
    pd.DataFrame([{"event_id": "DIS-0001", "entity": "GB01", "date_from": "2026-01-05", "date_to": "2026-01-05",
                   "stores": "GB011054; GB011055", "use_in_model": "Y"}]).to_excel(path, sheet_name="Events", index=False)
    assert f1.load_disruptions(path)["stores"].iloc[0] == ["GB011054", "GB011055"]
    assert adjustments.listed("GB011054; GB011055") == ["GB011054", "GB011055"]


def test_config_files_are_utf8_and_load_as_such():
    """D3: read with the Windows default (cp1252), a non-ASCII character such as models.yaml's § is misread."""
    for name, loaded in [("models.yaml", models_config()), ("paths.yaml", config_paths())]:
        text = (REPO_DIR / "config" / name).read_bytes().decode("utf-8")   # raises if the file is not UTF-8
        assert loaded == yaml.safe_load(text)
