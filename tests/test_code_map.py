"""
tests/test_code_map.py

docs/generate_code_map.py: summaries come from the docstrings, imports link the modules, every module is in the
map, and a module without a docstring stops the build.
"""
from pathlib import Path

import pytest

from conftest import REPO_DIR
from docs.generate_code_map import Module, build, code_files, read_module, resolve_imports, summary
from docs.generate_code_map import test_files as list_test_files  # not collected as a test


def test_summary_drops_the_path_line_and_keeps_the_first_paragraph():
    doc = "modelling/x.py\n\nWhat x does, in short.\nSecond line.\n\nDetails nobody needs in a table."
    assert summary(doc, "modelling/x.py") == "What x does, in short. Second line."


def test_summary_stops_at_an_indented_block_and_drops_its_introduction():
    doc = "x.py\n\nThe backtest. For each forecast date:\n    1. fit\n    2. predict"
    assert summary(doc, "x.py") == "The backtest."


def test_summary_is_cut_at_a_sentence_end():
    doc = "x.py\n\n" + "A short sentence. " + "word " * 100
    out = summary(doc, "x.py")
    assert out == "A short sentence. …"


def test_imports_resolve_to_repo_modules_only():
    modules = {"data/io.py": Module(Path("data/io.py"), "d"),
               "modelling/runs.py": Module(Path("modelling/runs.py"), "d"),
               "data/feature_engineering/f1_operational_clean.py":
                   Module(Path("data/feature_engineering/f1_operational_clean.py"), "d")}
    user = Module(Path("modelling/forecast.py"), "d",
                  imports={"io", "pandas", "data.io", "data.io.output_dir", "modelling", "modelling.runs",
                           "f1_operational_clean"})
    # `import io` is the standard library, not data/io.py; bare stems only reach the sys.path folders
    assert resolve_imports(modules, user) == {"data/io.py", "modelling/runs.py",
                                              "data/feature_engineering/f1_operational_clean.py"}


def test_every_module_is_in_the_map():
    text = build(REPO_DIR)
    for rel in code_files(REPO_DIR):
        assert f"### `{rel.as_posix()}`" in text


def test_every_module_and_test_opens_with_its_path():
    """The rule (CLAUDE.md; tests since D6, 2026-12-14): the docstring's first line is the file's own path."""
    for rel in [*code_files(REPO_DIR), *list_test_files(REPO_DIR)]:
        doc = read_module(REPO_DIR, rel).doc.strip()
        assert doc.split("\n")[0].strip() == rel.as_posix(), rel


def test_a_test_without_a_docstring_stops_the_build(tmp_path):
    for d in ("config", "data", "modelling", "evaluation", "docs", "tests", "notebooks"):
        (tmp_path / d).mkdir()
    for f in ("models.yaml", "paths.yaml"):
        (tmp_path / "config" / f).write_text((REPO_DIR / "config" / f).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "tests" / "test_bare.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="tests/test_bare.py"):
        build(tmp_path)


def test_a_module_without_a_docstring_stops_the_build(tmp_path):
    for d in ("config", "data", "modelling", "evaluation", "docs", "tests", "notebooks"):
        (tmp_path / d).mkdir()
    for f in ("models.yaml", "paths.yaml"):
        (tmp_path / "config" / f).write_text((REPO_DIR / "config" / f).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "modelling" / "bare.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="modelling/bare.py"):
        build(tmp_path)
