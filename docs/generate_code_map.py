"""
docs/generate_code_map.py

Regenerates docs/CODE_MAP.md from the code itself (plan step 8, 2026-12-08): what every module does (its own
docstring), the order the monthly run calls them in (run_monthly.STEPS), what imports what, which tests cover each
module, and which config blocks and data folders each one uses. Every fact is read from the code, none is typed, so
the map cannot drift; a module or test file without a docstring stops the script (tests since review fix D6,
2026-12-14). Rerun after changing a module (run_monthly.py
does it, step `code_map`):

    python docs/generate_code_map.py

Needs no data: it reads the code, config/*.yaml and the notebooks only.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_DIR = Path(__file__).resolve().parents[1]
OUT_FILE = REPO_DIR / "docs" / "CODE_MAP.md"
CODE_DIRS = ["data", "modelling", "evaluation", "docs", "scripts"]   # plus the .py files at the repo root
FOLDER_NOTE = {
    ".": "Entry points",
    "data/sources": "Source builders: raw files the business keeps, checked and completed",
    "data/feature_engineering": "Features F1-F6: one script, one parquet each",
    "data/canonical": "The modelling table",
    "data": "Shared data helpers",
    "modelling": "Models, backtest and the production forecast",
    "evaluation": "Scoring and monitoring",
    "docs": "Generated documents",
    "scripts": "The synthetic sample and the README results table",
}
# Scripts here are imported by bare name: tests/conftest.py and tests/test_canonical.py put the first two on sys.path,
# and scripts/make_sample_data.py its own folder
BARE_IMPORT_DIRS = {"data/feature_engineering", "data/canonical", "scripts"}
DIR_FUNCS = {"raw_dir": "raw", "processed_dir": "processed", "output_dir": "outputs"}
SUMMARY_MAX = 320


@dataclass
class Module:
    path: Path                                   # relative to the repo
    doc: str
    imports: set[str] = field(default_factory=set)
    strings: set[str] = field(default_factory=set)
    folders: set[str] = field(default_factory=set)
    tests: list[str] = field(default_factory=list)   # test_* functions, for a test file without a docstring

    @property
    def rel(self) -> str:
        return self.path.as_posix()

    @property
    def folder(self) -> str:
        parent = self.path.parent.as_posix()
        return "." if parent in ("", ".") else parent


# ── reading the code ──────────────────────────────────────────────────────────

def code_files(repo: Path) -> list[Path]:
    files = [p for d in CODE_DIRS for p in (repo / d).rglob("*.py")] + list(repo.glob("*.py"))
    return sorted(p.relative_to(repo) for p in files if p.name != "__init__.py")


def test_files(repo: Path) -> list[Path]:
    return sorted(p.relative_to(repo) for p in (repo / "tests").glob("test_*.py"))


def summary(doc: str, rel: str = "") -> str:
    """The docstring's first paragraph on one line, without the leading 'path/to/module.py' line most modules start
    with; cut at the last sentence end before SUMMARY_MAX characters."""
    lines = doc.strip().splitlines()
    if lines and (lines[0].strip() == rel or lines[0].strip().endswith(".py")):
        lines = lines[1:]
    para: list[str] = []
    for line in lines:
        if not line.strip():
            if para:
                break
            continue
        # an indented or list line starts a block (steps, a table): the paragraph ended before it
        if para and (line.startswith((" ", "\t")) or re.match(r"\s*(- |\d+\. )", line)):
            break
        para.append(line.strip())
    text = " ".join(para)
    if text.endswith(":"):
        # it introduces the block left out; keep the sentences before it, or close it as a sentence
        cut = text.rfind(". ")
        text = text[:cut + 1] if cut > 0 else text[:-1] + "."
    if len(text) <= SUMMARY_MAX:
        return text
    cut = max(text.rfind(". ", 0, SUMMARY_MAX), text.rfind(": ", 0, SUMMARY_MAX))
    return text[:cut + 1] + " …" if cut > 0 else text[:SUMMARY_MAX] + " …"


def test_summary(t: Module, shown: int = 4) -> str:
    """A test file's docstring summary; without one, its test names, which say what is checked."""
    if t.doc.strip():
        return summary(t.doc, t.rel)
    names = [n.removeprefix("test_").replace("_", " ") for n in t.tests]
    more = f", … ({len(names)} tests)" if len(names) > shown else ""
    return "; ".join(names[:shown]) + more if names else "–"


def path_folders(repo: Path) -> dict[str, str]:
    """data/io.py's *_path() functions -> the folder each file is in, so importing calendar_path counts as reading
    raw/calendar (F5: the scripts no longer name the folders themselves)."""
    io = repo / "data" / "io.py"
    if not io.exists():
        return {}
    return {f"data.io.{f.name}": f"{DIR_FUNCS[c.func.id]}:{c.args[0].value}"
            for f in ast.parse(io.read_text(encoding="utf-8-sig")).body
            if isinstance(f, ast.FunctionDef) and f.name.endswith("_path")
            for c in ast.walk(f) if isinstance(c, ast.Call) and getattr(c.func, "id", "") in DIR_FUNCS}


def read_module(repo: Path, rel: Path) -> Module:
    tree = ast.parse((repo / rel).read_text(encoding="utf-8-sig"))
    m = Module(rel, ast.get_docstring(tree) or "")
    m.tests = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            m.imports |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            m.imports.add(node.module)
            m.imports |= {f"{node.module}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if isinstance(node.slice.value, str):
                m.strings.add(node.slice.value)
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            arg = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
            if name in DIR_FUNCS and isinstance(arg, str):
                m.folders.add(f"{DIR_FUNCS[name]}:{arg}")
            elif name == "models_dir":
                m.folders.add("models")
            elif name == "get" and isinstance(arg, str):
                m.strings.add(arg)
    m.folders |= {folder for f, folder in path_folders(repo).items() if f in m.imports}
    return m


def module_names(rel: Path) -> set[str]:
    """The names an import can reach a module by: dotted from the repo root and, in the folders the tests put on
    sys.path (BARE_IMPORT_DIRS), the bare stem (`from f1_operational_clean import ...`)."""
    names = {".".join(rel.with_suffix("").parts)}
    if rel.parent.as_posix() in BARE_IMPORT_DIRS:
        names.add(rel.stem)
    return names


def resolve_imports(modules: dict[str, Module], importer: Module) -> set[str]:
    """Repo modules the importer uses (relative paths), itself excluded."""
    by_name: dict[str, str] = {n: rel for rel in modules for n in module_names(Path(rel))}
    return {by_name[i] for i in importer.imports if i in by_name} - {importer.rel}


# ── config, pipeline, notebooks ───────────────────────────────────────────────

def config_blocks(repo: Path) -> tuple[list[str], dict[str, str]]:
    """Top-level blocks of config/models.yaml (except `models`), and each model block -> the module of its class."""
    cfg = yaml.safe_load((repo / "config" / "models.yaml").read_text(encoding="utf-8"))
    top = [k for k in cfg if k != "models"]
    owner = {}
    for name, block in cfg.get("models", {}).items():
        cls = (block or {}).get("class", "")
        if cls:
            owner[name] = cls.rsplit(".", 1)[0].replace(".", "/") + ".py"
    return top, owner


def folder_path(repo: Path, key: str) -> str:
    paths = yaml.safe_load((repo / "config" / "paths.yaml").read_text(encoding="utf-8"))
    if key == "models":
        return paths["models"].rstrip("/")
    group, name = key.split(":")
    return paths.get(group, {}).get(name, f"{group}/{name}").rstrip("/")


def pipeline(repo: Path) -> list[tuple[str, str]]:
    """(step, what it runs) of the monthly run, in order: a module path, a notebook or a command."""
    sys.path.insert(0, str(repo))
    import run_monthly  # noqa: E402  (defines STEPS; runs nothing on import)

    out = []
    for name, cmd in run_monthly.STEPS:
        if cmd and cmd[0].endswith(".py"):
            out.append((name, cmd[0]))
        elif "nbconvert" in cmd:
            out.append((name, cmd[-1]))
        else:
            out.append((name, "python " + " ".join(cmd)))
    return out


def notebook_title(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            for line in "".join(cell["source"]).splitlines():
                if line.startswith("# "):
                    return line[2:].strip()
    return ""


# ── writing ───────────────────────────────────────────────────────────────────

def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def link(rel: str) -> str:
    # CODE_MAP.md sits in docs/, so links climb one level
    return f"[`{rel}`](../{rel})"


def build(repo: Path = REPO_DIR) -> str:
    rels = code_files(repo)
    modules = {r.as_posix(): read_module(repo, r) for r in rels}
    tests = {t.as_posix(): read_module(repo, t) for t in test_files(repo)}
    missing = [m.rel for m in [*modules.values(), *tests.values()] if not m.doc.strip()]
    if missing:
        raise SystemExit(f"Modules or tests without a docstring (the map needs one): {', '.join(missing)}")
    top_blocks, model_owner = config_blocks(repo)

    used_by: dict[str, set[str]] = {r: set() for r in modules}
    for m in modules.values():
        for target in resolve_imports(modules, m):
            used_by[target].add(m.rel)
    tested_by: dict[str, set[str]] = {r: set() for r in modules}
    for t in tests.values():
        for target in resolve_imports({**modules, t.rel: t}, t):
            if target in tested_by:
                tested_by[target].add(Path(t.rel).name)
    blocks: dict[str, set[str]] = {r: {b for b in top_blocks if b in modules[r].strings} for r in modules}
    for name, rel in model_owner.items():
        if rel in blocks:
            blocks[rel].add(f"models.{name}")
    steps = pipeline(repo)
    step_of = {what: name for name, what in steps}

    out = ["# Code map", "",
           "**Generated by [`docs/generate_code_map.py`](generate_code_map.py) from the code itself: do not edit by "
           "hand.** Each description is the module's own docstring (its first paragraph here, in full in section 6); "
           "the links between modules are read from their imports, the config blocks and data folders from the code. "
           "To change what a module says, change its docstring and run `python docs/generate_code_map.py` (the "
           "monthly run does it, step `code_map`).", "",
           "Where to start: the monthly run (section 1) is the whole pipeline in order. "
           "[`modelling/README.md`](../modelling/README.md) has the model contract, "
           "[`data/feature_engineering/README.md`](../data/feature_engineering/README.md) the feature contract.", ""]

    out += ["## 1. The monthly run, in order", "",
            "`python run_monthly.py` runs these steps and stops at the first failure "
            "(`--from <step>` resumes). Every step can also run alone.", "",
            "| # | Step | Runs | What it does |", "|---|---|---|---|"]
    for i, (name, what) in enumerate(steps, 1):
        if what in modules:
            desc, shown = summary(modules[what].doc, what), link(what)
        elif what.endswith(".ipynb"):
            desc, shown = notebook_title(repo / what), link(what)
        else:
            desc, shown = "The automated tests (section 3)" if "pytest" in what else "", f"`{what}`"
        out.append(f"| {i} | `{name}` | {shown} | {cell(desc)} |")
    out.append("")

    out += ["## 2. Modules", "",
            "**Used by**: the modules that import it. **Tests**: the test files that import it. **Config**: the "
            "blocks of `config/models.yaml` it reads. **Data**: the data folders it reads or writes "
            "(`config/paths.yaml`). **Step**: its step in the monthly run, if it is one.", ""]
    by_folder: dict[str, list[Module]] = {}
    for m in modules.values():
        by_folder.setdefault(m.folder, []).append(m)
    order = [f for f in FOLDER_NOTE if f in by_folder] + sorted(set(by_folder) - set(FOLDER_NOTE))
    for folder in order:
        title = "Repo root" if folder == "." else f"`{folder}/`"
        out += [f"### {title}: {FOLDER_NOTE.get(folder, '')}".rstrip(": "), "",
                "| Module | What it does | Used by | Tests | Config | Data | Step |", "|---|---|---|---|---|---|---|"]
        for m in by_folder[folder]:
            users = ", ".join(f"`{Path(u).stem}`" for u in sorted(used_by[m.rel])) or "–"
            tst = ", ".join(f"`{t}`" for t in sorted(tested_by[m.rel])) or "–"
            cfg = ", ".join(f"`{b}`" for b in sorted(blocks[m.rel])) or "–"
            data = ", ".join(f"`{folder_path(repo, f)}`" for f in sorted(m.folders)) or "–"
            step = f"`{step_of[m.rel]}`" if m.rel in step_of else "–"
            out.append(f"| {link(m.rel)} | {cell(summary(m.doc, m.rel))} | {users} | {tst} | {cfg} | {data} | {step} |")
        out.append("")

    out += ["## 3. Tests", "", "`python -m pytest -q` runs them all; the monthly run does it before the forecast.", "",
            "| Test file | What it checks | Modules it imports |", "|---|---|---|"]
    for t in tests.values():
        targets = ", ".join(f"`{Path(r).stem}`" for r in sorted(resolve_imports({**modules, t.rel: t}, t))
                            if r in modules) or "–"
        out.append(f"| {link(t.rel)} | {cell(test_summary(t))} | {targets} |")
    out.append("")

    out += ["## 4. Notebooks", "", "Committed with their outputs; they read processed data and hold no pipeline logic.",
            "", "| Notebook | Title |", "|---|---|"]
    for nb in sorted((repo / "notebooks").glob("*.ipynb")):
        rel = nb.relative_to(repo).as_posix()
        out.append(f"| {link(rel)} | {cell(notebook_title(nb))} |")
    out.append("")

    out += ["## 5. Config blocks", "", "`config/models.yaml`, and who reads each block.", "",
            "| Block | Read by |", "|---|---|"]
    for b in top_blocks:
        readers = ", ".join(f"`{Path(r).stem}`" for r in sorted(r for r in modules if b in blocks[r])) or "–"
        out.append(f"| `{b}` | {readers} |")
    for name, rel in model_owner.items():
        out.append(f"| `models.{name}` | `{Path(rel).stem}` (its `class`) |")
    out.append("")

    out += ["## 6. Module reference", "", "Each module's docstring in full, as it is in the code.", ""]
    for folder in order:
        for m in by_folder[folder]:
            out += [f"### `{m.rel}`", "", "```text", m.doc.strip(), "```", ""]
    return "\n".join(out)


def main() -> None:
    text = build()
    OUT_FILE.write_text(text, encoding="utf-8", newline="\n")
    print(f"Saved → {OUT_FILE} ({len(code_files(REPO_DIR))} modules, {len(test_files(REPO_DIR))} test files)")


if __name__ == "__main__":
    main()
