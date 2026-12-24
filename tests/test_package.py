"""Package hygiene: version, type marker, public names, and lazy optional dependencies."""

from __future__ import annotations

import importlib
import importlib.metadata
import pkgutil
import re
import subprocess
import sys
import textwrap
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest

import dispatchatlas
from dispatchatlas.benchmarks.bound_lists import bound_lists
from tests.helpers import public_modules

ROOT = Path(__file__).resolve().parents[1]
HEAVY = ("ortools", "pulp", "highspy", "matplotlib", "torch", "sklearn", "wfcommons")


def test_the_version_matches_the_project_metadata() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert dispatchatlas.__version__ == project["version"]
    assert dispatchatlas.__version__ == importlib.metadata.version("dispatchatlas")
    assert re.fullmatch(r"\d+\.\d+\.\d+", dispatchatlas.__version__)
    assert dispatchatlas.__all__ == ["__version__"]


def test_the_package_ships_its_type_marker() -> None:
    assert files("dispatchatlas").joinpath("py.typed").is_file()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    packages = project["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert "src/dispatchatlas" in packages
    assert (ROOT / "src" / "dispatchatlas" / "py.typed").is_file()
    assert "Typing :: Typed" in project["project"]["classifiers"]


def test_the_notices_of_the_bundled_data_ship_with_the_package() -> None:
    document = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = document["project"]
    assert {c.licence for c in bound_lists().values() if c.licence} == {"CC-BY-SA-4.0"}
    included = document["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    for name in project["license-files"]:
        assert (ROOT / name).is_file(), name
        assert any(name == entry or name.startswith(f"{entry}/") for entry in included), name
    notices = [(ROOT / name).read_text(encoding="utf-8") for name in project["license-files"]]
    assert any("creativecommons.org/licenses/by-sa/4.0/" in notice for notice in notices)


def test_the_notice_of_or_library_ships_with_the_package() -> None:
    """OR-Library uses the text of the MIT licence, with a copyright line of its own."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "LICENSES/OR-Library.txt" in project["license-files"]
    notice = (ROOT / "LICENSES" / "OR-Library.txt").read_text(encoding="utf-8")
    own = (ROOT / "LICENSE.txt").read_text(encoding="utf-8")
    terms = own[own.index("Permission is hereby granted") :]
    assert notice.endswith(terms)
    assert "J E Beasley" in notice
    assert "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/legal.html" in notice


def test_a_table_under_a_share_alike_licence_links_the_text_of_the_licence() -> None:
    folder = files("dispatchatlas") / "data" / "bounds" / "lists"
    shared = [c.id for c in bound_lists().values() if c.licence == "CC-BY-SA-4.0"]
    assert shared
    for name in shared:
        header = (
            folder.joinpath(f"{name}.toml").read_text(encoding="utf-8").split("[bound_list]")[0]
        )
        assert "https://creativecommons.org/licenses/by-sa/4.0/" in header


def test_every_public_name_exists() -> None:
    checked = 0
    for name in public_modules():
        module = importlib.import_module(name)
        exported = getattr(module, "__all__", None)
        if exported is None:
            continue
        assert all(isinstance(item, str) for item in exported), name
        assert len(set(exported)) == len(exported), f"{name}.__all__ repeats a name"
        missing = [item for item in exported if not hasattr(module, item)]
        assert not missing, f"{name}.__all__ names missing attributes {missing}"
        checked += 1
    assert checked >= 20


def test_no_package_name_shadows_one_of_its_submodules() -> None:
    for name in public_modules():
        package = importlib.import_module(name)
        for info in pkgutil.iter_modules(getattr(package, "__path__", [])):
            if info.name.startswith("_"):
                continue
            submodule = importlib.import_module(f"{name}.{info.name}")
            assert getattr(package, info.name) is submodule, f"{name}.{info.name} is shadowed"
    import dispatchatlas.core.objectives as module  # noqa: PLC0415

    assert module is importlib.import_module("dispatchatlas.core.objectives")


def test_a_package_reports_a_name_it_does_not_have() -> None:
    for name in ("dispatchatlas", "dispatchatlas.cli", "dispatchatlas.processes"):
        module = importlib.import_module(name)
        for missing in ("nothing", "__wrapped__"):
            with pytest.raises(AttributeError, match=f"has no attribute '{missing}'"):
                getattr(module, missing)


def test_the_package_loads_its_modules_on_demand_and_every_name_without_a_warning() -> None:
    script = """
        import importlib
        import sys

        import dispatchatlas

        assert not [name for name in sys.modules if name.startswith("dispatchatlas.")]
        for name in sys.argv[1:]:
            module = importlib.import_module(name)
            for item in getattr(module, "__all__", ()):
                getattr(module, item)
            dir(module)
        """
    completed = subprocess.run(
        [
            *(sys.executable, "-W", "error::DeprecationWarning", "-c", textwrap.dedent(script)),
            *public_modules(),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_importing_the_package_loads_no_optional_dependency() -> None:
    script = "\n".join(
        [
            "import sys",
            f"heavy = set({HEAVY!r})",
            "def loaded():",
            "    print(sorted({name.split('.')[0] for name in sys.modules} & heavy))",
            "import dispatchatlas",
            "loaded()",
            "import dispatchatlas.core, dispatchatlas.solvers, dispatchatlas.benchmarks",
            "import dispatchatlas.experiments, dispatchatlas.analysis, dispatchatlas.references",
            "from dispatchatlas.solvers import default_registry",
            "from dispatchatlas.benchmarks import default_registry as families",
            "default_registry(plugins=False)",
            "families(plugins=False)",
            "loaded()",
        ]
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == ["[]", "[]"]
