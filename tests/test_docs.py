"""The documentation: README counts, README quickstarts, API coverage, and project metadata."""

from __future__ import annotations

import contextlib
import io
import re
import shlex
import shutil
import tomllib
from pathlib import Path

import pytest

import dispatchatlas
from dispatchatlas.analysis.figures import CATALOG
from dispatchatlas.benchmarks import default_registry as default_families
from dispatchatlas.benchmarks import suites
from dispatchatlas.benchmarks.bound_lists import bound_lists
from dispatchatlas.benchmarks.bounds import load_bounds
from dispatchatlas.benchmarks.published_results import published_results
from dispatchatlas.benchmarks.workflowsim import (
    WORKFLOWSIM_COMMIT,
    WORKFLOWSIM_LICENCES,
    WORKFLOWSIM_REPOSITORY,
)
from dispatchatlas.cli import main
from dispatchatlas.core import registered_objectives
from dispatchatlas.references import bibliography
from dispatchatlas.solvers import default_registry as default_solvers
from tests.helpers import public_modules

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
COUNT = re.compile(
    r"\*\*(?P<count>\d+) (?P<what>benchmark families|published suites|solvers|objectives|"
    r"figure families)\*\*"
)
PUBLICATION_FIELDS = {"authors", "year", "title", "venue", "doi", "url"}


def _section(text: str, heading: str) -> str:
    """Return the text of a ``##`` section, up to the next ``##`` heading."""
    start = text.index(f"## {heading}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end >= 0 else len(text)]


def _blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.DOTALL)


def test_the_readme_counts_match_the_registries() -> None:
    expected = {
        "benchmark families": len(default_families(plugins=False)),
        "published suites": len(suites.suites()),
        "solvers": len(default_solvers(plugins=False)),
        "objectives": len(registered_objectives()),
        "figure families": len(CATALOG),
    }
    found = [(match["what"], int(match["count"])) for match in COUNT.finditer(README)]
    assert sorted(what for what, _ in found) == sorted(expected)
    assert dict(found) == expected


def test_the_python_quickstart_prints_what_the_readme_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    section = _section(README, "Quickstart in Python")
    (code,) = _blocks(section, "python")
    (shown,) = _blocks(section, "text")
    monkeypatch.chdir(tmp_path)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(code, "README.md", "exec"), {"__name__": "readme"})
    assert output.getvalue() == shown


@pytest.mark.slow
def test_the_command_line_quickstart_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (script,) = _blocks(_section(README, "Quickstart on the command line"), "bash")
    commands = [shlex.split(line) for line in script.splitlines() if line.strip()]
    assert commands
    assert all(command[0] == "dispatchatlas" for command in commands)
    experiments = tmp_path / "examples" / "experiments"
    experiments.mkdir(parents=True)
    shutil.copy(ROOT / "examples" / "experiments" / "quickstart.toml", experiments)
    monkeypatch.chdir(tmp_path)
    for command in commands:
        assert main(command[1:]) == 0, " ".join(command)
    assert "33 match, 0 mismatch" in capsys.readouterr().out


def test_every_public_module_is_in_the_api_reference() -> None:
    public = set(public_modules())
    documented = set()
    for page in (ROOT / "docs" / "api").glob("*.md"):
        documented |= set(re.findall(r"^::: (\S+)$", page.read_text(encoding="utf-8"), re.M))
    assert sorted(public - documented) == []
    assert sorted(documented - public) == []


def test_every_api_page_is_in_the_navigation() -> None:
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    pages = {f"api/{path.name}" for path in (ROOT / "docs" / "api").glob("*.md")}
    assert {page for page in pages if page not in config} == set()


def test_the_data_sources_page_names_every_place_and_version_the_library_records() -> None:
    page = (ROOT / "docs" / "catalogue" / "sources.md").read_text(encoding="utf-8")
    recorded = {WORKFLOWSIM_REPOSITORY, WORKFLOWSIM_COMMIT, *WORKFLOWSIM_LICENCES}
    recorded |= {suite.source for suite in suites.suites()}
    for bound_list in bound_lists().values():
        recorded |= {bound_list.id, bound_list.url, bound_list.version}
    assert {text for text in recorded if text not in page} == set()
    assert "catalogue/sources.md" in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")


def test_every_entry_of_the_data_sources_page_gives_the_same_facts() -> None:
    """Use, place, version, terms and digest, except for the values without a source."""
    page = (ROOT / "docs" / "catalogue" / "sources.md").read_text(encoding="utf-8")
    entries = dict(re.findall(r"^### (.+)\n((?:(?!^##).*\n)*)", page, re.M))
    linked = re.findall(r"^\| \[(.+?)\]\(#(.+?)\) \|", page, re.M)
    assert [title for title, _ in linked] == list(entries)
    assert all(anchor == title.lower().replace(" ", "-") for title, anchor in linked)
    for title, text in entries.items():
        facts = re.findall(r"^- \*\*(.+?)\*\*:", text, re.M)
        if title == "Default platform":
            assert facts == ["Use"]
        else:
            assert [fact for fact in facts if fact != "Origin"] == [
                "Use",
                "Place",
                "Version",
                "Terms",
                "Digest",
            ], title


def test_the_data_sources_page_names_the_articles_and_notices_behind_the_bundled_values() -> None:
    page = (ROOT / "docs" / "catalogue" / "sources.md").read_text(encoding="utf-8")
    bounds = load_bounds("taillard-job-shop").values()
    dois = {bibliography()[item.source].doi for bound in bounds for item in bound.upper_sources}
    assert len(dois) == 2
    for suite_id in ("taillard-job-shop", "demirkol-job-shop"):
        results = published_results(suite_id).values()
        dois |= {bibliography()[result.source].doi for result in results}
    assert len(dois) == 3
    assert {doi for doi in dois if f"https://doi.org/{doi}" not in page} == set()
    assert "https://creativecommons.org/licenses/by-sa/4.0/" in page
    assert "LICENSES/OR-Library.txt" in page


def test_the_publications_file_is_well_formed() -> None:
    document = tomllib.loads((ROOT / "docs" / "publications.toml").read_text(encoding="utf-8"))
    assert set(document) <= {"publication"}
    for entry in document.get("publication", []):
        assert set(entry) <= PUBLICATION_FIELDS
        assert {"authors", "year", "title", "venue"} <= set(entry)
        assert isinstance(entry["year"], int)


def test_the_citation_metadata_names_this_version() -> None:
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    (version,) = re.findall(r"^version: (\S+)$", citation, flags=re.M)
    assert version == dispatchatlas.__version__
    assert re.search(r"^cff-version: 1\.2\.0$", citation, flags=re.M)


def test_the_changelog_has_an_entry_for_this_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[{re.escape(dispatchatlas.__version__)}\] - ", changelog, re.M)
