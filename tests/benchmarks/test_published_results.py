"""The makespans that articles print for their own methods: the rules of the loader and the values.

``MEANS`` and ``BEST`` hold the values as the articles print them: Gonçalves and Resende (2014,
Table A7, pp. 243-244, column Avg), Peng, Lü and Cheng (2015, Table 8, p. 160, column Mav under
TS/PR) and Zhang et al. (2007, Table 6, p. 3240, column New UB). The data files must agree with
them value by value.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from dispatchatlas.benchmarks import published_results as module
from dispatchatlas.benchmarks import suites
from dispatchatlas.benchmarks.bound_lists import best_known
from dispatchatlas.benchmarks.published_results import published_results
from dispatchatlas.core import ConfigError
from dispatchatlas.references import bibliography

TAILLARD = "taillard-job-shop"
DEMIRKOL = "demirkol-job-shop"

MEANS = """
ta01 1231 1231
ta02 1244 1244
ta03 1218 1218
ta04 1175 1175
ta05 1224.9 1224
ta06 1238.9 1238.4
ta07 1228 1228
ta08 1217 1217
ta09 1277 1274
ta10 1241 1241
ta11 1360 1359.9
ta12 1372.6 1369.9
ta13 1347.3 1346
ta14 1345 1345
ta15 1348.9 1339
ta16 1362.1 1360
ta17 1470.5 1473
ta18 1400.9 1401
ta19 1333.2 1336.6
ta20 1350.4 1351.3
ta21 1647 1645.2
ta22 1600 1603.8
ta23 1562.6 1559.6
ta24 1650.6 1647.7
ta25 1602 1597
ta26 1652.3 1651.4
ta27 1685.6 1686.7
ta28 1611.7 1616.2
ta29 1627.4 1627.4
ta30 1588.5 1588.3
ta31 1764.4 1764
ta32 1794.1 1803.5
ta33 1793.7 1794.6
ta34 1832.1 1831.2
ta35 2007 2007
ta36 1822.9 1819
ta37 1777.8 1776.8
ta38 1676.7 1673
ta39 1801.6 1795
ta40 1678.1 1676
ta41 2018.7 2018.6
ta42 1949.3 1950.3
ta43 1863.1 1865.1
ta44 1992.4 1989.1
ta45 2000 2000.5
ta46 2015.5 2022.3
ta47 1902.1 1906.2
ta48 1959.2 1955.5
ta49 1972.6 1971.5
ta50 1927 1931.4
"""

BEST = """
dmu66 5797
dmu67 5872
dmu68 5834
dmu69 5794
dmu70 5954
dmu71 6278
dmu72 6520
dmu73 6249
dmu74 6316
dmu75 6236
dmu76 6893
dmu77 6868
dmu78 6846
dmu79 7055
dmu80 6719
"""


def valid() -> dict[str, Any]:
    return {
        "zhang2007tabu": {
            "source": "zhang2007tabu",
            "method": "tabu search",
            "statistic": "best",
            "runs": 3,
            "where": "Table 6",
            "makespans": {"dmu67": 5872, "dmu66": 5797},
        }
    }


def parse(document: Mapping[str, Any]) -> Mapping[str, module.PublishedResult]:
    return module._parse(DEMIRKOL, document, suites.suite(DEMIRKOL).instances)


def test_the_averages_on_taillards_job_shops_are_the_printed_ones() -> None:
    results = published_results(TAILLARD)
    assert list(results) == ["goncalves2014extended", "peng2015tabu"]
    printed = [line.split() for line in MEANS.split("\n") if line]
    assert [name for name, *_ in printed] == [f"ta{i:02d}" for i in range(1, 51)]
    for column, result in enumerate(results.values(), start=1):
        assert dict(result.makespans) == {row[0]: float(row[column]) for row in printed}
        assert (result.statistic, result.runs) == ("mean", 10)


def test_the_best_makespans_on_demirkols_job_shops_are_the_printed_ones() -> None:
    (result,) = published_results(DEMIRKOL).values()
    printed = [line.split() for line in BEST.split("\n") if line]
    assert [name for name, _ in printed] == [f"dmu{i}" for i in range(66, 81)]
    assert dict(result.makespans) == {name: float(value) for name, value in printed}
    assert (result.id, result.statistic, result.runs) == ("zhang2007tabu", "best", 3)


@pytest.mark.parametrize("suite_id", [TAILLARD, DEMIRKOL])
def test_no_published_makespan_is_below_the_best_known_bounds(suite_id: str) -> None:
    known = best_known(suite_id)
    for result in published_results(suite_id).values():
        assert result.source in bibliography()
        for name, makespan in result.makespans.items():
            assert makespan >= known[name].upper >= known[name].lower, (result.id, name)


def test_the_makespans_follow_the_order_of_the_suite_and_cannot_be_changed() -> None:
    result = parse(valid())["zhang2007tabu"]
    assert list(result.makespans) == ["dmu66", "dmu67"]
    with pytest.raises(TypeError):
        result.makespans["dmu66"] = 1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        published_results(TAILLARD)["other"] = result  # type: ignore[index]


def test_a_suite_without_recorded_results_is_refused_with_the_recorded_ones() -> None:
    with pytest.raises(ConfigError, match=r"no published results .* Recorded: \['demirkol"):
        published_results("taillard-flow-shop")
    with pytest.raises(ConfigError, match="nothing"):
        published_results("nothing")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"source": "nobody2000"}, "unknown source 'nobody2000'"),
        ({"source": ""}, "source must be a text"),
        ({"method": " tabu"}, "method must be a text"),
        ({"where": 6}, "where must be a text"),
        ({"statistic": "median"}, "statistic must be 'mean' or 'best'"),
        ({"runs": 0}, "runs must be a positive integer"),
        ({"runs": True}, "runs must be a positive integer"),
        ({"runs": 2.5}, "runs must be a positive integer"),
        ({"makespans": {}}, "at least one instance"),
        ({"makespans": 5}, "at least one instance"),
        ({"makespans": {"ta01": 1231}}, r"the suite has no instances \['ta01'\]"),
        ({"makespans": {"dmu66": 0}}, "the makespan of dmu66 must be a positive number"),
        ({"makespans": {"dmu66": True}}, "the makespan of dmu66 must be a positive number"),
        ({"makespans": {"dmu66": float("nan")}}, "the makespan of dmu66 must be a positive number"),
        ({"makespans": {"dmu66": "5797"}}, "the makespan of dmu66 must be a positive number"),
        ({"note": "x"}, r"unknown keys \['note'\]"),
    ],
)
def test_a_result_of_the_wrong_form_is_refused(change: dict[str, Any], message: str) -> None:
    document = valid()
    document["zhang2007tabu"].update(change)
    with pytest.raises(ConfigError, match=message):
        parse(document)


@pytest.mark.parametrize("key", ["source", "method", "statistic", "runs", "where", "makespans"])
def test_a_missing_key_is_refused(key: str) -> None:
    document = valid()
    del document["zhang2007tabu"][key]
    with pytest.raises(ConfigError, match=rf"missing \['{key}'\]"):
        parse(document)


def test_a_file_that_is_not_toml_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = tmp_path / "results"
    folder.mkdir()
    (folder / f"{DEMIRKOL}.toml").write_text("[zhang2007tabu\n", encoding="utf-8")
    monkeypatch.setattr(module, "files", lambda package: tmp_path)
    module._read.cache_clear()
    try:
        with pytest.raises(ConfigError, match="are not valid TOML"):
            module._read(DEMIRKOL)
    finally:
        module._read.cache_clear()


def test_a_result_that_is_no_table_is_refused() -> None:
    with pytest.raises(ConfigError, match="must be a table"):
        parse({"zhang2007tabu": 5797})
