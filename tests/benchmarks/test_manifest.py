"""Manifests of generated files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dispatchatlas import __version__
from dispatchatlas.benchmarks.manifest import (
    ARTIFACT_MANIFEST_FORMAT,
    ArtifactManifest,
    ManifestEntry,
    generator_versions,
    verify_files,
)
from dispatchatlas.core.errors import ConfigError, SerializationError
from dispatchatlas.core.io import sha256

DIGEST = sha256(b"{}")


def _manifest(root: Path) -> ArtifactManifest:
    """A manifest of one file and one artifact without a file."""
    (root / "data").mkdir()
    (root / "data" / "w.json").write_bytes(b"{}")
    manifest = ArtifactManifest()
    manifest.add(
        "w",
        "workflow",
        file="data/w.json",
        sha256=DIGEST,
        parameters={"recipe": "Montage", "shares": (0.5, 0.5)},
        seeds={"workflow": 5},
    )
    manifest.add("p", "platform", sha256=DIGEST, parameters={"nodes": 20})
    return manifest


def test_versions_name_the_software_that_determines_the_bytes():
    versions = generator_versions(["pytest"])
    assert versions["dispatchatlas"] == __version__
    assert versions["numpy"] == np.__version__
    assert versions["pytest"] == pytest.__version__
    assert {"python", "platform"} <= set(versions)
    with pytest.raises(ConfigError, match="'no-such-distribution' is not installed"):
        generator_versions(["no-such-distribution"])


def test_a_manifest_reads_back_as_it_was_written(tmp_path: Path):
    manifest = _manifest(tmp_path)
    manifest.build["left_out"] = {"x": "too large"}
    path = tmp_path / "manifest.json"
    assert manifest.write(path) == sha256(path)
    again = ArtifactManifest.read(path)
    assert again.entries == manifest.entries
    assert again.build == manifest.build
    assert again.write(tmp_path / "again.json") == sha256(path)
    entry = again.entries["w"]
    assert (entry.kind, entry.file, entry.seeds["workflow"]) == ("workflow", "data/w.json", 5)
    assert entry.parameters["shares"] == [0.5, 0.5]
    assert entry.versions == generator_versions()


def test_the_document_names_its_format_and_an_empty_build_is_left_out(tmp_path: Path):
    manifest = _manifest(tmp_path)
    manifest.write(tmp_path / "manifest.json")
    document = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert document["format"] == ARTIFACT_MANIFEST_FORMAT
    assert set(document) == {"format", "version", "artifacts"}


def test_given_versions_are_recorded_with_each_entry():
    manifest = ArtifactManifest({"generator": "7"})
    assert manifest.add("a", "trace", sha256=DIGEST).versions == {"generator": "7"}


def test_verification_reports_changed_and_missing_files(tmp_path: Path):
    manifest = _manifest(tmp_path)
    assert verify_files(manifest, tmp_path) == []
    (tmp_path / "data" / "w.json").write_bytes(b"[]")
    assert verify_files(manifest, tmp_path) == ["w: data/w.json differs from its recorded SHA-256"]
    (tmp_path / "data" / "w.json").unlink()
    assert verify_files(manifest, tmp_path) == ["w: data/w.json is missing"]


def test_a_name_is_recorded_once(tmp_path: Path):
    manifest = _manifest(tmp_path)
    with pytest.raises(ConfigError, match="'w' is already in the manifest"):
        manifest.add("w", "workflow", sha256=DIGEST)
    with pytest.raises(ConfigError, match="needs a name"):
        manifest.add("", "workflow", sha256=DIGEST)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"kind": ""}, "needs a kind"),
        ({"sha256": "abc"}, "not a SHA-256"),
        ({"file": "../w.json"}, "relative path"),
        ({"file": "/etc/w.json"}, "relative path"),
        ({"file": "C:/w.json"}, "relative path"),
        ({"file": "data\\w.json"}, "relative path"),
        ({"file": ""}, "must be a path"),
        ({"parameters": {"x": object()}}, "must be JSON values"),
        ({"parameters": {"x": float("nan")}}, "must be JSON values"),
        ({"seeds": {1: 2}}, "string keys"),
    ],
)
def test_an_entry_refuses_malformed_values(fields, message):
    with pytest.raises(ConfigError, match=message):
        ManifestEntry(**{"kind": "trace", "sha256": DIGEST, **fields})


def test_an_entry_does_not_follow_later_changes_of_its_arguments():
    parameters = {"nodes": 20}
    entry = ManifestEntry("platform", DIGEST, parameters=parameters)
    parameters["nodes"] = 30
    assert entry.parameters == {"nodes": 20}
    with pytest.raises(TypeError):
        entry.parameters["nodes"] = 1  # type: ignore[index]


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([], "is not a"),
        ({"format": "other"}, "is not a"),
        ({"format": ARTIFACT_MANIFEST_FORMAT, "version": 9}, "unsupported manifest version 9"),
        ({"format": ARTIFACT_MANIFEST_FORMAT, "version": 1}, "no mapping of artifacts"),
        (
            {"format": ARTIFACT_MANIFEST_FORMAT, "version": 1, "artifacts": {"a": {"kind": "x"}}},
            "malformed entry 'a'",
        ),
        (
            {"format": ARTIFACT_MANIFEST_FORMAT, "version": 1, "artifacts": {"a": 3}},
            "malformed entry 'a'",
        ),
        (
            {
                "format": ARTIFACT_MANIFEST_FORMAT,
                "version": 1,
                "artifacts": {"a": {"kind": "x", "sha256": DIGEST, "file": "../a"}},
            },
            "malformed entry 'a'",
        ),
    ],
)
def test_a_malformed_manifest_is_refused(document, message, tmp_path: Path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SerializationError, match=message):
        ArtifactManifest.read(path)
