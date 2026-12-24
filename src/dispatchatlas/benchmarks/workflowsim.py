"""The Pegasus DAX files of the WorkflowSim repository: names, digests, check, and fetch.

WorkflowSim (Chen and Deelman 2012) is a simulator of scientific workflows. Its
public repository holds a folder of workflow files in the DAX format that
:func:`~dispatchatlas.benchmarks.pegasus.read_pegasus_dax` reads: synthetic
instances of Montage, CyberShake, Epigenomics, LIGO Inspiral, and SIPHT, and two
small examples. This module names that folder at one commit and holds the size
and the SHA-256 digest of each of its files, so that everybody who names a file
means the same bytes. It holds no copy of a file. :func:`fetch_workflowsim`
downloads the files, and :func:`verify_workflowsim` checks a folder that is
already there::

    from dispatchatlas.benchmarks import (
        fetch_workflowsim,
        read_pegasus_dax,
        three_tier_platform,
        verify_workflowsim,
    )

    (path,) = fetch_workflowsim("workflowsim/config/dax", ["Montage_25.xml"])
    problem = read_pegasus_dax(path, three_tier_platform())
    assert verify_workflowsim("workflowsim/config/dax", ["Montage_25.xml"]) == []

The sizes and digests are those of the bytes that the repository stores, which
end their lines with a line feed. A git checkout that converts line endings
holds other bytes, and :func:`verify_workflowsim` reports each of its files.

The reader accepts 21 of the 22 files. It refuses ``Epigenomics_997.xml``, which
gives negative sizes for 114 of the files that its jobs list. The number in a
name is not always the number of jobs: ``Epigenomics_46.xml`` has 47,
``Sipht_30.xml`` 29, ``Sipht_60.xml`` 58, ``Sipht_100.xml`` 97, and
``Sipht_1000.xml`` 968.

The repository states several licences, and they differ.
:data:`WORKFLOWSIM_LICENCES` holds the statements. None of them speaks of the workflow
files in particular, and the workflow files hold no statement of their own. Read
the statements before you pass a file on.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from http.client import HTTPException, HTTPMessage
from pathlib import Path
from types import MappingProxyType
from typing import IO

from dispatchatlas.core.errors import ConfigError, SerializationError
from dispatchatlas.core.io import atomic_write_bytes, sha256

__all__ = [
    "WORKFLOWSIM_COMMIT",
    "WORKFLOWSIM_FILES",
    "WORKFLOWSIM_FOLDER",
    "WORKFLOWSIM_LICENCES",
    "WORKFLOWSIM_REPOSITORY",
    "WorkflowSimFile",
    "fetch_workflowsim",
    "verify_workflowsim",
    "workflowsim_url",
]

WORKFLOWSIM_REPOSITORY = "https://github.com/WorkflowSim/WorkflowSim-1.0"
"""The repository the files come from."""

WORKFLOWSIM_COMMIT = "d3ea21afd8ce6479bd292d3bd7469045d7a36089"
"""The commit the files are read at, dated 2021-11-08."""

WORKFLOWSIM_FOLDER = "config/dax"
"""The folder of the repository that holds the files."""

WORKFLOWSIM_LICENCES: Mapping[str, str] = MappingProxyType(
    {
        "README.md": "names the Apache License, version 2.0",
        "license.txt": "holds the text of the GNU Lesser General Public License, version 3",
        "license-workflowsim.txt": "holds a notice of the Globus Toolkit Public License",
        "release_notes.txt": "names the LGPL for the release of CloudSim",
        "sources/org/cloudbus": "holds files whose headers name the GNU General Public License",
        "sources/org/workflowsim": "holds files whose headers name the Apache License, version 2.0",
    }
)
"""What the repository states about licences at the commit, by the file or folder that states it."""

_HOST = "https://raw.githubusercontent.com/"
_TIMEOUT = 60.0
_CHUNK = 1 << 16


@dataclass(frozen=True)
class WorkflowSimFile:
    """What identifies the content of one file.

    Attributes:
        size: Length in bytes.
        sha256: SHA-256 hex digest.
    """

    size: int
    sha256: str


WORKFLOWSIM_FILES: Mapping[str, WorkflowSimFile] = MappingProxyType(
    {
        "CyberShake_100.xml": WorkflowSimFile(
            61_502, "183ac79c4ee80a6293adff71d8386e7538d31a9bd1b609b176d94b131b9fdb52"
        ),
        "CyberShake_1000.xml": WorkflowSimFile(
            604_039, "4314ae0e6bb43c3f74818306b600151c0614b62184295438350837217f1df95b"
        ),
        "CyberShake_30.xml": WorkflowSimFile(
            18_328, "230b9861c69cb9b04165b6d37952a39059aaa1a406350f6c03b238c81aa0228e"
        ),
        "CyberShake_50.xml": WorkflowSimFile(
            30_706, "9fbf8c6b6455abf74b4a5cd4800af76bdafcc0a13a210ab8ad3055166b228bc2"
        ),
        "Epigenomics_100.xml": WorkflowSimFile(
            56_117, "374521746417b18133682de21b654b84c32acde6332462c0ce916c4ba12c7f36"
        ),
        "Epigenomics_24.xml": WorkflowSimFile(
            13_546, "867696c4d3028eded842bec41c9ce3ef6ddceb3ccd925212f1282281101c7af1"
        ),
        "Epigenomics_46.xml": WorkflowSimFile(
            25_829, "994c4bea6c5709bcf7cc8f703a53eab9cbb9af049cf331c02735b8cd115040ed"
        ),
        "Epigenomics_997.xml": WorkflowSimFile(
            556_336, "e9fecca3453f31873e890c36afe7c6ef87f53f786bf70c39a011b68a1da7a2e4"
        ),
        "HEFT_paper.xml": WorkflowSimFile(
            6056, "359175e71e6fb9e18870f4055e3c0fbbdaac4547ff6a445d80770c1051c4de33"
        ),
        "Inspiral_100.xml": WorkflowSimFile(
            95_996, "64e2bc60893d65f8347c436986841741d7ced1bd05435f67081707d4346decfa"
        ),
        "Inspiral_1000.xml": WorkflowSimFile(
            968_817, "6bb03f1e524af97d90425493fe52a74e38a7516bd15fd05ded85968acf2ebb17"
        ),
        "Inspiral_30.xml": WorkflowSimFile(
            29_074, "6d8773fecf8376fda8c5df5c33c527a2485c721371b11f476f4858e1e8f5229b"
        ),
        "Inspiral_50.xml": WorkflowSimFile(
            49_039, "af01a203c49ceefbb0820ceb514496d6034b91b1f3943f8f14b1bc149fd68ab7"
        ),
        "Montage_100.xml": WorkflowSimFile(
            104_155, "ac26318b5d34e8d4afa743ab6735d4daa2e8163b3493e5d640394f771220c6bf"
        ),
        "Montage_1000.xml": WorkflowSimFile(
            1_072_047, "720dfe953dcf54958f33ba33d2bdac8563c306081ff8a601ab6d14bdaeea70f5"
        ),
        "Montage_25.xml": WorkflowSimFile(
            23_087, "3c791f17b8e57a06e5e7afad57fffc625c0611caf168036efeaa18b1888bab19"
        ),
        "Montage_50.xml": WorkflowSimFile(
            48_868, "7fcbdcdc89c6d5c6afe0a86a0900b13a1c6debd2139033949bb7296539963454"
        ),
        "Sipht_100.xml": WorkflowSimFile(
            801_182, "eea7555c160d9d3c1bcb92297ef715e6ceb32a3c3448d3aece95fb3d5d8e38de"
        ),
        "Sipht_1000.xml": WorkflowSimFile(
            8_491_101, "69f7b3a52c5a030eaff23b90224b4b340dc2287f684e0c44c4f7f2c1f8fd87c4"
        ),
        "Sipht_30.xml": WorkflowSimFile(
            255_531, "f9d6bcaf70a9b3f9e57bd599955da2dd90fa35b8c2b9daabea7e137e36534bb6"
        ),
        "Sipht_60.xml": WorkflowSimFile(
            526_446, "36408cb17853caba79a743b2284207ed69d1ff8826b1c690818c12fd94ac8653"
        ),
        "floodplain.xml": WorkflowSimFile(
            2700, "bc620ab3d9997f8f852a53170029bd4b6903de597853b294b923159e827e8db1"
        ),
    }
)
"""Every file of the folder at the commit, by name."""


def workflowsim_url(name: str) -> str:
    """Return the https address of a file at the commit.

    Args:
        name: Name of the file, such as ``"Montage_25.xml"``.

    Raises:
        ConfigError: If ``name`` is not in :data:`WORKFLOWSIM_FILES`.
    """
    _check_name(name)
    path = WORKFLOWSIM_REPOSITORY.removeprefix("https://github.com/")
    return f"{_HOST}{path}/{WORKFLOWSIM_COMMIT}/{WORKFLOWSIM_FOLDER}/{name}"


def verify_workflowsim(directory: str | Path, names: Iterable[str] | None = None) -> list[str]:
    """Compare the files of a folder with the recorded sizes and digests.

    Args:
        directory: The folder that holds the files.
        names: The files to check. By default every file of
            :data:`WORKFLOWSIM_FILES` is checked, and any other ``.xml`` file in
            the folder is reported.

    Returns:
        One sentence per file that is missing, differs, or does not belong to
        the folder, and an empty list when every file matches.

    Raises:
        ConfigError: If a name is not in :data:`WORKFLOWSIM_FILES`.
        OSError: If a file cannot be read.
    """
    directory = Path(directory)
    problems: list[str] = []
    for name in _chosen(names):
        path = directory / name
        difference = _file_difference(name, path) if path.is_file() else "missing"
        if difference:
            problems.append(f"{name}: {difference}")
    if names is None and directory.is_dir():
        problems += [
            f"{path.name}: not a file of the WorkflowSim folder"
            for path in sorted(directory.iterdir())
            if path.suffix.lower() == ".xml" and path.name not in WORKFLOWSIM_FILES
        ]
    return problems


def fetch_workflowsim(
    directory: str | Path,
    names: Iterable[str] | None = None,
    *,
    open_url: Callable[[str], io.BufferedIOBase] | None = None,
) -> tuple[Path, ...]:
    """Download files of the WorkflowSim repository into a folder.

    A file that is present with the recorded size and digest is kept, and no
    request is made for it. Any other file is requested over https, read to at
    most one byte past its recorded size, and compared with its size and digest.
    Only then does it take its name, in one step, and replace a file of that
    name with other content.

    The files are fetched one after the other. After an error the files fetched
    before it stay, so a second call goes on with the rest.

    Args:
        directory: The folder to write to. It is made when it is absent.
        names: The files to fetch, by default every file of
            :data:`WORKFLOWSIM_FILES`. A name given twice counts once.
        open_url: Opens an address and returns the body of the answer as a
            binary stream, which is closed after use. The default uses
            :mod:`urllib.request` with a time limit of 60 seconds for each
            blocking operation, a choice of this library. It follows a redirect
            only to an https address of the host that serves the files.

    Returns:
        The paths of the files, in the order of ``names``.

    Raises:
        ConfigError: If a name is not in :data:`WORKFLOWSIM_FILES`. Nothing is
            requested in that case.
        SerializationError: If an answer has another size or digest than the
            recorded one. An answer that breaks off can appear as one that is
            too short. The answer is not written.
        OSError: If a request fails or a file cannot be read or written.
    """
    chosen = _chosen(names)
    opener = _open if open_url is None else open_url
    paths = []
    for name in chosen:
        path = Path(directory) / name
        if not path.is_file() or _file_difference(name, path):
            atomic_write_bytes(path, _download(name, opener))
        paths.append(path)
    return tuple(paths)


def _chosen(names: Iterable[str] | None) -> tuple[str, ...]:
    """Return the names without repetition, or raise at one outside the table."""
    if names is None:
        return tuple(WORKFLOWSIM_FILES)
    if isinstance(names, str):
        raise ConfigError(f"expected a collection of file names, got the text {names!r}")
    chosen = tuple(dict.fromkeys(names))
    for name in chosen:
        _check_name(name)
    return chosen


def _check_name(name: str) -> None:
    """Raise unless ``name`` is in the table."""
    if name not in WORKFLOWSIM_FILES:
        raise ConfigError(f"{name!r} is not a file of the WorkflowSim folder")


def _difference(name: str, data: bytes) -> str:
    """Say how ``data`` differs from the recorded file, or return an empty text."""
    entry = WORKFLOWSIM_FILES[name]
    if len(data) != entry.size:
        return f"{len(data)} bytes, expected {entry.size}"
    digest = sha256(data)
    if digest != entry.sha256:
        return f"SHA-256 digest {digest}, expected {entry.sha256}"
    return ""


def _file_difference(name: str, path: Path) -> str:
    """Compare the file at ``path``, which is read only when it has the recorded size."""
    size, expected = path.stat().st_size, WORKFLOWSIM_FILES[name].size
    if size != expected:
        return f"{size} bytes, expected {expected}"
    return _difference(name, path.read_bytes())


class _SameHost(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to an https address of the host that serves the files."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Return the next request, or raise when ``newurl`` leaves the host."""
        if not newurl.startswith(_HOST):
            reason = f"refused a redirect to {newurl}, which is not on {_HOST}"
            raise urllib.error.HTTPError(req.full_url, code, reason, headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str) -> io.BufferedIOBase:
    """Open an address with the time limit and the redirect rule of this module."""
    opener = urllib.request.build_opener(_SameHost)
    response: io.BufferedIOBase = opener.open(url, timeout=_TIMEOUT)
    return response


def _download(name: str, open_url: Callable[[str], io.BufferedIOBase]) -> bytes:
    """Return the body of the answer, or raise when it is not the recorded file."""
    size = WORKFLOWSIM_FILES[name].size
    limit = size + 1
    url = workflowsim_url(name)
    data = bytearray()
    try:
        with open_url(url) as body:
            while len(data) < limit:
                part = body.read(min(_CHUNK, limit - len(data)))
                if not part:
                    break
                data += part
    except HTTPException as error:
        raise OSError(f"{url}: no complete HTTP answer: {error}") from error
    difference = (
        f"more than the expected {size} bytes"
        if len(data) > size
        else _difference(name, bytes(data))
    )
    if difference:
        raise SerializationError(f"{url}: {difference}")
    return bytes(data)
