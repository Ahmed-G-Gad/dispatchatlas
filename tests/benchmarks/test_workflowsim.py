"""The files of the WorkflowSim repository: the table, the check, and the fetch.

No test opens a connection. The table of the module is replaced by a small one
whose digests are computed here from bytes written here.
"""

from __future__ import annotations

import hashlib
import io
import re
import urllib.request
from collections.abc import Callable, Mapping
from http.client import HTTPResponse, IncompleteRead
from pathlib import Path
from types import MappingProxyType

import pytest

from dispatchatlas.benchmarks import fetch_workflowsim, verify_workflowsim, workflowsim
from dispatchatlas.benchmarks.workflowsim import (
    WORKFLOWSIM_COMMIT,
    WORKFLOWSIM_FILES,
    WORKFLOWSIM_LICENCES,
    WorkflowSimFile,
    workflowsim_url,
)
from dispatchatlas.core.errors import ConfigError, SerializationError

CONTENT = {
    "a.xml": b"<adag/>\n",
    "b.xml": b"<adag name='b'/>\n",
    "c.xml": b"<adag name='c' version='2.1'/>\n",
}
FOLDER = (
    "https://raw.githubusercontent.com/WorkflowSim/WorkflowSim-1.0/"
    "d3ea21afd8ce6479bd292d3bd7469045d7a36089/config/dax/"
)


class Server:
    """Answers a request from a mapping of file names to bytes and records it."""

    def __init__(
        self,
        content: Mapping[str, bytes],
        body: Callable[[bytes], io.BufferedIOBase] = io.BytesIO,
    ) -> None:
        self.content = content
        self.body = body
        self.requests: list[str] = []

    def __call__(self, url: str) -> io.BufferedIOBase:
        self.requests.append(url)
        return self.body(self.content[url.removeprefix(FOLDER)])


class Slow(io.BytesIO):
    """A body that gives one byte for each read."""

    def read(self, size: int | None = -1, /) -> bytes:
        return super().read(min(1, -1 if size is None else size))


class Endless(io.BytesIO):
    """A body that never ends and counts the bytes it gave."""

    given = 0

    def read(self, size: int | None = -1, /) -> bytes:
        assert size is not None
        assert size > 0, "a read without a limit never returns"
        self.given += size
        return b"x" * size


class Cut(io.BytesIO):
    """A body whose connection closes before the announced length."""

    def read(self, size: int | None = -1, /) -> bytes:
        raise IncompleteRead(b"<ad", 5)


class Wire:
    """The part of a socket that an HTTP answer reads, with the bytes written here."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    def makefile(self, mode: str) -> io.BytesIO:
        return io.BytesIO(self.data)


def _answer(data: bytes) -> HTTPResponse:
    """Return the answer of the standard library's HTTP client to these bytes."""
    response = HTTPResponse(Wire(data))  # type: ignore[arg-type]
    response.begin()
    return response


def _unused(url: str) -> io.BufferedIOBase:
    raise AssertionError(f"requested {url}")


@pytest.fixture
def small_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the table by one of the three files of ``CONTENT``."""
    table = {
        name: WorkflowSimFile(size=len(data), sha256=hashlib.sha256(data).hexdigest())
        for name, data in CONTENT.items()
    }
    monkeypatch.setattr(workflowsim, "WORKFLOWSIM_FILES", MappingProxyType(table))


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, bytes], list[tuple[str, float]]]:
    """Replace the https connections of urllib by a mapping of addresses to answers.

    The second value records the address and the time limit of every request. A
    request over plain http or ftp fails the test.
    """
    answers: dict[str, bytes] = {}
    asked: list[tuple[str, float]] = []

    def https_open(self, request) -> HTTPResponse:
        asked.append((request.full_url, request.timeout))
        return _answer(answers[request.full_url])

    def refuse(self, request) -> None:
        raise AssertionError(f"requested {request.full_url}")

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", https_open)
    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", refuse)
    monkeypatch.setattr(urllib.request.FTPHandler, "ftp_open", refuse)
    return answers, asked


def _names(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()}


# The table


def test_the_table_lists_the_22_files_of_the_folder():
    """Count, total, and one entry, as GitHub lists the folder at the commit."""
    assert len(WORKFLOWSIM_FILES) == 22
    assert sum(entry.size for entry in WORKFLOWSIM_FILES.values()) == 13_840_502
    assert WORKFLOWSIM_FILES["Montage_25.xml"].size == 23_087
    assert WORKFLOWSIM_FILES["Sipht_1000.xml"].size == 8_491_101


def test_every_entry_has_a_plain_name_a_size_and_a_digest_of_its_own():
    for name, entry in WORKFLOWSIM_FILES.items():
        assert re.fullmatch(r"[A-Za-z0-9_]+\.xml", name)
        assert entry.size > 0
        assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256)
    assert len({entry.sha256 for entry in WORKFLOWSIM_FILES.values()}) == 22
    assert list(WORKFLOWSIM_FILES) == sorted(WORKFLOWSIM_FILES)


def test_the_table_holds_the_digests_of_the_files():
    """The constant is the digest of the lines "name size digest" of the 22 files.

    It was computed from the files, whose git blob identifiers equal those that
    GitHub lists for the folder at the commit.
    """
    lines = [f"{name} {entry.size} {entry.sha256}\n" for name, entry in WORKFLOWSIM_FILES.items()]
    assert (
        hashlib.sha256("".join(lines).encode()).hexdigest()
        == "b17972a6674344707806db5e32583a8b326361b25f2d8264cc9d34e7908c7132"
    )


def test_the_table_and_the_licence_statements_are_read_only():
    with pytest.raises(TypeError):
        WORKFLOWSIM_FILES["d.xml"] = WorkflowSimFile(1, "0" * 64)  # type: ignore[index]
    with pytest.raises(TypeError):
        WORKFLOWSIM_LICENCES["d"] = "none"  # type: ignore[index]


def test_a_url_names_the_full_commit():
    assert re.fullmatch(r"[0-9a-f]{40}", WORKFLOWSIM_COMMIT)
    assert workflowsim_url("Montage_25.xml") == FOLDER + "Montage_25.xml"


@pytest.mark.parametrize("name", ["", "montage_25.xml", "../Montage_25.xml", "Montage_25"])
def test_a_url_of_a_name_outside_the_table_is_refused(name: str):
    with pytest.raises(ConfigError, match="not a file of the WorkflowSim folder"):
        workflowsim_url(name)


# The fetch


@pytest.mark.usefixtures("small_table")
def test_fetch_writes_the_chosen_files_in_the_order_asked(tmp_path: Path):
    server = Server(CONTENT)
    target = tmp_path / "config" / "dax"
    paths = fetch_workflowsim(target, ["c.xml", "a.xml"], open_url=server)
    assert paths == (target / "c.xml", target / "a.xml")
    assert server.requests == [FOLDER + "c.xml", FOLDER + "a.xml"]
    assert _names(target) == {"a.xml", "c.xml"}
    assert (target / "a.xml").read_bytes() == CONTENT["a.xml"]
    assert (target / "c.xml").read_bytes() == CONTENT["c.xml"]


@pytest.mark.usefixtures("small_table")
def test_fetch_without_names_takes_the_whole_table(tmp_path: Path):
    paths = fetch_workflowsim(tmp_path, open_url=Server(CONTENT))
    assert [path.name for path in paths] == ["a.xml", "b.xml", "c.xml"]
    assert verify_workflowsim(tmp_path) == []


@pytest.mark.usefixtures("small_table")
def test_fetch_of_no_names_requests_nothing(tmp_path: Path):
    assert fetch_workflowsim(tmp_path, [], open_url=_unused) == ()
    assert _names(tmp_path) == set()


@pytest.mark.usefixtures("small_table")
def test_a_name_given_twice_is_fetched_once(tmp_path: Path):
    server = Server(CONTENT)
    paths = fetch_workflowsim(tmp_path, ["b.xml", "a.xml", "b.xml"], open_url=server)
    assert [path.name for path in paths] == ["b.xml", "a.xml"]
    assert len(server.requests) == 2


@pytest.mark.usefixtures("small_table")
def test_a_correct_file_is_kept_without_a_request(tmp_path: Path):
    (tmp_path / "a.xml").write_bytes(CONTENT["a.xml"])
    before = (tmp_path / "a.xml").stat()
    assert fetch_workflowsim(tmp_path, ["a.xml"], open_url=_unused) == (tmp_path / "a.xml",)
    after = (tmp_path / "a.xml").stat()
    assert (after.st_mtime_ns, after.st_ino) == (before.st_mtime_ns, before.st_ino)


@pytest.mark.usefixtures("small_table")
@pytest.mark.parametrize("present", [b"<adag/>\r\n", b"<Adag/>\n", b""])
def test_a_file_with_other_bytes_is_replaced(tmp_path: Path, present: bytes):
    (tmp_path / "a.xml").write_bytes(present)
    fetch_workflowsim(tmp_path, ["a.xml"], open_url=Server(CONTENT))
    assert (tmp_path / "a.xml").read_bytes() == CONTENT["a.xml"]


@pytest.mark.usefixtures("small_table")
def test_a_body_that_comes_in_parts_is_read_to_its_end(tmp_path: Path):
    fetch_workflowsim(tmp_path, ["b.xml"], open_url=Server(CONTENT, Slow))
    assert (tmp_path / "b.xml").read_bytes() == CONTENT["b.xml"]


@pytest.mark.usefixtures("small_table")
@pytest.mark.parametrize(
    ("sent", "message"),
    [
        (b"<adag/>", r"a\.xml: 7 bytes, expected 8"),
        (b"", r"a\.xml: 0 bytes, expected 8"),
        (b"<adag/>\n\n", r"a\.xml: more than the expected 8 bytes"),
        (b"<Adag/>\n", r"a\.xml: SHA-256 digest [0-9a-f]{64}, expected [0-9a-f]{64}"),
    ],
)
def test_other_content_is_refused_and_leaves_the_folder_as_it_was(
    tmp_path: Path, sent: bytes, message: str
):
    (tmp_path / "a.xml").write_bytes(b"earlier")
    with pytest.raises(SerializationError, match=message):
        fetch_workflowsim(tmp_path, ["a.xml"], open_url=Server({"a.xml": sent}))
    assert _names(tmp_path) == {"a.xml"}
    assert (tmp_path / "a.xml").read_bytes() == b"earlier"


@pytest.mark.usefixtures("small_table")
def test_an_answer_that_breaks_off_is_never_written(tmp_path: Path):
    """The HTTP client of Python reports a cut body only when it comes in chunks."""
    head = b"HTTP/1.1 200 OK\r\n"
    announced = head + b"Content-Length: 8\r\n\r\n<ad"
    with pytest.raises(SerializationError, match=r"a\.xml: 3 bytes, expected 8"):
        fetch_workflowsim(tmp_path, ["a.xml"], open_url=lambda url: _answer(announced))
    chunked = head + b"Transfer-Encoding: chunked\r\n\r\n3\r\n<ad\r\n"
    with pytest.raises(OSError, match=r"a\.xml: no complete HTTP answer"):
        fetch_workflowsim(tmp_path, ["a.xml"], open_url=lambda url: _answer(chunked))
    assert _names(tmp_path) == set()


@pytest.mark.usefixtures("small_table")
def test_a_file_takes_its_name_in_one_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """When the last step fails, the earlier file is whole and nothing else is left."""
    (tmp_path / "a.xml").write_bytes(b"earlier")

    def refuse(self: Path, target: Path) -> Path:
        assert self.read_bytes() == CONTENT["a.xml"]
        raise PermissionError(target)

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(PermissionError):
        fetch_workflowsim(tmp_path, ["a.xml"], open_url=Server(CONTENT))
    assert _names(tmp_path) == {"a.xml"}
    assert (tmp_path / "a.xml").read_bytes() == b"earlier"


@pytest.mark.usefixtures("small_table")
def test_a_body_without_end_is_read_one_byte_past_the_size(tmp_path: Path):
    body = Endless()
    with pytest.raises(SerializationError, match="more than the expected 8 bytes"):
        fetch_workflowsim(tmp_path, ["a.xml"], open_url=lambda url: body)
    assert body.given == 9
    assert body.closed
    assert _names(tmp_path) == set()


@pytest.mark.usefixtures("small_table")
def test_a_failure_keeps_the_files_fetched_before_it(tmp_path: Path):
    server = Server({**CONTENT, "b.xml": b"other"})
    with pytest.raises(SerializationError, match=r"b\.xml: 5 bytes, expected 17"):
        fetch_workflowsim(tmp_path, open_url=server)
    assert _names(tmp_path) == {"a.xml"}


@pytest.mark.usefixtures("small_table")
@pytest.mark.parametrize("name", ["d.xml", "../a.xml", "A.xml", ""])
def test_a_name_outside_the_table_is_refused_before_any_request(tmp_path: Path, name: str):
    with pytest.raises(ConfigError, match=re.escape(repr(name))):
        fetch_workflowsim(tmp_path / "new", ["a.xml", name], open_url=_unused)
    assert not (tmp_path / "new").exists()


@pytest.mark.usefixtures("small_table")
def test_one_name_in_place_of_a_collection_is_refused(tmp_path: Path):
    with pytest.raises(ConfigError, match="collection of file names"):
        fetch_workflowsim(tmp_path, "a.xml", open_url=_unused)
    with pytest.raises(ConfigError, match="collection of file names"):
        verify_workflowsim(tmp_path, "a.xml")


@pytest.mark.usefixtures("small_table")
def test_a_failed_request_raises_oserror_and_writes_nothing(tmp_path: Path):
    def refuse(url: str) -> io.BufferedIOBase:
        raise ConnectionRefusedError(url)

    with pytest.raises(ConnectionRefusedError):
        fetch_workflowsim(tmp_path, ["a.xml"], open_url=refuse)
    with pytest.raises(OSError, match=r"a\.xml: no complete HTTP answer"):
        fetch_workflowsim(tmp_path, ["a.xml"], open_url=Server(CONTENT, Cut))
    assert _names(tmp_path) == set()


@pytest.mark.usefixtures("small_table")
def test_without_an_argument_the_url_is_opened_with_a_time_limit(tmp_path: Path, web):
    answers, asked = web
    answers[FOLDER + "a.xml"] = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\n<adag/>\n"
    fetch_workflowsim(tmp_path, ["a.xml"])
    assert asked == [(FOLDER + "a.xml", 60.0)]
    assert (tmp_path / "a.xml").read_bytes() == CONTENT["a.xml"]


@pytest.mark.usefixtures("small_table")
def test_a_redirect_within_the_host_is_followed(tmp_path: Path, web):
    answers, asked = web
    moved = "https://raw.githubusercontent.com/moved/a.xml"
    answers[FOLDER + "a.xml"] = f"HTTP/1.1 301 Moved\r\nLocation: {moved}\r\n\r\n".encode()
    answers[moved] = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\n<adag/>\n"
    fetch_workflowsim(tmp_path, ["a.xml"])
    assert asked == [(FOLDER + "a.xml", 60.0), (moved, 60.0)]
    assert (tmp_path / "a.xml").read_bytes() == CONTENT["a.xml"]


@pytest.mark.usefixtures("small_table")
@pytest.mark.parametrize(
    "target",
    [
        "http://raw.githubusercontent.com/a.xml",
        "ftp://raw.githubusercontent.com/a.xml",
        "https://example.org/a.xml",
        "https://raw.githubusercontent.com.example.org/a.xml",
        "//example.org/a.xml",
    ],
)
def test_a_redirect_to_another_host_or_scheme_is_refused(tmp_path: Path, web, target: str):
    answers, asked = web
    answers[FOLDER + "a.xml"] = f"HTTP/1.1 302 Found\r\nLocation: {target}\r\n\r\n".encode()
    with pytest.raises(OSError, match="redirect"):
        fetch_workflowsim(tmp_path, ["a.xml"])
    assert asked == [(FOLDER + "a.xml", 60.0)]
    assert _names(tmp_path) == set()


# The check


@pytest.mark.usefixtures("small_table")
def test_verify_gives_one_sentence_for_every_difference(tmp_path: Path):
    (tmp_path / "a.xml").write_bytes(b"<adag/>\r\n")
    (tmp_path / "b.xml").write_bytes(b"<adag name='B'/>\n")
    (tmp_path / "d.xml").write_bytes(b"<adag/>\n")
    (tmp_path / "e.XML").write_bytes(b"<adag/>\n")
    (tmp_path / "notes.txt").write_bytes(b"not a workflow")
    issues = verify_workflowsim(tmp_path)
    assert [issue.split(":")[0] for issue in issues] == [*CONTENT, "d.xml", "e.XML"]
    assert issues[0] == "a.xml: 9 bytes, expected 8"
    assert re.fullmatch(r"b\.xml: SHA-256 digest [0-9a-f]{64}, expected [0-9a-f]{64}", issues[1])
    assert issues[2] == "c.xml: missing"
    assert issues[3] == "d.xml: not a file of the WorkflowSim folder"
    assert issues[4] == "e.XML: not a file of the WorkflowSim folder"


@pytest.mark.usefixtures("small_table")
def test_a_file_of_another_size_is_not_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "a.xml").write_bytes(b"more than eight bytes")

    def refuse(self: Path) -> bytes:
        raise AssertionError(f"read {self}")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", refuse)
        assert verify_workflowsim(tmp_path, ["a.xml"]) == ["a.xml: 21 bytes, expected 8"]
        fetch_workflowsim(tmp_path, ["a.xml"], open_url=Server(CONTENT))
    assert (tmp_path / "a.xml").read_bytes() == CONTENT["a.xml"]


@pytest.mark.usefixtures("small_table")
def test_verify_of_chosen_files_looks_at_them_alone(tmp_path: Path):
    (tmp_path / "a.xml").write_bytes(CONTENT["a.xml"])
    (tmp_path / "d.xml").write_bytes(b"<adag/>\n")
    assert verify_workflowsim(tmp_path, ["a.xml"]) == []
    assert verify_workflowsim(tmp_path, ["b.xml", "a.xml"]) == ["b.xml: missing"]
    with pytest.raises(ConfigError, match=r"'d\.xml'"):
        verify_workflowsim(tmp_path, ["d.xml"])


@pytest.mark.usefixtures("small_table")
def test_verify_of_an_absent_folder_misses_every_file(tmp_path: Path):
    assert verify_workflowsim(tmp_path / "none") == [
        "a.xml: missing",
        "b.xml: missing",
        "c.xml: missing",
    ]
