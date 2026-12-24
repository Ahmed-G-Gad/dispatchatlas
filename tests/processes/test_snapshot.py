from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from dispatchatlas.experiments.processors import allowed_cpus, confined
from dispatchatlas.processes.memory import (
    available_memory_bytes,
    peak_memory_bytes,
    total_memory_bytes,
)
from dispatchatlas.processes.snapshot import (
    ProcessInfo,
    descendants,
    end_process,
    interpreters_on,
    is_running,
    list_processes,
)
from tests.processes.helpers import (
    console_script,
    gone,
    needs_pinning,
    needs_proc,
    sleeper,
    wait_for,
)

SUPPORTED = sys.platform == "win32" or Path("/proc/self/stat").exists()
needs_processes = pytest.mark.skipif(not SUPPORTED, reason="no list of processes here")


@needs_processes
def test_the_list_holds_this_process_and_its_tree(tmp_path: Path) -> None:
    marker = tmp_path / "pids"
    script = (
        "import os, subprocess, sys, time\n"
        "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(marker)!r}, 'w').write(f'{{os.getpid()}} {{g.pid}}')\n"
        "time.sleep(60)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", script])
    unrelated = sleeper()
    try:
        interpreter, grandchild = map(int, wait_for(marker).split())
        listed = list_processes()
        mine = next(info for info in listed if info.pid == os.getpid())
        assert mine.parent_pid == os.getppid()
        assert mine.started_utc is not None
        # Started through a console script (uv run pytest), this process has the
        # script's name on Linux, but its executable is the interpreter.
        assert mine.executable is not None
        assert Path(mine.executable).name.lower().startswith("python")
        started = next(info for info in listed if info.pid == interpreter)
        assert started.name.lower().startswith("python")  # started from the interpreter itself
        tree = {info.pid for info in descendants(os.getpid(), listed)}
        assert {child.pid, interpreter, grandchild} <= tree
        assert unrelated.pid in tree  # a child of this process too
        assert unrelated.pid not in {info.pid for info in descendants(child.pid, listed)}
    finally:
        for process in (child, unrelated):
            process.kill()
            process.wait(30)


def test_a_reused_parent_id_is_not_followed() -> None:
    parent = ProcessInfo(1, None, "a", None, None, "2026-01-01T00:00:10.000000+00:00")
    older = ProcessInfo(2, 1, "b", None, None, "2026-01-01T00:00:05.000000+00:00")
    newer = ProcessInfo(3, 1, "c", None, None, "2026-01-01T00:00:15.000000+00:00")
    assert [info.pid for info in descendants(1, [parent, older, newer])] == [3]


@needs_pinning
@needs_processes
def test_interpreters_on_given_processors_are_found() -> None:
    cpu = allowed_cpus()[-1]
    with confined(cpu):
        pinned = sleeper()
    try:
        tree = {info.pid for info in descendants(pinned.pid)} | {pinned.pid}
        found = {info.pid for info in interpreters_on([cpu])}
        assert tree & found
        assert not tree & {info.pid for info in interpreters_on([cpu], exclude=tree)}
    finally:
        pinned.kill()
        pinned.wait(30)


def test_an_interpreter_is_told_by_its_name_or_its_executable() -> None:
    def record(pid: int, name: str, executable: str | None) -> ProcessInfo:
        return ProcessInfo(pid, 1, name, executable, 0b1, None)

    listed = [
        record(10, "python3.13", None),
        record(11, "pytest", "/srv/venv/bin/python3.13"),  # a console script on Linux
        record(12, "dispatchatlas", "/opt/python/bin/python3.13 (deleted)"),  # replaced since
        record(13, "pythonw.exe", r"C:\Python313\pythonw.exe"),
        record(14, "pytest.exe", r"C:\venv\Scripts\pytest.exe"),  # its child is the interpreter
        record(15, "unattended-upgr", None),  # another user's script on Linux
        record(16, "bash", "/usr/bin/bash"),
    ]
    assert [info.pid for info in interpreters_on([0], listed)] == [10, 11, 12, 13]


@needs_proc
def test_an_interpreter_run_through_its_script_line_is_found(tmp_path: Path) -> None:
    script = console_script(tmp_path)
    process = subprocess.Popen([str(script)], stdin=subprocess.DEVNULL)
    try:
        assert int(wait_for(Path(f"{script}.pid"))) == process.pid
        listed = list_processes()
        started = next(info for info in listed if info.pid == process.pid)
        assert started.name == script.name  # Linux names the process after the script
        assert started.executable is not None
        assert Path(started.executable).name.lower().startswith("python")
        assert process.pid in {info.pid for info in interpreters_on(allowed_cpus(), listed)}
    finally:
        process.kill()
        process.wait(30)


def test_end_process_ends_a_process_and_reports_what_it_cannot_end() -> None:
    process = sleeper()
    assert is_running(process.pid)
    assert end_process(process.pid) is None
    process.wait(30)
    assert gone(process.pid)
    assert not is_running(process.pid)
    assert end_process(process.pid) is not None


def test_a_child_that_has_ended_is_not_running_before_it_is_reaped() -> None:
    process = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    assert gone(process.pid)  # ended, and not yet waited for by this process
    assert process.wait(30) == 3  # the check left the exit status to the parent


def test_memory_is_read_where_the_platform_tells() -> None:
    peak = peak_memory_bytes()
    available, total = available_memory_bytes(), total_memory_bytes()
    if sys.platform in ("win32", "linux"):
        assert peak is not None
        assert peak > 0
        assert available is not None
        assert total is not None
        assert 0 < available <= total
        block = b"x" * (64 << 20)
        after = peak_memory_bytes() or 0
        assert after >= max(peak, len(block))
        del block
