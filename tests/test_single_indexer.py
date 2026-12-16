"""At most one indexer runs for an index at a time.

Why: a post-commit hook starts `semdex index` in the background on every commit, so a rebase of N commits starts N
indexers at once. On 2026-12-16 eight of them ran together at 3.5 to 4.6 GB each and the machine ran out of memory.

The invariants:

  two indexers never run on one index at the same time, whatever starts them;
  an index request that arrives while one is running is not lost: the running indexer picks it up before it exits;
  an indexer that keeps receiving requests still ends (a bounded number of passes).
"""
import subprocess
import sys
import textwrap
from pathlib import Path

from click.testing import CliRunner

import semdex.cli as cli
from semdex import lock


def project(tmp_path):
    """A project directory with a .git directory and semdex's own directory."""
    (tmp_path / ".git").mkdir()
    d = tmp_path / ".claude" / "semdex"
    d.mkdir(parents=True)
    return tmp_path, d


def stats(n=0):
    return {"files_discovered": n, "files_indexed": n, "chunks_created": n, "files_skipped": 0, "files_deleted": 0}


def test_the_lock_is_held_by_one_at_a_time(tmp_path):
    _, d = project(tmp_path)
    first = lock.acquire(d)
    assert first is not None
    assert lock.acquire(d) is None, "a second indexer does not get the lock while the first holds it"
    lock.release(first)
    again = lock.acquire(d)
    assert again is not None, "and gets it once the first is done"
    lock.release(again)


def test_pending_requests_are_kept_once_each_in_order_and_taken_once(tmp_path):
    _, d = project(tmp_path)
    assert lock.take_pending(d) == []
    for req in ("", "/repo/a", "", "/repo/b", "/repo/a"):
        lock.add_pending(d, req)
    assert lock.take_pending(d) == ["", "/repo/a", "/repo/b"]
    assert lock.take_pending(d) == [], "taking them clears them"


def test_six_processes_started_together_run_one_at_a_time(tmp_path):
    """Across real processes: each takes the lock or stands aside at once; only one is ever inside."""
    _, d = project(tmp_path)
    log = tmp_path / "log.txt"
    script = textwrap.dedent(f"""
        import sys, time
        from pathlib import Path
        from semdex import lock
        h = lock.acquire(Path({str(d)!r}))
        if h is None:
            sys.exit(0)
        with open({str(log)!r}, "a") as f:
            f.write("start\\n"); f.flush()
            time.sleep(0.6)
            f.write("end\\n")
        lock.release(h)
    """)
    env = {"PYTHONPATH": str(Path(cli.__file__).resolve().parents[1]), "PATH": "/usr/bin:/bin"}
    procs = [subprocess.Popen([sys.executable, "-c", script], env=env) for _ in range(6)]
    for p in procs:
        assert p.wait(timeout=30) == 0
    lines = log.read_text().split()
    assert lines == ["start", "end"], f"exactly one ran, the others stood aside at once: {lines}"


def test_an_index_started_while_another_runs_stands_aside_and_leaves_its_request(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    calls = []
    monkeypatch.setattr(cli, "index_project", lambda *a, **k: calls.append((a, k)) or stats())
    held = lock.acquire(d)                           # another indexer is running
    try:
        result = CliRunner().invoke(cli.cli, ["index"])
    finally:
        lock.release(held)
    assert result.exit_code == 0, result.output
    assert calls == [], "it indexed nothing itself"
    assert "another" in result.output.lower() and "running" in result.output.lower()
    assert lock.take_pending(d) == [""], "its request (the whole project) waits for the running indexer"


def test_the_running_indexer_picks_up_requests_that_arrived_while_it_ran(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)
    calls = []

    def fake(root_, config, files=None, target_dir=None, force=False):
        calls.append({"files": files, "target_dir": target_dir, "force": force})
        if len(calls) == 1:                          # while the first pass runs, two more requests arrive
            lock.add_pending(d, "")
            lock.add_pending(d, str(other))
        return stats()
    monkeypatch.setattr(cli, "index_project", fake)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert [c["target_dir"] for c in calls] == [None, None, other.resolve()], "its own pass, then each one that arrived"
    assert lock.take_pending(d) == [], "nothing is left waiting"
    again = lock.acquire(d)
    assert again is not None, "and the lock is released"
    lock.release(again)


def test_an_indexer_that_keeps_receiving_requests_still_ends(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    calls = []

    def fake(*a, **k):
        calls.append(1)
        lock.add_pending(d, "")                      # a new commit lands during every pass
        return stats()
    monkeypatch.setattr(cli, "index_project", fake)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert len(calls) == lock.MAX_PASSES
    assert lock.take_pending(d) == [""], "the last request stays for the next indexer"


def test_the_lock_is_released_when_indexing_fails(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)

    def boom(*a, **k):
        raise RuntimeError("index failed")
    monkeypatch.setattr(cli, "index_project", boom)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code != 0
    again = lock.acquire(d)
    assert again is not None
    lock.release(again)


def test_a_request_that_arrives_just_as_the_holder_finishes_is_run_by_the_one_that_made_it(tmp_path, monkeypatch):
    """The holder checks for pending requests, finds none and releases; a request written in that gap would wait for
    the next commit. So the one that stood aside tries the lock once more after leaving its request, and runs it."""
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    calls = []
    monkeypatch.setattr(cli, "index_project", lambda *a, **k: calls.append(1) or stats())
    held = lock.acquire(d)
    real_add = lock.add_pending

    def add_then_holder_finishes(semdex_dir, request):
        real_add(semdex_dir, request)
        lock.release(held)                           # the holder exits right after the request is written
    monkeypatch.setattr(cli.lock, "add_pending", add_then_holder_finishes)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert calls == [1], "it ran its own request"
    assert lock.take_pending(d) == []
