"""At most one indexer runs for an index at a time, and no index request is lost.

Why: a post-commit hook starts `semdex index` in the background on every commit, so a rebase of N commits starts N
indexers at once. On 2026-12-16 eight of them ran together at 3.5 to 4.6 GB each and the machine ran out of memory.

The invariants:

  1. two indexers never run on one index at the same time, whatever starts them (`index`, `init`, a hook);
  2. a request that arrives while one is running is run before the index is left alone: by the running indexer, or
     by the one that made it; never left waiting for some later commit;
  3. a request keeps what it asked for (its target, and --force);
  4. one request that cannot be run does not stop the others, and never leaves the lock held;
  5. an interrupted indexer stops: it starts no further pass;
  6. a request is forgotten only once it has been run (a killed indexer's requests are still there).

A pre-push review (2026-12-16) found 2 to 6 broken in the first version of the lock; each has a test here.
"""
import errno
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner

import semdex.cli as cli
from semdex import lock


def project(tmp_path):
    """A project directory with a .git directory and semdex's own directory."""
    (tmp_path / ".git").mkdir()
    d = tmp_path / ".claude" / "semdex"
    d.mkdir(parents=True)
    return tmp_path, d


def stats(n=0, **more):
    return dict({"files_discovered": n, "files_indexed": n, "chunks_created": n, "files_skipped": 0,
                 "files_deleted": 0}, **more)


def waiting(d):
    """The requests waiting, as (target, force) pairs."""
    return [(r.target, r.force) for r in lock.pending(d)]


class Recorder:
    """A stand-in for index_project that notes each call and can do something during it."""

    def __init__(self, during=None, result=None):
        self.calls, self.during, self.result = [], during, result or (lambda n: stats())

    def __call__(self, root, config, files=None, target_dir=None, force=False):
        self.calls.append({"files": files, "target_dir": target_dir, "force": force})
        if self.during:
            self.during(len(self.calls))
        return self.result(len(self.calls))


# ---- the lock ----

def test_the_lock_is_held_by_one_at_a_time(tmp_path):
    _, d = project(tmp_path)
    first = lock.acquire(d)
    assert first is not None
    assert lock.acquire(d) is None, "a second indexer does not get the lock while the first holds it"
    lock.release(first)
    again = lock.acquire(d)
    assert again is not None, "and gets it once the first is done"
    lock.release(again)


def test_only_a_held_lock_reads_as_held(tmp_path, monkeypatch):
    """Any other failure to lock (a filesystem with no flock, a bad descriptor) is an error to see, not a reason for
    every indexer to stand aside for ever."""
    _, d = project(tmp_path)

    def broken(fd, op):
        raise OSError(errno.ENOLCK, "no locks available")
    monkeypatch.setattr(lock.fcntl, "flock", broken)
    with pytest.raises(OSError):
        lock.acquire(d)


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


# ---- the waiting requests ----

def test_waiting_requests_come_oldest_first_each_target_once_and_forced_if_any_asked(tmp_path):
    _, d = project(tmp_path)
    assert lock.pending(d) == []
    for target, force in (("", False), ("/repo/a", False), ("", True), ("/repo/b", False), ("/repo/a", False)):
        lock.add_pending(d, target, force)
    assert waiting(d) == [("", True), ("/repo/a", False), ("/repo/b", False)]


def test_a_request_is_forgotten_only_once_it_is_done(tmp_path):
    """An indexer killed in the middle of a pass never says done: its requests are still there for the next."""
    _, d = project(tmp_path)
    lock.add_pending(d, "", False)
    lock.add_pending(d, "/repo/a", False)
    first = lock.pending(d)
    assert waiting(d) == [("", False), ("/repo/a", False)], "reading them does not remove them"
    lock.done(first[0])
    assert waiting(d) == [("/repo/a", False)]
    assert lock.has_pending(d)
    lock.done(first[1])
    assert not lock.has_pending(d)


def test_a_request_made_while_others_are_being_read_is_kept(tmp_path):
    """Each request is its own file, put in place whole: one made after the reader listed them is in the next
    reading, and a half-written one is never read."""
    _, d = project(tmp_path)
    lock.add_pending(d, "/repo/a", False)
    seen = lock.pending(d)
    lock.add_pending(d, "/repo/b", False)             # arrives after the reading
    for r in seen:
        lock.done(r)
    assert waiting(d) == [("/repo/b", False)]
    (d / lock.PENDING_DIR / ".half-written.json.tmp").write_text('{"target": "/repo/c"')
    assert waiting(d) == [("/repo/b", False)], "a file still being written is not a request yet"


# ---- the index command ----

def test_an_index_started_while_another_runs_stands_aside_and_leaves_its_request(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)                           # another indexer is running
    try:
        result = CliRunner().invoke(cli.cli, ["index"])
    finally:
        lock.release(held)
    assert result.exit_code == 0, result.output
    assert rec.calls == [], "it indexed nothing itself"
    assert "another" in result.output.lower() and "running" in result.output.lower()
    assert waiting(d) == [("", False)], "its request (the whole project) waits for the running indexer"


def test_force_is_kept_when_the_command_stands_aside(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "index_project", Recorder())
    held = lock.acquire(d)
    try:
        result = CliRunner().invoke(cli.cli, ["index", "--force"])
    finally:
        lock.release(held)
    assert result.exit_code == 0, result.output
    assert waiting(d) == [("", True)]
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    result = CliRunner().invoke(cli.cli, ["index", str(root / ".git")])     # the next indexer runs what waits
    assert result.exit_code == 0, result.output
    assert "Rebuilding full index from scratch" in result.output, "the waiting request was run with its --force"
    assert not lock.has_pending(d)


def test_the_running_indexer_picks_up_requests_that_arrived_while_it_ran(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)

    def arrive(n):
        if n == 1:                                   # while the first pass runs, two more requests arrive
            lock.add_pending(d, "", False)
            lock.add_pending(d, str(other), False)
    rec = Recorder(during=arrive)
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert [c["target_dir"] for c in rec.calls] == [None, None, other.resolve()], "its own, then each that arrived"
    assert not lock.has_pending(d), "nothing is left waiting"
    again = lock.acquire(d)
    assert again is not None, "and the lock is released"
    lock.release(again)


def test_a_request_that_arrives_after_the_last_look_and_before_the_release_is_still_run(tmp_path, monkeypatch):
    """The holder finds nothing waiting and goes to release; a request lands in that gap, and the one that made it
    finds the lock still held and stands aside. The holder looks once more after releasing, and runs it."""
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    real_release, state = lock.release, {"n": 0}

    def release(handle):
        state["n"] += 1
        if state["n"] == 1:
            lock.add_pending(d, "", False)           # lands after the holder's last look, before it lets go
        real_release(handle)
    monkeypatch.setattr(cli.lock, "release", release)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 2, "its own request, then the one that landed in the gap"
    assert not lock.has_pending(d)


def test_a_request_that_arrives_just_as_the_holder_finishes_is_run_by_the_one_that_made_it(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)
    real_add = lock.add_pending

    def add_then_holder_finishes(semdex_dir, target, force=False):
        real_add(semdex_dir, target, force)
        lock.release(held)                           # the holder exits right after the request is written
    monkeypatch.setattr(cli.lock, "add_pending", add_then_holder_finishes)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 1, "it ran its own request"
    assert not lock.has_pending(d)


def test_an_indexer_that_keeps_receiving_requests_still_ends_and_leaves_the_rest(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(lock, "MAX_PASSES", 4)
    rec = Recorder(during=lambda n: lock.add_pending(d, "", False))     # a new commit lands during every pass
    monkeypatch.setattr(cli, "index_project", rec)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 4
    assert waiting(d) == [("", False)], "the last request stays for the next indexer"
    assert lock.MAX_PASSES == 4 and "MAX_PASSES = 50" in Path(lock.__file__).read_text(), \
        "the bound is a guard against a loop, set far above any rebase"


def test_an_interrupted_pass_stops_the_indexer(tmp_path, monkeypatch):
    """The indexer notes SIGINT and SIGTERM and returns `interrupted`. Killing an indexer that is using too much
    memory must stop it: it does not go on to the next request or the next pass."""
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)
    lock.add_pending(d, str(other), False)           # another request is waiting
    rec = Recorder(result=lambda n: stats(interrupted=True))
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert len(rec.calls) == 1, "one pass was interrupted and no other started"
    assert result.exit_code == 130
    assert len(lock.pending(d)) == 1, "the request not reached is still waiting"
    again = lock.acquire(d)
    assert again is not None
    lock.release(again)


def test_a_waiting_request_for_a_path_that_is_gone_is_skipped_and_the_others_run(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)
    lock.add_pending(d, str(tmp_path / "deleted-since"), False)
    lock.add_pending(d, str(other), False)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert [c["target_dir"] for c in rec.calls] == [other.resolve(), None]
    assert not lock.has_pending(d)


def test_a_target_that_does_not_exist_is_an_error_whether_or_not_another_indexer_runs(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "index_project", Recorder())
    free = CliRunner().invoke(cli.cli, ["index", str(tmp_path / "nope")])
    held = lock.acquire(d)
    try:
        busy = CliRunner().invoke(cli.cli, ["index", str(tmp_path / "nope")])
    finally:
        lock.release(held)
    assert free.exit_code == 1 and busy.exit_code == 1
    assert "not found" in free.output and "not found" in busy.output
    assert not lock.has_pending(d), "a request that can never be run is not left waiting"


def test_a_request_that_fails_does_not_stop_the_others_or_hold_the_lock(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)
    lock.add_pending(d, str(other), False)

    def result(n):
        if n == 1:
            raise RuntimeError("index failed")
        return stats()
    rec = Recorder(result=result)
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    out = CliRunner().invoke(cli.cli, ["index"])
    assert len(rec.calls) == 2, "the request after the failing one still ran"
    assert out.exit_code == 1
    assert "index failed" in out.output
    assert not lock.has_pending(d), "the failed request is not left to fail every later indexer"
    again = lock.acquire(d)
    assert again is not None
    lock.release(again)


def test_init_does_not_index_beside_a_running_indexer(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    held = lock.acquire(d)
    try:
        result = CliRunner().invoke(cli.cli, ["init"])
    finally:
        lock.release(held)
    assert result.exit_code == 0, result.output
    assert rec.calls == []
    assert "another" in result.output.lower()
    assert waiting(d) == [("", False)]
