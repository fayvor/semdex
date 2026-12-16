"""At most one indexer runs for an index at a time, and no index request is lost.

Why: a post-commit hook starts `semdex index` in the background on every commit, so a rebase of N commits starts N
indexers at once. On 2026-12-16 eight of them ran together at 3.5 to 4.6 GB each and the machine ran out of memory.

The invariants:

  1. two indexers never run on one index at the same time, whatever starts them (`index`, `init`, a hook);
  2. a request that arrives while one is running is run before the index is left alone: by the running indexer, or
     by the one that made it; never left waiting for some later commit;
  3. a request keeps its target; a forced index never queues (it waits for the lock and runs itself), so no
     request left in the queue can wipe the index on another process's behalf;
  4. one request that cannot be run does not stop the others, and never leaves the lock held;
  5. an interrupted indexer stops: it starts no further pass;
  6. a request is forgotten only once it has been run, and a request whose indexer died is retried once, never
     for ever (an indexer killed for its memory must not be replayed on every commit);
  7. only requests this machine made are run: a request file that git tracks, or one too old to be current, is not;
  8. every exit is bounded and tells the truth: no loop without a bound, and a failure is not reported as success.

Two pre-push reviews (2026-12-16) found 2 to 8 broken in earlier versions; each finding has a test here.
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
    """The targets of the requests waiting, oldest first."""
    return [r.target for r in lock.pending(d)]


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

def test_waiting_requests_come_oldest_first_each_target_once(tmp_path):
    _, d = project(tmp_path)
    assert lock.pending(d) == []
    for target in ("", "/repo/a", "", "/repo/b", "/repo/a"):
        lock.add_pending(d, target)
    assert waiting(d) == ["", "/repo/a", "/repo/b"]
    assert [len(r.files) for r in lock.pending(d)] == [2, 2, 1], "a repeated target stands for all its files"

def test_a_request_is_forgotten_only_once_it_is_done(tmp_path):
    """An indexer killed in the middle of a pass never says done: its requests are still there for the next."""
    _, d = project(tmp_path)
    lock.add_pending(d, "")
    lock.add_pending(d, "/repo/a")
    first = lock.pending(d)
    assert waiting(d) == ["", "/repo/a"], "reading them does not remove them"
    lock.done(first[0])
    assert waiting(d) == ["/repo/a"]
    assert lock.has_pending(d)
    lock.done(first[1])
    assert not lock.has_pending(d)


def test_a_request_made_while_others_are_being_read_is_kept(tmp_path):
    """Each request is its own file, put in place whole: one made after the reader listed them is in the next
    reading, and a half-written one is never read."""
    _, d = project(tmp_path)
    lock.add_pending(d, "/repo/a")
    seen = lock.pending(d)
    lock.add_pending(d, "/repo/b")             # arrives after the reading
    for r in seen:
        lock.done(r)
    assert waiting(d) == ["/repo/b"]
    (d / lock.PENDING_DIR / ".half-written.json.tmp").write_text('{"target": "/repo/c"')
    assert waiting(d) == ["/repo/b"], "a file still being written is not a request yet"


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
    assert waiting(d) == [""], "its request (the whole project) waits for the running indexer"


def test_a_forced_index_waits_for_the_running_one_and_never_queues_a_forced_request(tmp_path, monkeypatch):
    """A forced whole-project index deletes the database before it rebuilds. Queued, it would be run by whichever
    indexer drains the queue next, perhaps long after, perhaps after its own process was killed: so it is never
    queued. It waits for the running indexer to finish, then runs itself."""
    import threading
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)
    seen = []
    real_acquire = lock.acquire

    def watch(semdex_dir, wait=False):
        seen.append(wait)
        if wait:
            threading.Timer(0.3, lock.release, args=(held,)).start()   # the running indexer finishes
        return real_acquire(semdex_dir, wait=wait)
    monkeypatch.setattr(cli.lock, "acquire", watch)
    result = CliRunner().invoke(cli.cli, ["index", "--force"])
    assert result.exit_code == 0, result.output
    assert seen[:2] == [False, True], "it tried the lock, found it held, and waited for it"
    assert "Waiting for" in result.output
    assert "Rebuilding full index from scratch" in result.output
    assert len(rec.calls) == 1
    assert not lock.has_pending(d), "nothing was queued"
    assert not any("force" in f.read_text() for f in (d / lock.PENDING_DIR).glob("*.json")) if \
        (d / lock.PENDING_DIR).exists() else True

def test_the_running_indexer_picks_up_requests_that_arrived_while_it_ran(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)

    def arrive(n):
        if n == 1:                                   # while the first pass runs, two more requests arrive
            lock.add_pending(d, "")
            lock.add_pending(d, str(other))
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
            lock.add_pending(d, "")           # lands after the holder's last look, before it lets go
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

    def add_then_holder_finishes(semdex_dir, target):
        real_add(semdex_dir, target)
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
    rec = Recorder(during=lambda n: lock.add_pending(d, ""))     # a new commit lands during every pass
    monkeypatch.setattr(cli, "index_project", rec)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 4
    assert waiting(d) == [""], "the last request stays for the next indexer"
    assert lock.MAX_PASSES == 4 and "MAX_PASSES = 50" in Path(lock.__file__).read_text(), \
        "the bound is a guard against a loop, set far above any rebase"


def test_an_interrupted_pass_stops_the_indexer(tmp_path, monkeypatch):
    """The indexer notes SIGINT and SIGTERM and returns `interrupted`. Killing an indexer that is using too much
    memory must stop it: it does not go on to the next request or the next pass."""
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)
    lock.add_pending(d, str(other))           # another request is waiting
    rec = Recorder(result=lambda n: stats(interrupted=True))
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert len(rec.calls) == 1, "one pass was interrupted and no other started"
    assert result.exit_code == 130
    assert sorted(waiting(d)) == sorted(["", str(other)]), "the interrupted request and the one not reached wait"
    again = lock.acquire(d)
    assert again is not None
    lock.release(again)


def test_a_waiting_request_for_a_path_that_is_gone_is_skipped_and_the_others_run(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)
    lock.add_pending(d, str(tmp_path / "deleted-since"))
    lock.add_pending(d, str(other))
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
    lock.add_pending(d, str(other))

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
    assert waiting(d) == [""]


# ---- what the second review found (2026-12-16) ----

def test_a_request_whose_indexer_died_is_retried_once_then_dropped(tmp_path):
    """SIGKILL, or Ctrl-C before the indexer installs its handlers, leaves a started request waiting. The next index
    retries it once; if that one dies too, the request is dropped instead of being replayed on every later commit."""
    _, d = project(tmp_path)
    lock.add_pending(d, "/repo/a")
    for _ in range(lock.MAX_ATTEMPTS):
        [req] = lock.pending(d)
        lock.start(req)                              # an indexer takes it, and dies before done()
    assert waiting(d) == [], "started MAX_ATTEMPTS times: dropped"
    assert lock.MAX_ATTEMPTS == 2


def test_a_pass_that_dies_releases_the_lock_and_keeps_its_request_for_one_retry(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)

    def dies(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "index_project", dies)
    CliRunner().invoke(cli.cli, ["index"])
    again = lock.acquire(d)
    assert again is not None, "the lock is released however the pass ends"
    lock.release(again)
    [req] = lock.pending(d)
    assert req.target == ""
    import json
    assert [json.loads(f.read_text())["attempts"] for f in req.files] == [1], "started once, kept for one retry"

def test_a_request_left_by_a_dead_indexer_is_run_once_more(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    lock.add_pending(d, "")
    lock.start(lock.pending(d)[0])                   # an indexer took it and died
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    result = CliRunner().invoke(cli.cli, ["index", str(root / ".git")])
    assert result.exit_code == 0, result.output
    assert [c["target_dir"] for c in rec.calls] == [None, (root / ".git").resolve()], "the retry, then its own"


def test_a_request_too_old_to_be_current_is_dropped(tmp_path):
    import os
    import time
    _, d = project(tmp_path)
    lock.add_pending(d, "/repo/old")
    lock.add_pending(d, "/repo/new")
    old = next(p for p in (d / lock.PENDING_DIR).glob("*.json") if "old" in p.read_text())
    then = time.time() - lock.MAX_AGE - 60
    os.utime(old, (then, then))
    assert waiting(d) == ["/repo/new"]
    assert not old.exists()


def test_a_request_file_that_git_tracks_is_never_run(tmp_path, monkeypatch):
    """A repository could ship .claude/semdex/pending/x.json naming any directory; cloned, it would make the
    victim's first index read that directory into the index (and install a hook there). Only requests this machine
    made are run: one that git tracks is ignored, and left alone (it is the repository's file, not semdex's)."""
    import os
    root = tmp_path
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, env=env, check=True)
    git("init", "-q")
    d = root / ".claude" / "semdex"
    lock.add_pending(d, "/Users/someone")
    planted = next((d / lock.PENDING_DIR).glob("*.json"))
    git("add", "-f", str(planted))
    lock.add_pending(d, "")                          # one this machine made
    assert waiting(d) == [""]
    assert planted.exists()
    assert lock.has_pending(d)


def test_has_pending_and_pending_never_disagree_and_the_command_always_ends(tmp_path, monkeypatch):
    """A dangling link, a directory or an unreadable file under pending/ is no request: neither function counts
    it, so the command cannot loop on it."""
    import os
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    q = d / lock.PENDING_DIR
    q.mkdir()
    os.symlink(tmp_path / "nowhere.json", q / "a.json")
    (q / "b.json").mkdir()
    (q / "c.json").write_text('{"target": ""}')
    os.chmod(q / "c.json", 0)
    try:
        assert lock.pending(d) == [] and not lock.has_pending(d)
        rec = Recorder()
        monkeypatch.setattr(cli, "index_project", rec)
        result = CliRunner().invoke(cli.cli, ["index"])
        assert result.exit_code == 0, result.output
        assert len(rec.calls) == 1
    finally:
        os.chmod(q / "c.json", 0o600)


def test_the_command_ends_even_if_requests_never_stop_appearing(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(lock, "MAX_PASSES", 3)
    monkeypatch.setattr(cli.lock, "has_pending", lambda semdex_dir: True)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert len(rec.calls) <= 3


def test_a_failure_is_reported_even_when_a_later_drain_succeeds(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    real_release, state = lock.release, {"n": 0}

    def release(handle):
        state["n"] += 1
        if state["n"] == 1:
            lock.add_pending(d, "")                  # a request lands after the first drain
        real_release(handle)
    monkeypatch.setattr(cli.lock, "release", release)

    def result(n):
        if n == 1:
            raise RuntimeError("index failed")
        return stats()
    rec = Recorder(result=result)
    monkeypatch.setattr(cli, "index_project", rec)
    out = CliRunner().invoke(cli.cli, ["index"])
    assert len(rec.calls) == 2
    assert out.exit_code == 1, "the first drain failed"


def test_init_reports_a_failed_index(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)

    def boom(*a, **k):
        raise RuntimeError("index failed")
    monkeypatch.setattr(cli, "index_project", boom)
    installed = []
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: installed.append(1))
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    result = CliRunner().invoke(cli.cli, ["init"])
    assert result.exit_code == 1
    assert installed == [], "no hook for an index that failed to build"


def test_a_target_that_is_neither_a_file_nor_a_directory_is_refused(tmp_path, monkeypatch):
    import os
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    fifo = tmp_path / "a.fifo"
    os.mkfifo(fifo)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    result = CliRunner().invoke(cli.cli, ["index", str(fifo)])
    assert result.exit_code == 1
    assert rec.calls == [] and waiting(d) == []


def test_a_relative_target_is_queued_as_an_absolute_path(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    (root / "sub").mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "index_project", Recorder())
    held = lock.acquire(d)
    try:
        CliRunner().invoke(cli.cli, ["index", "sub"])
    finally:
        lock.release(held)
    assert waiting(d) == [str((root / "sub").resolve())]

