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
  7. only requests this user's semdex made are run, and only those are ever deleted: each is signed with a key kept
     outside every repository, so a file shipped in a repository, or a queue directory that is a symlink, can make
     semdex neither index a path nor delete a file;
  8. every exit is bounded and tells the truth: no loop without a bound, and a failure is not reported as success.

Three pre-push reviews (2026-12-16) found 2 to 8 broken in earlier versions; each finding has a test here.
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


def test_init_waits_for_a_running_indexer_then_builds_its_own_index(tmp_path, monkeypatch):
    """init judges its own index, so it does not leave it to another process: beside a running indexer it waits
    for the lock (at most lock.FORCE_WAIT), then indexes. It never indexes beside one."""
    import threading
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    inside = []
    rec = Recorder(during=lambda n: inside.append(lock.acquire(d) is None))   # is the lock held during the pass?
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    held = lock.acquire(d)
    threading.Timer(0.3, lock.release, args=(held,)).start()
    try:
        _alarm(20)
        result = CliRunner().invoke(cli.cli, ["init"])
    finally:
        _no_alarm()
    assert result.exit_code == 0, result.output
    assert "Waiting for" in result.output
    assert len(rec.calls) == 1 and inside == [True], "it indexed once, holding the lock"


def test_init_gives_up_after_the_bound_and_installs_no_hook(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(lock, "FORCE_WAIT", 0.3)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    installed = []
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: installed.append(1))
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    held = lock.acquire(d)
    try:
        _alarm(10)
        result = CliRunner().invoke(cli.cli, ["init"])
    finally:
        _no_alarm()
        lock.release(held)
    assert result.exit_code == 1
    assert rec.calls == [] and installed == []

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


# ---- what the third review found (2026-12-16) ----

def _alarm(seconds):
    """Fail, rather than hang, if the code under test loops."""
    import signal

    def boom(*a):
        raise AssertionError(f"still running after {seconds} s: a loop with no bound")
    signal.signal(signal.SIGALRM, boom)
    signal.alarm(seconds)


def _no_alarm():
    import signal
    signal.alarm(0)


def test_a_forced_index_waits_for_the_running_one_runs_forced_and_queues_nothing(tmp_path, monkeypatch):
    """A forced whole-project index deletes the database before it rebuilds. Queued, it would be run by whichever
    indexer drained the queue next: so it is never queued. It waits for the running indexer, then runs itself."""
    import threading
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)
    threading.Timer(0.3, lock.release, args=(held,)).start()          # the running indexer finishes
    result = CliRunner().invoke(cli.cli, ["index", "--force"])
    assert result.exit_code == 0, result.output
    assert "Waiting for" in result.output
    assert "Rebuilding full index from scratch" in result.output
    assert len(rec.calls) == 1
    assert not lock.has_pending(d), "nothing was queued"


def test_queued_requests_are_never_run_forced(tmp_path, monkeypatch):
    """The property that makes a forced request safe to stand aside from: whoever drains the queue runs every
    request unforced, whatever the process that drains it was asked to do."""
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)
    lock.add_pending(d, str(other))
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    result = CliRunner().invoke(cli.cli, ["index", "--force"])
    assert result.exit_code == 0, result.output
    assert [(c["target_dir"], c["force"]) for c in rec.calls] == [(None, False), (other.resolve(), False)], \
        "its own forced run (the whole project wipes and rebuilds: index_project is called unforced), then the queue"
    assert "Rebuilding full index from scratch" in result.output


def test_requests_queued_during_a_forced_run_are_run_after_it(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)
    rec = Recorder(during=lambda n: n == 1 and lock.add_pending(d, str(other)))
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    result = CliRunner().invoke(cli.cli, ["index", "--force", str(other)])
    assert result.exit_code == 0, result.output
    assert [(c["target_dir"], c["force"]) for c in rec.calls] == [(other.resolve(), True), (other.resolve(), False)]
    assert not lock.has_pending(d)


def test_an_interrupted_forced_run_stops_without_draining(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    lock.add_pending(d, "")
    rec = Recorder(result=lambda n: stats(interrupted=True))
    monkeypatch.setattr(cli, "index_project", rec)
    result = CliRunner().invoke(cli.cli, ["index", "--force"])
    assert result.exit_code == 130
    assert len(rec.calls) == 1
    assert waiting(d) == [""], "the queued request still waits"


def test_a_forced_index_gives_up_waiting_after_a_bound(tmp_path, monkeypatch):
    """A holder that is stopped (Ctrl-Z) or hung must not leave `index --force`, the natural recovery step, waiting
    for ever."""
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(lock, "FORCE_WAIT", 0.3)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)
    try:
        _alarm(10)
        result = CliRunner().invoke(cli.cli, ["index", "--force"])
    finally:
        _no_alarm()
        lock.release(held)
    assert result.exit_code == 1
    assert "gave up" in result.output.lower()
    assert rec.calls == [] and not lock.has_pending(d)
    assert lock.FORCE_WAIT == 0.3 and "FORCE_WAIT = 1800" in Path(lock.__file__).read_text()


def test_a_request_without_this_users_signature_is_never_run_and_never_deleted(tmp_path):
    """A repository can ship .claude/semdex/pending/<name>.json naming any directory. Unsigned, or signed with
    another key, it is not a request: it is neither run nor deleted (it may be the repository's own file)."""
    import json
    _, d = project(tmp_path)
    q = d / lock.PENDING_DIR
    q.mkdir()
    planted = [q / "00000000000000000001-1-deadbeef.json", q / "00000000000000000002-1-deadbeef.json"]
    planted[0].write_text(json.dumps({"target": "/Users/someone", "attempts": 0}))
    planted[1].write_text(json.dumps({"target": "/Users/someone", "attempts": 0, "sig": "0" * 64}))
    lock.add_pending(d, "")                          # one this user's semdex made
    assert waiting(d) == [""]
    assert all(p.exists() for p in planted)
    for r in lock.pending(d):
        lock.done(r)
    assert all(p.exists() for p in planted), "done() removes only what it was given"
    assert not lock.has_pending(d)


def test_files_that_are_not_semdex_requests_are_never_deleted(tmp_path):
    """An unparsable file, a file of another name, or a request whose fields are broken: semdex deletes a file only
    when its own signature proves it wrote it."""
    import json
    _, d = project(tmp_path)
    q = d / lock.PENDING_DIR
    q.mkdir()
    (q / "notes.json").write_text("{not json")
    (q / "settings.json").write_text(json.dumps({"theme": "dark"}))
    (q / "00000000000000000003-1-deadbeef.json").write_text("{broken")
    assert lock.pending(d) == []
    assert sorted(p.name for p in q.iterdir()) == ["00000000000000000003-1-deadbeef.json", "notes.json",
                                                     "settings.json"]


def test_a_symlinked_queue_is_refused_and_nothing_it_points_at_is_touched(tmp_path, monkeypatch):
    import json
    import os
    import time
    root, d = project(tmp_path)
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "settings.json").write_text(json.dumps({"keep": True}))
    (victim / "old.json").write_text("{}")
    then = time.time() - 7200
    os.utime(victim / "old.json", (then, then))
    os.symlink(victim, d / lock.PENDING_DIR)
    assert lock.pending(d) == [] and not lock.has_pending(d)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "index_project", Recorder())
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 1
    assert "pending" in result.output and "symlink" in result.output
    assert sorted(p.name for p in victim.iterdir()) == ["old.json", "settings.json"], "nothing written or deleted"


def test_a_signed_request_with_broken_fields_is_dropped_not_fatal(tmp_path, monkeypatch):
    """A request this user's semdex wrote whose attempts field is unusable (Infinity, a string): dropped, and no
    later index crashes on it."""
    import json
    root, d = project(tmp_path)
    lock.add_pending(d, "")
    [f] = list((d / lock.PENDING_DIR).glob("*.json"))
    for bad in ("Infinity", '"two"', "-1e400"):
        rec = json.loads(f.read_text())
        f.write_text(json.dumps(rec).replace('"attempts": 0', f'"attempts": {bad}'))
        assert lock.pending(d) == []
        assert not f.exists()
        lock.add_pending(d, "")
        [f] = list((d / lock.PENDING_DIR).glob("*.json"))


def test_a_request_waiting_behind_a_long_pass_is_still_run(tmp_path, monkeypatch):
    """No age limit: a request that waited two hours behind a slow pass is run (two started attempts are the only
    bound on replay)."""
    import os
    import time
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)

    def arrive_and_age(n):
        if n == 1:
            lock.add_pending(d, str(other))
            then = time.time() - 7200
            for f in (d / lock.PENDING_DIR).glob("*.json"):
                os.utime(f, (then, then))
    rec = Recorder(during=arrive_and_age)
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    result = CliRunner().invoke(cli.cli, ["index"])
    assert result.exit_code == 0, result.output
    assert [c["target_dir"] for c in rec.calls] == [None, other.resolve()]


def test_the_command_ends_even_if_requests_never_stop_appearing(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(lock, "MAX_PASSES", 3)
    monkeypatch.setattr(cli.lock, "has_pending", lambda semdex_dir: True)
    rec = Recorder(during=lambda n: lock.add_pending(d, ""))
    monkeypatch.setattr(cli, "index_project", rec)
    try:
        _alarm(20)
        result = CliRunner().invoke(cli.cli, ["index"])
    finally:
        _no_alarm()
    assert result.exit_code == 0, result.output
    assert 3 <= len(rec.calls) <= 9, "bounded: MAX_PASSES drains of at most MAX_PASSES passes"


def test_init_judges_its_own_index_not_an_unrelated_queued_request(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    other = tmp_path / "other-repo"
    other.mkdir()
    monkeypatch.chdir(root)
    lock.add_pending(d, str(other))

    def result(n):
        if n == 2:
            raise RuntimeError("the queued request failed")
        return stats()
    rec = Recorder(result=result)
    monkeypatch.setattr(cli, "index_project", rec)
    installed = []
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: installed.append(a))
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    out = CliRunner().invoke(cli.cli, ["init"])
    assert out.exit_code == 0, out.output
    assert [c["target_dir"] for c in rec.calls] == [None, other.resolve()]
    assert len(installed) >= 1, "its own index succeeded, so its hook is installed"
    assert "the queued request failed" in out.output


def test_a_target_that_is_neither_a_file_nor_a_directory_is_refused_and_never_queued(tmp_path, monkeypatch):
    import os
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    fifo = tmp_path / "a.fifo"
    os.mkfifo(fifo)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)                           # another indexer is running: the request would be queued
    try:
        _alarm(10)
        result = CliRunner().invoke(cli.cli, ["index", str(fifo)])
    finally:
        _no_alarm()
        lock.release(held)
    assert result.exit_code == 1
    assert "not a file or a directory" in result.output
    assert rec.calls == [] and waiting(d) == []


def test_the_indexer_refuses_a_target_that_turned_into_something_else(tmp_path, monkeypatch):
    """The command checks its target when asked; by the time a queued request runs, the path may be a FIFO."""
    import os
    root, d = project(tmp_path)
    fifo = tmp_path / "later.fifo"
    os.mkfifo(fifo)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    from semdex.config import SemdexConfig
    with pytest.raises(ValueError):
        cli._run_index(root, SemdexConfig(project_root=root), str(fifo), False)
    assert rec.calls == []

