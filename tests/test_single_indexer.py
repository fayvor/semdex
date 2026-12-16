"""At most one indexer runs for an index at a time, and a commit made while one runs is still indexed.

Why: a post-commit hook starts `semdex index` in the background on every commit, so a rebase of N commits starts N
indexers at once. On 2026-12-16 eight of them ran together at 3.5 to 4.6 GB each and the machine ran out of memory.

The design (semdex.lock): an exclusive lock on the index, and one empty flag file, <semdex dir>/index.again.

- `semdex index` (the hooks' command) sets the flag, then tries the lock. With it, it runs incremental passes while
  the flag is set, clearing it before each; without it, it stands aside: the holder will see the flag.
- The holder looks at the flag once more after it lets go of the lock, so a flag set between its last look and its
  release is not missed.
- An explicit target, --force and init never stand aside: they wait for the lock (at most lock.FORCE_WAIT), run,
  then run any pass the flag asks for.

Earlier versions kept a queue of request files naming targets. Four pre-push reviews (2026-12-16) found that every
such file has to be trusted, parsed, signed and cleaned up, and each fix opened another way in. The flag names
nothing, so a file a repository ships can at most cause one extra incremental index.

The invariants:

  1. two indexers never run on one index at the same time, whatever starts them;
  2. a commit made while an indexer runs is indexed before the index is left alone;
  3. no loop without a bound: passes are counted, and waiting for the lock gives up after FORCE_WAIT;
  4. a forced index runs only for the process that asked for it;
  5. an interrupted indexer stops, and a failing pass never leaves the lock held;
  6. the flag is semdex's own: setting it writes nothing through a symlink, and nothing else in the directory is
     read or deleted;
  7. exit codes tell the truth: the worst of what this process ran; init judges its own index.
"""
import os
import subprocess
import sys
import textwrap
import threading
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


class Recorder:
    """A stand-in for index_project that notes each call and can do something during it."""

    def __init__(self, during=None, result=None):
        self.calls, self.during, self.result = [], during, result or (lambda n: stats())

    def __call__(self, root, config, files=None, target_dir=None, force=False):
        self.calls.append({"files": files, "target_dir": target_dir, "force": force})
        if self.during:
            self.during(len(self.calls))
        return self.result(len(self.calls))


def _alarm(seconds):
    """Fail, rather than hang, if the code under test loops. Tests that use it also assert `result.exception`, since
    CliRunner turns the alarm's AssertionError into an exit code."""
    import signal

    def boom(*a):
        raise TimeoutError(f"still running after {seconds} s: a loop with no bound")
    signal.signal(signal.SIGALRM, boom)
    signal.alarm(seconds)


def _no_alarm():
    import signal
    signal.alarm(0)


def invoke(*args):
    try:
        _alarm(20)
        result = CliRunner().invoke(cli.cli, list(args))
    finally:
        _no_alarm()
    assert not isinstance(result.exception, TimeoutError), "the command did not end"
    return result


def free(d):
    held = lock.acquire(d)
    assert held is not None, "the lock is free"
    lock.release(held)


# ---- the lock ----

def test_the_lock_is_held_by_one_at_a_time(tmp_path):
    _, d = project(tmp_path)
    first = lock.acquire(d)
    assert first is not None
    assert lock.acquire(d) is None, "a second indexer does not get the lock while the first holds it"
    lock.release(first)
    free(d)


def test_only_a_held_lock_reads_as_held(tmp_path, monkeypatch):
    import errno
    _, d = project(tmp_path)

    def broken(fd, op):
        raise OSError(errno.ENOLCK, "no locks available")
    monkeypatch.setattr(lock.fcntl, "flock", broken)
    with pytest.raises(OSError):
        lock.acquire(d)


def test_six_processes_started_together_run_one_at_a_time(tmp_path):
    """Across real processes. Each one holds the lock for a while and notes its start and end; a process that finds
    the lock held waits and tries again, so all six run, and no two overlap."""
    _, d = project(tmp_path)
    log = tmp_path / "log.txt"
    script = textwrap.dedent(f"""
        import time
        from pathlib import Path
        from semdex import lock
        h = lock.wait_for(Path({str(d)!r}), 30)
        assert h is not None
        with open({str(log)!r}, "a") as f:
            f.write("start\\n"); f.flush()
            time.sleep(0.2)
            f.write("end\\n"); f.flush()
        lock.release(h)
    """)
    env = {"PYTHONPATH": str(Path(cli.__file__).resolve().parents[1]), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    procs = [subprocess.Popen([sys.executable, "-c", script], env=env) for _ in range(6)]
    for p in procs:
        assert p.wait(timeout=60) == 0
    assert log.read_text().split() == ["start", "end"] * 6, "six runs, never two at once"


def test_waiting_for_the_lock_gives_up_after_its_bound(tmp_path):
    import time
    _, d = project(tmp_path)
    held = lock.acquire(d)
    try:
        started = time.monotonic()
        assert lock.wait_for(d, 0.3) is None
        assert time.monotonic() - started < 2
    finally:
        lock.release(held)


# ---- the flag ----

def test_the_flag_is_set_taken_once_and_read_without_side_effects(tmp_path):
    _, d = project(tmp_path)
    assert not lock.again(d) and not lock.take_again(d)
    lock.ask_again(d)
    lock.ask_again(d)
    assert lock.again(d) and lock.again(d), "reading it changes nothing"
    assert lock.take_again(d)
    assert not lock.again(d) and not lock.take_again(d)


def test_setting_the_flag_writes_nothing_through_a_symlink(tmp_path):
    """A repository can ship .claude/semdex/index.again as a symlink to a file of the victim's. Setting the flag
    must not create, truncate or touch the file it points at."""
    import time
    _, d = project(tmp_path)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    then = time.time() - 3600
    os.utime(victim, (then, then))
    os.symlink(victim, d / lock.AGAIN)
    lock.ask_again(d)
    assert victim.read_text() == "keep" and abs(victim.stat().st_mtime - then) < 1
    assert lock.again(d)
    assert lock.take_again(d)
    assert victim.read_text() == "keep", "clearing it removed the link, not the file"
    assert not (d / lock.AGAIN).exists() and victim.exists()


def test_a_directory_in_place_of_the_flag_is_no_flag_and_breaks_nothing(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    (d / lock.AGAIN).mkdir()
    (d / lock.AGAIN / "kept.txt").write_text("x")
    assert not lock.again(d) and not lock.take_again(d)
    lock.ask_again(d)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    result = invoke("index")
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 1, "it still indexed, once"
    assert (d / lock.AGAIN / "kept.txt").read_text() == "x"


def test_nothing_else_in_the_semdex_directory_is_read_or_removed(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    (d / "pending").mkdir()
    (d / "pending" / "00000000000000000001-1-deadbeef.json").write_text('{"target": "/Users/someone"}')
    (d / "notes.json").write_text("{not json")
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    result = invoke("index")
    assert result.exit_code == 0, result.output
    assert [c["target_dir"] for c in rec.calls] == [None], "the project, and no path named by a file"
    assert (d / "pending" / "00000000000000000001-1-deadbeef.json").exists() and (d / "notes.json").exists()


# ---- the index command ----

def test_an_index_started_while_another_runs_stands_aside_and_leaves_the_flag(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)
    try:
        result = invoke("index")
    finally:
        lock.release(held)
    assert result.exit_code == 0, result.output
    assert rec.calls == [], "it indexed nothing itself"
    assert "another" in result.output.lower() and "running" in result.output.lower()
    assert lock.again(d), "the running indexer will see it"


def test_a_free_index_runs_one_pass_and_clears_the_flag(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    result = invoke("index")
    assert result.exit_code == 0, result.output
    assert [(c["target_dir"], c["force"]) for c in rec.calls] == [(None, False)]
    assert not lock.again(d)
    free(d)


def test_commits_made_during_a_pass_are_indexed_in_one_more_pass(tmp_path, monkeypatch):
    """Three commits land while the first pass runs: each sets the flag; one more pass covers them all."""
    root, d = project(tmp_path)
    monkeypatch.chdir(root)

    def three_commits(n):
        if n == 1:
            for _ in range(3):
                lock.ask_again(d)
    rec = Recorder(during=three_commits)
    monkeypatch.setattr(cli, "index_project", rec)
    result = invoke("index")
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 2
    assert not lock.again(d)


def test_a_flag_set_after_the_last_look_and_before_the_release_is_still_run(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    real_release, state = lock.release, {"n": 0}

    def release(handle):
        state["n"] += 1
        if state["n"] == 1:
            lock.ask_again(d)                        # a commit lands after the holder's last look
        real_release(handle)
    monkeypatch.setattr(cli.lock, "release", release)
    result = invoke("index")
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 2, "the holder looked again after releasing, and ran it"
    assert not lock.again(d)


def test_a_flag_set_just_as_the_holder_finishes_is_run_by_the_one_that_set_it(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)
    real_ask = lock.ask_again

    def ask_then_holder_finishes(semdex_dir):
        real_ask(semdex_dir)
        lock.release(held)                           # the holder exits right after the flag is set
    monkeypatch.setattr(cli.lock, "ask_again", ask_then_holder_finishes)
    result = invoke("index")
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 1
    assert not lock.again(d)


def test_the_passes_are_bounded_when_commits_never_stop(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(lock, "MAX_PASSES", 4)
    rec = Recorder(during=lambda n: lock.ask_again(d))   # a commit lands during every pass
    monkeypatch.setattr(cli, "index_project", rec)
    result = invoke("index")
    assert result.exception is None, result.exception
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 4
    assert lock.again(d), "the flag stays for the next indexer"
    assert "MAX_PASSES = 20" in Path(lock.__file__).read_text()


def test_an_interrupted_pass_stops_the_indexer_and_leaves_the_flag(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder(during=lambda n: lock.ask_again(d), result=lambda n: stats(interrupted=True))
    monkeypatch.setattr(cli, "index_project", rec)
    result = invoke("index")
    assert result.exit_code == 130
    assert len(rec.calls) == 1, "no further pass"
    assert lock.again(d), "a commit that landed during it is indexed by the next indexer"
    free(d)


def test_a_failing_pass_is_reported_and_never_leaves_the_lock_held(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)

    def boom(*a, **k):
        raise RuntimeError("index failed")
    monkeypatch.setattr(cli, "index_project", boom)
    result = invoke("index")
    assert result.exit_code == 1
    assert "index failed" in result.output
    free(d)


def test_a_keyboard_interrupt_out_of_a_pass_releases_the_lock(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)

    def dies(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "index_project", dies)
    CliRunner().invoke(cli.cli, ["index"])
    free(d)


def test_a_failure_is_kept_when_a_later_pass_succeeds(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)

    def result(n):
        if n == 1:
            lock.ask_again(d)
            raise RuntimeError("index failed")
        return stats()
    monkeypatch.setattr(cli, "index_project", Recorder(result=result))
    out = invoke("index")
    assert out.exit_code == 1


# ---- requests that never stand aside: an explicit target, --force, init ----

def test_a_forced_index_waits_for_the_running_one_runs_forced_then_any_pass_asked_for(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)

    def finish():
        lock.ask_again(d)                            # a commit landed while the other indexer ran
        lock.release(held)
    threading.Timer(0.3, finish).start()
    result = invoke("index", "--force")
    assert result.exception is None, result.exception
    assert result.exit_code == 0, result.output
    assert "Waiting for" in result.output and "Rebuilding full index from scratch" in result.output
    assert [c["force"] for c in rec.calls] == [False, False], \
        "the forced rebuild (index_project after the wipe), then an unforced pass for the flag"
    assert not lock.again(d)


def test_a_forced_index_never_sets_the_flag_or_forces_anyone_else(tmp_path, monkeypatch):
    """The flag carries no force: whoever runs a pass for it runs it unforced."""
    root, d = project(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(root)
    seen = []

    def watch(n):
        seen.append(lock.again(d))
    rec = Recorder(during=watch)
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    result = invoke("index", "--force", str(other))
    assert result.exit_code == 0, result.output
    assert [(c["target_dir"], c["force"]) for c in rec.calls] == [(other.resolve(), True)]
    assert seen == [False], "no flag was set on its behalf"


def test_an_interrupted_forced_run_stops_without_another_pass(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    lock.ask_again(d)
    rec = Recorder(result=lambda n: stats(interrupted=True))
    monkeypatch.setattr(cli, "index_project", rec)
    result = invoke("index", "--force")
    assert result.exit_code == 130
    assert len(rec.calls) == 1
    assert lock.again(d)


def test_a_forced_index_gives_up_waiting_after_the_bound(tmp_path, monkeypatch):
    """A holder that is stopped (Ctrl-Z) or hung must not leave the natural recovery step waiting for ever."""
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(lock, "FORCE_WAIT", 0.3)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)
    try:
        result = invoke("index", "--force")
    finally:
        lock.release(held)
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    assert result.exit_code == 1
    assert "gave up" in result.output.lower()
    assert rec.calls == [] and not lock.again(d)
    assert "FORCE_WAIT = 1800" in Path(lock.__file__).read_text()


def test_an_explicit_target_waits_and_runs_itself(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    held = lock.acquire(d)
    threading.Timer(0.3, lock.release, args=(held,)).start()
    result = invoke("index", str(other))
    assert result.exception is None, result.exception
    assert result.exit_code == 0, result.output
    assert [c["target_dir"] for c in rec.calls] == [other.resolve()]


def test_a_target_that_does_not_exist_is_an_error_whether_or_not_another_indexer_runs(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "index_project", Recorder())
    first = invoke("index", str(tmp_path / "nope"))
    held = lock.acquire(d)
    try:
        busy = invoke("index", str(tmp_path / "nope"))
    finally:
        lock.release(held)
    for r in (first, busy):
        assert r.exit_code == 1 and "not found" in r.output


def test_a_target_that_is_neither_a_file_nor_a_directory_is_refused_at_once(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    fifo = tmp_path / "a.fifo"
    os.mkfifo(fifo)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    held = lock.acquire(d)                           # it must not even wait for the lock
    try:
        result = invoke("index", str(fifo))
    finally:
        lock.release(held)
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    assert result.exit_code == 1 and "not a file or a directory" in result.output
    assert rec.calls == []


def test_the_indexer_refuses_a_target_that_turned_into_something_else(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    fifo = tmp_path / "later.fifo"
    os.mkfifo(fifo)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    from semdex.config import SemdexConfig
    with pytest.raises(ValueError):
        cli._run_index(root, SemdexConfig(project_root=root), str(fifo), False)
    assert rec.calls == []


def test_init_waits_for_a_running_indexer_then_builds_its_own_index(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    inside = []
    rec = Recorder(during=lambda n: inside.append(lock.acquire(d) is None))
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    held = lock.acquire(d)
    threading.Timer(0.3, lock.release, args=(held,)).start()
    result = invoke("init")
    assert result.exception is None, result.exception
    assert result.exit_code == 0, result.output
    assert "Waiting for" in result.output
    assert len(rec.calls) == 1 and inside == [True], "it indexed once, holding the lock"


def test_init_gives_up_after_the_bound_says_so_and_installs_no_hook(tmp_path, monkeypatch):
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
        result = invoke("init")
    finally:
        lock.release(held)
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    assert result.exit_code == 1
    assert "gave up" in result.output.lower() and "failed" not in result.output.lower()
    assert rec.calls == [] and installed == []


def test_init_reports_a_failed_index_and_installs_no_hook(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)

    def boom(*a, **k):
        raise RuntimeError("index failed")
    monkeypatch.setattr(cli, "index_project", boom)
    installed = []
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: installed.append(1))
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    result = invoke("init")
    assert result.exit_code == 1
    assert installed == []


def test_init_judges_its_own_index_not_a_pass_run_for_the_flag(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    lock.ask_again(d)

    def result(n):
        if n == 2:
            raise RuntimeError("the flag's pass failed")
        return stats()
    rec = Recorder(result=result)
    monkeypatch.setattr(cli, "index_project", rec)
    installed = []
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: installed.append(1))
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    out = invoke("init")
    assert out.exit_code == 0, out.output
    assert len(rec.calls) == 2 and installed == [1]


# ---- what the final review found (2026-12-16) ----

def _git(repo, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=True)


def _repo(path):
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "x@y.z")
    _git(path, "config", "user.name", "X")
    return path


def test_a_commit_made_during_a_pass_is_indexed_by_the_next_pass(tmp_path, monkeypatch):
    """End to end, with the real indexer: a pass records as indexed the commit it read when it started, not HEAD at
    its end. Otherwise a commit made during the pass is marked indexed without being read, and the extra pass the
    flag asks for finds nothing to do (the review reproduced exactly that)."""
    import semdex.indexer as ix
    from semdex.config import SemdexConfig
    from semdex.git import GitState, get_current_commit
    root = _repo(tmp_path / "proj")
    (root / "a.py").write_text("def a():\n    return 1\n")
    _git(root, "add", "a.py")
    _git(root, "commit", "-qm", "c0")
    config = SemdexConfig(project_root=root)
    config.ensure_dirs()
    ix.index_project(root, config)                   # the index is current at c0
    (root / "c.py").write_text("def c():\n    return 3\n")
    _git(root, "add", "c.py")
    _git(root, "commit", "-qm", "c1")
    c1 = get_current_commit(root)
    real = ix.LocalEmbedder
    state = {"done": False}

    class CommitsDuringThePass(real):
        def encode(self, texts):
            if not state["done"]:                    # a commit lands while the pass runs
                state["done"] = True
                (root / "b.py").write_text("def b():\n    return 2\n")
                _git(root, "add", "b.py")
                _git(root, "commit", "-qm", "c2")
            return super().encode(texts)
    monkeypatch.setattr(ix, "LocalEmbedder", CommitsDuringThePass)
    ix.index_project(root, config)
    assert state["done"], "the pass embedded something, so the commit landed during it"
    recorded = GitState(config.state_path).get_commit(str(root.resolve()))
    assert recorded == c1, "the commit the pass started from, not the one made during it"
    monkeypatch.setattr(ix, "LocalEmbedder", real)
    second = ix.index_project(root, config)
    assert second["files_indexed"] == 1, "the next pass indexes b.py"


def test_importing_the_cli_loads_no_heavy_module(tmp_path):
    """Every hook run imports the CLI before it tries the lock, and most of them only stand aside: the import must
    not load the embedding model, the vector store or the MCP server (about 195 MB before this was fixed)."""
    code = ("import sys, semdex.cli; "
            "print(','.join(m for m in ('fastembed', 'onnxruntime', 'lancedb', 'mcp', 'semdex.indexer', "
            "'semdex.store', 'semdex.server') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                         env={"PYTHONPATH": str(Path(cli.__file__).resolve().parents[1]), "PATH": "/usr/bin:/bin",
                              "HOME": str(tmp_path)})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "", f"loaded at import: {out.stdout.strip()}"


def test_no_wait_stands_aside_for_an_explicit_target(tmp_path, monkeypatch):
    """The external-repo hook passes --no-wait: a rebase there must not leave one waiting process per commit. The
    repo's next commit indexes what this one skipped (the index diffs from the last commit it recorded)."""
    root, d = project(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: None)
    held = lock.acquire(d)
    try:
        busy = invoke("index", "--no-wait", str(other))
    finally:
        lock.release(held)
    assert busy.exit_code == 0 and rec.calls == []
    assert "another" in busy.output.lower()
    assert not lock.again(d), "no flag: the flag asks for the project, not this repo"
    free_run = invoke("index", "--no-wait", str(other))
    assert free_run.exit_code == 0 and [c["target_dir"] for c in rec.calls] == [other.resolve()]


def test_init_interrupted_during_a_further_pass_exits_130_and_installs_nothing(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    lock.ask_again(d)
    rec = Recorder(result=lambda n: stats(interrupted=(n == 2)))
    monkeypatch.setattr(cli, "index_project", rec)
    installed = []
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: installed.append(1))
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    result = invoke("init")
    assert result.exit_code == 130
    assert len(rec.calls) == 2 and installed == []


def test_a_symlinked_lock_file_is_refused_and_its_target_never_created(tmp_path, monkeypatch):
    """A repository could ship .claude/semdex/index.lock -> ../../.git/index.lock: opening it with a create flag would
    make an empty .git/index.lock, and git would then refuse every write to that repository."""
    root, d = project(tmp_path)
    target = root / ".git" / "index.lock"
    os.symlink(Path("..") / ".." / ".git" / "index.lock", d / lock.LOCK_NAME)
    with pytest.raises(lock.UnsafeLock):
        lock.acquire(d)
    assert not target.exists()
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    result = invoke("index")
    assert result.exit_code == 1 and "index.lock" in result.output
    assert rec.calls == [] and not target.exists()


def test_a_fifo_or_a_socket_in_place_of_the_flag_neither_hangs_nor_fails(tmp_path, monkeypatch):
    import socket
    for kind in ("fifo", "socket"):
        (tmp_path / kind).mkdir()
        root, d = project(tmp_path / kind)
        path = d / lock.AGAIN
        if kind == "fifo":
            os.mkfifo(path)
        else:
            s = socket.socket(socket.AF_UNIX)
            here = os.getcwd()
            os.chdir(d)
            try:
                s.bind(lock.AGAIN)                   # a relative name: AF_UNIX paths are short on macOS
            finally:
                os.chdir(here)
        try:
            assert not lock.again(d)
            lock.ask_again(d)                        # returns at once
            monkeypatch.chdir(root)
            rec = Recorder()
            monkeypatch.setattr(cli, "index_project", rec)
            result = invoke("index")
            assert result.exception is None or isinstance(result.exception, SystemExit), (kind, result.exception)
            assert result.exit_code == 0, (kind, result.output)
            assert len(rec.calls) == 1, kind
        finally:
            if kind == "socket":
                s.close()


def test_a_flag_that_cannot_be_cleared_ends_the_passes_and_spares_init(tmp_path, monkeypatch):
    """os.unlink can fail (a read-only directory, a swap for a directory). The indexer must end, and init, whose
    own index succeeded, still installs its hook."""
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    lock.ask_again(d)
    real_unlink = os.unlink

    def refuse(path, *a, **k):
        if str(path).endswith(lock.AGAIN):
            raise PermissionError(1, "Operation not permitted", str(path))
        return real_unlink(path, *a, **k)
    monkeypatch.setattr(lock.os, "unlink", refuse)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    installed = []
    monkeypatch.setattr(cli, "install_hook", lambda *a, **k: installed.append(1))
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    result = invoke("init")
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    assert result.exit_code == 0, result.output
    assert installed == [1]
    assert len(rec.calls) <= lock.MAX_PASSES
    result = invoke("index")
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    assert result.exit_code == 0


@pytest.mark.parametrize("args", [["index", "--force"], ["init"]])
def test_a_base_exception_out_of_an_own_pass_releases_the_lock(tmp_path, monkeypatch, args):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)

    def dies(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "index_project", dies)
    monkeypatch.setattr(cli, "_install_skill", lambda: False)
    real_release, released = lock.release, []
    monkeypatch.setattr(cli.lock, "release", lambda h: (released.append(1), real_release(h)))
    CliRunner().invoke(cli.cli, args)
    assert released, "released by the command itself, not only by the process exiting"
    free(d)


def test_an_own_pass_counts_toward_the_bound(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(lock, "MAX_PASSES", 3)
    rec = Recorder(during=lambda n: lock.ask_again(d))
    monkeypatch.setattr(cli, "index_project", rec)
    result = invoke("index", "--force")
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 3, "the forced pass and two for the flag: three in all"


def test_when_another_indexer_takes_the_lock_after_the_release_the_flag_is_left_to_it(tmp_path, monkeypatch):
    root, d = project(tmp_path)
    monkeypatch.chdir(root)
    rec = Recorder()
    monkeypatch.setattr(cli, "index_project", rec)
    real_release, other = lock.release, {}

    def release(handle):
        real_release(handle)
        if "held" not in other:
            lock.ask_again(d)                        # a commit lands, and its indexer takes the lock first
            other["held"] = lock.acquire(d)
    monkeypatch.setattr(cli.lock, "release", release)
    try:
        result = invoke("index")
    finally:
        if other.get("held") is not None:
            real_release(other["held"])
    assert result.exit_code == 0, result.output
    assert len(rec.calls) == 1, "it did not run the other's pass"
    assert lock.again(d), "the flag is left for the indexer that holds the lock"


def test_four_real_processes_never_overlap_and_leave_no_flag_unserved(tmp_path):
    """The protocol across real processes: four `semdex index` started together, each pass a short sleep in place of
    the indexer. No two passes overlap, and when all four have exited no flag is left."""
    root, d = project(tmp_path)
    log = tmp_path / "log.txt"
    script = textwrap.dedent(f"""
        import time, sys
        import semdex.cli as cli
        def fake(*a, **k):
            with open({str(log)!r}, "a") as f:
                f.write("start\\n"); f.flush(); time.sleep(0.4); f.write("end\\n")
            return {{"files_discovered": 0, "files_indexed": 0, "chunks_created": 0}}
        cli.index_project = fake
        try:
            cli.cli(["index"], standalone_mode=False)
        except SystemExit:
            pass
    """)
    env = {"PYTHONPATH": str(Path(cli.__file__).resolve().parents[1]), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    procs = [subprocess.Popen([sys.executable, "-c", script], cwd=root, env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) for _ in range(4)]
    for p in procs:
        assert p.wait(timeout=60) == 0
    lines = log.read_text().split()
    assert lines and lines == ["start", "end"] * (len(lines) // 2), f"passes overlapped: {lines}"
    assert 1 <= len(lines) // 2 <= 4
    assert not lock.again(d), "every flag was served"
