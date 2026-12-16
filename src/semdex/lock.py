"""At most one indexer per index, and no index request lost or replayed for ever.

A post-commit hook starts `semdex index` in the background on every commit, so a rebase of N commits starts N
indexers. Each loads the embedding model; several at once can exhaust a machine's memory. This module lets one run
and makes the others stand aside without losing what they asked for.

The lock. acquire() takes an exclusive lock on <semdex dir>/index.lock: without waiting, returning None when another
indexer holds it, or waiting for it (a forced index, which must not be queued). The lock belongs to the open file,
so it is released when the process exits, however it exits. (On Linux, where worker processes are forked, a worker
inherits the open file and would keep the lock while it lives; macOS starts workers with spawn.)

The requests. An index request that may have to wait is written to <semdex dir>/pending/, one small file each
(add_pending): its target, "" for the whole project or else an absolute path. A file is written under a temporary
name and renamed into place, so a reader sees it whole or not at all, and one made while another indexer reads the
directory is simply in the next reading. The indexer that holds the lock marks a request started (start) before it
runs it and removes its files once it has been run (done). A request whose indexer died keeps its files: it is
retried by the next indexer, once (MAX_ATTEMPTS), and a request older than MAX_AGE is dropped.

Only requests this machine made are run: a request file that git tracks (one shipped in a repository) is ignored.

Who runs a request. Whoever makes one tries the lock afterwards; if it is held, the holder will see the request,
because a holder looks again after it lets go of the lock (the index command does). So a request is run either by
the running indexer or by the one that made it, never left for some later commit.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import NamedTuple

LOCK_NAME = "index.lock"
PENDING_DIR = "pending"
MAX_PASSES = 50         # passes one indexer makes before it leaves the rest: a guard against a loop, set far above any rebase
MAX_ATTEMPTS = 2        # times a request is started; one whose indexer died twice is dropped
MAX_AGE = 3600          # seconds a request may wait; an older one is dropped


class Request(NamedTuple):
    target: str                 # "" for the whole project, else an absolute path to a file or directory
    files: tuple                # the request files this stands for (several, when the same target was asked for again)


def acquire(semdex_dir: Path, wait: bool = False):
    """The open lock file when this process now holds the index lock. Without `wait`, None when another indexer
    holds it; with `wait`, block until it is free. Any other failure to lock is raised: it is not a reason to stand
    aside."""
    semdex_dir.mkdir(parents=True, exist_ok=True)
    handle = open(semdex_dir / LOCK_NAME, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except BaseException:
        handle.close()
        raise
    return handle


def release(handle) -> None:
    """Give the index lock back."""
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _write(path: Path, record: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, path)                        # in place whole, or not there


def add_pending(semdex_dir: Path, target: str) -> None:
    """Leave an index request: `target` is "" for the whole project, else an absolute path."""
    d = semdex_dir / PENDING_DIR
    d.mkdir(parents=True, exist_ok=True)
    _write(d / f"{time.time_ns():020d}-{os.getpid()}-{uuid.uuid4().hex[:8]}.json", {"target": target, "attempts": 0})


def _tracked(semdex_dir: Path) -> set[str]:
    """The names of the request files that git tracks in the project (none when the project is not a git repo)."""
    from semdex.git import git_env
    d = semdex_dir / PENDING_DIR
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--", "."], cwd=d, capture_output=True, env=git_env(),
                             timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return set()
    if out.returncode != 0:
        return set()
    return {Path(p).name for p in out.stdout.decode("utf-8", "replace").split("\0") if p}


def pending(semdex_dir: Path) -> list[Request]:
    """The waiting requests, oldest first, each target once. Reading them removes none that can still be run (done
    removes those); it drops what can no longer be: an unparsable file, one too old, one started MAX_ATTEMPTS times.
    A path that is not a readable regular file, or a file git tracks, is no request and is left alone."""
    d = semdex_dir / PENDING_DIR
    if not d.is_dir():
        return []
    names = sorted(p.name for p in d.iterdir() if p.suffix == ".json" and not p.name.startswith("."))
    if not names:
        return []
    tracked = _tracked(semdex_dir)
    now = time.time()
    by_target: dict[str, list] = {}
    for name in names:
        path = d / name
        if name in tracked:
            continue
        try:
            if not path.is_file() or path.is_symlink():
                continue
            age = now - path.stat().st_mtime
            rec = json.loads(path.read_text())
            target, attempts = str(rec["target"]), int(rec.get("attempts", 0))
        except (FileNotFoundError, PermissionError, IsADirectoryError):
            continue                              # gone meanwhile, or not ours to read
        except (ValueError, KeyError, TypeError, OSError):
            path.unlink(missing_ok=True)          # not a request: nothing can be run from it
            continue
        if attempts >= MAX_ATTEMPTS or age > MAX_AGE:
            path.unlink(missing_ok=True)
            continue
        by_target.setdefault(target, []).append(path)
    return [Request(target, tuple(files)) for target, files in by_target.items()]


def start(request: Request) -> None:
    """Note that an indexer is starting `request`: if it dies, the next one retries it at most once more."""
    for path in request.files:
        try:
            rec = json.loads(path.read_text())
            rec["attempts"] = int(rec.get("attempts", 0)) + 1
            _write(path, rec)
        except (OSError, ValueError, KeyError, TypeError):
            continue


def done(request: Request) -> None:
    """Forget a request that has been run (or that can never be)."""
    for path in request.files:
        path.unlink(missing_ok=True)


def has_pending(semdex_dir: Path) -> bool:
    """Whether a request is waiting: the same reading as pending(), so the two never disagree."""
    return bool(pending(semdex_dir))
