"""At most one indexer per index, and no index request lost.

A post-commit hook starts `semdex index` in the background on every commit, so a rebase of N commits starts N
indexers. Each loads the embedding model; several at once can exhaust a machine's memory. This module lets one run
and makes the others stand aside without losing what they asked for.

The lock. acquire() takes a non-blocking exclusive lock on <semdex dir>/index.lock, or returns None when another
indexer holds it. The lock belongs to the open file, so it is released when the process exits, however it exits.

The requests. Every index request is first written to <semdex dir>/pending/, one small file each (add_pending):
its target ("" for the whole project, else a path) and whether it was forced. A file is written under a temporary
name and renamed into place, so a reader sees it whole or not at all, and one made while another indexer reads the
directory is simply in the next reading. The indexer that holds the lock runs the waiting requests (pending) and
removes each one's files only when it has been run (done): an indexer that is killed leaves its requests there.

Who runs a request. Whoever makes one tries the lock afterwards; if it is held, the holder will see the request,
because a holder looks again after it lets go of the lock (the index command does). So a request is run either by
the running indexer or by the one that made it, never left for some later commit.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from pathlib import Path
from typing import NamedTuple

LOCK_NAME = "index.lock"
PENDING_DIR = "pending"
MAX_PASSES = 50         # passes one indexer makes before it leaves the rest: a guard against a loop, set far above any rebase


class Request(NamedTuple):
    target: str                 # "" for the whole project, else a file or directory
    force: bool
    files: tuple                # the request files this stands for (several, when the same target was asked for again)


def acquire(semdex_dir: Path):
    """The open lock file when this process now holds the index lock, None when another indexer holds it. Any other
    failure to lock is raised: it is not a reason to stand aside."""
    semdex_dir.mkdir(parents=True, exist_ok=True)
    handle = open(semdex_dir / LOCK_NAME, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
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


def add_pending(semdex_dir: Path, target: str, force: bool = False) -> None:
    """Leave an index request: `target` is "" for the whole project, else a path."""
    d = semdex_dir / PENDING_DIR
    d.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns():020d}-{os.getpid()}-{uuid.uuid4().hex[:8]}.json"
    tmp = d / f".{name}.tmp"
    tmp.write_text(json.dumps({"target": target, "force": bool(force)}))
    os.replace(tmp, d / name)                    # in place whole, or not there


def _files(semdex_dir: Path) -> list[Path]:
    d = semdex_dir / PENDING_DIR
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.suffix == ".json" and not p.name.startswith("."))


def pending(semdex_dir: Path) -> list[Request]:
    """The waiting requests, oldest first: each target once, forced when any waiting request for it was. Reading
    them removes nothing (done does)."""
    by_target: dict[str, list] = {}
    for path in _files(semdex_dir):
        try:
            rec = json.loads(path.read_text())
            target, force = str(rec["target"]), bool(rec.get("force"))
        except FileNotFoundError:
            continue                              # another reading finished it meanwhile
        except (ValueError, KeyError, TypeError):
            path.unlink(missing_ok=True)          # not a request: nothing can be run from it
            continue
        entry = by_target.setdefault(target, [False, []])
        entry[0] = entry[0] or force
        entry[1].append(path)
    return [Request(target, force, tuple(files)) for target, (force, files) in by_target.items()]


def done(request: Request) -> None:
    """Forget a request that has been run."""
    for path in request.files:
        path.unlink(missing_ok=True)


def has_pending(semdex_dir: Path) -> bool:
    return bool(_files(semdex_dir))
