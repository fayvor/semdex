"""At most one indexer per index.

A post-commit hook starts `semdex index` in the background on every commit, so a rebase of N commits starts N
indexers. Each loads the embedding model; several at once can exhaust a machine's memory. This module lets one run
and makes the others stand aside without losing their request.

- acquire() takes a non-blocking exclusive lock on <semdex dir>/index.lock, or returns None when another indexer
  holds it. The lock belongs to the open file, so it is released when the process exits, however it exits.
- A request that finds the lock held is written to <semdex dir>/index.pending (add_pending). The indexer that holds
  the lock reads and clears the file when it finishes a pass (take_pending) and runs what it finds, for at most
  MAX_PASSES passes, so an indexer that keeps receiving requests still ends.
"""
from __future__ import annotations

import fcntl
import os
from pathlib import Path

LOCK_NAME = "index.lock"
PENDING_NAME = "index.pending"
MAX_PASSES = 5          # passes one indexer makes before it leaves the rest to the next one


def acquire(semdex_dir: Path):
    """The open lock file when this process now holds the index lock, None when another indexer holds it."""
    semdex_dir.mkdir(parents=True, exist_ok=True)
    handle = open(semdex_dir / LOCK_NAME, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def release(handle) -> None:
    """Give the index lock back."""
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def add_pending(semdex_dir: Path, request: str) -> None:
    """Leave an index request for the indexer that holds the lock: "" for the whole project, else a path."""
    semdex_dir.mkdir(parents=True, exist_ok=True)
    with open(semdex_dir / PENDING_NAME, "a") as f:      # one short line: an append is not interleaved
        f.write(request + "\n")


def take_pending(semdex_dir: Path) -> list[str]:
    """The requests left since the last take, each once, in the order they first arrived; and clear them."""
    path = semdex_dir / PENDING_NAME
    taken = path.with_name(f"{PENDING_NAME}.{os.getpid()}")
    try:
        os.replace(path, taken)                           # whole file or nothing: a request added after stays for the next take
    except FileNotFoundError:
        return []
    try:
        lines = taken.read_text().split("\n")[:-1]
    finally:
        taken.unlink(missing_ok=True)
    return list(dict.fromkeys(lines))
