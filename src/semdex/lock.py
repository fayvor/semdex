"""At most one indexer per index, and a commit made while one runs still indexed.

A post-commit hook starts `semdex index` in the background on every commit, so a rebase of N commits starts N
indexers. Each loads the embedding model; several at once can exhaust a machine's memory. This module lets one run.

The lock. acquire() takes an exclusive lock on <semdex dir>/index.lock without waiting, or returns None when another
indexer holds it; wait_for() polls for it for at most FORCE_WAIT seconds. The lock belongs to the open file, so it
is released when the process exits, however it exits. (On Linux, where worker processes are forked, a worker
inherits the open file and keeps the lock while it lives; macOS starts workers with spawn.)

The flag. <semdex dir>/index.again is one empty file that says "index the project again". An indexer that finds the
lock held sets it (ask_again) and stands aside; the holder clears it before each incremental pass (take_again) and
runs another while it is set, at most MAX_PASSES in all, and looks at it once more after it lets go of the lock. The
flag names nothing and carries nothing: a file a repository ships in its place can at most cause one extra
incremental index. Setting it never writes through a symlink, and clearing it removes only the name itself.

Earlier versions kept a queue of request files naming targets; every such file had to be trusted, parsed, signed and
cleaned up, and four reviews found a way in each time (2026-12-16). The flag replaces it.
"""
from __future__ import annotations

import errno
import fcntl
import os
import time
from pathlib import Path

LOCK_NAME = "index.lock"
AGAIN = "index.again"
MAX_PASSES = 20         # incremental passes one indexer makes for the flag before it leaves the rest
FORCE_WAIT = 1800       # seconds an explicit, forced or initial index waits for a running one before it gives up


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


def wait_for(semdex_dir: Path, seconds: float | None = None):
    """The lock, polling for it for at most `seconds` (FORCE_WAIT by default); None when it stayed held."""
    deadline = time.monotonic() + (FORCE_WAIT if seconds is None else seconds)
    while True:
        held = acquire(semdex_dir)
        if held is not None:
            return held
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        time.sleep(min(0.5, left))


def release(handle) -> None:
    """Give the index lock back."""
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def again(semdex_dir: Path) -> bool:
    """Whether the flag is set: a file or a symlink by that name (a directory is not the flag)."""
    path = semdex_dir / AGAIN
    return path.is_symlink() or path.is_file()


def ask_again(semdex_dir: Path) -> None:
    """Set the flag. Never writes through a symlink: one already there already reads as set."""
    path = semdex_dir / AGAIN
    if again(semdex_dir):
        return
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.EISDIR, errno.EEXIST):
            return                            # a symlink (set already) or a directory (not ours): leave it
        raise
    os.close(fd)


def take_again(semdex_dir: Path) -> bool:
    """Clear the flag: True when it was set. Removes only the name (a symlink's target is untouched)."""
    if not again(semdex_dir):
        return False
    try:
        os.unlink(semdex_dir / AGAIN)
    except FileNotFoundError:
        return False                          # another process cleared it meanwhile
    return True
