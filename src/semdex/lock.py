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
import stat
import time
from pathlib import Path

LOCK_NAME = "index.lock"
AGAIN = "index.again"
MAX_PASSES = 20         # incremental passes one indexer makes for the flag before it leaves the rest
FORCE_WAIT = 1800       # seconds an explicit, forced or initial index waits for a running one before it gives up


class UnsafeLock(OSError):
    """index.lock is not a regular file of semdex's own (a symlink, a FIFO, a directory)."""


class StuckFlag(OSError):
    """index.again is set and cannot be cleared."""


def acquire(semdex_dir: Path):
    """The open lock file when this process now holds the index lock, None when another indexer holds it. The lock
    file is opened without following a symlink and must be a regular file (UnsafeLock otherwise): a repository could
    ship index.lock as a link to, say, its .git/index.lock, which opening with a create flag would make. Any other
    failure to lock is raised: it is not a reason to stand aside."""
    semdex_dir.mkdir(parents=True, exist_ok=True)
    path = semdex_dir / LOCK_NAME
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.EISDIR, errno.ENXIO, errno.EOPNOTSUPP):
            raise UnsafeLock(f"{path} is not a regular file (a symlink, a directory or a special file): semdex will "
                             "not use it as its lock") from e
        raise
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise UnsafeLock(f"{path} is not a regular file: semdex will not use it as its lock")
    handle = os.fdopen(fd, "a+")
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
    """Whether the flag is set: a regular file or a symlink by that name. A directory, a FIFO or a socket is not the
    flag, and is left alone."""
    try:
        mode = os.lstat(semdex_dir / AGAIN).st_mode
    except FileNotFoundError:
        return False
    return stat.S_ISREG(mode) or stat.S_ISLNK(mode)


def ask_again(semdex_dir: Path) -> None:
    """Set the flag, best effort. It never writes through a symlink, never opens anything already there (a FIFO would
    block), and never raises: the caller's own pass, when it gets the lock, runs whether or not the flag is set."""
    path = semdex_dir / AGAIN
    if os.path.lexists(path):
        return                                # set already, or something that is not ours
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    except OSError:
        return                                # made meanwhile by another process, or the directory is unwritable
    os.close(fd)


def take_again(semdex_dir: Path) -> bool:
    """Clear the flag: True when it was set. Removes only the name (a symlink's target is untouched). Raises
    StuckFlag when it is set and cannot be cleared, so a caller stops looking at it."""
    if not again(semdex_dir):
        return False
    try:
        os.unlink(semdex_dir / AGAIN)
    except FileNotFoundError:
        return False                          # another process cleared it meanwhile
    except OSError as e:
        raise StuckFlag(f"{semdex_dir / AGAIN} is set and cannot be cleared: {e}") from e
    return True
