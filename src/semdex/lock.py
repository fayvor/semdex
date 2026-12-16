"""At most one indexer per index; no index request lost, replayed for ever, or taken from anyone but this user.

A post-commit hook starts `semdex index` in the background on every commit, so a rebase of N commits starts N
indexers. Each loads the embedding model; several at once can exhaust a machine's memory. This module lets one run
and makes the others stand aside without losing what they asked for.

The lock. acquire() takes an exclusive lock on <semdex dir>/index.lock without waiting, or returns None when another
indexer holds it; wait_for() polls for it for at most FORCE_WAIT seconds (a forced index, which is never queued).
The lock belongs to the open file, so it is released when the process exits, however it exits. (On Linux, where
worker processes are forked, a worker inherits the open file and keeps the lock while it lives; macOS starts
workers with spawn.)

The requests. An index request that may have to wait is a file in <semdex dir>/pending/ (add_pending): its target,
"" for the whole project or else an absolute path, and a signature. The file is written under a temporary name and
renamed into place, so a reader sees it whole or not at all. The holder of the lock marks a request started (start)
before it runs it and removes its files once it has run (done). A request whose indexer died keeps its files and is
retried by the next indexer, once: one started MAX_ATTEMPTS times is dropped.

Trust. Each request is signed with a key kept outside every repository (~/.config/semdex/request.key, or the file
SEMDEX_KEY_FILE names). A file without this user's signature is not a request: it is never run and never deleted,
so a file shipped in a repository can make semdex neither index a path nor delete anything. Only files with
semdex's own name pattern are read at all, and a queue directory that is a symlink is refused outright.

Who runs a request. Whoever makes one tries the lock afterwards; if it is held, the holder will see the request,
because a holder looks again after it lets go of the lock (the index command does). So a request is run either by
the running indexer or by the one that made it, never left for some later commit.
"""
from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import time
import uuid
from pathlib import Path
from typing import NamedTuple

LOCK_NAME = "index.lock"
PENDING_DIR = "pending"
MAX_PASSES = 50         # passes one indexer makes before it leaves the rest: a guard against a loop, set far above any rebase
MAX_ATTEMPTS = 2        # times a request is started; one whose indexer died twice is dropped
FORCE_WAIT = 1800       # seconds a forced index waits for a running indexer before it gives up
NAME = re.compile(r"^\d{20}-\d+-[0-9a-f]{8}\.json$")


class UnsafeQueue(OSError):
    """The queue directory is not a plain directory inside the project's semdex directory."""


class Request(NamedTuple):
    target: str                 # "" for the whole project, else an absolute path to a file or directory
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


def _key() -> bytes:
    """This user's request key, made on first use (32 random bytes, readable by the user alone)."""
    path = Path(os.environ.get("SEMDEX_KEY_FILE") or Path.home() / ".config" / "semdex" / "request.key")
    try:
        return path.read_bytes()
    except FileNotFoundError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:                   # another process made it first
        return path.read_bytes()
    with os.fdopen(fd, "wb") as f:
        f.write(secrets.token_bytes(32))
    return path.read_bytes()


def _sign(semdex_dir: Path, target: str) -> str:
    message = f"{os.path.realpath(semdex_dir)}\0{target}".encode()
    return hmac.new(_key(), message, hashlib.sha256).hexdigest()


def _queue(semdex_dir: Path, make: bool = False) -> Path | None:
    """The queue directory, None when there is none yet. Raises UnsafeQueue when it is a symlink or does not resolve
    to itself inside the semdex directory."""
    d = semdex_dir / PENDING_DIR
    if d.is_symlink() or (d.exists() and Path(os.path.realpath(d)) != Path(os.path.realpath(semdex_dir)) / PENDING_DIR):
        raise UnsafeQueue(f"{d} is a symlink or lies outside {semdex_dir}: semdex will not read or write it")
    if not d.exists():
        if not make:
            return None
        d.mkdir(parents=True, exist_ok=True)
    if not d.is_dir():
        raise UnsafeQueue(f"{d} is not a directory")
    return d


def _write(path: Path, record: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, path)                        # in place whole, or not there


def add_pending(semdex_dir: Path, target: str) -> None:
    """Leave an index request: `target` is "" for the whole project, else an absolute path. Raises UnsafeQueue when
    the queue directory is not semdex's own."""
    d = _queue(semdex_dir, make=True)
    name = f"{time.time_ns():020d}-{os.getpid()}-{uuid.uuid4().hex[:8]}.json"
    _write(d / name, {"target": target, "attempts": 0, "sig": _sign(semdex_dir, target)})


def _read(semdex_dir: Path, path: Path):
    """(target, attempts) of a request this user's semdex wrote; "drop" for one it wrote that can no longer be run;
    None for anything else (not ours to read, run or delete)."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        rec = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or not isinstance(rec.get("target"), str) or not isinstance(rec.get("sig"), str):
        return None
    if not hmac.compare_digest(rec["sig"], _sign(semdex_dir, rec["target"])):
        return None
    attempts = rec.get("attempts", 0)
    if not isinstance(attempts, int) or isinstance(attempts, bool) or not 0 <= attempts < MAX_ATTEMPTS:
        return "drop"                         # ours, but started too often or broken: nothing to retry
    return rec["target"], attempts


def pending(semdex_dir: Path) -> list[Request]:
    """The waiting requests, oldest first, each target once. Reading them removes nothing that can still be run
    (done removes those); it drops only requests this user's semdex wrote that can no longer be (started
    MAX_ATTEMPTS times, or broken). Anything else in the directory is left alone. A queue directory that is not
    semdex's own (a symlink) reads as empty."""
    try:
        d = _queue(semdex_dir)
    except UnsafeQueue:
        return []
    if d is None:
        return []
    by_target: dict[str, list] = {}
    for name in sorted(n for n in os.listdir(d) if NAME.match(n)):
        path = d / name
        got = _read(semdex_dir, path)
        if got is None:
            continue
        if got == "drop":
            path.unlink(missing_ok=True)
            continue
        by_target.setdefault(got[0], []).append(path)
    return [Request(target, tuple(files)) for target, files in by_target.items()]


def start(request: Request) -> None:
    """Note that an indexer is starting `request`: if it dies, the next one retries it at most once more."""
    for path in request.files:
        try:
            rec = json.loads(path.read_text())
            rec["attempts"] = int(rec.get("attempts", 0)) + 1
            _write(path, rec)
        except (OSError, ValueError, TypeError, OverflowError):
            continue


def done(request: Request) -> None:
    """Forget a request that has been run (or that can never be)."""
    for path in request.files:
        path.unlink(missing_ok=True)


def has_pending(semdex_dir: Path) -> bool:
    """Whether a request is waiting: the same reading as pending(), so the two never disagree."""
    return bool(pending(semdex_dir))
