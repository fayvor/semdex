from __future__ import annotations

import json
import signal
from pathlib import Path

import pathspec

from semdex.config import SemdexConfig, DEFAULT_EXCLUDES, BINARY_EXTENSIONS
from semdex.git import GitState, get_current_commit, is_ancestor, get_changed_files, is_git_repo, git_env


def _discover_via_git(root: Path, config: SemdexConfig) -> list[Path] | None:
    """Use git ls-files for fast discovery. Returns None if not a git repo."""
    import subprocess

    if not is_git_repo(root):
        return None

    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            capture_output=True,
            env=git_env(),   # the repository at `root`, whatever GIT_DIR a hook exported
            timeout=30,
        )
        if result.returncode != 0:
            return None

        # Parse null-separated output
        raw = result.stdout.decode("utf-8", errors="replace")
        rel_paths = [p for p in raw.split("\0") if p]

    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None

    # Apply our filters (excludes, binary, size)
    ignore_patterns = list(DEFAULT_EXCLUDES) + config.extra_excludes
    spec = pathspec.GitIgnoreSpec.from_lines(ignore_patterns)

    files = []
    for rel in rel_paths:
        if spec.match_file(rel):
            continue

        path = root / rel
        if path.suffix.lower() in BINARY_EXTENSIONS:
            continue

        try:
            # a regular file only: git tracks symlinks, and one to a directory (or a dangling one) is no file to read
            if not path.is_file() or path.stat().st_size > config.max_file_size:
                continue
        except OSError:
            continue

        files.append(path)

    return sorted(files)


def _discover_via_walk(root: Path, config: SemdexConfig, respect_gitignore: bool) -> list[Path]:
    """Fallback: walk filesystem with rglob."""
    ignore_patterns = list(DEFAULT_EXCLUDES) + config.extra_excludes

    if respect_gitignore:
        gitignore_path = root / ".gitignore"
        if gitignore_path.exists():
            ignore_patterns.extend(
                gitignore_path.read_text().splitlines()
            )

    spec = pathspec.GitIgnoreSpec.from_lines(ignore_patterns)
    files = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        rel = path.relative_to(root)

        if spec.match_file(str(rel)):
            continue

        if path.suffix.lower() in BINARY_EXTENSIONS:
            continue

        if path.stat().st_size > config.max_file_size:
            continue

        files.append(path)

    return sorted(files)


def discover_files(
    root: Path, config: SemdexConfig, respect_gitignore: bool = True
) -> list[Path]:
    """Discover indexable files. Uses git ls-files when available for speed."""
    if respect_gitignore:
        # Try git first - much faster for large repos
        files = _discover_via_git(root, config)
        if files is not None:
            return files

    # Fallback to filesystem walk
    return _discover_via_walk(root, config, respect_gitignore)


from datetime import datetime, timezone

import click

from semdex.chunker import chunk_file
from semdex.embeddings import LocalEmbedder
from semdex.store import SemdexStore


class Checkpoint:
    """Track indexing progress for resume after interruption.

    Complements the store's mtime-based skip: the store only knows about files
    that were flushed to DB. If indexing is interrupted mid-batch, those files
    are lost. The checkpoint tracks what's been processed so a rerun skips them.
    """

    def __init__(self, path: Path):
        self._path = path
        self._data: dict = {"completed": {}, "version": 1}
        self._load()

    def _load(self):
        if self._path.exists():
            try:
                self._data = json.loads(self._path.read_text())
            except (json.JSONDecodeError, OSError):
                pass

    def save(self):
        self._path.write_text(json.dumps(self._data))

    def is_current(self, rel_path: str, mtime: float) -> bool:
        """True if file was already indexed with the same mtime."""
        entry = self._data["completed"].get(rel_path)
        return entry is not None and entry.get("mtime") == mtime

    def mark_done(self, rel_path: str, mtime: float):
        self._data["completed"][rel_path] = {"mtime": mtime}

    def clear(self):
        self._data = {"completed": {}, "version": 1}

    def remove(self):
        if self._path.exists():
            self._path.unlink()


# Global cache for worker embedders (process-local)
_worker_embedder_cache = {}


def _process_file_worker(args: tuple) -> dict:
    """Process a single file in worker process.

    Args:
        args: (file_path, base_path, config_dict, model_name, source_dir, now)

    Returns:
        {
            'file_path': str (relative),
            'chunks': list[dict] with vectors,
            'mtime': float,
            'error': str | None
        }
    """
    file_path, base_path, config_dict, model_name, source_dir, now = args

    try:
        # Get or create embedder for this worker process
        import os
        pid = os.getpid()
        if pid not in _worker_embedder_cache:
            from semdex.embeddings import LocalEmbedder
            _worker_embedder_cache[pid] = LocalEmbedder(model_name=model_name)
        embedder = _worker_embedder_cache[pid]

        # Calculate relative path
        try:
            rel_path = str(file_path.relative_to(base_path))
        except ValueError:
            rel_path = file_path.name

        # Chunk the file
        from semdex.chunker import chunk_file
        chunks = chunk_file(file_path, threshold=config_dict["chunk_threshold"])

        # Get file mtime
        mtime = file_path.stat().st_mtime

        # Build chunk dicts
        file_chunks = []
        for chunk in chunks:
            file_chunks.append({
                "file_path": rel_path,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "chunk_type": chunk.chunk_type,
                "content": chunk.content,
                "source_dir": source_dir,
                "last_indexed": now,
                "mtime": mtime,
            })

        # Generate embeddings
        if file_chunks:
            texts = [c["content"] for c in file_chunks]
            vectors = embedder.encode(texts)
            for chunk, vector in zip(file_chunks, vectors):
                chunk["vector"] = vector

        return {
            "file_path": rel_path,
            "chunks": file_chunks,
            "mtime": mtime,
            "error": None,
        }

    except Exception as e:
        return {
            "file_path": str(file_path),
            "chunks": [],
            "mtime": 0,
            "error": str(e),
        }


def _index_parallel(
    files: list[Path],
    store: SemdexStore,
    config: SemdexConfig,
    base_path: Path,
    source_dir: str,
    now: str,
    checkpoint: Checkpoint | None = None,
) -> dict:
    """Index files in parallel using process pool.

    Args:
        files: List of file paths to index
        store: SemdexStore instance
        config: SemdexConfig instance
        base_path: Base path for relative path calculation
        source_dir: Source directory string
        now: ISO timestamp string
        checkpoint: Optional Checkpoint for resume support

    Returns:
        Stats dict with files_indexed, files_failed, chunks_created, interrupted
    """
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    interrupted = False

    def _handle_signal(signum, frame):
        nonlocal interrupted
        interrupted = True

    old_sigint = signal.signal(signal.SIGINT, _handle_signal)
    old_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

    # Determine worker count
    num_workers = config.parallel_workers
    if num_workers == 0:
        num_workers = max(1, os.cpu_count() - 1)
    num_workers = min(num_workers, 11)  # Cap at 11

    # Sort files by size (largest first) for better load balancing
    files_with_size = [(f, f.stat().st_size) for f in files]
    files_with_size.sort(key=lambda x: x[1], reverse=True)
    sorted_files = [f for f, _ in files_with_size]

    # Prepare config dict (serializable)
    config_dict = {
        "chunk_threshold": config.chunk_threshold,
        "max_file_size": config.max_file_size,
    }

    # Stats tracking
    files_indexed = 0
    files_failed = 0
    total_chunks = 0
    results_buffer = []

    def _flush():
        nonlocal results_buffer
        if results_buffer:
            store.add_chunks(results_buffer)
            results_buffer = []
        if checkpoint:
            checkpoint.save()

    try:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            future_to_file = {
                executor.submit(
                    _process_file_worker,
                    (f, base_path, config_dict, config.embedding_model, source_dir, now)
                ): f
                for f in sorted_files
            }

            with click.progressbar(
                length=len(sorted_files),
                label="Indexing",
                show_pos=True
            ) as bar:
                for future in as_completed(future_to_file):
                    if interrupted:
                        executor.shutdown(wait=False, cancel_futures=True)
                        break

                    result = future.result()

                    if result["error"]:
                        files_failed += 1
                        click.echo(f"\nWarning: Failed to process {result['file_path']}: {result['error']}", err=True)
                    else:
                        store.delete_by_file(result["file_path"])
                        results_buffer.extend(result["chunks"])
                        files_indexed += 1
                        total_chunks += len(result["chunks"])

                        if checkpoint:
                            checkpoint.mark_done(result["file_path"], result["mtime"])

                        if len(results_buffer) >= config.write_batch_size:
                            _flush()

                    bar.update(1)

                _flush()
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        if checkpoint:
            checkpoint.save()

    if interrupted:
        click.echo("\nInterrupted — progress saved. Run again to resume.")

    return {
        "files_indexed": files_indexed,
        "files_failed": files_failed,
        "chunks_created": total_chunks,
        "interrupted": interrupted,
    }


def _index_sequential(
    files: list[Path],
    store: SemdexStore,
    config: SemdexConfig,
    base_path: Path,
    source_dir: str,
    now: str,
    checkpoint: Checkpoint | None = None,
) -> dict:
    """Index files sequentially.

    Args:
        files: List of file paths to index
        store: SemdexStore instance
        config: SemdexConfig instance
        base_path: Base path for relative path calculation
        source_dir: Source directory string
        now: ISO timestamp string
        checkpoint: Optional Checkpoint for resume support

    Returns:
        Stats dict with files_indexed, chunks_created, interrupted
    """
    interrupted = False

    def _handle_signal(signum, frame):
        nonlocal interrupted
        interrupted = True

    old_sigint = signal.signal(signal.SIGINT, _handle_signal)
    old_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

    embedder = LocalEmbedder(model_name=config.embedding_model)

    total_chunks = 0
    files_indexed = 0

    try:
        with click.progressbar(files, label="Indexing", length=len(files),
                               item_show_func=lambda p: p.name if p else "") as bar:
            for path in bar:
                if interrupted:
                    break

                try:
                    rel_path = str(path.relative_to(base_path))
                except ValueError:
                    rel_path = str(path)

                try:
                    chunks = chunk_file(path, threshold=config.chunk_threshold)
                    mtime = path.stat().st_mtime
                except OSError as e:          # one unreadable file must not fail the pass (it records no commit)
                    click.echo(f"\nSkipping {rel_path}: {e}", err=True)
                    continue
                store.delete_by_file(rel_path)

                file_chunks = []
                for chunk in chunks:
                    file_chunks.append({
                        "file_path": rel_path,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "chunk_type": chunk.chunk_type,
                        "content": chunk.content,
                        "source_dir": source_dir,
                        "last_indexed": now,
                        "mtime": mtime,
                    })

                if file_chunks:
                    texts = [c["content"] for c in file_chunks]
                    vectors = embedder.encode(texts)
                    for chunk, vector in zip(file_chunks, vectors):
                        chunk["vector"] = vector
                    store.add_chunks(file_chunks)
                    total_chunks += len(file_chunks)
                    files_indexed += 1

                if checkpoint:
                    checkpoint.mark_done(rel_path, mtime)
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        if checkpoint:
            checkpoint.save()

    if interrupted:
        click.echo("\nInterrupted — progress saved. Run again to resume.")

    return {
        "files_indexed": files_indexed,
        "chunks_created": total_chunks,
        "interrupted": interrupted,
    }


def index_project(
    project_root: Path,
    config: SemdexConfig,
    files: list[Path] | None = None,
    target_dir: Path | None = None,
    force: bool = False,
) -> dict:
    """Index files and store embeddings. Returns stats dict."""
    store = SemdexStore(db_path=config.db_path, dimension=384)
    checkpoint = Checkpoint(config.semdex_dir / "checkpoint.json")
    git_state = GitState(config.state_path)
    used_git_diff = False
    files_to_delete: list[str] = []

    # Determine paths
    if target_dir:
        source_dir = str(target_dir.resolve())
        base_path = target_dir
        git_root = target_dir
        respect_gitignore = False
    elif files:
        source_dir = str(project_root.resolve())
        base_path = project_root
        git_root = project_root
        respect_gitignore = True
    else:
        source_dir = str(project_root.resolve())
        base_path = project_root
        git_root = project_root
        respect_gitignore = True

    # Check if we can use git diff (skip full discovery for incremental)
    current_commit = get_current_commit(git_root) if is_git_repo(git_root) else None
    last_commit = git_state.get_commit(source_dir)

    can_use_git_diff = (
        not force
        and not files  # Can't use git diff for specific file lists
        and current_commit
        and last_commit
        and is_ancestor(git_root, last_commit, current_commit)
    )

    if can_use_git_diff:
        # Fast path: get only changed files from git, skip full discovery
        to_index, files_to_delete = _get_changed_files_for_index(
            git_root, base_path, config, last_commit, current_commit
        )
        # For git diff mode, we don't know total file count without discovery
        # Use store stats as approximation
        store_stats = store.stats()
        total_files = store_stats["total_files"] + len(to_index)
        to_skip = []  # We don't enumerate skipped files in fast path
        used_git_diff = True
    else:
        # Full discovery path
        if files:
            file_list = files
        else:
            file_list = discover_files(base_path, config, respect_gitignore=respect_gitignore)

        total_files = len(file_list)
        to_index, to_skip = _filter_files_by_mtime(file_list, store, force, base_path)

    # Further filter using checkpoint (covers files processed but not yet flushed to DB)
    if not force:
        checkpoint_skipped = []
        checkpoint_remaining = []
        for f in to_index:
            try:
                rel = str(f.relative_to(base_path))
            except ValueError:
                rel = f.name
            try:
                mtime = f.stat().st_mtime
            except OSError:
                continue
            if checkpoint.is_current(rel, mtime):
                checkpoint_skipped.append(f)
            else:
                checkpoint_remaining.append(f)
        to_skip = to_skip + checkpoint_skipped
        to_index = checkpoint_remaining

    now = datetime.now(timezone.utc).isoformat()
    files_skipped = len(to_skip)

    use_parallel = (
        config.parallel_enabled
        and len(to_index) >= config.min_files_for_parallel
    )

    if use_parallel:
        index_stats = _index_parallel(
            to_index, store, config, base_path, source_dir, now, checkpoint
        )
    else:
        index_stats = _index_sequential(
            to_index, store, config, base_path, source_dir, now, checkpoint
        )

    was_interrupted = index_stats.get("interrupted", False)

    # Handle deleted files
    files_deleted = 0
    if not was_interrupted and not files:
        if used_git_diff:
            # Git told us exactly what was deleted
            for rel_path in files_to_delete:
                store.delete_by_file(rel_path)
            files_deleted = len(files_to_delete)
        elif not used_git_diff:
            # Mtime mode: scan for files no longer present (file_list exists in this path)
            files_deleted = _prune_deleted_files(file_list, store, source_dir, base_path)

    # Update git state after successful indexing (not for specific file lists). Record the commit read when the pass
    # started, never HEAD as it is now: a commit made during the pass has not been read, and recording it would mark
    # it indexed, so the next pass (which diffs from the recorded commit) would skip it.
    if not was_interrupted and not files:
        if current_commit:
            git_state.set_commit(current_commit, source_dir)
            git_state.save()
        if not target_dir:
            checkpoint.remove()

    return {
        "files_discovered": total_files,
        "files_skipped": files_skipped,
        "files_indexed": index_stats["files_indexed"],
        "files_failed": index_stats.get("files_failed", 0),
        "files_deleted": files_deleted,
        "chunks_created": index_stats["chunks_created"],
        "interrupted": was_interrupted,
        "used_git_diff": used_git_diff,
    }


def _filter_files_by_mtime(
    files: list[Path],
    store: SemdexStore,
    force: bool,
    base_path: Path,
) -> tuple[list[Path], list[Path]]:
    """Filter files based on mtime, returning (to_index, to_skip).

    Args:
        files: List of file paths to consider
        store: SemdexStore instance
        force: If True, skip all filtering and index everything
        base_path: Base path for calculating relative paths (project_root or target_dir)

    Returns:
        (files_to_index, files_to_skip)
    """
    if force:
        return (files, [])

    # Get all metadata in one query
    all_metadata = store.get_all_file_metadata()

    to_index = []
    to_skip = []

    for file_path in files:
        # Get current mtime
        current_mtime = file_path.stat().st_mtime

        # Calculate relative path for lookup (store uses relative paths)
        try:
            rel_path = str(file_path.relative_to(base_path))
        except ValueError:
            # File outside base_path (shouldn't happen, but handle gracefully)
            rel_path = file_path.name

        # Check if file is in index
        if rel_path in all_metadata:
            stored_metadata = all_metadata[rel_path]
            stored_mtime = stored_metadata.get("mtime")

            # Skip if mtime matches (file unchanged)
            if stored_mtime is not None and current_mtime == stored_mtime:
                to_skip.append(file_path)
                continue

        # Index if: new file, mtime changed, or missing mtime (old schema)
        to_index.append(file_path)

    return (to_index, to_skip)


def _get_changed_files_for_index(
    git_root: Path,
    base_path: Path,
    config: SemdexConfig,
    last_commit: str,
    current_commit: str,
) -> tuple[list[Path], list[str]]:
    """Get changed files directly from git diff, skipping full discovery.

    Args:
        git_root: Git repository root
        base_path: Base path for file resolution
        config: SemdexConfig for filtering
        last_commit: Last indexed commit SHA
        current_commit: Current HEAD commit SHA

    Returns:
        (files_to_index, files_to_delete)
    """
    modified_or_added, deleted = get_changed_files(git_root, last_commit, current_commit)

    # Build exclude spec
    ignore_patterns = list(DEFAULT_EXCLUDES) + config.extra_excludes
    spec = pathspec.GitIgnoreSpec.from_lines(ignore_patterns)

    to_index = []
    for rel_path in modified_or_added:
        # Apply filters
        if spec.match_file(rel_path):
            continue

        path = base_path / rel_path
        if path.suffix.lower() in BINARY_EXTENSIONS:
            continue

        try:
            # a regular file only: a tracked symlink to a directory once failed every pass from then on
            if not path.is_file():
                continue
            if path.stat().st_size > config.max_file_size:
                continue
        except OSError:
            continue

        to_index.append(path)

    return (to_index, deleted)


def _prune_deleted_files(
    discovered_files: list[Path],
    store: SemdexStore,
    source_dir: str,
    project_root: Path,
) -> int:
    """Remove entries from index for files that no longer exist.

    Args:
        discovered_files: Files found during discovery
        store: SemdexStore instance
        source_dir: Source directory to filter by (only delete files from this source)
        project_root: Project root for relative path calculation

    Returns:
        Count of files deleted from index
    """
    # Build set of discovered file paths (relative)
    discovered_set = set()
    for file_path in discovered_files:
        try:
            rel_path = str(file_path.relative_to(project_root))
        except ValueError:
            rel_path = file_path.name
        discovered_set.add(rel_path)

    # Get all chunks from the store and check source_dir
    table = store._get_table()
    if table is None:
        return 0

    arrow_table = table.to_arrow()
    file_paths = arrow_table.column("file_path").to_pylist()
    source_dirs = arrow_table.column("source_dir").to_pylist()

    # Find unique files in this source_dir that weren't discovered
    files_to_delete = set()
    for file_path, file_source_dir in zip(file_paths, source_dirs):
        # Only consider files from our source_dir (don't touch external indexes)
        if file_source_dir == source_dir and file_path not in discovered_set:
            files_to_delete.add(file_path)

    # Delete stale files
    for file_path in files_to_delete:
        store.delete_by_file(file_path)

    return len(files_to_delete)
