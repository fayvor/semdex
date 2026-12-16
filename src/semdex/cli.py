from __future__ import annotations

import os
import shutil
import traceback
from pathlib import Path

import click

from semdex import lock
from semdex.config import SemdexConfig
from semdex.hooks import install_hook, uninstall_hook

# The indexer, the vector store and the MCP server load the embedding model's runtime, lancedb and mcp (about 195 MB).
# Every hook run imports this module before it tries the lock, and most of those runs only stand aside, so they are
# imported where they are used.


def index_project(*args, **kwargs):
    from semdex.indexer import index_project as run
    return run(*args, **kwargs)


def run_server(*args, **kwargs):
    from semdex.server import run_server as run
    return run(*args, **kwargs)


def SemdexStore(*args, **kwargs):
    from semdex.store import SemdexStore as Store
    return Store(*args, **kwargs)


def _install_skill() -> bool:
    """Install the semdex skill to Claude's skill directory.

    Returns:
        True if skill was installed or already exists, False on error
    """
    # Find Claude's skills directory
    claude_home = Path.home() / ".claude"
    skills_dir = claude_home / "skills"

    if not skills_dir.exists():
        click.echo("Claude skills directory not found. Skipping skill installation.", err=True)
        click.echo("The skill will be available when you install Claude Code.", err=True)
        return False

    # Find the bundled skill in the package
    try:
        import semdex
        semdex_module_path = Path(semdex.__file__).parent

        # Try multiple possible locations for the skill
        # 1. Installed package: site-packages/semdex-skill/
        skill_source = semdex_module_path.parent / "semdex-skill"

        # 2. Development install: src/semdex/../.. => project root
        if not skill_source.exists():
            # Go up to src/, then to project root
            project_root = semdex_module_path.parent.parent
            skill_source = project_root / "semdex-skill"

        # 3. Alternative: skill bundled inside the package
        if not skill_source.exists():
            skill_source = semdex_module_path / "skill"

        if not skill_source.exists():
            click.echo("Warning: semdex skill not found in package", err=True)
            return False
    except Exception as e:
        click.echo(f"Warning: Could not locate semdex skill: {e}", err=True)
        return False

    # Install skill
    skill_dest = skills_dir / "semdex"

    try:
        if skill_dest.exists():
            shutil.rmtree(skill_dest)
        shutil.copytree(skill_source, skill_dest)
        return True
    except Exception as e:
        click.echo(f"Warning: Could not install skill: {e}", err=True)
        return False


def _find_project_root() -> Path:
    """Find the project root (directory containing .git)."""
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        if (parent / ".git").is_dir():
            return parent
    return cwd


def _ensure_gitignore(root: Path) -> bool:
    """Ensure .claude/ is in .gitignore. Returns True if modified."""
    gitignore = root / ".gitignore"
    if gitignore.exists():
        content = gitignore.read_text()
        if ".claude/" not in content:
            with open(gitignore, "a") as f:
                f.write("\n.claude/\n")
            return True
    else:
        gitignore.write_text(".claude/\n")
        return True
    return False


@click.group()
def cli():
    """semdex - A semantic project indexer for Claude."""
    pass


@cli.command()
@click.pass_context
def init(ctx):
    """Initialize semdex for the current project."""
    root = _find_project_root()
    config = SemdexConfig(project_root=root)
    config.ensure_dirs()

    if _ensure_gitignore(root):
        click.echo("Added .claude/ to .gitignore")

    # Save config
    config.save()

    # Build initial index (one indexer at a time: beside a running one, this waits for it, at most 30 minutes)
    click.echo("Building initial index...")
    try:
        own, rest = _own_then_again(root, config, "", False)   # judged on its own index
    except lock.UnsafeLock as e:
        click.echo(f"Error: {e}", err=True)
        own, rest = 1, 0
    if own or rest == 130:                    # its own index failed or was interrupted, or the user stopped it after
        click.echo("No hook was installed.", err=True)
        ctx.exit(own or rest)
    if rest:
        click.echo("A further pass, run for commits made meanwhile, failed (above); the initial index is built.",
                   err=True)

    # Install hook
    if (root / ".git").is_dir():
        install_hook(root)
        click.echo("Installed post-commit hook")

    # Install Claude skill
    skill_installed = _install_skill()
    if skill_installed:
        click.echo("Installed semdex skill for Claude Code")

    # Print next steps
    click.echo("\n--- Next steps ---")
    click.echo("")
    click.echo("1. Register the MCP server with Claude Code:")
    click.echo("   claude mcp add semdex -- semdex serve")
    click.echo("")
    click.echo("2. Verify Claude can see it:")
    click.echo("   claude mcp list")
    click.echo("")
    click.echo("3. Start a Claude Code session and ask it to search your project!")
    if skill_installed:
        click.echo("   Claude now has access to: search, related, summary tools")
        click.echo("   The semdex skill teaches Claude to use these tools proactively")
    else:
        click.echo("   Claude now has access to: search, related, summary tools")


def _run_index(root: Path, config: SemdexConfig, target: str, force: bool) -> dict:
    """One index pass for `target` ("" for the whole project, else a file or directory): its report, and its stats."""
    if force and not target:
        # Full project + force: nuclear option - wipe and rebuild
        click.echo("Deleting existing index...")
        if config.db_path.exists():
            shutil.rmtree(config.db_path)
        click.echo("Rebuilding full index from scratch...")
        stats = index_project(root, config)
    elif target:
        # Specific file/dir: pass force flag to bypass mtime check
        target_path = Path(target).resolve()
        if target_path.is_dir():
            click.echo(f"Indexing directory: {target_path}")
            stats = index_project(root, config, target_dir=target_path, force=force)
            # Install hook in external repo if it's a git repo
            if (target_path / ".git").is_dir() and target_path != root:
                install_hook(target_path, controller_dir=root)
                click.echo(f"Installed hook in {target_path.name} -> {root}")
        elif target_path.is_file():
            click.echo(f"Indexing file: {target_path}")
            stats = index_project(root, config, files=[target_path], force=force)
        else:
            raise ValueError(f"{target} is not a file or a directory")
    else:
        # Full project, no force: smart indexing
        click.echo("Rebuilding full index...")
        stats = index_project(root, config)

    # Display results
    skipped = stats.get("files_skipped", 0)
    deleted = stats.get("files_deleted", 0)
    method = "git diff" if stats.get("used_git_diff") else "mtime"
    if skipped > 0 or deleted > 0:
        click.echo(f"Processed {stats['files_discovered']} files "
                   f"({skipped} skipped, {stats['files_indexed']} indexed, {deleted} deleted) [{method}]")
    click.echo(f"Indexed {stats['files_indexed']} files ({stats['chunks_created']} chunks)")
    return stats


def _run_one(root: Path, config: SemdexConfig, target: str, force: bool) -> int:
    """One pass (the caller holds the lock): 0, 1 when it failed, 130 when interrupted. A KeyboardInterrupt or
    SystemExit is not caught; the caller releases the lock."""
    try:
        stats = _run_index(root, config, target, force)
    except Exception as e:
        click.echo(f"Error indexing {target or 'the project'}: {e}", err=True)
        click.echo(traceback.format_exc(), err=True)
        return 1
    return 130 if stats.get("interrupted") else 0


def _again_passes(root: Path, config: SemdexConfig, held, passes: int) -> tuple[int, int, object]:
    """While holding the lock: run an incremental pass while the flag is set, then let go, look once more, and take
    the lock again if a flag landed in between. Bounded by lock.MAX_PASSES passes in all (counting `passes` already
    made). (worst exit code, passes made, None): the lock is always released when it returns."""
    code = 0
    try:
        for _ in range(lock.MAX_PASSES):              # rounds of look, pass, release, look again: bounded too
            try:
                while passes < lock.MAX_PASSES and lock.take_again(config.semdex_dir):
                    passes += 1
                    c = _run_one(root, config, "", False)
                    code = max(code, c)
                    if c == 130:
                        click.echo("Interrupted: stopping. A commit made meanwhile is indexed by the next indexer.",
                                   err=True)
                        return code, passes, None
            except lock.StuckFlag as e:
                click.echo(f"Warning: {e}; no further pass is run for it.", err=True)
                return code, passes, None
            lock.release(held)
            held = None
            # a flag can land after the last look and before the release, set by a process that then found the lock
            # held and stood aside: look once more now that the lock is free
            if passes >= lock.MAX_PASSES or not lock.again(config.semdex_dir):
                return code, passes, None
            held = lock.acquire(config.semdex_dir)
            if held is None:
                return code, passes, None             # another indexer has it, and will see the flag
        return code, passes, None
    finally:
        if held is not None:
            lock.release(held)


def _own_then_again(root: Path, config: SemdexConfig, target: str, force: bool,
                    wait: bool = True) -> tuple[int, int]:
    """An explicit target, a forced index, or init: wait for the lock (at most lock.FORCE_WAIT), run this request,
    then any pass the flag asks for. (this request's exit code, the flag passes'.) A forced whole-project index
    deletes the database before it rebuilds, so it never stands aside for another process to run later. Without
    `wait` (the external-repo hook's --no-wait), it stands aside instead when another indexer holds the lock: that
    repository's next commit indexes what this one skipped, since an index diffs from the commit it last recorded."""
    held = lock.acquire(config.semdex_dir)
    if held is None and not wait:
        click.echo("Another semdex index is running for this project; this repository is indexed at its next commit.")
        return 0, 0
    if held is None:
        click.echo("Waiting for the running semdex index to finish...")
        held = lock.wait_for(config.semdex_dir)
        if held is None:
            click.echo(f"Gave up waiting after {lock.FORCE_WAIT:g} s: another semdex index still holds the lock.",
                       err=True)
            return 1, 0
    try:
        own = _run_one(root, config, target, force)
    except BaseException:
        lock.release(held)
        raise
    if own == 130:
        lock.release(held)
        return own, 0
    rest, _, _ = _again_passes(root, config, held, 1)   # its own pass counts toward the bound
    return own, rest


def _index(root: Path, config: SemdexConfig) -> int:
    """The hooks' command: set the flag, then, unless another indexer is running (it will see the flag), run this
    process's own pass and any further pass the flag asks for. The own pass runs whatever the flag reads, so a
    directory planted where the flag goes cannot stop the index."""
    lock.ask_again(config.semdex_dir)
    held = lock.acquire(config.semdex_dir)
    if held is None:
        click.echo("Another semdex index is running for this project; it will index again when it finishes its "
                   "pass.")
        return 0
    try:
        try:
            lock.take_again(config.semdex_dir)       # this pass is the one it asked for
        except lock.StuckFlag:
            pass                                     # it runs anyway; _again_passes says the flag is stuck
        own = _run_one(root, config, "", False)
    except BaseException:
        lock.release(held)
        raise
    if own == 130:
        lock.release(held)
        click.echo("Interrupted: stopping. A commit made meanwhile is indexed by the next indexer.", err=True)
        return own
    rest, _, _ = _again_passes(root, config, held, 1)
    return max(own, rest)


@cli.command()
@click.argument("target", required=False)
@click.option("--force", is_flag=True, help="Force re-index (bypass mtime checks or rebuild from scratch)")
@click.option("--no-wait", is_flag=True, help="With a target: stand aside, rather than wait, when another index runs")
@click.pass_context
def index(ctx, target, force, no_wait):
    """Build or rebuild the semantic index.

    At most one indexer runs for an index at a time. Without a target, one started while another runs asks the
    running indexer for another pass and stands aside. With a target, or with --force, it waits for the running
    indexer instead (at most 30 minutes), then runs.
    """
    root = _find_project_root()
    config = SemdexConfig.load(root)
    config.ensure_dirs()
    _ensure_gitignore(root)

    request = ""
    if target:
        path = Path(target).resolve()
        if not path.exists():                         # an error now, whether or not another indexer is running
            click.echo(f"Error: {target} not found", err=True)
            ctx.exit(1)
        if not (path.is_dir() or path.is_file()):     # a FIFO or a device would block the indexer on its read
            click.echo(f"Error: {target} is not a file or a directory", err=True)
            ctx.exit(1)
        request = str(path)
    try:
        if not request and not force:
            ctx.exit(_index(root, config))
        own, rest = _own_then_again(root, config, request, force, wait=not no_wait)
    except lock.UnsafeLock as e:
        click.echo(f"Error: {e}", err=True)
        ctx.exit(1)
    ctx.exit(max(own, rest))


@cli.command()
@click.argument("query")
@click.option("--top-k", default=10, type=int, help="Number of results")
def search(query, top_k):
    """Search the semantic index."""
    root = _find_project_root()
    config = SemdexConfig.load(root)

    from semdex.embeddings import LocalEmbedder

    embedder = LocalEmbedder(model_name=config.embedding_model)
    store = SemdexStore(db_path=config.db_path, dimension=embedder.dimension)

    vector = embedder.encode([query])[0]
    results = store.search(vector, top_k=top_k)

    if not results:
        click.echo("No results found. Is the index built? Run: semdex init")
        return

    for i, r in enumerate(results, 1):
        score = r.get("score", 0)
        click.echo(f"{i}. {r['file_path']}:{r['start_line']}-{r['end_line']} "
                    f"({r['chunk_type']}, score: {score:.4f})")


@cli.command()
def serve():
    """Start the MCP server."""
    root = _find_project_root()
    run_server(root)


@cli.command()
def status():
    """Show index statistics."""
    from semdex.git import GitState, get_current_commit, is_git_repo

    root = _find_project_root()
    config = SemdexConfig.load(root)

    if not config.db_path.exists():
        click.echo("No index found. Run: semdex init")
        return

    store = SemdexStore(db_path=config.db_path)
    stats = store.stats()
    git_state = GitState(config.state_path)
    source_dirs = store.get_source_dirs()

    click.echo(f"Files indexed: {stats['total_files']}")
    click.echo(f"Total chunks:  {stats['total_chunks']}")
    click.echo(f"Last indexed:  {stats['last_indexed']}")
    click.echo(f"Index path:    {config.semdex_dir}")

    if source_dirs:
        click.echo(f"\nSources ({len(source_dirs)}):")
        for source_dir, file_count in sorted(source_dirs.items()):
            source_path = Path(source_dir)
            last_commit = git_state.get_commit(source_dir)

            # Check if source is a git repo and get current commit
            status_str = ""
            if is_git_repo(source_path):
                current = get_current_commit(source_path)
                if last_commit and current:
                    if current == last_commit:
                        status_str = f" [{last_commit[:8]}]"
                    else:
                        status_str = f" [{last_commit[:8]} -> {current[:8]} stale]"
                elif current:
                    status_str = " [not tracked]"

            click.echo(f"  {source_dir} ({file_count} files){status_str}")


@cli.command()
@click.argument("path")
def forget(path):
    """Remove a path from the index."""
    root = _find_project_root()
    config = SemdexConfig.load(root)
    store = SemdexStore(db_path=config.db_path)

    target = Path(path).resolve()
    if target.is_dir():
        store.delete_by_source_dir(str(target))
        click.echo(f"Removed directory from index: {target}")
    else:
        rel = str(Path(path))
        store.delete_by_file(rel)
        click.echo(f"Removed file from index: {rel}")


@cli.group()
def hook():
    """Manage git hooks."""
    pass


@hook.command("install")
def hook_install():
    """Install the post-commit hook."""
    root = _find_project_root()
    if not (root / ".git").is_dir():
        click.echo("Not a git repository", err=True)
        raise SystemExit(1)
    install_hook(root)
    click.echo("Post-commit hook installed")


@hook.command("uninstall")
def hook_uninstall():
    """Uninstall the post-commit hook."""
    root = _find_project_root()
    uninstall_hook(root)
    click.echo("Post-commit hook removed")


@cli.command()
@click.argument("source_path")
def merge(source_path):
    """Merge another semdex index into this one.

    SOURCE_PATH can be:
    - A project directory containing .claude/semdex/
    - A direct path to a lance.db directory
    """
    from semdex.git import GitState

    root = _find_project_root()
    config = SemdexConfig.load(root)
    config.ensure_dirs()
    _ensure_gitignore(root)

    source = Path(source_path).resolve()

    # Find the source lance.db
    if (source / ".claude" / "semdex" / "lance.db").exists():
        source_db = source / ".claude" / "semdex" / "lance.db"
        source_state = source / ".claude" / "semdex" / "state.json"
    elif (source / "lance.db").exists():
        source_db = source / "lance.db"
        source_state = source.parent / "state.json"
    elif source.name == "lance.db" and source.exists():
        source_db = source
        source_state = source.parent / "state.json"
    else:
        click.echo(f"Error: Could not find semdex index at {source_path}", err=True)
        click.echo("Expected: project/.claude/semdex/lance.db or direct path to lance.db")
        raise SystemExit(1)

    click.echo(f"Merging from: {source_db}")

    # Open stores
    dest_store = SemdexStore(db_path=config.db_path)
    source_store = SemdexStore(db_path=source_db)

    # Merge chunks
    stats = dest_store.merge_from(source_store)

    click.echo(f"Merged {stats['files_merged']} files ({stats['chunks_merged']} chunks) "
               f"from {stats['source_dirs_merged']} source(s)")

    # Merge git state if available
    if source_state.exists():
        dest_git_state = GitState(config.state_path)
        source_git_state = GitState(source_state)

        merged_sources = 0
        # Handle new format (per-source)
        if hasattr(source_git_state, '_data') and 'sources' in source_git_state._data:
            for source_dir, data in source_git_state._data['sources'].items():
                if source_dir != "_default":
                    dest_git_state.set_commit(data.get('commit'), source_dir)
                    merged_sources += 1

        # Handle old format (single commit) - associate with the source project path
        if hasattr(source_git_state, '_data') and 'last_indexed_commit' in source_git_state._data:
            old_commit = source_git_state._data['last_indexed_commit']
            # Find the source_dir from merged chunks (the project that was indexed)
            source_dirs = source_store.get_source_dirs()
            for sd in source_dirs:
                if dest_git_state.get_commit(sd) is None:
                    dest_git_state.set_commit(old_commit, sd)
                    merged_sources += 1

        if merged_sources > 0:
            dest_git_state.save()
            click.echo(f"Merged git state for {merged_sources} source(s)")
