from __future__ import annotations

import os
import shutil
from pathlib import Path

import click

from semdex import lock
from semdex.config import SemdexConfig
from semdex.hooks import install_hook, uninstall_hook
from semdex.indexer import index_project
from semdex.server import run_server
from semdex.store import SemdexStore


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
def init():
    """Initialize semdex for the current project."""
    root = _find_project_root()
    config = SemdexConfig(project_root=root)
    config.ensure_dirs()

    if _ensure_gitignore(root):
        click.echo("Added .claude/ to .gitignore")

    # Save config
    config.save()

    # Build initial index
    click.echo("Building initial index...")
    stats = index_project(root, config)
    click.echo(f"Indexed {stats['files_indexed']} files ({stats['chunks_created']} chunks)")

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


def _run_index(root: Path, config: SemdexConfig, request: str, force: bool) -> None:
    """One index pass for `request` ("" for the whole project, else a file or directory), and its report."""
    if force and not request:
        # Full project + force: nuclear option - wipe and rebuild
        click.echo("Deleting existing index...")
        if config.db_path.exists():
            shutil.rmtree(config.db_path)
        click.echo("Rebuilding full index from scratch...")
        stats = index_project(root, config)
    elif request:
        # Specific file/dir: pass force flag to bypass mtime check
        target_path = Path(request).resolve()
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
            click.echo(f"Error: {request} not found", err=True)
            raise SystemExit(1)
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


@cli.command()
@click.argument("target", required=False)
@click.option("--force", is_flag=True, help="Force re-index (bypass mtime checks or rebuild from scratch)")
def index(target, force):
    """Build or rebuild the semantic index.

    At most one indexer runs for an index at a time (semdex.lock). One started while another runs leaves its
    request for the running indexer, which picks it up before it exits, and stands aside.
    """
    root = _find_project_root()
    config = SemdexConfig.load(root)
    config.ensure_dirs()
    _ensure_gitignore(root)

    request = str(Path(target).resolve()) if target else ""
    held = lock.acquire(config.semdex_dir)
    if held is None:
        lock.add_pending(config.semdex_dir, request)
        held = lock.acquire(config.semdex_dir)        # the running indexer may have finished just before the request landed
        if held is None:
            click.echo("Another semdex index is running for this project; it will pick this request up when it "
                       "finishes its pass.")
            return
        todo, forced = lock.take_pending(config.semdex_dir), False
    else:
        todo, forced = [request], force
    try:
        for n in range(lock.MAX_PASSES):
            for req in todo:
                _run_index(root, config, req, forced)
            forced = False                            # --force is this command's own request's, not a later one's
            if n == lock.MAX_PASSES - 1:
                break                                 # what arrived during the last pass stays for the next indexer
            todo = lock.take_pending(config.semdex_dir)
            if not todo:
                break
    finally:
        lock.release(held)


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
