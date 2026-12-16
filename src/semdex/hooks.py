from __future__ import annotations

import shlex
import stat
from pathlib import Path

HOOK_MARKER = "# --- semdex ---"
HOOK_END_MARKER = "# --- semdex --- end"
_UNSET_GIT = "unset $(git rev-parse --local-env-vars 2>/dev/null)"


def _make_hook_script(controller_dir: Path | None = None, repo_root: Path | None = None) -> str:
    """Generate hook script content.

    Args:
        controller_dir: If set, this is an external repo that calls back to
                       the controller project's semdex. If None, this is the
                       main project.
        repo_root: The external repo the hook is installed in (required with
                  controller_dir): the path the hook asks the controller to index.

    Both hooks start the indexer in the background at low priority. `semdex index`
    lets one indexer run per index at a time (semdex.lock), so a rebase that fires
    the hook once per commit runs one indexer, not one per commit: the main hook's
    runs that find the lock held ask the running indexer for another pass and exit;
    the external hook's runs (--no-wait) exit, and the repository's next commit
    indexes what they skipped.

    The indexer runs in a subshell whose output goes to the hook log and whose input
    is /dev/null: it holds none of the hook's pipes, so a caller that captures a
    commit's output does not wait for it. The subshell first drops the variables git
    exports to a hook (GIT_DIR, GIT_INDEX_FILE, ...), which would point semdex's own
    git calls at the checkout that committed. Where the project has no
    .claude/semdex, the hook does nothing and prints nothing.
    """
    if controller_dir:
        if repo_root is None:
            raise ValueError("an external repo's hook names the repo it indexes: pass repo_root")
        # External repo: run semdex in the controller, naming this repo. The repo's path is written here, not
        # read with $(pwd): after the cd, $(pwd) is the controller, and the hook indexed the whole controller.
        controller = shlex.quote(str(controller_dir.resolve()))
        repo = shlex.quote(str(repo_root.resolve()))
        log_dir = shlex.quote(str(controller_dir.resolve() / ".claude" / "semdex"))
        log = shlex.quote(str(controller_dir.resolve() / ".claude" / "semdex" / "hook.log"))
        return f"""{HOOK_MARKER}
# Re-index this external repo in the controller project's semdex
if [ -d {log_dir} ]; then
  ( {_UNSET_GIT}; cd {controller} && exec nice -n 10 semdex index --no-wait {repo} ) >> {log} 2>&1 < /dev/null &
fi
{HOOK_END_MARKER}"""
    else:
        # Main project: `semdex index` with no target indexes what changed since the last indexed commit. (It took
        # $(git diff HEAD~1 --name-only) until 2026-12-16: `index` has one target, so a commit of two files failed.)
        return f"""{HOOK_MARKER}
# Incremental re-index after commit
if [ -d .claude/semdex ]; then
  ( {_UNSET_GIT}; exec nice -n 10 semdex index ) >> .claude/semdex/hook.log 2>&1 < /dev/null &
fi
{HOOK_END_MARKER}"""


def install_hook(repo_root: Path, controller_dir: Path | None = None) -> None:
    """Install post-commit hook.

    Args:
        repo_root: The git repository to install the hook in
        controller_dir: If set, hook will call back to this project's semdex
    """
    hook_path = repo_root / ".git" / "hooks" / "post-commit"
    hook_script = _make_hook_script(controller_dir, repo_root)

    if hook_path.exists():
        content = hook_path.read_text()
        if HOOK_MARKER in content:
            # Already installed - update it
            uninstall_hook(repo_root)
            content = hook_path.read_text() if hook_path.exists() else ""

        if content:
            content = content.rstrip() + "\n\n" + hook_script + "\n"
        else:
            content = "#!/bin/sh\n\n" + hook_script + "\n"
    else:
        content = "#!/bin/sh\n\n" + hook_script + "\n"

    hook_path.write_text(content)
    hook_path.chmod(hook_path.stat().st_mode | stat.S_IEXEC)


def uninstall_hook(repo_root: Path) -> None:
    hook_path = repo_root / ".git" / "hooks" / "post-commit"
    if not hook_path.exists():
        return

    content = hook_path.read_text()
    if HOOK_MARKER not in content:
        return

    # Remove the semdex section
    lines = content.splitlines(keepends=True)
    new_lines = []
    in_semdex = False
    for line in lines:
        if HOOK_MARKER in line and HOOK_END_MARKER not in line:
            in_semdex = True
            continue
        if HOOK_END_MARKER in line:
            in_semdex = False
            continue
        if not in_semdex:
            new_lines.append(line)

    remaining = "".join(new_lines).strip()
    if remaining == "#!/bin/sh" or not remaining:
        hook_path.unlink()
    else:
        hook_path.write_text(remaining + "\n")
