import tempfile
from pathlib import Path

from semdex.hooks import install_hook, uninstall_hook, HOOK_MARKER


def test_install_hook_creates_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        hooks_dir = Path(tmpdir) / ".git" / "hooks"
        hooks_dir.mkdir(parents=True)
        install_hook(Path(tmpdir))
        hook_file = hooks_dir / "post-commit"
        assert hook_file.exists()
        content = hook_file.read_text()
        assert HOOK_MARKER in content
        assert "semdex" in content


def test_install_hook_preserves_existing():
    with tempfile.TemporaryDirectory() as tmpdir:
        hooks_dir = Path(tmpdir) / ".git" / "hooks"
        hooks_dir.mkdir(parents=True)
        hook_file = hooks_dir / "post-commit"
        hook_file.write_text("#!/bin/sh\necho 'existing'\n")
        hook_file.chmod(0o755)
        install_hook(Path(tmpdir))
        content = hook_file.read_text()
        assert "existing" in content
        assert HOOK_MARKER in content


def test_uninstall_hook_removes_semdex_section():
    with tempfile.TemporaryDirectory() as tmpdir:
        hooks_dir = Path(tmpdir) / ".git" / "hooks"
        hooks_dir.mkdir(parents=True)
        install_hook(Path(tmpdir))
        uninstall_hook(Path(tmpdir))
        hook_file = hooks_dir / "post-commit"
        if hook_file.exists():
            assert HOOK_MARKER not in hook_file.read_text()


def test_install_hook_is_idempotent():
    with tempfile.TemporaryDirectory() as tmpdir:
        hooks_dir = Path(tmpdir) / ".git" / "hooks"
        hooks_dir.mkdir(parents=True)
        install_hook(Path(tmpdir))
        install_hook(Path(tmpdir))
        content = (hooks_dir / "post-commit").read_text()
        assert content.count(HOOK_MARKER) == 2  # start and end markers only


def test_install_hook_for_external_repo():
    """External repo hook calls back to controller project."""
    with tempfile.TemporaryDirectory() as tmpdir:
        controller = Path(tmpdir) / "main-project"
        external = Path(tmpdir) / "external-repo"
        controller.mkdir()
        (external / ".git" / "hooks").mkdir(parents=True)

        install_hook(external, controller_dir=controller)

        hook_file = external / ".git" / "hooks" / "post-commit"
        assert hook_file.exists()
        content = hook_file.read_text()
        assert HOOK_MARKER in content
        assert str(controller.resolve()) in content
        assert "semdex index" in content


# --- What the installed hooks actually run (2026-12-16) -----------------------------------------------------------
#
# The checks above read the hook's text. These run it, with a stand-in `semdex` first on the PATH that records the
# directory it was started in and its arguments. Two defects were live in the generated text and passed every check
# above:
#
#   the external repo's hook ran `cd <controller> && semdex index "$(pwd)"`: $(pwd) is expanded after the cd, so it
#   named the controller, and every commit in the external repo indexed the whole controller project;
#
#   the main project's hook ran `semdex index $(git diff HEAD~1 --name-only)`: `index` takes one target, so a commit
#   that touched two files failed with "Got unexpected extra arguments", and one whose diff was empty indexed
#   everything.
import os
import stat
import subprocess
import time


def _stand_in(bin_dir: Path, record: Path) -> None:
    """A `semdex` that writes where it was started and what it was given to `record`, one line each."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "semdex"
    exe.write_text('#!/bin/sh\n{ pwd -P; for a in "$@"; do echo "$a"; done; } > "%s.tmp" && mv "%s.tmp" "%s"\n'
                   % (record, record, record))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)


def _run_hook(hook: Path, cwd: Path, bin_dir: Path, record: Path) -> list[str]:
    """Run the hook as git does (in `cwd`) and return the stand-in's record: its directory, then its arguments."""
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}/usr/bin:/bin")
    subprocess.run(["/bin/sh", str(hook)], cwd=cwd, env=env, check=True, timeout=30)
    for _ in range(100):                              # the hook starts semdex in the background
        if record.exists():
            return record.read_text().split("\n")[:-1]
        time.sleep(0.05)
    raise AssertionError("the hook did not start semdex")


def test_the_external_repos_hook_indexes_the_external_repo_from_the_controller(tmp_path):
    controller, external = tmp_path / "main-project", tmp_path / "external-repo"
    (controller / ".claude" / "semdex").mkdir(parents=True)
    (external / ".git" / "hooks").mkdir(parents=True)
    install_hook(external, controller_dir=controller)
    record = tmp_path / "record.txt"
    _stand_in(tmp_path / "bin", record)
    got = _run_hook(external / ".git" / "hooks" / "post-commit", external, tmp_path / "bin", record)
    assert got == [str(controller.resolve()), "index", str(external.resolve())], \
        "started in the controller, told to index the external repo (never the controller itself)"


def test_the_external_repos_hook_names_the_same_repo_from_one_of_its_worktrees(tmp_path):
    """git runs a hook in the worktree that committed, and every worktree shares the main checkout's hooks. The hook
    names the repo it was installed in, so a commit in any worktree asks for that one repo."""
    controller, external, worktree = tmp_path / "main-project", tmp_path / "external-repo", tmp_path / "external.wt"
    (controller / ".claude" / "semdex").mkdir(parents=True)
    (external / ".git" / "hooks").mkdir(parents=True)
    worktree.mkdir()
    install_hook(external, controller_dir=controller)
    record = tmp_path / "record.txt"
    _stand_in(tmp_path / "bin", record)
    got = _run_hook(external / ".git" / "hooks" / "post-commit", worktree, tmp_path / "bin", record)
    assert got == [str(controller.resolve()), "index", str(external.resolve())]


def test_the_main_projects_hook_asks_for_an_incremental_index_and_names_no_files(tmp_path):
    project = tmp_path / "project"
    (project / ".git" / "hooks").mkdir(parents=True)
    (project / ".claude" / "semdex").mkdir(parents=True)
    install_hook(project)
    hook = project / ".git" / "hooks" / "post-commit"
    assert "git diff" not in hook.read_text(), "no file list: `semdex index` finds what changed since the last index"
    record = tmp_path / "record.txt"
    _stand_in(tmp_path / "bin", record)
    got = _run_hook(hook, project, tmp_path / "bin", record)
    assert got == [str(project.resolve()), "index"], "one command, no arguments, whatever the commit touched"


def test_the_hooks_run_the_indexer_at_low_priority_in_the_background(tmp_path):
    controller, external = tmp_path / "main-project", tmp_path / "external-repo"
    controller.mkdir()
    for repo in (controller, external):
        (repo / ".git" / "hooks").mkdir(parents=True)
    install_hook(controller)
    install_hook(external, controller_dir=controller)
    for repo in (controller, external):
        line = next(l for l in (repo / ".git" / "hooks" / "post-commit").read_text().splitlines() if "semdex index" in l)
        assert "nice " in line, line
        assert line.rstrip().endswith("&"), line


def test_a_path_with_a_space_or_a_quote_is_passed_whole(tmp_path):
    controller, external = tmp_path / "main project", tmp_path / "ext 'repo'"
    (controller / ".claude" / "semdex").mkdir(parents=True)
    (external / ".git" / "hooks").mkdir(parents=True)
    install_hook(external, controller_dir=controller)
    record = tmp_path / "record.txt"
    _stand_in(tmp_path / "bin", record)
    got = _run_hook(external / ".git" / "hooks" / "post-commit", external, tmp_path / "bin", record)
    assert got == [str(controller.resolve()), "index", str(external.resolve())]
