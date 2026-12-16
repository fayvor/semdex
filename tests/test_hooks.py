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
    assert got == [str(controller.resolve()), "index", "--no-wait", str(external.resolve())], \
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
    assert got == [str(controller.resolve()), "index", "--no-wait", str(external.resolve())]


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
    assert got == [str(controller.resolve()), "index", "--no-wait", str(external.resolve())]


# --- From a real commit, in a real linked worktree (pre-push review, 2026-12-16) ----------------------------------

def _git(repo: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=True)


def _recording_env(bin_dir: Path, record: Path) -> None:
    """A `semdex` that records its directory, its arguments, and every GIT_ variable it was started with."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "semdex"
    exe.write_text('#!/bin/sh\n{ pwd -P; for a in "$@"; do echo "$a"; done; echo ---; env | grep "^GIT_" | sort; } '
                   '> "%s.tmp" && mv "%s.tmp" "%s"\n' % (record, record, record))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)


def test_a_commit_in_a_linked_worktree_starts_semdex_with_no_git_repository_in_its_environment(tmp_path):
    """git hands a hook GIT_DIR (the worktree's git directory) and GIT_INDEX_FILE. Passed on to semdex they would
    make every git call it runs answer for that worktree instead of the repository it asks about."""
    controller, external, worktree = tmp_path / "main-project", tmp_path / "external-repo", tmp_path / "external.wt"
    (controller / ".claude" / "semdex").mkdir(parents=True)
    external.mkdir()
    _git(external, "init", "-q")
    _git(external, "config", "user.email", "x@y.z")
    _git(external, "config", "user.name", "X")
    (external / "f").write_text("0\n")
    _git(external, "add", "f")
    _git(external, "commit", "-qm", "base")
    _git(external, "worktree", "add", "-q", "-b", "side", str(worktree))
    install_hook(external, controller_dir=controller)
    record = tmp_path / "record.txt"
    _recording_env(tmp_path / "bin", record)
    (worktree / "g").write_text("1\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["PATH"] = f"{tmp_path / 'bin'}{os.pathsep}{env['PATH']}"
    subprocess.run(["git", "-C", str(worktree), "add", "g"], env=env, check=True, capture_output=True)
    subprocess.run(["git", "-C", str(worktree), "commit", "-qm", "in the worktree"], env=env, check=True,
                   capture_output=True, timeout=30)
    for _ in range(100):
        if record.exists():
            break
        time.sleep(0.05)
    got = record.read_text().split("\n")[:-1]
    at = got.index("---")
    assert got[:at] == [str(controller.resolve()), "index", "--no-wait", str(external.resolve())]
    leaked = [line.split("=")[0] for line in got[at + 1:]]
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX"):
        assert name not in leaked, f"{name} reached semdex: {got[at + 1:]}"


def test_a_commit_in_a_linked_worktree_of_the_main_project_gives_semdex_no_git_repository(tmp_path):
    """The main project's hook too: a worktree of the project commits, and semdex starts with none of git's
    repository variables."""
    project, worktree = tmp_path / "project", tmp_path / "project.wt"
    project.mkdir()
    _git(project, "init", "-q")
    _git(project, "config", "user.email", "x@y.z")
    _git(project, "config", "user.name", "X")
    (project / "f").write_text("0\n")
    _git(project, "add", "f")
    _git(project, "commit", "-qm", "base")
    _git(project, "worktree", "add", "-q", "-b", "side", str(worktree))
    install_hook(project)
    (worktree / ".claude" / "semdex").mkdir(parents=True)   # the hook runs in the worktree, which has an index here
    record = tmp_path / "record.txt"
    _recording_env(tmp_path / "bin", record)
    (worktree / "g").write_text("1\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["PATH"] = f"{tmp_path / 'bin'}{os.pathsep}{env['PATH']}"
    subprocess.run(["git", "-C", str(worktree), "add", "g"], env=env, check=True, capture_output=True)
    subprocess.run(["git", "-C", str(worktree), "commit", "-qm", "c"], env=env, check=True, capture_output=True,
                   timeout=30)
    for _ in range(100):
        if record.exists():
            break
        time.sleep(0.05)
    got = record.read_text().split("\n")[:-1]
    at = got.index("---")
    assert got[:at] == [str(worktree.resolve()), "index"]
    leaked = [line.split("=")[0] for line in got[at + 1:]]
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX"):
        assert name not in leaked, f"{name} reached semdex: {got[at + 1:]}"


def _slow(bin_dir: Path, seconds: int) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "semdex"
    exe.write_text(f"#!/bin/sh\nsleep {seconds}\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)


def test_neither_hook_makes_a_caller_that_captures_its_output_wait_for_the_indexer(tmp_path):
    """`git commit | tail`, or any tool that captures a commit's output, waits until every process holding the pipe
    has closed it. The indexer runs in the background and must not hold the hook's stdout or stderr."""
    controller, external = tmp_path / "main-project", tmp_path / "external-repo"
    (controller / ".claude" / "semdex").mkdir(parents=True)
    for repo in (controller, external):
        (repo / ".git" / "hooks").mkdir(parents=True)
    install_hook(controller)
    install_hook(external, controller_dir=controller)
    _slow(tmp_path / "bin", 4)
    env = dict(os.environ, PATH=f"{tmp_path / 'bin'}{os.pathsep}/usr/bin:/bin")
    for repo in (controller, external):
        started = time.monotonic()
        subprocess.run(["/bin/sh", str(repo / ".git" / "hooks" / "post-commit")], cwd=repo, env=env,
                       capture_output=True, check=True, timeout=30)
        assert time.monotonic() - started < 2.0, f"{repo.name}'s hook held the caller for the indexer's run"


def test_a_hook_with_no_index_to_write_to_starts_nothing_and_says_nothing(tmp_path):
    """A project with no .claude/semdex (never initialised, or a worktree of one): the hook is silent and starts no
    indexer. It used to print "hook.log: No such file or directory" on every commit."""
    controller, external = tmp_path / "main-project", tmp_path / "external-repo"
    controller.mkdir()
    for repo in (controller, external):
        (repo / ".git" / "hooks").mkdir(parents=True)
    install_hook(controller)
    install_hook(external, controller_dir=controller)
    record = tmp_path / "record.txt"
    _stand_in(tmp_path / "bin", record)
    env = dict(os.environ, PATH=f"{tmp_path / 'bin'}{os.pathsep}/usr/bin:/bin")
    for repo in (controller, external):
        out = subprocess.run(["/bin/sh", str(repo / ".git" / "hooks" / "post-commit")], cwd=repo, env=env,
                             capture_output=True, text=True, timeout=30)
        assert (out.returncode, out.stdout, out.stderr) == (0, "", ""), repo.name
    time.sleep(0.3)
    assert not record.exists(), "no indexer was started"


def test_a_hook_on_a_machine_without_semdex_says_nothing_to_the_caller_and_does_not_fail(tmp_path):
    project = tmp_path / "project"
    (project / ".git" / "hooks").mkdir(parents=True)
    (project / ".claude" / "semdex").mkdir(parents=True)
    install_hook(project)
    out = subprocess.run(["/bin/sh", str(project / ".git" / "hooks" / "post-commit")], cwd=project,
                         env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, timeout=30)
    assert (out.returncode, out.stdout, out.stderr) == (0, "", "")
