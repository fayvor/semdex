"""semdex's git calls read the repository they are given, whatever git environment the process inherited.

git exports GIT_DIR, GIT_INDEX_FILE and others to the hooks it runs; in a linked worktree GIT_DIR names that
worktree's git directory. `semdex index` is started from a hook and inherits them. With GIT_DIR set, git ignores the
directory it is run in, so every git call semdex made answered for the worktree that committed, not for the
repository semdex asked about: the index was marked current at another checkout's commit, and a whole-project pass
listed another repository's files, found none of them on disk and deleted the project's entries (found by a
pre-push review, 2026-12-16).
"""
import os
import subprocess
from pathlib import Path

import semdex.git as sgit
from semdex.config import SemdexConfig
from semdex.indexer import _discover_via_git

CLEAN = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=CLEAN, check=True)
    return out.stdout.strip()


def make_repo(path: Path, name: str) -> tuple[str, str]:
    """A repository with two commits, the second adding `name`: (first commit, head)."""
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "user.email", "x@y.z")
    git(path, "config", "user.name", "X")
    (path / "base.py").write_text("x = 0\n")
    git(path, "add", "base.py")
    git(path, "commit", "-qm", "base")
    first = git(path, "rev-parse", "HEAD")
    (path / name).write_text("y = 1\n")
    git(path, "add", name)
    git(path, "commit", "-qm", "add " + name)
    return first, git(path, "rev-parse", "HEAD")


def test_every_git_call_answers_for_the_repo_it_is_given(tmp_path, monkeypatch):
    mine, other = tmp_path / "mine", tmp_path / "other"
    first, head = make_repo(mine, "mine.py")
    _, other_head = make_repo(other, "other.py")
    assert head != other_head
    # what a hook fired in `other` hands a process it starts
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))
    assert sgit.get_current_commit(mine) == head
    assert sgit.is_git_repo(mine)
    assert sgit.is_ancestor(mine, first, head)
    assert sgit.get_changed_files(mine, first, head) == (["mine.py"], [])
    found = _discover_via_git(mine, SemdexConfig(project_root=mine))
    assert sorted(p.name for p in found) == ["base.py", "mine.py"], "the files of the repo asked about"


def test_is_git_repo_answers_for_the_directory_it_is_given(tmp_path, monkeypatch):
    """With GIT_DIR naming a real repository, a plain directory would read as a repository; with GIT_DIR naming
    nothing, a real one would read as none."""
    mine, plain = tmp_path / "mine", tmp_path / "plain"
    make_repo(mine, "mine.py")
    plain.mkdir()
    monkeypatch.setenv("GIT_DIR", str(mine / ".git"))
    assert not sgit.is_git_repo(plain)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "no-such-repo"))
    assert sgit.is_git_repo(mine)


def test_the_environment_semdex_gives_git_names_no_repository(monkeypatch):
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_PREFIX"):
        monkeypatch.setenv(name, "/somewhere/else")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "kept")
    env = sgit.git_env()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_PREFIX"):
        assert name not in env, name
    assert env["GIT_AUTHOR_NAME"] == "kept", "only the variables that point git at a repository are dropped"
    assert env["PATH"] == os.environ["PATH"]


def test_the_list_of_dropped_variables_is_gits_own():
    """`git rev-parse --local-env-vars` names the variables that are local to a repository: the list semdex drops
    must hold every one of them, so a variable git adds is noticed here."""
    theirs = subprocess.run(["git", "rev-parse", "--local-env-vars"], capture_output=True, text=True, env=CLEAN,
                            check=True).stdout.split()
    assert theirs, "git names its local variables"
    assert set(theirs) <= set(sgit.LOCAL_ENV), sorted(set(theirs) - set(sgit.LOCAL_ENV))
