"""The indexer indexes regular files only, and one unreadable file never fails a whole pass.

Why (2026-12-16): Collate tracks `.agents/skills/board-management` as a symlink to a directory. git lists it as a
changed path; the indexer's existence check followed the link, queued the directory as a file, and reading it raised
IsADirectoryError, which failed the whole pass. A failed pass records no commit, so every later pass diffed from the
same commit, reached the same path and failed again: the index stopped advancing for good.

The invariants:

  1. only regular files are indexed, by both discovery paths (git ls-files, and the git diff of an incremental pass);
     a symlink to a directory, or a dangling one, is skipped;
  2. a file that cannot be read is reported and skipped; the pass goes on, finishes, and records its commit.
"""
import os
import subprocess
from pathlib import Path

from semdex.config import SemdexConfig
from semdex.git import GitState, get_current_commit
from semdex.indexer import index_project


def _git(repo, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=True)


def _repo(path):
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "x@y.z")
    _git(path, "config", "user.name", "X")
    return path


def test_a_tracked_symlink_to_a_directory_does_not_fail_an_incremental_pass(tmp_path):
    root = _repo(tmp_path / "proj")
    (root / "a.py").write_text("def a():\n    return 1\n")
    (root / "real").mkdir()
    (root / "real" / "skill.md").write_text("# a skill\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c0")
    config = SemdexConfig(project_root=root)
    config.ensure_dirs()
    index_project(root, config)
    (root / "links").mkdir()
    os.symlink(Path("..") / "real", root / "links" / "skill")      # a tracked symlink to a directory
    os.symlink(Path("..") / "nowhere", root / "links" / "dangling")
    (root / "b.py").write_text("def b():\n    return 2\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c1")
    stats = index_project(root, config)
    assert stats["files_indexed"] == 1, "b.py, and neither link"
    assert GitState(config.state_path).get_commit(str(root.resolve())) == get_current_commit(root), \
        "the pass finished and recorded its commit"


def test_full_discovery_skips_a_symlink_to_a_directory(tmp_path):
    root = _repo(tmp_path / "proj")
    (root / "real").mkdir()
    (root / "real" / "skill.md").write_text("# a skill\n")
    (root / "links").mkdir()
    os.symlink(Path("..") / "real", root / "links" / "skill")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c0")
    config = SemdexConfig(project_root=root)
    config.ensure_dirs()
    stats = index_project(root, config)
    assert stats["files_indexed"] == 1, "real/skill.md only"


def test_an_unreadable_file_is_skipped_and_the_pass_still_records_its_commit(tmp_path, monkeypatch):
    import semdex.indexer as ix
    root = _repo(tmp_path / "proj")
    (root / "a.py").write_text("def a():\n    return 1\n")
    (root / "b.py").write_text("def b():\n    return 2\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c0")
    config = SemdexConfig(project_root=root)
    config.ensure_dirs()
    real = ix.chunk_file

    def chunk(path, *a, **k):
        if path.name == "a.py":
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *a, **k)
    monkeypatch.setattr(ix, "chunk_file", chunk)
    stats = index_project(root, config)
    assert stats["files_indexed"] == 1
    assert GitState(config.state_path).get_commit(str(root.resolve())) == get_current_commit(root)
