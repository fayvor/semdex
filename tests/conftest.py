"""Shared test setup: every test signs index requests with a key of its own, never the user's real one."""
import pytest


@pytest.fixture(autouse=True)
def _request_key(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("SEMDEX_KEY_FILE", str(tmp_path_factory.mktemp("key") / "request.key"))
