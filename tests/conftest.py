"""Shared pytest fixtures ensuring Gateway SQLite state stays isolated in temp directories."""

from __future__ import annotations

import sys

import pytest


def _reset_loaded_gateway_store() -> None:
    mod = sys.modules.get("genie_tts.API.GatewayStore")
    if mod is not None and hasattr(mod, "gateway_store"):
        mod.gateway_store.close()
        mod.gateway_store.reset_rate_limits()


@pytest.fixture(autouse=True)
def _isolate_gateway_store(tmp_path, monkeypatch):
    """Redirect `GENIE_GATEWAY_DB_PATH` per test without importing `genie_tts` prematurely."""
    monkeypatch.setenv("GENIE_GATEWAY_DB_PATH", str(tmp_path / "_gateway_test.db"))
    monkeypatch.delenv("GENIE_ADMIN_PASSWORD", raising=False)
    _reset_loaded_gateway_store()
    yield
    _reset_loaded_gateway_store()
