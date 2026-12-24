"""The server that the benchmark runner starts for a managed environment."""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

AWS_SDK = (
    "boto3",
    "botocore",
    "botocore.auth",
    "botocore.awsrequest",
    "botocore.config",
    "botocore.exceptions",
    "botocore.httpsession",
)


@pytest.fixture
def core(monkeypatch):
    """benchmark.runner.core with the AWS SDK mocked: the `dev` extra does not install it."""
    for name in AWS_SDK:
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.delitem(sys.modules, "benchmark.runner.core", raising=False)
    yield importlib.import_module("benchmark.runner.core")
    sys.modules.pop("benchmark.runner.core", None)


@pytest.fixture
def server(core, monkeypatch, tmp_path):
    """A managed server whose command runs for minutes and never answers a health check."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))  # where the server's log goes
    lifecycle = {
        "type": "managed",
        "command": [sys.executable, "-c", "import time; time.sleep(600)"],
        "health_timeout_s": 0,
    }
    environment = SimpleNamespace(
        endpoint="http://127.0.0.1:{port}", timeout_s=1, lifecycle=lifecycle
    )
    managed = core.ManagedServer(environment, "model")
    yield managed
    managed.stop()


def test_a_server_that_is_never_ready_is_stopped(server):
    with pytest.raises(TimeoutError, match="did not become ready"):
        server.start()
    assert server.process.poll() is not None
    assert server.log_file.closed


def test_an_interrupted_start_stops_the_server(server, core, monkeypatch):
    def interrupted(self):
        raise KeyboardInterrupt

    server.environment.lifecycle["health_timeout_s"] = 60
    monkeypatch.setattr(core.HTTPClient, "health", interrupted)
    with pytest.raises(KeyboardInterrupt):
        server.start()
    assert server.process.poll() is not None


def test_a_ready_server_keeps_running(server, core, monkeypatch):
    server.environment.lifecycle["health_timeout_s"] = 60
    monkeypatch.setattr(core.HTTPClient, "health", lambda self: {"status": "ok"})
    assert server.start() == server.base_url
    assert server.alive()
