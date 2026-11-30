"""Tests of the App's start-up: the credential hand-over, and that it happens before anything else is configured.

`agent_server.auth` is tested on a fake environment and a mocked workspace client. The start-up
module is imported for real, with its three collaborators replaced, to pin the one property that a
tidy-minded refactoring (or an import sorter) would break without any other test noticing: the
credentials are set before tracing is configured and before the agent's clients are built.
"""

import importlib
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlflow
import pytest
from databricks.sdk.errors import PermissionDenied
from mlflow.genai.agent_server import server

from agent_server import auth
from evidence_curator import serving, tracing

CFG = SimpleNamespace(catalog="llmops_dev", schema="someone", secret_name=lambda key: f"llmops_dev.someone.{key}")


@pytest.fixture
def app_identity(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Set up an App process as Databricks starts it: its own credentials injected, a workspace holding the secrets."""
    monkeypatch.setattr(
        os, "environ", {"DATABRICKS_CLIENT_ID": "app-sp", "DATABRICKS_CLIENT_SECRET": "app-secret", "HOME": "/tmp"}
    )
    client = MagicMock()
    client.config.host = "https://workspace.example"
    client.secrets_uc.get_secret.side_effect = [
        SimpleNamespace(effective_value="runtime-sp"),
        SimpleNamespace(effective_value="runtime-secret"),
    ]
    monkeypatch.setattr(auth, "WorkspaceClient", MagicMock(return_value=client))
    return client


def test_the_hand_over_reads_both_secrets_and_replaces_the_injected_credentials(app_identity: MagicMock) -> None:
    """Two reads with their values, as the App's identity; afterwards the process is the service principal."""
    auth.setup_auth(CFG)  # type: ignore[arg-type]
    assert [c.kwargs for c in app_identity.secrets_uc.get_secret.call_args_list] == [
        {"full_name": "llmops_dev.someone.databricks_client_id", "include_value": True},
        {"full_name": "llmops_dev.someone.databricks_client_secret", "include_value": True},
    ]
    assert os.environ["DATABRICKS_CLIENT_ID"] == "runtime-sp"
    assert os.environ["DATABRICKS_CLIENT_SECRET"] == "runtime-secret"
    assert os.environ["DATABRICKS_HOST"] == "https://workspace.example"


def test_a_process_that_inherited_the_hand_over_does_not_repeat_it(app_identity: MagicMock) -> None:
    """A worker starts with the service principal's credentials, which hold no grant on the secrets: it must not read."""
    auth.setup_auth(CFG)  # type: ignore[arg-type]
    auth.setup_auth(CFG)  # type: ignore[arg-type]
    assert auth.WorkspaceClient.call_count == 1  # type: ignore[attr-defined]
    assert app_identity.secrets_uc.get_secret.call_count == 2


def test_a_denied_or_empty_secret_stops_start_up_with_the_app_identity_untouched(app_identity: MagicMock) -> None:
    """The SDK's error propagates; a secret returned without a value names the missing grant. Nothing is half set."""
    denied = PermissionDenied("User does not have READ SECRET")
    app_identity.secrets_uc.get_secret.side_effect = denied
    with pytest.raises(PermissionDenied) as error:
        auth.setup_auth(CFG)  # type: ignore[arg-type]
    assert error.value is denied

    app_identity.secrets_uc.get_secret.side_effect = [
        SimpleNamespace(effective_value="runtime-sp"),
        SimpleNamespace(effective_value=None),
    ]
    with pytest.raises(RuntimeError, match="READ SECRET"):
        auth.setup_auth(CFG)  # type: ignore[arg-type]
    assert os.environ["DATABRICKS_CLIENT_ID"] == "app-sp" and auth.HANDED_OVER not in os.environ


def test_start_up_hands_over_credentials_before_tracing_and_the_agent_and_registers_both_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Import `agent_server.agent` as the App does: environment → hand-over → tracing → runtime → handlers."""
    order: list[str] = []
    monkeypatch.setenv("EVIDENCE_CURATOR_ENV", "acc")
    monkeypatch.setenv("GENIE_SPACE_ID", "space-acc")
    monkeypatch.setattr(auth, "setup_auth", lambda cfg: order.append(f"auth:{cfg.catalog}"))
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: order.append(f"tracking:{uri}"))
    monkeypatch.setattr(tracing, "configure_tracing", lambda cfg: order.append("tracing") or "experiment")
    monkeypatch.setattr(
        serving,
        "build_runtime",
        lambda cfg, genie_space_id=None: order.append(f"runtime:{genie_space_id}") or SimpleNamespace(new_agent=None),
    )
    monkeypatch.setattr(server, "_invoke_function", None)
    monkeypatch.setattr(server, "_stream_function", None)
    monkeypatch.delitem(sys.modules, "agent_server.agent", raising=False)
    module = importlib.import_module("agent_server.agent")
    try:
        assert order == ["auth:llmops_acc", "tracking:databricks", "tracing", "runtime:space-acc"]
        assert module.ENV == "acc" and module.cfg.agent_app_name == "curator-bharadwajpopuri-acc"
        assert server.get_invoke_function() is not None and server.get_stream_function() is not None
        assert server.get_invoke_function().__name__ == "invoke_handler"
    finally:
        sys.modules.pop("agent_server.agent", None)


def test_the_entry_point_serves_the_responses_api_on_the_handlers_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """`start-server` imports the handlers first, then builds the AgentServer whose app the App runtime serves."""
    monkeypatch.setitem(sys.modules, "agent_server.agent", SimpleNamespace())  # start-up itself is the test above
    monkeypatch.delitem(sys.modules, "agent_server.start_server", raising=False)
    module = importlib.import_module("agent_server.start_server")
    try:
        routes = {route.path for route in module.app.routes}
        assert {"/responses", "/invocations", "/health", "/agent/info"} <= routes
        assert module.server.agent_type == "ResponsesAgent" and callable(module.main)
    finally:
        sys.modules.pop("agent_server.start_server", None)


@pytest.mark.parametrize(
    ("platform_port", "argv", "bound"), [("8123", [], 8123), (None, [], 8000), ("8123", ["--port", "9000"], 9000)]
)
def test_the_server_listens_on_the_port_the_platform_names_on_all_interfaces(
    monkeypatch: pytest.MonkeyPatch, platform_port: str | None, argv: list[str], bound: int
) -> None:
    """`DATABRICKS_APP_PORT` decides, 8000 without it, an explicit `--port` wins: a process elsewhere is a 502."""
    monkeypatch.setitem(sys.modules, "agent_server.agent", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "agent_server.start_server", raising=False)
    module = importlib.import_module("agent_server.start_server")
    run = MagicMock()
    monkeypatch.setattr(server.uvicorn, "run", run)
    monkeypatch.setattr(sys, "argv", ["start-server", *argv])
    if platform_port is None:
        monkeypatch.delenv("DATABRICKS_APP_PORT", raising=False)
    else:
        monkeypatch.setenv("DATABRICKS_APP_PORT", platform_port)
    try:
        module.main()
        run.assert_called_once_with(
            "agent_server.start_server:app", host="0.0.0.0", port=bound, workers=1, reload=False
        )
    finally:
        sys.modules.pop("agent_server.start_server", None)
