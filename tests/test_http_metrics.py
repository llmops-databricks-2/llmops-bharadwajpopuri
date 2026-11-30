"""Tests of the App's request metric: what one HTTP response records, and when the metric exists at all.

The middleware is tested twice. On hand-built ASGI calls, for the two properties a diagram of it
would state: the status of the response is recorded, and a handler that dies before responding is
recorded as a 500. And on MLflow's real AgentServer application with an in-memory reader in place of
the exporter, so the route, method and status are the ones the deployed App would export. Nothing is
sent anywhere; whether a configured destination actually receives rows is only shown by
notebooks/agent_monitoring.py against a running App.
"""

import asyncio
import importlib
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
from mlflow.genai.agent_server import AgentServer
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from starlette.testclient import TestClient

from agent_server import http_metrics
from agent_server.http_metrics import HttpMetricsMiddleware, configure_http_metrics
from evidence_curator import monitoring


async def _discard(message: dict[str, Any]) -> None:
    return None


def test_a_response_is_recorded_with_its_route_method_and_status() -> None:
    """One measurement per response: the duration, and the three attributes the queries group by."""
    duration = Mock()

    async def application(scope: dict[str, Any], receive: object, send: Any) -> None:  # noqa: ANN401
        scope["route"] = SimpleNamespace(path="/responses")
        await send({"type": "http.response.start", "status": 503})
        await send({"type": "http.response.body", "body": b""})

    scope = {"type": "http", "method": "POST", "path": "/responses"}
    asyncio.run(HttpMetricsMiddleware(application, duration)(scope, None, _discard))  # type: ignore[arg-type]
    value, attributes = duration.record.call_args.args
    assert value >= 0
    assert attributes == {
        "http.route": "/responses",
        "http.request.method": "POST",
        "http.response.status_code": 503,
    }


def test_a_handler_that_fails_before_responding_is_recorded_as_a_500_and_still_fails() -> None:
    """The error is not swallowed; the caller's 500 is counted, on a route no router matched."""
    duration = Mock()

    async def application(scope: dict[str, Any], receive: object, send: object) -> None:
        raise RuntimeError("failure")

    async def run() -> None:
        await HttpMetricsMiddleware(application, duration)({"type": "http", "method": "GET"}, None, _discard)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="failure"):
        asyncio.run(run())
    attributes = duration.record.call_args.args[1]
    assert attributes["http.response.status_code"] == 500
    assert attributes["http.route"] == http_metrics.UNMATCHED_ROUTE


def test_what_is_not_an_http_request_passes_through_unmeasured() -> None:
    """The server's start-up and shutdown messages are not requests."""
    duration = Mock()
    seen: list[str] = []

    async def application(scope: dict[str, Any], receive: object, send: object) -> None:
        seen.append(scope["type"])

    asyncio.run(HttpMetricsMiddleware(application, duration)({"type": "lifespan"}, None, _discard))  # type: ignore[arg-type]
    assert seen == ["lifespan"] and not duration.record.called


def test_without_app_telemetry_nothing_is_set_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """No endpoint in the environment (a laptop, a test, an App without telemetry): no provider, no middleware."""
    monkeypatch.delenv(http_metrics.ENDPOINT_VARIABLE, raising=False)
    app = MagicMock()
    assert configure_http_metrics(app) is None
    app.add_middleware.assert_not_called()


def test_a_failure_while_setting_up_leaves_the_server_without_metrics_not_without_a_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Telemetry never decides whether the agent serves: the failure is logged and start-up goes on."""
    monkeypatch.setenv(http_metrics.ENDPOINT_VARIABLE, "http://localhost:4317")
    monkeypatch.setattr(http_metrics, "OTLPMetricExporter", MagicMock(side_effect=ValueError("bad endpoint")))
    app = MagicMock()
    assert configure_http_metrics(app) is None
    app.add_middleware.assert_not_called()


def test_the_real_server_exports_route_method_and_status_of_each_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """MLflow's AgentServer app with the metric switched on: a health check and an unknown path, as they would be exported."""
    reader = InMemoryMetricReader()
    monkeypatch.setenv(http_metrics.ENDPOINT_VARIABLE, "http://localhost:4317")
    monkeypatch.setattr(http_metrics, "OTLPMetricExporter", MagicMock())
    monkeypatch.setattr(http_metrics, "PeriodicExportingMetricReader", lambda exporter, export_interval_millis: reader)
    app = AgentServer("ResponsesAgent").app
    provider = configure_http_metrics(app)
    assert provider is not None
    try:
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/no-such-path/with-user-text").status_code == 404
        [resource] = reader.get_metrics_data().resource_metrics
        [scope] = resource.scope_metrics
        [metric] = scope.metrics
        assert metric.name == http_metrics.METRIC_NAME == monitoring.HTTP_DURATION_METRIC and metric.unit == "s"
        points = {
            (
                p.attributes["http.route"],
                p.attributes["http.request.method"],
                p.attributes["http.response.status_code"],
            ): p
            for p in metric.data.data_points
        }
        assert set(points) == {("/health", "GET", 200), (http_metrics.UNMATCHED_ROUTE, "GET", 404)}
        assert points[("/health", "GET", 200)].count == 2 and points[("/health", "GET", 200)].sum >= 0
        assert "with-user-text" not in str(metric.data.data_points)  # an unmatched path is the caller's text
    finally:
        provider.shutdown()


@pytest.mark.parametrize("telemetry", [True, False])
def test_the_entry_point_switches_the_metric_on_only_where_the_platform_names_an_endpoint(
    monkeypatch: pytest.MonkeyPatch, telemetry: bool
) -> None:
    """`start-server` wires the middleware once when App telemetry is configured, and not at all otherwise."""
    monkeypatch.setitem(sys.modules, "agent_server.agent", SimpleNamespace())  # start-up is tested in test_agent_server
    monkeypatch.delitem(sys.modules, "agent_server.start_server", raising=False)
    monkeypatch.setattr(http_metrics, "OTLPMetricExporter", MagicMock())
    monkeypatch.setattr(
        http_metrics, "PeriodicExportingMetricReader", lambda exporter, export_interval_millis: InMemoryMetricReader()
    )
    if telemetry:
        monkeypatch.setenv(http_metrics.ENDPOINT_VARIABLE, "http://localhost:4317")
    else:
        monkeypatch.delenv(http_metrics.ENDPOINT_VARIABLE, raising=False)
    module = importlib.import_module("agent_server.start_server")
    try:
        wired = [middleware.cls for middleware in module.app.user_middleware].count(HttpMetricsMiddleware)
        assert wired == (1 if telemetry else 0)
        assert (module.metrics_provider is not None) is telemetry
    finally:
        if module.metrics_provider is not None:
            module.metrics_provider.shutdown()
        sys.modules.pop("agent_server.start_server", None)
