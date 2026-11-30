"""Count and time the HTTP requests that reach the App, as an OpenTelemetry histogram, apart from MLflow's traces.

A trace exists when the agent ran. A request that was refused as malformed, that failed in the
server before the handler, or that only asked `/health` leaves no trace, and `/health` is exactly
what the release check and any probe call. So the App records one measurement per HTTP response it
sends: the duration in seconds, with the route, the method and the status code. Nothing of the
request or the response body is recorded.

Where it goes: when App telemetry is configured (`telemetry_export_destinations` in
resources/agent_app.yml), the platform sets `OTEL_EXPORTER_OTLP_ENDPOINT` in the App's environment,
and what is exported there lands in the `app_otel_metrics` table of the environment's schema.
Without that variable (a laptop, a test, an App without telemetry) nothing is set up and the server
runs exactly as before.

Two decisions, both the course's (`agent_server/http_metrics.py` there):

- **A meter provider of its own, not the global one.** MLflow owns the trace provider that writes
  the agent's traces; this module creates a separate `MeterProvider` and never touches the globals,
  so adding metrics cannot change tracing.
- **Delta temporality.** Each export carries the requests since the previous one (every 30 s), so a
  query adds the counts up; a cumulative series would restart at zero with every App start.

What it cannot see is everything that never entered this process: a request the Apps proxy rejected,
a 502 while the App was starting or stopped. And the last interval before the process ends is lost
if the process is killed before it exports. Setting it up must never stop the App: a failure here is
logged and the server starts without metrics.
"""

import os
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from loguru import logger
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import AggregationTemporality, PeriodicExportingMetricReader

METRIC_NAME = "app.http.request.duration"  # evidence_curator.monitoring.HTTP_DURATION_METRIC reads it back
ENDPOINT_VARIABLE = "OTEL_EXPORTER_OTLP_ENDPOINT"
EXPORT_INTERVAL_MS = 30000
UNMATCHED_ROUTE = "<unmatched>"  # a path no route matched (a 404): its text is the caller's, so it is not recorded

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
AsgiApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class HttpMetricsMiddleware:
    """Measure every HTTP response the App sends, including errors, without reading a payload."""

    def __init__(self, app: AsgiApp, duration: Any) -> None:  # noqa: ANN401 - an OpenTelemetry histogram
        self.app = app
        self.duration = duration

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request on, note the status of the response, and record the duration whatever happened."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status = 500  # what the caller gets when the handler fails before any response was started

        async def send_and_note(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_note)
        finally:
            route = scope.get("route")  # set by the router once a route matched
            self.duration.record(
                time.perf_counter() - started,
                {
                    "http.route": getattr(route, "path", UNMATCHED_ROUTE),
                    "http.request.method": scope.get("method", "UNKNOWN"),
                    "http.response.status_code": status,
                },
            )


def configure_http_metrics(app: Any) -> MeterProvider | None:  # noqa: ANN401 - the server's FastAPI application
    """Add the request-duration histogram to the server when App telemetry is configured; None when it is not.

    Returns the provider so the caller can keep it alive for the life of the process.
    """
    if not os.getenv(ENDPOINT_VARIABLE):
        logger.info(f"HTTP metrics off: {ENDPOINT_VARIABLE} is not set (no App telemetry in this environment)")
        return None
    try:
        exporter = OTLPMetricExporter(preferred_temporality={Histogram: AggregationTemporality.DELTA})
        reader = PeriodicExportingMetricReader(exporter, export_interval_millis=EXPORT_INTERVAL_MS)
        provider = MeterProvider(metric_readers=[reader])
        duration = provider.get_meter("evidence_curator.http").create_histogram(
            METRIC_NAME, unit="s", description="HTTP request duration"
        )
        app.add_middleware(HttpMetricsMiddleware, duration=duration)
    except Exception as exc:  # noqa: BLE001 - telemetry must not decide whether the agent serves
        logger.warning(f"HTTP metrics off: setting them up failed with {type(exc).__name__}: {exc}")
        return None
    logger.info(f"HTTP metrics on: {METRIC_NAME} exported every {EXPORT_INTERVAL_MS // 1000} s")
    return provider
