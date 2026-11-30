"""Tests of the release steps: the App's lifecycle calls in order, the caller's token, and what counts as a pass.

The Apps API is a mock that keeps a small state (compute, pending deployment, application status), so
each test states a situation (a stopped App, a running one, one whose resumed deployment failed) and
checks which calls the code makes in which order. The checks of a reply and of a trace are tested on
hand-built replies and traces: they are the definition of "the deployed App works", and a reply that
is HTTP 200 is deliberately not enough to satisfy them.
"""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from databricks.sdk.service.apps import ApplicationState, ComputeState
from mlflow.entities import SpanType

from evidence_curator import release
from evidence_curator.release import AppReply


def _apps(
    compute: ComputeState, pending: str | None = None, after_deploy: ApplicationState = ApplicationState.RUNNING
) -> MagicMock:
    """Build a workspace whose App starts in `compute`, optionally resuming a deployment when started."""
    workspace = MagicMock()
    state = {"compute": compute, "pending": None, "app": ApplicationState.UNAVAILABLE}

    def get(name: str) -> SimpleNamespace:
        return SimpleNamespace(
            name=name,
            compute_status=SimpleNamespace(state=state["compute"]),
            pending_deployment=SimpleNamespace(deployment_id=state["pending"]) if state["pending"] else None,
            app_status=SimpleNamespace(state=state["app"], message="status message"),
        )

    def start(name: str) -> None:
        state.update(compute=ComputeState.ACTIVE, pending=pending)

    def waited(app_name: str, deployment_id: str) -> None:
        state["pending"] = None

    def deploy(app_name: str, app_deployment: Any) -> SimpleNamespace:  # noqa: ANN401 - the SDK's AppDeployment
        state["app"] = after_deploy
        return SimpleNamespace(deployment_id="dep-2")

    def stop(name: str) -> None:
        state["compute"] = ComputeState.STOPPED

    workspace.apps.get.side_effect = get
    workspace.apps.start_and_wait.side_effect = start
    workspace.apps.wait_get_deployment_app_succeeded.side_effect = waited
    workspace.apps.deploy_and_wait.side_effect = deploy
    workspace.apps.stop_and_wait.side_effect = stop
    return workspace


def _lifecycle(workspace: MagicMock) -> list[str]:
    return [c[0] for c in workspace.apps.method_calls if c[0] != "get"]


ENVIRONMENT = release.app_environment("acc", "space-1", "abc1234")

# ----------------------------------------------------------------------------- deploy, start, stop


def test_a_stopped_app_is_started_its_resumed_deployment_awaited_then_the_source_deployed() -> None:
    """Start alone would resume the previous release: the order is start, wait for what resumed, deploy this source."""
    workspace = _apps(ComputeState.STOPPED, pending="dep-1")
    deployment = release.deploy_source(workspace, "curator-acc", "/Workspace/x/versions/abc1234/files", ENVIRONMENT)
    assert deployment.deployment_id == "dep-2"
    assert _lifecycle(workspace) == ["start_and_wait", "wait_get_deployment_app_succeeded", "deploy_and_wait"]
    workspace.apps.wait_get_deployment_app_succeeded.assert_called_once_with(
        app_name="curator-acc", deployment_id="dep-1"
    )
    sent = workspace.apps.deploy_and_wait.call_args.kwargs
    assert sent["app_name"] == "curator-acc"
    assert sent["app_deployment"].source_code_path == "/Workspace/x/versions/abc1234/files"
    assert sent["app_deployment"].command == ["uv", "run", "start-server"]
    assert {v.name: v.value for v in sent["app_deployment"].env_vars} == {
        "EVIDENCE_CURATOR_ENV": "acc",
        "GENIE_SPACE_ID": "space-1",
        "GIT_SHA": "abc1234",
    }


def test_a_running_app_is_not_restarted() -> None:
    """Compute that is already active only gets the new deployment."""
    workspace = _apps(ComputeState.ACTIVE)
    release.deploy_source(workspace, "curator-acc", "/Workspace/x/files", ENVIRONMENT)
    assert _lifecycle(workspace) == ["deploy_and_wait"]


def test_a_broken_previous_release_does_not_block_the_one_that_fixes_it() -> None:
    """The resumed deployment fails to come up: that is a reason to deploy, not to stop."""
    workspace = _apps(ComputeState.STOPPED, pending="dep-1")
    workspace.apps.wait_get_deployment_app_succeeded.side_effect = RuntimeError("deployment dep-1 FAILED")
    release.deploy_source(workspace, "curator-acc", "/Workspace/x/files", ENVIRONMENT)
    assert _lifecycle(workspace)[-1] == "deploy_and_wait"


def test_a_deployment_that_does_not_serve_is_an_error_and_a_missing_path_is_refused() -> None:
    """A finished deployment whose process crashed must not pass for a release; a new App has no path to fall back on."""
    crashed = _apps(ComputeState.ACTIVE, after_deploy=ApplicationState.CRASHED)
    with pytest.raises(RuntimeError, match="CRASHED after deployment dep-2: status message"):
        release.deploy_source(crashed, "curator-acc", "/Workspace/x/files", ENVIRONMENT)
    untouched = _apps(ComputeState.STOPPED)
    with pytest.raises(ValueError, match="source_code_path is required"):
        release.deploy_source(untouched, "curator-acc", "", ENVIRONMENT)
    assert _lifecycle(untouched) == []


def test_stop_waits_and_says_whether_there_was_anything_to_stop() -> None:
    """Stopping a running App waits for it; a stopped one is left alone."""
    running = _apps(ComputeState.ACTIVE)
    assert release.stop_app(running, "curator-acc") is True
    running.apps.stop_and_wait.assert_called_once_with(name="curator-acc")
    stopped = _apps(ComputeState.STOPPED)
    assert release.stop_app(stopped, "curator-acc") is False
    stopped.apps.stop_and_wait.assert_not_called()


def test_the_platform_view_of_the_app_is_reported_state_by_state_with_identities_masked() -> None:
    """Read before the stop: "RUNNING" beside a 502 and "CRASHED: <why>" are different findings."""
    workspace = MagicMock()
    workspace.apps.get.return_value = SimpleNamespace(
        compute_status=SimpleNamespace(state=ComputeState.ACTIVE, message="App compute is running."),
        app_status=SimpleNamespace(
            state=ApplicationState.CRASHED,
            message="app crashed unexpectedly.\n  See https://dbc-1234.cloud.databricks.com/apps/x (someone@example.com)",
        ),
        active_deployment=SimpleNamespace(status=SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED"), message="")),
        pending_deployment=None,
    )
    states = release.app_state(workspace, "curator-acc")
    assert states == {
        "compute": "ACTIVE: App compute is running.",
        "application": "CRASHED: app crashed unexpectedly. See https://<workspace>/apps/x (<user>)",
        "active_deployment": "SUCCEEDED",
    }


# ----------------------------------------------------------------------------- is the process there?


def _health(statuses: list[int | Exception]) -> tuple[httpx.Client, list[httpx.Request]]:
    """Build a client whose App answers GET /health with each status in turn, then keeps repeating the last one."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        outcome = statuses[min(len(seen), len(statuses)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return httpx.Response(outcome, json={"status": "healthy"} if outcome == 200 else None)

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_the_check_waits_through_502_until_the_process_answers_health() -> None:
    """RUNNING came first, the port later: what the first release in dev ran into, now waited out."""
    client, seen = _health([502, 502, 200])
    serving = release.wait_until_serving("https://app.example/", "app-token", poll_s=0, http_client=client)
    assert (serving.healthy, serving.attempts, serving.last_status) == (True, 3, 200)
    assert serving.problem() is None
    assert {str(request.url) for request in seen} == {"https://app.example/health"}
    assert seen[0].headers["authorization"] == "Bearer app-token"


def test_a_process_that_never_listens_is_reported_with_where_its_reason_is() -> None:
    """Waiting ends: the finding names the last status and the only place the cause can be read."""
    client, seen = _health([502])
    serving = release.wait_until_serving("https://app.example", "t", timeout_s=0.05, poll_s=0.01, http_client=client)
    assert serving.healthy is False and serving.last_status == 502 and serving.attempts == len(seen) > 1
    problem = serving.problem() or ""
    assert "last: HTTP 502" in problem and "not listening" in problem and "databricks apps logs" in problem
    assert "app-token" not in problem and "https://" not in problem


def test_a_connection_error_counts_as_not_serving_and_a_refusal_is_not_blamed_on_the_process() -> None:
    """No response at all is kept as the error's type; 401, 403 and a redirect to the login page are the caller's."""
    client, _ = _health([httpx.ConnectError("refused")])
    unreachable = release.wait_until_serving("https://app.example", "t", timeout_s=0, poll_s=0, http_client=client)
    assert (unreachable.healthy, unreachable.last_status, unreachable.last_error) == (False, None, "ConnectError")
    assert "last: ConnectError" in (unreachable.problem() or "")
    for status in (401, 403, 302):
        client, _ = _health([status])
        refused = release.wait_until_serving("https://app.example", "t", timeout_s=0, poll_s=0, http_client=client)
        assert f"refused with HTTP {status}" in (refused.problem() or "") and "CAN USE" in (refused.problem() or "")


# ----------------------------------------------------------------------------- the caller's token


def _workspace_with_token(token: str = "caller-token") -> MagicMock:
    workspace = MagicMock()
    workspace.config.host = "https://workspace.example/"
    workspace.config.authenticate.return_value = {"Authorization": f"Bearer {token}"}
    return workspace


def test_outside_databricks_the_sdk_oauth_token_is_used_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """A laptop or a CI runner already holds OAuth: no exchange, no request."""
    monkeypatch.delenv("DATABRICKS_RUNTIME_VERSION", raising=False)
    monkeypatch.setattr(httpx, "post", MagicMock(side_effect=AssertionError("no exchange expected")))
    assert (
        release.app_token(_workspace_with_token(), SimpleNamespace(oauth2_app_client_id="app-client")) == "caller-token"
    )


def test_inside_a_job_the_runtime_credential_is_exchanged_for_a_token_scoped_to_the_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exchange names the App as audience and returns the OAuth token; a refused exchange raises."""
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "client.5.0")
    exchange = MagicMock()
    exchange.return_value.json.return_value = {"access_token": "app-oauth", "expires_in": 3600}
    monkeypatch.setattr(httpx, "post", exchange)
    token = release.app_token(
        _workspace_with_token("runtime-token"), SimpleNamespace(oauth2_app_client_id="app-client")
    )
    assert token == "app-oauth"
    (url,), kwargs = exchange.call_args
    assert url == "https://workspace.example/oidc/v1/token"
    assert kwargs["data"]["subject_token"] == "runtime-token" and kwargs["data"]["audience"] == "app-client"
    assert kwargs["data"]["grant_type"] == "urn:ietf:params:oauth:grant-type:token-exchange"
    exchange.return_value.raise_for_status.assert_called_once()

    empty = MagicMock()
    empty.config.authenticate.return_value = {}
    with pytest.raises(RuntimeError, match="no bearer token"):
        release.app_token(empty, SimpleNamespace(oauth2_app_client_id="app-client"))


# ----------------------------------------------------------------------------- what counts as a pass

CASE = {"tools_required": ["search_papers"], "must_cite": ["PMC12803658", "NCT04844918"]}
GOOD = AppReply(
    status=200,
    text="Body weight fell by 17.8% at 10 mg (PMC12803658, NCT04844918).",
    custom_outputs={"finish_reason": "answer", "tools": ["search_papers"], "tool_errors": [], "trace_id": "tr-1"},
)


def _reply(**changes: Any) -> AppReply:  # noqa: ANN401 - reply fields and custom outputs
    outputs = {**GOOD.custom_outputs, **changes.pop("outputs", {})}
    return AppReply(**{"status": GOOD.status, "text": GOOD.text, "custom_outputs": outputs, **changes})


def test_a_reply_passes_only_when_service_answer_and_trace_id_are_all_there() -> None:
    """The good reply has no problem; each way of being wrong is named separately."""
    assert release.reply_problems(GOOD, CASE) == []
    assert release.reply_problems(AppReply(status=502, body="upstream not available"), CASE) == [
        "HTTP 502: upstream not available"
    ]
    limit = release.reply_problems(_reply(outputs={"finish_reason": "limit"}), CASE)
    assert len(limit) == 1 and limit[0].startswith("completed: finish_reason='limit'")
    no_tool = release.reply_problems(_reply(outputs={"tools": []}), CASE)
    assert no_tool == ["routed_as_expected: used no tools; missing ['search_papers']; outside the allowed set none"]
    uncited = release.reply_problems(_reply(text="Weight fell by about 18%."), CASE)
    assert uncited == ["required_content: missing citations ['PMC12803658', 'NCT04844918']"]


def test_a_polite_answer_over_a_failed_tool_or_without_a_trace_does_not_pass() -> None:
    """HTTP 200 and fluent text hide a denied tool and a disabled trace; the custom outputs do not."""
    denied = release.reply_problems(_reply(outputs={"tool_errors": ["search_papers"]}), CASE)
    assert len(denied) == 1 and denied[0].startswith("tools returned an error: ['search_papers']")
    untraced = release.reply_problems(_reply(outputs={"trace_id": None}), CASE)
    assert untraced == ["the reply names no trace: tracing is disabled in the App"]
    assert release.reply_problems(_reply(outputs={"trace_id": None}, server_trace_id="tr-server"), CASE) == []


def _trace(tags: dict[str, str], tool_spans: list[str]) -> SimpleNamespace:
    spans = [SimpleNamespace(name="evidence_curator.chat", span_type=SpanType.AGENT)]
    spans += [SimpleNamespace(name=name, span_type=SpanType.TOOL) for name in tool_spans]
    return SimpleNamespace(info=SimpleNamespace(tags=tags), data=SimpleNamespace(spans=spans))


def _tool_span(name: str, status: str, outputs: object) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        span_type=SpanType.TOOL,
        outputs=outputs,
        status=SimpleNamespace(status_code=SimpleNamespace(value=status)),
    )


def test_a_failed_tools_own_message_is_read_from_its_span_masked_and_once() -> None:
    """The reply says which tool failed; the reason is on the span, as a dict or as the JSON text UC storage returns."""
    denied = (
        "PERMISSION_DENIED: User 0c4a7f33-9196-4ebb-a85f-136d714943f4 does not have SELECT on table "
        "llmops_dev.someone.trials (asked by someone@example.com at https://dbc-1.cloud.databricks.com)"
    )
    spans = [
        SimpleNamespace(name="evidence_curator.chat", span_type=SpanType.AGENT, outputs={"error": "not a tool"}),
        _tool_span("search_papers", "OK", {"results": []}),
        _tool_span("query_trials", "ERROR", {"error": denied, "tool": "query_trials"}),
        _tool_span("query_trials", "ERROR", json.dumps({"error": denied})),
        _tool_span("query_trials", "ERROR", "the server closed the connection"),
    ]
    trace = SimpleNamespace(data=SimpleNamespace(spans=spans))
    assert release.tool_error_messages(trace) == [  # type: ignore[arg-type]
        "query_trials: PERMISSION_DENIED: User 0c4a7f33… does not have SELECT on table llmops_dev.someone.trials "
        "(asked by <user> at https://<workspace>)",
        "query_trials: the server closed the connection",
    ]
    assert release.tool_error_messages(None) == []


def test_the_trace_must_be_readable_and_describe_this_app_revision_and_tools() -> None:
    """A trace that never arrived names its three possible causes; one that did is held to the deployment and the case."""
    tags = {"deployment_name": "curator-acc", "git_sha": "abc1234", "finish_reason": "answer"}
    good = _trace(tags, ["search_papers"])
    assert release.trace_problems(good, "tr-1", "curator-acc", "abc1234", ["search_papers"]) == []  # type: ignore[arg-type]
    [missing] = release.trace_problems(None, "tr-1", "curator-acc", "abc1234", ["search_papers"])
    assert "tr-1 could not be read back" in missing and "MODIFY" in missing and "warehouse" in missing
    wrong = release.trace_problems(
        _trace({"deployment_name": "local", "git_sha": "old"}, []),  # type: ignore[arg-type]
        "tr-1",
        "curator-acc",
        "abc1234",
        ["search_papers"],
    )
    assert wrong == [
        "trace tag deployment_name is 'local', expected 'curator-acc'",
        "trace tag git_sha is 'old', expected 'abc1234'",
        "no TOOL span for ['search_papers']; tool spans in the trace: none",
    ]
    assert release.trace_problems(good, "tr-1", "curator-acc") == []  # type: ignore[arg-type]
