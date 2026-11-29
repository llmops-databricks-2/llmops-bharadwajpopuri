"""Releasing the App: activate a source revision, call it as a client would, check what came back, stop it.

Creating the App, starting its compute and activating source code are three different things
(lecture 5). `databricks bundle deploy` does the first and uploads the files; it starts nothing, so
a deployed bundle costs nothing and proves nothing about the code. `deploy_source` does the other
two with the Apps SDK, the way `databricks bundle run <app>` does from a terminal, because a job
notebook cannot run the CLI: start stopped compute, wait for whatever deployment that resumes, then
activate the given source path with the command and environment of `resources/agent_app.yml`.

The check afterwards looks at four outcomes separately, because each can fail alone:

0. **Process**: the App's process answers `GET /health` (`wait_until_serving`). A finished
   deployment and the status RUNNING mean that the platform started the command, not that anything
   listens on the App's port: the first release in dev was RUNNING and answered 502 to everything.
1. **Service**: the App answers the request with HTTP 200 (`call_app`).
2. **Answer**: the reply is an answer to the question, not a limit notice or a tool failure in
   polite words. `reply_problems` holds the reply to the reviewed case the question came from,
   with the same code checks the evaluation uses, and reports any tool that returned an error:
   that is how a missing grant on Genie or Lakebase shows up, since the agent survives tool
   errors by design.
3. **Trace**: the request's trace can be read back from the environment's trace store and is
   tagged with this App and this source revision (`trace_problems`). An App can answer correctly
   and still lose every trace when the acting identity may not write the tables.

Nothing here prints or logs a token.
"""

import contextlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import openai
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.apps import App, AppDeployment, ApplicationState, ComputeState, EnvVar
from mlflow.entities import SpanType, Trace

from evidence_curator.evaluation import completed, required_content, routed_as_expected
from evidence_curator.tracing import mask, preview

APP_COMMAND = ["uv", "run", "start-server"]  # the [project.scripts] entry point; uv installs from uv.lock first
ENV_VARIABLE = "EVIDENCE_CURATOR_ENV"
TOKEN_EXCHANGE = "urn:ietf:params:oauth:grant-type:token-exchange"
RETURN_TRACE_HEADER = "x-mlflow-return-trace-id"  # MLflow's AgentServer then adds metadata.trace_id to the reply
_UUID = re.compile(r"\b([0-9a-f]{8})-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
HEALTH_PATH = "/health"  # MLflow's AgentServer answers {"status": "healthy"} here as soon as it listens


def app_environment(env: str, genie_space_id: str, git_sha: str) -> dict[str, str]:
    """Return the environment variables of the App process; `config.env` in resources/agent_app.yml lists the same names.

    Two places state them because two tools deploy: the bundle (a terminal, `bundle run`) and the
    SDK (a notebook, the release job). tests/test_bundle.py fails when they drift apart.
    """
    return {ENV_VARIABLE: env, "GENIE_SPACE_ID": genie_space_id, "GIT_SHA": git_sha}


# ---------------------------------------------------------------------- lifecycle


def _stopped(app: App) -> bool:
    state = app.compute_status.state if app.compute_status else None
    return state in (ComputeState.STOPPED, ComputeState.ERROR, None)


def start_app(workspace: WorkspaceClient, app_name: str) -> App:
    """Start the App's compute if it is stopped and wait for what that resumes; no new code is selected.

    Starting resumes the last deployment. If that deployment fails to come up, the failure is
    returned to the caller of `deploy_source` as a reason to deploy, not as a reason to stop: a
    broken previous release must not block the release that fixes it.
    """
    app = workspace.apps.get(name=app_name)
    if _stopped(app):
        workspace.apps.start_and_wait(name=app_name)
        app = workspace.apps.get(name=app_name)
    if app.pending_deployment and app.pending_deployment.deployment_id:
        # A resumed deployment that fails is not an error here: a new one may still be submitted.
        with contextlib.suppress(Exception):
            workspace.apps.wait_get_deployment_app_succeeded(
                app_name=app_name, deployment_id=app.pending_deployment.deployment_id
            )
        app = workspace.apps.get(name=app_name)
    return app


def deploy_source(
    workspace: WorkspaceClient, app_name: str, source_code_path: str, environment: dict[str, str]
) -> AppDeployment:
    """Activate the source at `source_code_path` on the App and wait until the platform reports it running.

    Raises when the deployment fails or the App is not RUNNING afterwards. RUNNING is the platform's
    word for "the command was started"; whether the process answers is `wait_until_serving`'s question.

    The path is given explicitly on every deployment: a new App has no previous source path to
    fall back on, and an explicit path is also what makes a rollback (deploy the folder of an
    earlier revision) the same operation as a release.
    """
    if not source_code_path:
        raise ValueError("source_code_path is required: the workspace folder the bundle uploaded the files to")
    start_app(workspace, app_name)
    deployment = workspace.apps.deploy_and_wait(
        app_name=app_name,
        app_deployment=AppDeployment(
            source_code_path=source_code_path,
            command=APP_COMMAND,
            env_vars=[EnvVar(name=name, value=value) for name, value in environment.items()],
        ),
    )
    app = workspace.apps.get(name=app_name)
    state = app.app_status.state if app.app_status else None
    if state != ApplicationState.RUNNING:
        message = app.app_status.message if app.app_status else ""
        raise RuntimeError(
            f"{app_name} is {getattr(state, 'value', state)} after deployment {deployment.deployment_id}: {message} "
            "(start-up errors are in the App's Logs tab: imports, missing dependencies, the secret read)"
        )
    return deployment


def stop_app(workspace: WorkspaceClient, app_name: str) -> bool:
    """Stop the App's compute and wait; the App and its deployment are kept. Returns False if it was already stopped."""
    app = workspace.apps.get(name=app_name)
    if app.compute_status and app.compute_status.state == ComputeState.STOPPED:
        return False
    workspace.apps.stop_and_wait(name=app_name)
    return True


def app_state(workspace: WorkspaceClient, app_name: str) -> dict[str, str]:
    """Return what the platform says about the App now: each state with its message, identities and hosts masked.

    Read before the App is stopped when it did not serve: "RUNNING" next to a 502 and "CRASHED" with
    a message are different findings, and after the stop both read STOPPED.
    """
    app = workspace.apps.get(name=app_name)

    def described(status: object) -> str:
        if status is None:
            return "unknown"
        state = getattr(status, "state", None)
        message = " ".join((getattr(status, "message", None) or "").split())
        name = str(getattr(state, "value", state))
        return f"{name}: {preview(mask(message), 300)}" if message else name

    states = {"compute": described(app.compute_status), "application": described(app.app_status)}
    for label, deployment in (
        ("active_deployment", app.active_deployment),
        ("pending_deployment", app.pending_deployment),
    ):
        if deployment is not None:
            states[label] = described(deployment.status)
    return states


# ---------------------------------------------------------------------- calling the App


def app_token(workspace: WorkspaceClient, app: App) -> str:
    """Return a bearer token the App accepts for the current identity. Apps take OAuth only, never a PAT.

    From a laptop or a CI runner the SDK already holds an OAuth token (`databricks auth login`, a
    service principal) and it is used as it is. Inside a Databricks notebook or job the SDK holds
    the runtime's own credential, which the App refuses; it is exchanged for an OAuth token scoped
    to this App, as the course's notebook 5.1 does (verified there on serverless environment 5; a
    freshly created PAT is rejected by the same exchange).
    """
    header = workspace.config.authenticate().get("Authorization", "")
    token = header.removeprefix("Bearer ").strip()
    if not token:
        raise RuntimeError("the workspace client returned no bearer token for the current identity")
    if "DATABRICKS_RUNTIME_VERSION" not in os.environ:
        return token
    response = httpx.post(
        f"{workspace.config.host.rstrip('/')}/oidc/v1/token",
        data={
            "grant_type": TOKEN_EXCHANGE,
            "subject_token": token,
            "subject_token_type": "urn:databricks:params:oauth:token-type:personal-access-token",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "scope": "all-apis",
            "audience": app.oauth2_app_client_id,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["access_token"]


@dataclass
class Serving:
    """Whether the App's process answered its health endpoint, and what was seen while waiting."""

    healthy: bool
    seconds: float
    attempts: int
    last_status: int | None = None  # the last HTTP status; None when no response arrived at all
    last_error: str = ""  # the type of the last connection error, when there was one

    def problem(self) -> str | None:
        """Say what is wrong in the terms of the release report; None when the App serves."""
        if self.healthy:
            return None
        waited = f"{self.seconds:.0f} s ({self.attempts} attempts)"
        if self.last_status is not None and (self.last_status in (401, 403) or 300 <= self.last_status < 400):
            return (
                f"GET {HEALTH_PATH} was refused with HTTP {self.last_status} for {waited}: that is the caller's OAuth "
                "token or its CAN USE on the App, not the App's process"
            )
        seen = f"HTTP {self.last_status}" if self.last_status is not None else (self.last_error or "no response")
        return (
            f"the App was reported as started, but GET {HEALTH_PATH} did not answer 200 within {waited}, last: "
            f"{seen}. The agent's process is not listening on the App's port: it is still starting, or it ended "
            "during start-up (dependencies, imports, the secret read, the experiment). The reason is in the App's "
            "own log, which exists only while the App runs: `databricks apps logs <app>`, or Compute > Apps > Logs"
        )


def wait_until_serving(
    app_url: str,
    token: str,
    timeout_s: float = 240.0,
    poll_s: float = 5.0,
    http_client: httpx.Client | None = None,
) -> Serving:
    """Poll the App's health endpoint until it answers 200; give up after `timeout_s`.

    A finished deployment and the status RUNNING mean that the platform started the command. Until
    uvicorn has bound the port, and for good when the process ended while importing the agent, the
    Apps proxy answers 502 on every route. So the check first waits for the one route that needs
    nothing but a live process, and only then asks questions that cost a model call. Any status
    other than 200 and any connection error count as not serving yet; the last one seen is kept.
    """
    client = http_client or httpx.Client(timeout=15.0)
    started = time.monotonic()
    attempts = 0
    try:
        while True:
            attempts += 1
            status: int | None = None
            error = ""
            try:
                status = client.get(
                    f"{app_url.rstrip('/')}{HEALTH_PATH}", headers={"Authorization": f"Bearer {token}"}
                ).status_code
            except httpx.HTTPError as exc:
                error = type(exc).__name__
            elapsed = time.monotonic() - started
            if status == 200:
                return Serving(healthy=True, seconds=elapsed, attempts=attempts, last_status=status)
            if elapsed + poll_s > timeout_s:
                return Serving(False, seconds=elapsed, attempts=attempts, last_status=status, last_error=error)
            time.sleep(poll_s)
    finally:
        if http_client is None:
            client.close()


@dataclass
class AppReply:
    """What one call to the App returned, in the terms the checks need."""

    status: int
    text: str = ""
    custom_outputs: dict[str, Any] = field(default_factory=dict)
    server_trace_id: str | None = None  # from the AgentServer's metadata; equals custom_outputs["trace_id"]
    body: str = ""  # the response body when the call failed

    @property
    def trace_id(self) -> str | None:
        """The trace of this request: reported by the agent, else by the server."""
        return self.custom_outputs.get("trace_id") or self.server_trace_id


def call_app(
    app_url: str,
    app_name: str,
    token: str,
    question: str,
    session_id: str | None = None,
    request_id: str | None = None,
    timeout: float = 300.0,
    http_client: httpx.Client | None = None,
) -> AppReply:
    """Send one question to the App's Responses endpoint with the OpenAI client, as any consumer would.

    An HTTP error status is returned as a reply with that status and the body, not raised: 401 or
    403 (the token or `CAN USE`), 500 (the handler's error message) and 502 (the process is not
    up) are findings the release check reports. Connection failures and timeouts still raise.
    """
    custom_inputs = {key: value for key, value in (("session_id", session_id), ("request_id", request_id)) if value}
    client = openai.OpenAI(api_key=token, base_url=app_url, timeout=timeout, max_retries=0, http_client=http_client)
    try:
        raw = client.responses.with_raw_response.create(
            model=f"apps/{app_name}",
            input=[{"role": "user", "content": question}],
            extra_body={"custom_inputs": custom_inputs} if custom_inputs else None,
            extra_headers={RETURN_TRACE_HEADER: "true"},
        )
    except openai.APIStatusError as exc:
        return AppReply(status=exc.status_code, body=exc.response.text)
    try:
        body = json.loads(raw.text)
    except json.JSONDecodeError:
        return AppReply(status=raw.status_code, body=raw.text)
    return AppReply(
        status=raw.status_code,
        text=(raw.parse().output_text or "").strip(),
        custom_outputs=body.get("custom_outputs") or {},
        server_trace_id=(body.get("metadata") or {}).get("trace_id"),
    )


# ---------------------------------------------------------------------- checking what came back


def reply_problems(reply: AppReply, expectations: dict[str, Any]) -> list[str]:
    """Hold the App's reply to a reviewed case; returns what is wrong with it, empty when nothing is.

    The service must return 200; the answer must pass the case's `completed`, `routed_as_expected`
    and `required_content` checks (the evaluation's own scorers, on the reply instead of a local
    turn); no tool may have returned an error; and the reply must name its trace.
    """
    if reply.status != 200:
        return [f"HTTP {reply.status}: {preview(reply.body, 400) or 'no body'}"]
    outputs = {
        "answer": reply.text,
        "finish_reason": reply.custom_outputs.get("finish_reason"),
        "tools": reply.custom_outputs.get("tools") or [],
    }
    problems = []
    for check in (completed, routed_as_expected, required_content):
        feedback = check(outputs=outputs, expectations=expectations)
        if feedback.value is not True:
            problems.append(f"{check.name}: {feedback.rationale}")
    if reply.custom_outputs.get("tool_errors"):
        problems.append(
            f"tools returned an error: {reply.custom_outputs['tool_errors']} (the acting identity's access to "
            "Genie, Lakebase or the gateway; the tool span in the trace has the message)"
        )
    if not reply.trace_id:
        problems.append("the reply names no trace: tracing is disabled in the App")
    return problems


def tool_error_messages(trace: Trace | None, limit: int = 400) -> list[str]:
    """Return what each failed tool call said, read from the trace's TOOL spans; one line per distinct message.

    The reply names the tools that returned an error and nothing more, by design: the message can
    hold table and principal names and belongs in the trace. The release check reads the trace
    anyway, and "query_trials failed" without the reason costs a second run to diagnose. Messages
    are masked (identities, hosts, credentials), IDs are cut to their first eight characters, and
    each is bounded.
    """
    messages: list[str] = []
    for span in trace.data.spans if trace is not None else []:
        code = getattr(getattr(span, "status", None), "status_code", None)
        if span.span_type != SpanType.TOOL or str(getattr(code, "value", code)).upper() != "ERROR":
            continue
        outputs = span.outputs
        if isinstance(outputs, str):
            try:
                outputs = json.loads(outputs)
            except json.JSONDecodeError:
                outputs = {"error": outputs}
        error = outputs.get("error") if isinstance(outputs, dict) else outputs
        text = _UUID.sub(r"\1…", mask(" ".join(str(error or "no message on the span").split())))
        line = f"{span.name}: {preview(text, limit)}"
        if line not in messages:
            messages.append(line)
    return messages


def trace_problems(
    trace: Trace | None,
    trace_id: str | None,
    deployment_name: str,
    git_sha: str | None = None,
    tools_required: list[str] | None = None,
) -> list[str]:
    """Check that the request's trace reached the store and describes this deployment; empty when it does."""
    if trace is None:
        return [
            f"trace {trace_id} could not be read back: the acting service principal lacks SELECT and MODIFY on "
            "the trace tables, or the reader lacks SELECT on them or CAN USE on the warehouse, or ingestion is late"
        ]
    problems = []
    tags = trace.info.tags or {}
    if tags.get("deployment_name") != deployment_name:
        problems.append(f"trace tag deployment_name is {tags.get('deployment_name')!r}, expected {deployment_name!r}")
    if git_sha and tags.get("git_sha") != git_sha:
        problems.append(f"trace tag git_sha is {tags.get('git_sha')!r}, expected {git_sha!r}")
    executed = [span.name for span in trace.data.spans if span.span_type == SpanType.TOOL]
    missing = [name for name in tools_required or [] if name not in executed]
    if missing:
        problems.append(f"no TOOL span for {missing}; tool spans in the trace: {executed or 'none'}")
    return problems
