# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Call the deployed App as a client: what is running, a two-turn session, the traces read back, the App stopped; writes docs/agent_app_log.md."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Invoke the deployed App (lecture 5)
# MAGIC
# MAGIC The release job (`resources/deployment_notebooks/evaluate_deploy_app.py`) deploys the App and
# MAGIC checks it unattended. This notebook is the same look from the outside, by hand, and it writes
# MAGIC down what it sees.
# MAGIC
# MAGIC | Part | What it does | Homework evidence |
# MAGIC |---|---|---|
# MAGIC | A | Reads the App's compute state and names the three identities | who calls, who starts up, as whom the agent acts |
# MAGIC | B | Starts the compute, which resumes the last release (no new code); reads the deployment and its environment; waits for `GET /health` | start is not deploy; the App uses the intended Genie space and environment; a started App is not yet a serving one |
# MAGIC | C | Two requests in one session through the Responses API, with an OAuth token | HTTP status, the answer's content |
# MAGIC | D | Reads both traces back from Unity Catalog: spans, tags, the session | the request's trace and its tool execution |
# MAGIC | E | Stops the App | no compute left running |
# MAGIC
# MAGIC Run it from the repository root after a release has deployed the App:
# MAGIC `uv run python notebooks/agent_app_invoke.py` (signed in with OAuth; an App refuses a PAT).
# MAGIC `APPLY_GRANTS=true` first applies the grants of the release job, for the case where the App
# MAGIC was deployed with `databricks bundle run evidence_curator_app` instead of the job.

# COMMAND ----------

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from loguru import logger

from evidence_curator.app_permissions import (
    grant_app_secret_access,
    grant_genie_run,
    grant_genie_table_access,
    grant_runtime_trace_access,
    runtime_principal,
)
from evidence_curator.config import load_config, parameter
from evidence_curator.evaluation import load_cases
from evidence_curator.release import (
    AppReply,
    app_state,
    app_token,
    call_app,
    reply_problems,
    start_app,
    stop_app,
    tool_error_messages,
    trace_problems,
    wait_until_serving,
)
from evidence_curator.reporting import preserve_observations
from evidence_curator.tracing import configure_tracing, mask, sanitize_trace, span_rows, wait_for_trace

# Folders from the repo root (local run) or from notebooks/ (a job run).
ROOT = Path(".") if Path("docs").is_dir() else Path("..")
DOCS = ROOT / "docs"
EXAMPLES = DOCS / "trace_examples"
LOG = DOCS / "agent_app_log.md"
FOLLOW_UP = "And how many participants did that trial enroll?"

log: list[str] = []


class AppNotServing(RuntimeError):
    """The App was started but its process does not answer: a finding of this run, after which nothing can be asked."""


def md(*lines: str) -> None:
    """Append lines to the Markdown report."""
    log.extend(lines)


def cell(value: object, width: int = 200) -> str:
    """One table cell: single line, pipes escaped, bounded, identities masked."""
    text = json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str) else value
    text = mask(" ".join(text.split())).replace("|", "/")
    return text if len(text) <= width else text[: width - 1] + "…"


def short(principal: str | None) -> str:
    """Show a service principal by the start of its ID."""
    return f"`{(principal or '?')[:8]}…`"


env = parameter("env", "dev")
cfg = load_config("project_config.yml", env=env)
apply_grants = parameter("apply_grants", "false").lower() == "true"
stop_after = parameter("stop_after", "true").lower() == "true"
app_name = cfg.agent_app_name or ""
w = WorkspaceClient()
me = w.current_user.me().user_name
started_at = datetime.now(UTC)
md(
    "# Agent App log",
    "",
    f"Run of {started_at:%Y-%m-%d %H:%M} UTC by `notebooks/agent_app_invoke.py`, env `{env}`, as `{mask(me)}`. "
    f"App `{app_name}`; MLflow {mlflow.__version__}.",
    "",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## A. Who is who
# MAGIC
# MAGIC What is deployed is asked in section B, after the start: a stopped App reports no deployment at
# MAGIC all (`active_deployment` is empty until its compute runs), and the release job always leaves the
# MAGIC App stopped.

# COMMAND ----------

app = w.apps.get(name=app_name)
compute_before = app.compute_status.state.value
try:
    actor: str | None = runtime_principal(w, cfg)
except Exception as exc:  # noqa: BLE001 - reading the ID needs READ SECRET; the run goes on without it
    logger.warning(f"the acting service principal's ID could not be read: {type(exc).__name__}")
    actor = None
logger.info(f"{app_name}: compute {compute_before} before this run")
md(
    "## A. The App",
    "",
    "| | |",
    "| --- | --- |",
    f"| Compute before this run | `{compute_before}` |",
    f"| Caller of this run | `{mask(me)}`: calling the App needs `CAN USE` on it, starting and stopping it "
    "`CAN MANAGE`; whoever deployed the bundle has both |",
    f"| The App's own service principal | {short(app.service_principal_client_id)}: reads the two credential "
    "secrets at start-up, nothing else |",
    f"| The identity the agent acts as | {short(actor) if actor else 'not readable by this caller'}: the "
    f"`{env}` service principal, whose credentials those secrets hold |",
    "",
)
if apply_grants:
    if not actor or not app.service_principal_client_id:
        raise RuntimeError("cannot apply the grants: the App's or the acting service principal's ID is not known")
    # The space's ID is in the running deployment's environment; for a stopped App it has to be given or configured.
    running_env = {var.name: var.value for var in (getattr(app.active_deployment, "env_vars", None) or [])}
    space_id = running_env.get("GENIE_SPACE_ID") or parameter("genie_space_id", cfg.genie_space_id or "")
    granted = [
        *grant_app_secret_access(w, cfg, app.service_principal_client_id),
        *grant_runtime_trace_access(w, cfg, actor),
        *(
            (["CAN RUN on the Genie space"] if grant_genie_run(w, space_id, actor) else [])
            if space_id
            else ["CAN RUN on the Genie space NOT applied: its ID is unknown while the App is stopped (GENIE_SPACE_ID)"]
        ),
        *grant_genie_table_access(w, cfg, actor),
    ]
    logger.info(f"applied {len(granted)} grants")
    md(f"Grants applied by this run ({len(granted)}): {cell('; '.join(granted), 900)}.", "")
else:
    md("No grant was changed by this run: the release job applied them before it deployed.", "")

# COMMAND ----------

# MAGIC %md
# MAGIC ## B–E. Start, call, read the traces, stop

# COMMAND ----------

case = next(c for c in load_cases(ROOT / "eval" / "cases.yml") if c.get("release_check") and c["id"] == "D2")
session_id = f"app-{uuid4().hex[:8]}"
problems: list[str] = []
replies: list[tuple[str, AppReply]] = []
try:
    app = start_app(w, app_name)
    token = app_token(w, app)
    # The start returns when the compute is up, which is before the resumed deployment exists: `/health` is
    # what says the last release has come up, and only then does the App report a deployment to read.
    serving = wait_until_serving(app.url, token)
    logger.info(f"GET /health: healthy {serving.healthy} after {serving.seconds:.0f} s, {serving.attempts} attempts")
    app = w.apps.get(name=app_name)
    state = app.app_status.state.value if app.app_status and app.app_status.state else "?"
    active = app.active_deployment
    deployed_env = {var.name: var.value for var in (getattr(active, "env_vars", None) or [])}
    deployed_sha = deployed_env.get("GIT_SHA")
    logger.info(f"started: compute {app.compute_status.state.value}, application {state}, deployment {deployed_env}")
    md(
        "## B. Start",
        "",
        f"The compute was `{compute_before}`. `start_and_wait` brought it to `{app.compute_status.state.value}`; "
        + (
            f"the platform resumed the last release as deployment `{active.deployment_id}` (created "
            f"{active.create_time}, state `{active.status.state.value if active.status and active.status.state else '?'}`)"
            if active is not None
            else "**no deployment is reported**"
        )
        + f"; application `{state}`. No source was uploaded or activated by this run.",
        "",
        "| | |",
        "| --- | --- |",
        f"| Deployed with | command `{' '.join(getattr(active, 'command', None) or [])}`; environment "
        f"`{cell(deployed_env, 300)}` |",
        f"| Source revision (`GIT_SHA`) | `{deployed_sha or 'not reported; see the git_sha tag of the trace in D'}` |",
        "",
        "Those states say the command was started; whether the process listens is a separate question, asked of "
        "`GET /health`: "
        + (
            f"it answered 200 after {serving.seconds:.0f} s ({serving.attempts} attempts)."
            if serving.healthy
            else f"**it did not answer 200** within {serving.seconds:.0f} s (last: "
            f"{serving.last_status or serving.last_error or 'no response'}). The platform reports "
            f"`{cell(app_state(w, app_name), 500)}`."
        ),
        "",
    )
    if not serving.healthy:
        raise AppNotServing(
            serving.problem()
            if active is not None
            else f"{app_name} has no deployment after its compute started and never answered /health: nothing was "
            f"ever released to it. Run `databricks bundle run evaluate_deploy_app -t {env}` first"
        )
    for turn, question in enumerate((case["question"], FOLLOW_UP), start=1):
        reply = call_app(app.url, app_name, token, question, session_id=session_id, request_id=f"{session_id}-{turn}")
        replies.append((question, reply))
        logger.info(f"turn {turn}: HTTP {reply.status} {reply.custom_outputs}\n{reply.text or reply.body}")
    problems += [f"turn 1: {p}" for p in reply_problems(replies[0][1], case["expectations"])]
    if replies[1][1].status != 200:
        problems.append(f"turn 2: HTTP {replies[1][1].status}")
    md(
        "## C. Two requests in one session",
        "",
        f"`POST <app url>/responses` with the OpenAI client and an OAuth token for the caller; session `{session_id}` in "
        "`custom_inputs.session_id`, a request ID per turn. Turn 1 is evaluation case D2; its reply is held to that "
        "case's `completed`, `routed_as_expected` and `required_content` checks.",
        "",
        "| Turn | Question | HTTP | Finish | Tools | Tool errors | Citations | Answer |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- |",
    )
    for turn, (question, reply) in enumerate(replies, start=1):
        out = reply.custom_outputs
        md(
            f"| {turn} | {cell(question, 120)} | {reply.status} | {out.get('finish_reason', '')} | "
            f"{', '.join(out.get('tools') or []) or 'none'} | {', '.join(out.get('tool_errors') or []) or 'none'} | "
            f"{', '.join(out.get('citations') or []) or 'none'} | {cell(reply.text or reply.body, 700)} |"
        )
    md("")

    mlflow.set_tracking_uri("databricks")
    experiment = configure_tracing(cfg)
    first, second = (wait_for_trace(reply.trace_id) if reply.status == 200 else None for _, reply in replies)
    turn1 = replies[0][1]
    problems += [
        f"turn {turn}, {said}" for turn, trace in ((1, first), (2, second)) for said in tool_error_messages(trace)
    ]
    problems += [
        f"trace of turn 1: {p}"
        for p in trace_problems(
            first, turn1.trace_id, app_name, deployed_sha, case["expectations"].get("tools_required")
        )
    ]
    md(
        "## D. The traces",
        "",
        f"Read back from experiment `{experiment.name}` (Unity Catalog trace storage in `{cfg.full_schema_name}`). "
        "The trace was written by the App as the acting service principal and is read here as the caller.",
        "",
    )
    if first is not None:
        shareable = sanitize_trace(first)
        EXAMPLES.mkdir(parents=True, exist_ok=True)
        (EXAMPLES / "app_request.json").write_text(json.dumps(shareable, indent=2, ensure_ascii=False) + "\n")
        md(
            f"Turn 1, trace `{shareable['trace_id']}`: state `{shareable['state']}`, {shareable['duration_ms']} ms, "
            f"session `{shareable['session']}`, client_request_id `{shareable['client_request_id']}`, tags "
            f"`{cell(shareable['tags'], 300)}`. The server's `metadata.trace_id` "
            f"{'matches' if turn1.server_trace_id == turn1.custom_outputs.get('trace_id') else 'differs from'} "
            "the agent's. Sanitized copy: [trace_examples/app_request.json](trace_examples/app_request.json).",
            "",
            "| Span | Type | Status | ms | Inputs → outputs (bounded) |",
            "| --- | --- | --- | ---: | --- |",
            *[
                f"| {name} | {kind} | {status} | {ms} | {cell(summary, 260)} |"
                for name, kind, status, ms, summary in span_rows(shareable, 260)
            ],
            "",
        )
    if second is not None:
        follow_up = sanitize_trace(second)
        loaded = [s for s in follow_up["spans"] if s["name"] == "memory_load"]
        outputs = loaded[0]["outputs"] if loaded else None
        carried = isinstance(outputs, dict) and bool(outputs.get("messages"))
        md(
            f"Turn 2, trace `{follow_up['trace_id']}`, session `{follow_up['session']}`: `memory_load` returned "
            f"{cell(outputs) if loaded else 'no span'}. The second request carried only its own question; "
            + (
                "the first turn reached the model from session memory, written and read by the App in Lakebase."
                if carried
                else "**no earlier message was loaded**, so the model answered it without the first turn."
            ),
            "",
        )
        if follow_up["session"] != session_id:
            problems.append(f"trace of turn 2 is in session {follow_up['session']!r}, expected {session_id!r}")
        if not carried:
            problems.append("turn 2 loaded no history: session memory did not carry the first turn through the App")
except AppNotServing as finding:
    problems.append(str(finding))  # recorded, the App is stopped below and the log is still written
finally:
    if stop_after:
        stopped = stop_app(w, app_name)
        final = w.apps.get(name=app_name).compute_status.state.value
        logger.info(f"stopped: {stopped}; compute {final}")
        md("## E. Stop", "", f"`stop_and_wait`: compute `{final}`. The App and its deployment are kept.", "")
    else:
        md("## E. Stop", "", f"**`{app_name}` was left running** (`STOP_AFTER=false`).", "")

md(
    "## Check",
    "",
    *([f"- {cell(problem, 600)}" for problem in problems] or ["Service, answer and trace: no problem found."]),
    "",
)
observations = preserve_observations(
    LOG,
    "_Filled in after the run: whether the answer is right, not only present; what the trace shows that the reply "
    "does not; which identity each step ran as; what differs between this run and the release job's._",
)
md("## Observations", "", observations, "")
LOG.write_text("\n".join(log) + "\n")
logger.info(f"\nwrote {LOG}")
if problems:
    raise RuntimeError("The App did not pass its check: " + "; ".join(problems))
