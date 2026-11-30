# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Monitor the deployed App: send requests, score the stored traces, build the live view, read the App's telemetry; writes docs/agent_monitoring_log.md."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Monitor the deployed App (lecture 6)
# MAGIC
# MAGIC Lecture 5 ended with an App that answers and is checked once, by the release. This notebook is
# MAGIC what happens afterwards: requests nobody wrote a case for, scored where they are stored, and
# MAGIC three sources read next to each other.
# MAGIC
# MAGIC | Part | What it does | Homework evidence |
# MAGIC |---|---|---|
# MAGIC | A | Starts the App, sends `REQUEST_COUNT` research questions, each in its own session; reads one trace back; waits one export interval and stops the App | App traces generated and one inspected |
# MAGIC | B | Selects this App's traces that have no `completed` feedback yet; the judge scores a hash-based sample, the two code checks score all; reads the feedback back from an original trace | production traces evaluated, feedback on the original traces |
# MAGIC | C | Creates the live view over the span and annotation tables and summarises it: volume, latency, errors, each check with its count | the view the dashboard reads |
# MAGIC | D | Reads the App's own telemetry (request histogram, log lines) and puts three counts of the same requests side by side | App logs and metrics explored; what each source can miss |
# MAGIC
# MAGIC Run it from the repository root after a release has deployed the App with this code:
# MAGIC `uv run python notebooks/agent_monitoring.py` (signed in with OAuth; an App refuses a PAT).
# MAGIC
# MAGIC | Parameter | Default | Meaning |
# MAGIC |---|---|---|
# MAGIC | `REQUEST_COUNT` | 10 | questions sent in part A; 0 sends none and never starts the App (B to D then read what is stored) |
# MAGIC | `LLM_SAMPLE_PERCENT` | 10 | share of each new batch the judge scores; with a dozen traces 10% is often none, so a first run may want 50 |
# MAGIC | `TELEMETRY_HOURS` | 24 | how far back part D reads when this run sent no requests |
# MAGIC | `STOP_AFTER` | true | stop the App when part A is done |
# MAGIC
# MAGIC It costs what it says: model calls for every question and for every judged trace, App compute
# MAGIC while part A runs, and warehouse time for the statements.

# COMMAND ----------

import json
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from loguru import logger

from evidence_curator.config import load_config, parameter
from evidence_curator.evaluation import passed
from evidence_curator.monitoring import (
    APP_LOGS_TABLE,
    APP_METRICS_TABLE,
    LIVE_CHECKS,
    LIVE_CODE_SCORERS,
    LIVE_JUDGE_NAME,
    MARKER_CHECK,
    TRAFFIC_QUESTIONS,
    VIEW_NAME,
    SqlFailed,
    app_log_sql,
    evidence_support_scorer,
    feedback_rows,
    feedback_sql,
    http_metrics_sql,
    is_missing_table,
    monitoring_view_sql,
    pause,
    plain_trace_id,
    run_sql,
    scrub_log_line,
    select_candidates,
    table,
    traces_since_sql,
    view_summary_sql,
)
from evidence_curator.release import AppReply, app_token, call_app, start_app, stop_app, wait_until_serving
from evidence_curator.reporting import preserve_observations
from evidence_curator.tracing import configure_tracing, mask, sanitize_trace, span_rows, wait_for_trace

# Folders from the repo root (local run) or from notebooks/ (a job run).
ROOT = Path(".") if Path("docs").is_dir() else Path("..")
LOG = ROOT / "docs" / "agent_monitoring_log.md"
EXPORT_WAIT_S = 45  # the App exports its request histogram every 30 s; stopping earlier could lose the last interval
INGEST_WAIT_S = 120  # how long part B waits for this run's traces and tags to become selectable

log: list[str] = []
problems: list[str] = []  # what stops this run from being evidence: the service, the traces, the evaluation
notes: list[str] = []  # findings that are themselves the result: a table that does not exist, an empty sample


def md(*lines: str) -> None:
    """Append lines to the Markdown report."""
    log.extend(lines)


def cell(value: object, width: int = 200) -> str:
    """One table cell: single line, pipes escaped, bounded, identities masked."""
    text = json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str) else value
    text = mask(" ".join(text.split())).replace("|", "/")
    return text if len(text) <= width else text[: width - 1] + "…"


def rows_table(rows: list[dict[str, Any]], columns: list[str], width: int = 60) -> list[str]:
    """Render statement rows as a Markdown table with the given columns."""
    head = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    return head + [
        "| " + " | ".join(cell("" if row.get(c) is None else row.get(c), width) for c in columns) + " |" for row in rows
    ]


def number(value: object) -> int:
    """Read a count the warehouse returned as text."""
    return int(float(value)) if value not in (None, "") else 0


env = parameter("env", "dev")
cfg = load_config("project_config.yml", env=env)
request_count = int(parameter("request_count", "10"))
llm_sample_percent = float(parameter("llm_sample_percent", "10"))
telemetry_hours = float(parameter("telemetry_hours", "24"))
stop_after = parameter("stop_after", "true").lower() == "true"
judge_model = parameter("judge_model", f"databricks:/{cfg.llm_endpoint}")
app_name = cfg.agent_app_name or ""
if not 0 <= request_count <= len(TRAFFIC_QUESTIONS):
    raise ValueError(f"REQUEST_COUNT must be between 0 and {len(TRAFFIC_QUESTIONS)}")
w = WorkspaceClient()
me = w.current_user.me().user_name
started_at = datetime.now(UTC)
md(
    "# Agent monitoring log",
    "",
    f"Run of {started_at:%Y-%m-%d %H:%M} UTC by `notebooks/agent_monitoring.py`, env `{env}`, as `{mask(me)}`. "
    f"App `{app_name}`; MLflow {mlflow.__version__}; {request_count} requests, judge sample {llm_sample_percent:g}%.",
    "",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## A. Requests to the App
# MAGIC
# MAGIC Each question goes to `POST /responses` in a session of its own, with a request ID, exactly as
# MAGIC a consumer would send it. Nothing here checks an answer against a case: these are requests
# MAGIC without expectations, which is the point. The App is stopped at the end of this part, after
# MAGIC one export interval, because parts B to D read tables and need no running App.

# COMMAND ----------

sent: list[tuple[str, str, AppReply, float]] = []  # kind, question, reply, seconds as the caller saw them
health = "was not asked"
if request_count:
    try:
        app = start_app(w, app_name)
        token = app_token(w, app)
        serving = wait_until_serving(app.url, token)
        logger.info(f"GET /health: healthy {serving.healthy} after {serving.seconds:.0f} s")
        health = f"answered 200 after {serving.seconds:.0f} s" if serving.healthy else "**did not answer 200**"
        if not serving.healthy:
            problems.append(str(serving.problem()))
        for index, (kind, question) in enumerate(TRAFFIC_QUESTIONS[:request_count] if serving.healthy else [], 1):
            session_id = f"monitor-{uuid4().hex[:8]}"
            t0 = time.perf_counter()
            try:
                reply = call_app(
                    app.url, app_name, token, question, session_id=session_id, request_id=f"{session_id}-1"
                )
            except Exception as exc:  # noqa: BLE001 - a timeout or a dropped connection is a finding; the run goes on
                reply = AppReply(status=0, body=f"{type(exc).__name__}: no response")
            seconds = time.perf_counter() - t0
            sent.append((kind, question, reply, seconds))
            logger.info(f"[{index}/{request_count}] HTTP {reply.status} in {seconds:.1f} s: {question}")
            if reply.status != 200:
                problems.append(f"request {index} ({kind}): HTTP {reply.status or 'none'} {cell(reply.body, 160)}")
        if sent:
            logger.info(f"waiting {EXPORT_WAIT_S} s so the App exports its last interval of request metrics")
            pause(EXPORT_WAIT_S)
    finally:
        if stop_after:
            stop_app(w, app_name)
            logger.info(f"stopped {app_name}")
else:
    logger.info("REQUEST_COUNT=0: no request is sent and the App is not started")

md("## A. Requests to the App", "")
if not request_count:
    md(
        "No request was sent by this run (`REQUEST_COUNT=0`) and the App was not started; parts B to D read what is stored.",
        "",
    )
else:
    md(
        "`POST <app url>/responses` with the OpenAI client and an OAuth token for the caller; one session and one "
        f"request ID per question. `GET /health` {health}. Seconds are what the caller waited; HTTP 0 means no "
        "response arrived.",
        "",
        "| # | Kind | Question | HTTP | Finish | Tools | Tool errors | Citations | s |",
        "| ---: | --- | --- | ---: | --- | --- | --- | ---: | ---: |",
    )
    for index, (kind, question, reply, seconds) in enumerate(sent, 1):
        out = reply.custom_outputs
        md(
            f"| {index} | {kind} | {cell(question, 110)} | {reply.status} | {out.get('finish_reason', '')} | "
            f"{', '.join(out.get('tools') or []) or 'none'} | {', '.join(out.get('tool_errors') or []) or 'none'} | "
            f"{len(out.get('citations') or [])} | {seconds:.1f} |"
        )
    md(
        "",
        f"The App was {'stopped' if stop_after else '**left running** (`STOP_AFTER=false`)'} "
        f"{EXPORT_WAIT_S} s after the last request, one export interval of its request metrics.",
        "",
    )

mlflow.set_tracking_uri("databricks")
experiment = configure_tracing(cfg)
inspected = next((reply for _, _, reply, _ in sent if reply.status == 200 and reply.trace_id), None)
if inspected is not None:
    trace = wait_for_trace(inspected.trace_id)
    if trace is None:
        problems.append(f"trace {plain_trace_id(inspected.trace_id)[:12]}… of the first request could not be read back")
    else:
        shareable = sanitize_trace(trace)
        md(
            f"One request inspected, read back from experiment `{experiment.name}` (Experiments > Traces in the "
            f"workspace; filter `tags.deployment_name = '{app_name}'`). Trace `{plain_trace_id(shareable['trace_id'])}`: "
            f"state `{shareable['state']}`, {shareable['duration_ms']} ms, session `{shareable['session']}`, tags "
            f"`{cell(shareable['tags'], 300)}`.",
            "",
            "| Span | Type | Status | ms | Inputs → outputs (bounded) |",
            "| --- | --- | --- | ---: | --- |",
            *[
                f"| {name} | {kind} | {status} | {ms} | {cell(summary, 220)} |"
                for name, kind, status, ms, summary in span_rows(shareable, 220)
            ],
            "",
        )

# COMMAND ----------

# MAGIC %md
# MAGIC ## B. Evaluate the stored traces
# MAGIC
# MAGIC The selection is SQL over the trace tables (`monitoring.candidates_sql`): this App's traces
# MAGIC whose root span ended OK and that carry no valid `completed` feedback. The judge's sample is
# MAGIC evaluated first and the code checks last, so a batch whose judge run failed is not marked as
# MAGIC evaluated and is selected again next time. `mlflow.genai.evaluate` is given the stored traces
# MAGIC as data and no `predict_fn`: the agent is not run again, and the feedback is written to the
# MAGIC traces the App produced.

# COMMAND ----------

os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "2")  # the gateway rate-limits
# evaluate() would otherwise switch on auto tracing of the OpenAI client: the judge's calls as traces of their own.
mlflow.openai.autolog(disable=True)

mine = {plain_trace_id(reply.trace_id) for _, _, reply, _ in sent if reply.status == 200 and reply.trace_id}
deadline = time.monotonic() + INGEST_WAIT_S
while True:
    candidates = select_candidates(w, cfg, app_name, llm_sample_percent)
    missing = mine - {candidate.trace_id for candidate in candidates}
    if not missing or time.monotonic() >= deadline:
        break
    logger.info(f"{len(missing)} of this run's traces are not selectable yet; waiting for ingestion")
    pause(10)
if missing:
    problems.append(
        f"{len(missing)} of this run's {len(mine)} traces were not selectable after {INGEST_WAIT_S} s: spans or the "
        "deployment_name tag had not reached the tables"
    )

loaded = [(candidate, mlflow.get_trace(candidate.trace_id)) for candidate in candidates]
unreadable = [candidate.trace_id for candidate, stored in loaded if stored is None]
if unreadable:
    problems.append(f"{len(unreadable)} selected traces could not be loaded: {[t[:12] for t in unreadable]}")
traces = [stored for _, stored in loaded if stored is not None]
sampled = [stored for candidate, stored in loaded if stored is not None and candidate.llm_sample]
logger.info(f"{len(traces)} traces to evaluate, {len(sampled)} of them in the judge's sample")

verdicts: dict[str, dict[str, tuple[object, str]]] = {}  # trace id → check → (value, rationale)
if traces:
    with mlflow.start_run(run_name=f"monitoring-{env}-{started_at:%Y%m%d-%H%M}", tags={"stage": "production"}):
        mlflow.log_params({"app": app_name, "traces": len(traces), "judge_sample_percent": llm_sample_percent})
        for scorers, batch in (([evidence_support_scorer(judge_model)], sampled), (LIVE_CODE_SCORERS, traces)):
            if not batch:
                continue
            result = mlflow.genai.evaluate(data=batch, scorers=scorers)
            for _, row in result.result_df.iterrows():
                for check in (scorer.name for scorer in scorers):
                    value = row.get(f"{check}/value")
                    rationale = row.get(f"{check}/rationale")
                    if value is None or value != value:  # NaN marks a check that wrote no value for this trace
                        continue
                    verdicts.setdefault(plain_trace_id(row.get("trace_id")), {})[check] = (
                        value.item() if hasattr(value, "item") else value,
                        rationale if isinstance(rationale, str) else "",
                    )

# The marker works when a second selection no longer finds what was just evaluated: that is also the moment the
# feedback is in the annotation table, which the view of part C reads.
evaluated = {plain_trace_id(stored.info.trace_id) for stored in traces}
deadline = time.monotonic() + INGEST_WAIT_S
still_selected = evaluated
while evaluated:
    still_selected = evaluated & {c.trace_id for c in select_candidates(w, cfg, app_name, llm_sample_percent)}
    if not still_selected or time.monotonic() >= deadline:
        break
    logger.info(f"{len(still_selected)} evaluated traces are still selected; waiting for their feedback to be stored")
    pause(10)
if still_selected:
    problems.append(
        f"{len(still_selected)} of {len(evaluated)} evaluated traces were still selected after {INGEST_WAIT_S} s: "
        f"their `{MARKER_CHECK}` feedback is not in the annotation table (a scorer error, or MODIFY on that table)"
    )

from_this_run = len(mine & {candidate.trace_id for candidate in candidates})
md(
    "## B. Evaluation of the stored traces",
    "",
    f"Selected: {len(candidates)} traces of `{app_name}` whose root span ended OK and that had no valid "
    f"`{MARKER_CHECK}` feedback ({from_this_run} from part A, {len(candidates) - from_this_run} "
    f"older). A stable hash of the trace ID put {len(sampled)} of them in the judge's {llm_sample_percent:g}% sample. "
    "The agent was not run again: the stored traces were the data. A second selection afterwards "
    + (
        "found none of them: the feedback marks them as evaluated."
        if evaluated and not still_selected
        else "was not needed: nothing was evaluated."
        if not evaluated
        else f"**still found {len(still_selected)} of them**."
    ),
    "",
    "| Check | Kind | Traces scored | Pass | Fail | Undecided |",
    "| --- | --- | ---: | ---: | ---: | ---: |",
)
for check in LIVE_CHECKS:
    values = [checks[check][0] for checks in verdicts.values() if check in checks]
    outcome = [passed(value) for value in values]
    kind = "LLM judge, sampled" if check == LIVE_JUDGE_NAME else "code, every selected trace"
    md(
        f"| `{check}` | {kind} | {len(values)} | {outcome.count(True)} | {outcome.count(False)} | {outcome.count(None)} |"
    )
md("")
if traces and not sampled:
    notes.append(
        f"the judge scored nothing: none of the {len(traces)} selected traces fell in the {llm_sample_percent:g}% "
        "sample (a hash-based sample of a small batch can be empty; `LLM_SAMPLE_PERCENT` raises it)"
    )
failed = [
    (trace_id, check, rationale)
    for trace_id, checks in verdicts.items()
    for check, (value, rationale) in checks.items()
    if passed(value) is not True
]
if failed:
    md("Not passed, with the check's own reason:", "", "| Trace | Check | Reason |", "| --- | --- | --- |")
    md(*[f"| `{trace_id[:12]}…` | `{check}` | {cell(rationale, 420)} |" for trace_id, check, rationale in failed], "")

# Proof that the feedback is on the original trace: read one back through MLflow and from the annotation table.
shown = next(iter([*[t for t in sampled if plain_trace_id(t.info.trace_id) in mine], *sampled, *traces]), None)
if shown is not None:
    shown_id = plain_trace_id(shown.info.trace_id)
    again = mlflow.get_trace(shown_id)
    on_trace = feedback_rows(again) if again is not None else []
    stored_rows = run_sql(w, cfg.warehouse_id, feedback_sql(cfg), {"trace_id": shown_id})
    md(
        f"Feedback on an original trace, `{shown_id}`, read back with `mlflow.get_trace` "
        f"(feedback rows for it in `{cfg.full_schema_name}.llmops_otel_annotations`: {len(stored_rows)}):",
        "",
        "| Check | Value | Source | Rationale |",
        "| --- | --- | --- | --- |",
        *[f"| `{name}` | {value} | {source} | {cell(rationale, 300)} |" for name, value, source, rationale in on_trace],
        "",
    )
    if MARKER_CHECK not in {name for name, _, _, _ in on_trace}:
        problems.append(f"trace {shown_id[:12]}… shows no `{MARKER_CHECK}` feedback after the evaluation")
elif not candidates:
    notes.append("no trace was awaiting evaluation: every OK trace of this App already has `completed` feedback")

# COMMAND ----------

# MAGIC %md
# MAGIC ## C. The live view
# MAGIC
# MAGIC `CREATE OR REPLACE VIEW` over the span and annotation tables: one row per trace of this App.
# MAGIC It copies nothing and evaluates nothing; it reads whatever parts A and B, the release checks
# MAGIC and every later request have left in the tables. The dashboard of the bundle
# MAGIC (`resources/monitoring_dashboard.yml`) reads this view and nothing else for its trace panels.

# COMMAND ----------

run_sql(w, cfg.warehouse_id, monitoring_view_sql(cfg, app_name))
view = table(cfg, VIEW_NAME)
[summary] = run_sql(w, cfg.warehouse_id, view_summary_sql(cfg))
recent = run_sql(w, cfg.warehouse_id, f"SELECT * FROM {view} ORDER BY request_time DESC LIMIT 15")
logger.info(f"{view}: {summary}")
md(
    "## C. The live view",
    "",
    f"`{cfg.full_schema_name}.{VIEW_NAME}`, created or replaced by this run: one row per trace carrying the tag "
    f"`deployment_name = {app_name}`.",
    "",
    "| | |",
    "| --- | --- |",
    f"| Traces | {summary['traces']}, from {summary['first_request']} to {summary['last_request']} (UTC) |",
    f"| Latency | mean {summary['avg_latency_seconds']} s, max {summary['max_latency_seconds']} s |",
    f"| Traces with an error span | {number(summary['traces_with_error'])} ({number(summary['tool_errors'])} failed tool calls) |",
    f"| Tool calls per trace | {summary['avg_tool_calls']} |",
    *[
        f"| `{check}` | {number(summary[f'{check}_passed'])} passed of {number(summary[f'{check}_assessed'])} assessed "
        f"({number(summary['traces']) - number(summary[f'{check}_assessed'])} not assessed) |"
        for check in LIVE_CHECKS
    ],
    "",
    "The latest traces as the view shows them (1 pass, 0 fail, empty not assessed):",
    "",
    *rows_table(
        [
            {**row, "trace_id": str(row["trace_id"])[:12] + "…", "request_time": str(row["request_time"])[:19]}
            for row in recent
        ],
        [
            "trace_id",
            "request_time",
            "latency_seconds",
            "llm_call_count",
            "tool_call_count",
            "tool_error_count",
            "has_error",
            "finish_reason",
            "git_sha",
            *LIVE_CHECKS,
            "evidence_support_verdict",
        ],
        width=24,
    ),
    "",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## D. The App's own telemetry
# MAGIC
# MAGIC A second stream, apart from the traces: what the App exports because
# MAGIC `telemetry_export_destinations` is set on it (resources/agent_app.yml). The request histogram
# MAGIC is recorded by `agent_server.http_metrics` for every HTTP response the process sends; the log
# MAGIC table holds build, application and access lines together. Both tables appear only once an App
# MAGIC deployed with that setting has run, so a missing table is reported as a finding.

# COMMAND ----------

since = started_at - timedelta(minutes=1) if sent else started_at - timedelta(hours=telemetry_hours)
window = {"app_name": app_name, "since": since}


def read(statement: str, what: str, name: str) -> list[dict[str, Any]] | None:
    """Run one telemetry query; a table that does not exist is a finding, any other failure a problem."""
    try:
        return run_sql(w, cfg.warehouse_id, statement, window)
    except SqlFailed as error:
        if is_missing_table(error):
            notes.append(
                f"`{cfg.full_schema_name}.{name}` does not exist, so there are no {what}: the App has not run since "
                "it was deployed with `telemetry_export_destinations` (release it once with this code)"
            )
        else:
            problems.append(f"{what}: {cell(str(error), 300)}")
        return None


metrics = read(http_metrics_sql(cfg), "request metrics", APP_METRICS_TABLE)
request_lines = read(app_log_sql(cfg, "requests"), "log lines", APP_LOGS_TABLE)
error_lines = read(app_log_sql(cfg, "errors"), "log lines", APP_LOGS_TABLE) if request_lines is not None else None
failed_lines = read(app_log_sql(cfg, "http_5xx"), "log lines", APP_LOGS_TABLE) if request_lines is not None else None
recent_lines = read(app_log_sql(cfg, "recent"), "log lines", APP_LOGS_TABLE) if request_lines is not None else None
[traced] = run_sql(w, cfg.warehouse_id, traces_since_sql(cfg), {"since": since})

md(
    "## D. The App's own telemetry",
    "",
    f"Read from `{cfg.full_schema_name}.{APP_METRICS_TABLE}` and `{APP_LOGS_TABLE}` for `service_name = {app_name}` since "
    f"{since:%Y-%m-%d %H:%M} UTC. These tables are filled by the App's telemetry export, not by MLflow.",
    "",
)
if metrics is not None:
    md(
        f"Request histogram `app.http.request.duration` by route, method and status ({len(metrics)} combinations):",
        "",
        *rows_table(metrics, ["route", "method", "status", "requests", "avg_duration_seconds", "latest"], width=40),
        "",
    )
    if not metrics:
        notes.append(
            "the metrics table exists but holds no request histogram for this App in the period: the App runs code "
            "without `agent_server.http_metrics`, or was stopped before its first export"
        )
for title, lines in (
    ("Log lines mentioning `POST /responses`", request_lines),
    ("Log lines with severity ERROR or FATAL", error_lines),
    ("Proxy access lines with a 5xx status", failed_lines),
    ("The latest lines of any kind", recent_lines),
):
    if lines is None:
        continue
    if not lines:
        md(f"{title}: none in the period.", "")
        continue
    md(f"{title}: {len(lines)}{' or more' if len(lines) == 50 else ''}; the first {min(len(lines), 6)}, scrubbed:", "")
    md(
        *[
            f"- `{str(line['time'])[:19]}` {line['severity_text'] or '-'} `{scrub_log_line(line['body'], 220)}`"
            for line in lines[:6]
        ],
        "",
    )

answered = [reply.status for _, _, reply, _ in sent]
by_status = cell({status: answered.count(status) for status in sorted(set(answered))}, 80) if answered else "none"
posted = [row for row in metrics or [] if row.get("route") == "/responses" and row.get("method") == "POST"]
measured = cell({row["status"]: number(row["requests"]) for row in posted}, 80) if posted else "0"
line_count = "no table"
if request_lines is not None:
    line_count = f"{len(request_lines)}{' or more' if len(request_lines) == 50 else ''} lines"
md(
    "The same period, counted from each source:",
    "",
    "| Source | Count in the period | What it counts | What it cannot see |",
    "| --- | --- | --- | --- |",
    f"| This run, as the caller | {len(answered)} sent, by status: {by_status} "
    "| every request this notebook made, whatever came back | anyone else's requests |",
    f"| MLflow traces (the view) | {traced['traces']} | requests that reached the agent's code, with what the agent did "
    "| a request refused before the handler, a 502 from the proxy, `/health` |",
    f"| App request histogram, `POST /responses` | {measured if metrics is not None else 'no table'} by status "
    "| every HTTP response the process sent | a request that never entered the process; the last interval if the "
    "process is killed before it exports |",
    f"| App log lines, `POST /responses` | {line_count} "
    "| lines, not requests: one request can appear in the server's format and in the proxy's "
    "| lines dropped under load; a status is in the text, not in the severity |",
    "",
)

# COMMAND ----------

md(
    "## Check",
    "",
    *(
        [f"- {cell(problem, 600)}" for problem in problems]
        or ["Service, traces, evaluation and view: no problem found."]
    ),
    "",
    *(["Findings of this run:", "", *[f"- {cell(note, 600)}" for note in notes], ""] if notes else []),
)
observations = preserve_observations(
    LOG,
    "_Filled in after the run: one thing about the App's production behaviour worth bringing to class; which failures "
    "each of the three sources would miss, with an example from this run; a quality problem neither code check nor the "
    "judge caught, read from a trace, and the check or review step that would catch it; what the dashboard shows for "
    "the same period._",
)
md("## Observations", "", observations, "")
LOG.write_text("\n".join(log) + "\n")
logger.info(f"\nwrote {LOG}")
if problems:
    raise RuntimeError("The monitoring run is not complete evidence: " + "; ".join(problems))
