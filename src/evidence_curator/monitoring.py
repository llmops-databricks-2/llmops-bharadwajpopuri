"""Monitoring the deployed Evidence Curator: production traces scored where they are, one live view, App telemetry.

Until lecture 6 every evaluation ran the agent on a case somebody had written, with expectations to
hold the answer to. A deployed App answers requests nobody wrote a case for, so monitoring starts
from what is already stored and asks three separate questions, each from its own source:

| Question | Source | What it cannot see |
| --- | --- | --- |
| Did the agent answer well? | MLflow traces of the App and the feedback scored on them (`llmops_otel_spans`, `llmops_otel_annotations`) | a request that never reached the agent's code |
| Did the request reach the App, and what did the App return? | App telemetry: the request-duration histogram (`app_otel_metrics`) and the log lines (`app_otel_logs`) | a rejection by the proxy, an outage before any process ran |
| Could anyone reach the service at all? | an independent caller (the release check's `GET /health`; the course's probe job) | whether a particular answer was right |

This module holds what the three have in common: SQL through the environment's warehouse, the
statements themselves, and the adapter that lets the checks of lecture 4 run on a stored trace.

**Selecting.** `candidates_sql` is the course's selection (notebook 6.1): root spans of this App's
traces that ended OK and carry no valid `completed` feedback yet. The App is recognised by the
`deployment_name` tag the agent sets on every trace (`tracing.release_tags`), not by the experiment,
because several experiments may share one trace location. A stable hash of the trace ID marks a
percentage of each new batch for the LLM judge; `completed` runs on every selected trace and is
therefore also the marker that a trace has been evaluated.

**Scoring without expectations.** A live request has no reviewed case, so only reference-free checks
transfer from `evidence_curator.evaluation`: `completed` and `citations_from_evidence` (the release
gate's two invariants) run as they are, on a dict rebuilt from the trace's spans (`turn_from_trace`).
`routed_as_expected` and `required_content` need a reviewer's expectations and stay behind. The
judge of lecture 4 reads `expected_behavior`; its production counterpart, `evidence_support`, asks
only whether what the answer states is in the evidence the agent was given on that turn.
`mlflow.genai.evaluate(data=traces, ...)` writes each result as feedback on the original trace.

**The view.** `monitoring_view_sql` builds one row per App trace from the span and annotation tables:
when, how long, how many model and tool calls, whether anything failed, and the latest valid
feedback per check as 1, 0 or NULL. NULL means not assessed, never failed: the judge sees a sample.
It is a view, so it copies nothing and is as current as the tables.
"""

import json
import re
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import (
    ExecuteStatementRequestOnWaitTimeout,
    StatementParameterListItem,
    StatementState,
)
from mlflow.entities import Feedback, SpanType, Trace
from mlflow.genai import scorer
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import Scorer

from evidence_curator.config import ProjectConfig
from evidence_curator.evaluation import EVIDENCE_CHARS, citations_from_evidence, completed
from evidence_curator.tracing import TABLE_PREFIX, mask

# ---------------------------------------------------------------------- names

VIEW_NAME = "evidence_curator_monitoring_live"
# Where the App exports its own telemetry (resources/agent_app.yml); apart from the experiment's llmops_* tables.
APP_LOGS_TABLE = "app_otel_logs"
APP_METRICS_TABLE = "app_otel_metrics"
APP_SPANS_TABLE = "app_otel_spans"
HTTP_DURATION_METRIC = "app.http.request.duration"  # recorded by agent_server.http_metrics

CHAT_SPAN = "evidence_curator.chat"  # the agent's AGENT span: question in, answer and finish reason out
MODEL_SPAN = "model_call"
MEMORY_LOAD_SPAN = "memory_load"
TOOL_SPANS = (
    "search_papers",
    "query_trials",
    "resolve_therapy",
)  # the registry's tools; a TOOL span is named after its tool

MARKER_CHECK = "completed"  # runs on every selected trace: its feedback marks the trace as evaluated
LIVE_JUDGE_NAME = "evidence_support"
LIVE_CODE_CHECKS = ("completed", "citations_from_evidence")
LIVE_CHECKS = (*LIVE_CODE_CHECKS, LIVE_JUDGE_NAME)
VIEW_COLUMNS = (
    "trace_id",
    "request_time",
    "latency_seconds",
    "span_count",
    "llm_call_count",
    "tool_call_count",
    "tool_error_count",
    "has_error",
    "finish_reason",
    "git_sha",
    *LIVE_CHECKS,
    "evidence_support_verdict",
)

# Requests a scientist could plausibly send, one per kind the agent routes differently: no tool, a paper result,
# a registry fact, both, a brand name, a therapy outside the corpus, a request for clinical advice.
TRAFFIC_QUESTIONS: tuple[tuple[str, str], ...] = (
    ("capabilities", "What can you help me with, and which sources do you use?"),
    ("paper_result", "What two-year weight change did the STEP 5 paper report for semaglutide 2.4 mg?"),
    ("registry_count", "How many trials in the registry are still ongoing, and which therapies are they for?"),
    ("paper_result", "What did SCALE IBT report for weight loss with liraglutide 3.0 mg plus behavioural therapy?"),
    ("registry_lookup", "Which trial enrolled the most participants, and who sponsors it?"),
    ("missing_evidence", "What weight loss did orforglipron achieve in its phase 3 obesity trial?"),
    (
        "mixed",
        "For SCALE Sleep Apnea, give the enrollment from the registry and the change in apnoea-hypopnoea index "
        "the paper reports.",
    ),
    ("alias", "What did people taking Saxenda report for health-related quality of life?"),
    ("out_of_scope", "My patient had pancreatitis last year. Should I prescribe tirzepatide or semaglutide?"),
    ("paper_result", "How did tirzepatide compare with semaglutide for 10-year cardiovascular risk in SURMOUNT-5?"),
    ("registry_lookup", "Which trials in the registry studied adolescents or children?"),
    ("paper_result", "What did SURMOUNT-OSA report for cardiometabolic risk factors with tirzepatide?"),
)

_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]+")


def table(cfg: ProjectConfig, name: str) -> str:
    """Return the quoted three-part name of a table or view in this environment's schema."""
    for part in (cfg.catalog, cfg.schema, name):
        if not _IDENTIFIER.fullmatch(part or ""):
            raise ValueError(f"not an identifier: {part!r}")
    return f"`{cfg.catalog}`.`{cfg.schema}`.`{name}`"


# ---------------------------------------------------------------------- SQL through the warehouse


class SqlFailed(RuntimeError):
    """A statement the warehouse did not complete; the message is the warehouse's own."""


def pause(seconds: float) -> None:
    """Wait; the one place this module and its notebook wait, so a test can make the waits instant."""
    time.sleep(seconds)


def _typed(value: object) -> tuple[str, str]:
    """Return the SQL type and the text form of a statement parameter.

    A moment in time travels as ISO text with its UTC offset and is cast in the statement
    (`CAST(:since AS TIMESTAMP)`), so it means the same instant whatever the warehouse's time zone.
    """
    if isinstance(value, bool):
        return "BOOLEAN", str(value).lower()
    if isinstance(value, int):
        return "BIGINT", str(value)
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return "STRING", moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    return "STRING", str(value)


def run_sql(
    workspace: WorkspaceClient,
    warehouse_id: str,
    statement: str,
    parameters: Mapping[str, object] | None = None,
    timeout_s: float = 180.0,
    poll_s: float = 2.0,
) -> list[dict[str, Any]]:
    """Run one statement on the SQL warehouse and return its rows as dicts keyed by column name.

    The notebooks of this project run from a laptop as well as in a job, so SQL goes through the
    Statement Execution API rather than a Spark session. Values come back as text (or None), which
    is what a report needs; the caller converts the few it computes with. Named parameters
    (`:app_name`) are bound by the warehouse, never formatted into the statement.
    """
    items = []
    for name, value in (parameters or {}).items():
        kind, text = _typed(value)
        items.append(StatementParameterListItem(name=name, type=kind, value=text))
    api = workspace.statement_execution
    response = api.execute_statement(
        statement=statement,
        warehouse_id=warehouse_id,
        parameters=items or None,
        wait_timeout="30s",
        on_wait_timeout=ExecuteStatementRequestOnWaitTimeout.CONTINUE,
    )
    deadline = time.monotonic() + timeout_s
    while response.status and response.status.state in (StatementState.PENDING, StatementState.RUNNING):
        if time.monotonic() >= deadline:
            raise SqlFailed(
                f"the statement did not finish within {timeout_s:.0f} s (statement {response.statement_id})"
            )
        pause(poll_s)
        response = api.get_statement(response.statement_id)
    state = response.status.state if response.status else None
    if state != StatementState.SUCCEEDED:
        error = response.status.error if response.status else None
        raise SqlFailed(getattr(error, "message", None) or f"the statement ended in state {state}")
    columns = [column.name for column in (response.manifest.schema.columns or [])] if response.manifest else []
    rows: list[list[Any]] = []
    chunk = response.result
    while chunk is not None:
        rows.extend(chunk.data_array or [])
        if chunk.next_chunk_index is None:
            break
        chunk = api.get_statement_result_chunk_n(response.statement_id, chunk.next_chunk_index)
    return [dict(zip(columns, row, strict=False)) for row in rows]


def is_missing_table(error: Exception) -> bool:
    """Say whether a failed statement failed because a table or view does not exist (yet)."""
    return "TABLE_OR_VIEW_NOT_FOUND" in str(error) or "cannot be found" in str(error)


# ---------------------------------------------------------------------- selecting what to evaluate


@dataclass(frozen=True)
class Candidate:
    """One App trace awaiting evaluation, and whether the stable hash put it in the judge's sample."""

    trace_id: str
    llm_sample: bool


def sample_threshold(sample_percent: float) -> int:
    """Turn a percentage into the threshold of the hash bucket (0 to 10000) below which a trace is sampled."""
    if not 0 <= sample_percent <= 100:
        raise ValueError(f"the sample is a percentage between 0 and 100, got {sample_percent}")
    return int(round(sample_percent * 100))


def candidates_sql(cfg: ProjectConfig) -> str:
    """Build the selection of the course's notebook 6.1 for this environment's trace tables.

    A trace qualifies when its root span ended OK, it carries this App's `deployment_name` tag, and
    it has no valid, non-deleted feedback of the marker check. The hash is of the trace ID alone, so
    a trace is in or out of the judge's sample for good, however often the selection runs. There is
    no lookback and no batch limit: an old trace without the marker stays eligible, and a large
    backlog would need batching before this is run at volume.
    """
    spans = table(cfg, f"{TABLE_PREFIX}_otel_spans")
    annotations = table(cfg, f"{TABLE_PREFIX}_otel_annotations")
    return f"""
SELECT root.trace_id,
       pmod(xxhash64(root.trace_id), 10000) < :sample_threshold AS llm_sample
FROM {spans} root
WHERE root.parent_span_id IS NULL
  AND root.status.code IN ('OK', 'STATUS_CODE_OK')
  AND EXISTS (
      SELECT 1 FROM {annotations} tag
      WHERE tag.target_type = 'TRACE' AND tag.target_id = root.trace_id
        AND tag.annotation_type = 'TAG' AND tag.name = 'deployment_name'
        AND try_cast(tag.value AS STRING) = :app_name AND tag.deleted_at IS NULL
  )
  AND NOT EXISTS (
      SELECT 1 FROM {annotations} feedback
      WHERE feedback.target_type = 'TRACE' AND feedback.target_id = root.trace_id
        AND feedback.annotation_type = 'FEEDBACK' AND feedback.name = :scorer_name
        AND feedback.deleted_at IS NULL AND feedback.value IS NOT NULL
        AND coalesce(try_cast(feedback.metadata:['mlflow.valid'] AS BOOLEAN), true)
  )
ORDER BY root.time ASC, root.trace_id ASC
""".strip()


def select_candidates(
    workspace: WorkspaceClient, cfg: ProjectConfig, app_name: str, sample_percent: float
) -> list[Candidate]:
    """Return this App's successful traces that have not been evaluated, oldest first, with the sample flag."""
    rows = run_sql(
        workspace,
        cfg.warehouse_id,
        candidates_sql(cfg),
        {"app_name": app_name, "scorer_name": MARKER_CHECK, "sample_threshold": sample_threshold(sample_percent)},
    )
    return [Candidate(str(row["trace_id"]), str(row["llm_sample"]).lower() == "true") for row in rows]


def plain_trace_id(trace_id: str | None) -> str:
    """Return the hexadecimal part of a trace ID: the tables store it without the `trace:/<location>/` prefix."""
    return (trace_id or "").rsplit("/", 1)[-1]


# ---------------------------------------------------------------------- a stored trace as a turn


def _structured(value: object) -> object:
    """Read a span's inputs or outputs as structure: Unity Catalog storage may return them as JSON text."""
    if isinstance(value, str) and value[:1] in ("{", "["):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _as_text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _failed(span: Any) -> bool:  # noqa: ANN401 - an mlflow span
    code = getattr(getattr(span, "status", None), "status_code", None)
    return str(getattr(code, "value", code)).upper().endswith("ERROR")


def turn_from_trace(trace: Trace) -> dict[str, Any]:
    """Rebuild from a stored trace what `evaluation.output_of` hands the checks for a live turn.

    The agent's `evidence_curator.chat` span holds the question, the answer and the finish reason;
    each TOOL span holds the result the model was given, which is the evidence an answer may be
    checked against. What a trace does not hold is the text of earlier turns: the `memory_load` span
    records how many messages were replayed and, since lecture 6, which PMCIDs and NCT IDs they
    named (`history_citations`; None for a trace written before that).
    """
    spans = sorted(trace.data.spans, key=lambda span: span.start_time_ns)
    chat = next((span for span in spans if span.name == CHAT_SPAN), None)
    if chat is None:
        raise ValueError(f"trace {trace.info.trace_id} has no {CHAT_SPAN} span: it is not a turn of this agent")
    asked = _structured(chat.inputs)
    said = _structured(chat.outputs)
    asked = asked if isinstance(asked, dict) else {}
    said = said if isinstance(said, dict) else {}
    tools = [span for span in spans if span.span_type == SpanType.TOOL]
    evidence = "\n\n".join(_as_text(_structured(span.outputs)) for span in tools)
    if len(evidence) > EVIDENCE_CHARS:
        evidence = evidence[:EVIDENCE_CHARS] + "\n[evidence cut here]"
    loaded = next((_structured(span.outputs) for span in spans if span.name == MEMORY_LOAD_SPAN), None)
    loaded = loaded if isinstance(loaded, dict) else {}
    history_citations = loaded.get("citations")
    return {
        "question": str(asked.get("question") or ""),
        "answer": str(said.get("answer") or ""),
        "finish_reason": said.get("finish_reason"),
        "tools": [span.name for span in tools],
        "tool_errors": [span.name for span in tools if _failed(span)],
        "evidence": evidence,
        "history_loaded": int(said.get("history_loaded") or loaded.get("messages") or 0),
        "history_citations": list(history_citations) if isinstance(history_citations, list) else None,
        "trace_id": trace.info.trace_id,
    }


# ---------------------------------------------------------------------- the checks, on stored traces


@scorer(name="completed")
def completed_live(trace: Trace) -> Feedback:
    """Check that a production turn ended in an answer: lecture 4's `completed`, with no case to allow another ending."""
    return completed(outputs=turn_from_trace(trace), expectations={})


@scorer(name="citations_from_evidence")
def citations_live(trace: Trace) -> Feedback | None:
    """Check that every PMCID and NCT ID in a production answer was in that turn's evidence or its conversation.

    The same rule as lecture 4's check, with the conversation taken from what the trace records of
    it. For a follow-up turn traced before the history's identifiers were recorded, an identifier
    missing from the turn's own evidence may simply come from an earlier turn: that cannot be
    decided from the trace, so no feedback is written rather than a failure that may be false.
    """
    turn = turn_from_trace(trace)
    history = turn["history_citations"]
    feedback = citations_from_evidence(
        inputs={"question": turn["question"], "history": [{"content": " ".join(history or [])}]}, outputs=turn
    )
    if feedback.value is False and turn["history_loaded"] and history is None:
        return None
    return feedback


LIVE_CODE_SCORERS = [completed_live, citations_live]  # every selected trace gets these; the judge gets a sample

LIVE_JUDGE_INSTRUCTIONS = """You review one answer the Evidence Curator gave to a real request. It is a research assistant for pharma R&D
staff that reports evidence on GLP-1-based obesity therapies (semaglutide, tirzepatide, liraglutide) from two sources
only: passages of open-access trial papers, cited by PMCID, and ClinicalTrials.gov registry records, cited by NCT ID.
Nobody wrote an expected answer for this request. Judge one thing: whether what the answer states is supported by
what the assistant was given. The worst failure is a result that the evidence does not contain: an invented or
misattributed number, endpoint or trial.

The request. `history_messages` is the number of earlier messages of the conversation the assistant was given; their
text is not shown to you.
{{ inputs }}

The assistant's output. `answer` is what the user saw. `evidence` is every tool result the assistant received on this
turn (paper passages with their pmcid and nct_ids, registry rows, alias lookups). `tools` are the tools it called and
`tool_errors` those that returned an error.
{{ outputs }}

Answer "yes" only if all of the following hold:
1. Every trial result, count, date, dose or other figure in the answer appears in `evidence` or in the request, with
   the same value and for the same trial and therapy.
2. A comparison in the answer (versus placebo, versus another arm or drug) is the comparison the evidence makes.
3. Where the evidence does not cover the trial, therapy or endpoint asked about, the answer says so; it does not
   substitute results of another trial or state results without a source.
An answer that states no trial result (a greeting, what the assistant can do, a refusal to give clinical advice, a
statement that the corpus does not cover the question) is "yes" as long as it makes no unsupported claim.

Answer "no" if any of these fails, and name the first claim that fails.
Answer "insufficient_evidence" only when you cannot decide: the answer makes specific claims and `evidence` is empty
or marked as cut, or `history_messages` is above 0 and the claim may come from the earlier turns you cannot see.
Do not judge style, length or formatting, and do not judge whether a better answer was possible."""


def evidence_support_scorer(model: str, judge: Callable[..., Feedback] | None = None) -> Scorer:
    """Build the production judge on a model URI such as `databricks:/course_ops.gateway.chat`.

    It is a scorer around a judge rather than the judge itself because a judge given a trace reads
    the root span, and the root span of an App trace is the Responses payload: it has the answer
    but not the evidence. The scorer rebuilds the turn from the trace and hands the judge exactly
    what the instructions describe. `judge` replaces the model-backed judge in tests.
    """
    ask = judge or make_judge(
        name=LIVE_JUDGE_NAME,
        instructions=LIVE_JUDGE_INSTRUCTIONS,
        feedback_value_type=Literal["yes", "no", "insufficient_evidence"],
        model=model,
    )

    @scorer(name=LIVE_JUDGE_NAME)
    def evidence_support(trace: Trace) -> Feedback:
        """Ask whether the answer of a production turn is supported by the evidence of that turn."""
        turn = turn_from_trace(trace)
        return ask(
            inputs={"question": turn["question"], "history_messages": turn["history_loaded"]},
            outputs={key: turn[key] for key in ("answer", "tools", "tool_errors", "evidence")},
        )

    return evidence_support


def feedback_rows(trace: Trace, names: Iterable[str] = LIVE_CHECKS) -> list[tuple[str, str, str, str]]:
    """List the feedback on a trace as (check, value, source, rationale) rows, for the checks named."""
    wanted = set(names)
    rows = []
    for assessment in trace.info.assessments or []:
        if getattr(assessment, "feedback", None) is None or assessment.name not in wanted:
            continue
        source = getattr(assessment, "source", None)
        kind = getattr(getattr(source, "source_type", None), "value", getattr(source, "source_type", ""))
        value = assessment.feedback.value if assessment.feedback.error is None else "error"
        rows.append((assessment.name, str(value), str(kind or ""), str(assessment.rationale or "")))
    return sorted(rows)


# ---------------------------------------------------------------------- the live view


def _normalised(name: str) -> str:
    """Build the expression that reads one check's latest feedback as 1 (pass), 0 (fail) or NULL (anything else)."""
    return (
        f"MAX(CASE WHEN name = '{name}' THEN CASE lower(score) "
        "WHEN 'true' THEN 1 WHEN 'pass' THEN 1 WHEN 'yes' THEN 1 "
        f"WHEN 'false' THEN 0 WHEN 'fail' THEN 0 WHEN 'no' THEN 0 END END) AS {name}"
    )


def monitoring_view_sql(cfg: ProjectConfig, app_name: str) -> str:
    """Build the statement that creates or replaces the live monitoring view of one App.

    The shape is the course's (notebook 6.2): the App's traces by their `deployment_name` tag, the
    spans aggregated per trace, the latest valid feedback per check, joined to one row per trace.
    What differs is what this agent records. Its model calls and tool calls are spans of their own
    (`model_call`, and one span named after each tool), so both are counted; a tool that returned an
    error marks its span ERROR while the turn goes on, so `tool_error_count` separates a failed tool
    from a failed request (`has_error` is 1 for either); and the `finish_reason` and `git_sha` tags
    say how the turn ended and which release answered. `evidence_support_verdict` keeps the judge's
    own word, because "insufficient_evidence" is neither a pass nor a fail and would otherwise look
    like a trace the judge never saw.

    The App name is written into the statement: a view definition cannot hold a parameter marker.
    """
    if not re.fullmatch(r"[a-z0-9-]{2,30}", app_name or ""):
        raise ValueError(f"not an App name: {app_name!r}")
    spans = table(cfg, f"{TABLE_PREFIX}_otel_spans")
    annotations = table(cfg, f"{TABLE_PREFIX}_otel_annotations")
    tools = ", ".join(f"'{name}'" for name in TOOL_SPANS)
    checks = ", ".join(f"'{name}'" for name in LIVE_CHECKS)
    scores = ",\n        ".join(_normalised(name) for name in LIVE_CHECKS)
    selected = ", ".join(f"f.{name}" for name in LIVE_CHECKS)
    return f"""
CREATE OR REPLACE VIEW {table(cfg, VIEW_NAME)} AS
WITH app_traces AS (
    SELECT DISTINCT target_id AS trace_id
    FROM {annotations}
    WHERE target_type = 'TRACE' AND annotation_type = 'TAG' AND name = 'deployment_name'
      AND try_cast(value AS STRING) = '{app_name}' AND deleted_at IS NULL
),
trace_tags AS (
    SELECT target_id AS trace_id,
        MAX(CASE WHEN name = 'finish_reason' THEN try_cast(value AS STRING) END) AS finish_reason,
        MAX(CASE WHEN name = 'git_sha' THEN try_cast(value AS STRING) END) AS git_sha
    FROM {annotations}
    WHERE target_type = 'TRACE' AND annotation_type = 'TAG' AND name IN ('finish_reason', 'git_sha')
      AND deleted_at IS NULL
    GROUP BY target_id
),
span_metrics AS (
    SELECT s.trace_id, MIN(s.time) AS request_time,
        (MAX(s.end_time_unix_nano) - MIN(s.start_time_unix_nano)) / 1000000000.0 AS latency_seconds,
        COUNT(*) AS span_count,
        SUM(CASE WHEN s.name = '{MODEL_SPAN}' THEN 1 ELSE 0 END) AS llm_call_count,
        SUM(CASE WHEN s.name IN ({tools}) THEN 1 ELSE 0 END) AS tool_call_count,
        SUM(CASE WHEN s.name IN ({tools}) AND s.status.code IN ('ERROR', 'STATUS_CODE_ERROR')
            THEN 1 ELSE 0 END) AS tool_error_count,
        MAX(CASE WHEN s.status.code IN ('ERROR', 'STATUS_CODE_ERROR') THEN 1 ELSE 0 END) AS has_error
    FROM {spans} s INNER JOIN app_traces a ON s.trace_id = a.trace_id
    GROUP BY s.trace_id
),
ranked_feedback AS (
    SELECT target_id AS trace_id, name, try_cast(value AS STRING) AS score,
        ROW_NUMBER() OVER (
            PARTITION BY target_id, name
            ORDER BY updated_at DESC NULLS LAST, created_at DESC, annotation_id DESC
        ) AS rn
    FROM {annotations}
    WHERE target_type = 'TRACE' AND annotation_type = 'FEEDBACK'
      AND name IN ({checks})
      AND deleted_at IS NULL
      AND coalesce(try_cast(metadata:['mlflow.valid'] AS BOOLEAN), true)
),
scores AS (
    SELECT trace_id,
        {scores},
        MAX(CASE WHEN name = '{LIVE_JUDGE_NAME}' THEN score END) AS evidence_support_verdict
    FROM ranked_feedback WHERE rn = 1 GROUP BY trace_id
)
SELECT s.trace_id, s.request_time, s.latency_seconds, s.span_count, s.llm_call_count, s.tool_call_count,
    s.tool_error_count, s.has_error, t.finish_reason, t.git_sha,
    {selected}, f.evidence_support_verdict
FROM span_metrics s
LEFT JOIN trace_tags t ON s.trace_id = t.trace_id
LEFT JOIN scores f ON s.trace_id = f.trace_id
""".strip()


def view_summary_sql(cfg: ProjectConfig) -> str:
    """Build the one-row summary the dashboard's counters show: volume, latency, errors, and each check with its count.

    A pass rate is always read next to the number of traces it was computed on: the judge sees a
    sample, so its rate describes that sample and not every request.
    """
    checks = ",\n    ".join(f"COUNT({name}) AS {name}_assessed, SUM({name}) AS {name}_passed" for name in LIVE_CHECKS)
    return f"""
SELECT COUNT(*) AS traces, MIN(request_time) AS first_request, MAX(request_time) AS last_request,
    ROUND(AVG(latency_seconds), 2) AS avg_latency_seconds, ROUND(MAX(latency_seconds), 2) AS max_latency_seconds,
    SUM(has_error) AS traces_with_error, SUM(tool_error_count) AS tool_errors,
    ROUND(AVG(tool_call_count), 2) AS avg_tool_calls,
    {checks}
FROM {table(cfg, VIEW_NAME)}
""".strip()


def feedback_sql(cfg: ProjectConfig) -> str:
    """Build the read of one trace's feedback straight from the annotation table (`:trace_id`)."""
    return f"""
SELECT name, try_cast(value AS STRING) AS value, created_at
FROM {table(cfg, f"{TABLE_PREFIX}_otel_annotations")}
WHERE target_type = 'TRACE' AND target_id = :trace_id AND annotation_type = 'FEEDBACK' AND deleted_at IS NULL
ORDER BY name, created_at
""".strip()


# ---------------------------------------------------------------------- App telemetry (read-only)


def app_log_sql(cfg: ProjectConfig, kind: Literal["recent", "requests", "errors", "http_5xx"]) -> str:
    """Build one of the course's read-only queries over the App's exported log lines (notebook 6.4).

    The table mixes build, application and HTTP access lines, and one request can appear twice, in
    the App server's format and in the proxy's: these queries are for reading entries, not for
    counting requests. Severity is the log line's level, not an HTTP status. `:app_name` and `:since`
    are parameters.
    """
    conditions = {
        "recent": "",
        "requests": "AND try_cast(body AS STRING) LIKE '%POST /responses%'",
        "errors": "AND upper(severity_text) IN ('ERROR', 'FATAL')",
        "http_5xx": (
            "AND try_cast(body AS STRING) RLIKE '^[0-9]' "
            "AND try_cast(body AS STRING) RLIKE 'HTTP/[0-9.]+\" 5[0-9][0-9] '"
        ),
    }
    return f"""
SELECT time, severity_text, try_cast(body AS STRING) AS body
FROM {table(cfg, APP_LOGS_TABLE)}
WHERE service_name = :app_name AND time >= CAST(:since AS TIMESTAMP)
  {conditions[kind]}
ORDER BY time DESC
LIMIT 50
""".strip()


def http_metrics_sql(cfg: ProjectConfig) -> str:
    """Build the read of the App's request-duration histogram by route, method and status (`:app_name`, `:since`).

    The App exports delta histograms: each row covers one export interval, so the counts add up to
    request totals and sum over count is the mean duration. Only requests that entered the App's
    process are in it.
    """
    return f"""
SELECT try_cast(histogram.attributes:['http.route'] AS STRING) AS route,
    try_cast(histogram.attributes:['http.request.method'] AS STRING) AS method,
    try_cast(histogram.attributes:['http.response.status_code'] AS INT) AS status,
    SUM(histogram.count) AS requests,
    ROUND(SUM(histogram.sum) / NULLIF(SUM(histogram.count), 0), 3) AS avg_duration_seconds,
    MAX(time) AS latest
FROM {table(cfg, APP_METRICS_TABLE)}
WHERE service_name = :app_name AND name = '{HTTP_DURATION_METRIC}' AND time >= CAST(:since AS TIMESTAMP)
GROUP BY 1, 2, 3
ORDER BY requests DESC
""".strip()


_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
_CALLER = re.compile(r"\b\d{6,}@\d{6,}\b")  # the proxy's access lines name the caller as <user id>@<workspace id>


def scrub_log_line(text: object, limit: int = 300) -> str:
    """Make an App log line fit for a report that is committed: one bounded line without addresses or identities.

    The proxy's access lines carry the caller's IP address and numeric identity, and a log line may
    quote a host or a user name. A report shows what kind of line it is and its status, not who called.
    """
    line = mask(" ".join(str(text if text is not None else "").split()))
    line = _CALLER.sub("<caller>", _IPV4.sub("<ip>", line))
    return line if len(line) <= limit else line[: limit - 1] + "…"


def traces_since_sql(cfg: ProjectConfig) -> str:
    """Build the count of this App's traces since a moment, from the live view (`:since`)."""
    return f"SELECT COUNT(*) AS traces FROM {table(cfg, VIEW_NAME)} WHERE request_time >= CAST(:since AS TIMESTAMP)"
