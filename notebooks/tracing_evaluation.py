# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Tracing and evaluation: the trace destination, traced requests, the reviewed cases through the checks and the judge, and one failure read from its trace; writes docs/tracing_evaluation_log.md."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Trace, evaluate, explain (lecture 4)
# MAGIC
# MAGIC | Part | What it does | Homework evidence |
# MAGIC |---|---|---|
# MAGIC | A | Selects the environment's experiment, checks its Unity Catalog binding, lists the trace tables and who holds which privilege on them | the trace destination, intended permissions |
# MAGIC | B | Two turns of one session through the agent; reads the first trace back and prints its spans, session, request and release metadata | a request with meaningful spans and version/session metadata |
# MAGIC | C | The `dev` and `regression` cases of `eval/cases.yml` through `mlflow.genai.evaluate` with four code checks and the `evidence_fidelity` judge | realistic behavior evaluated; a code check and a domain judge |
# MAGIC | D | The regression case's trace, sanitized into `docs/trace_examples/`, with the step that decided the outcome | a failure investigated |
# MAGIC | E | The `holdout` cases, run once, reported apart | a set kept aside for assessing changes |
# MAGIC
# MAGIC Runs locally in VS Code (`GENIE_SPACE_ID` set, the CLI signed in) or as the `tracing_evaluation`
# MAGIC job. Every agent turn and every judge call goes through `course_ops.gateway.chat`. No grant is
# MAGIC changed unless `apply_trace_grants` is `true` and `trace_writer_principal` names the principal.

# COMMAND ----------

import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow
import nest_asyncio
from databricks.sdk import WorkspaceClient
from loguru import logger

from evidence_curator.agent import AgentResponse, EvidenceCuratorAgent
from evidence_curator.config import load_config
from evidence_curator.evaluation import (
    CODE_CHECKS,
    JUDGE_NAME,
    case_results,
    evaluation_rows,
    evidence_fidelity_judge,
    load_cases,
    make_predict_fn,
    passed,
    superficial_passes,
    tally,
)
from evidence_curator.gateway import gateway_client
from evidence_curator.lakebase import LakebaseConnector
from evidence_curator.mcp_tools import GenieSpace
from evidence_curator.memory import LakebaseMemory
from evidence_curator.reporting import preserve_observations
from evidence_curator.tools import ToolRegistry, resolve_therapy_tool, search_papers_tool
from evidence_curator.tracing import (
    SESSION_KEY,
    bound_prefix,
    configure_tracing,
    grant_statements,
    mask,
    sanitize_trace,
    span_rows,
    trace_objects,
)
from evidence_curator.vector_store import LakebaseChunkStore

# Folders from the repo root (local run) or from notebooks/ (a job run).
ROOT = Path(".") if Path("docs").is_dir() else Path("..")
DOCS = ROOT / "docs"
EXAMPLES = DOCS / "trace_examples"
CASES = ROOT / "eval" / "cases.yml"
_UUID = re.compile(r"\b([0-9a-f]{8})-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")


def parameter(name: str, default: str = "") -> str:
    """Read a job parameter from a notebook widget, or from the environment when run locally."""
    try:
        from databricks.sdk.runtime import dbutils

        dbutils.widgets.text(name, default)
        return dbutils.widgets.get(name) or default
    except Exception:  # noqa: BLE001 - no notebook context
        return os.environ.get(name.upper(), default)


log: list[str] = []


def md(*lines: str) -> None:
    """Append lines to the Markdown report."""
    log.extend(lines)


def cell(value: object, width: int = 200) -> str:
    """One table cell: single line, pipes escaped, bounded, identities masked."""
    text = json.dumps(value, ensure_ascii=False, default=str) if not isinstance(value, str) else value
    text = mask(" ".join(text.split())).replace("|", "/")
    return text if len(text) <= width else text[: width - 1] + "…"


def principal_label(name: str) -> str:
    """Show a principal without publishing it: users masked, service principals by the start of their ID."""
    return _UUID.sub(lambda m: f"<service principal {m.group(1)}…>", mask(name))


def fetch_trace(trace_id: str | None, wait_s: int = 90) -> Any:  # noqa: ANN401 - an mlflow Trace or None
    """Read a trace back from the store, allowing for ingestion delay into the Unity Catalog tables."""
    if not trace_id:
        return None
    mlflow.flush_trace_async_logging()
    deadline = time.monotonic() + wait_s
    while True:
        try:
            trace = mlflow.get_trace(trace_id, silent=True)
        except Exception as exc:  # noqa: BLE001 - the store may not have the trace yet
            logger.info(f"trace {trace_id} not readable yet: {type(exc).__name__}")
            trace = None
        if trace is not None and trace.data.spans:
            return trace
        if time.monotonic() >= deadline:
            return None
        time.sleep(5)


def span_table(sanitized: dict[str, Any], width: int = 260) -> list[str]:
    """Render a sanitized trace's spans as a Markdown table."""
    lines = ["| Span | Type | Status | ms | Inputs → outputs (bounded) |", "| --- | --- | --- | ---: | --- |"]
    lines += [
        f"| {name} | {kind} | {status} | {ms} | {cell(summary, width)} |"
        for name, kind, status, ms, summary in span_rows(sanitized, width)
    ]
    return lines


nest_asyncio.apply()
env = parameter("env", "dev")
cfg = load_config("project_config.yml", env=env)
w = WorkspaceClient()
me = w.current_user.me().user_name
genie_space_id = parameter("genie_space_id", cfg.genie_space_id or "")
if not genie_space_id:
    raise ValueError(
        "genie_space_id is required: deploy the bundle and pass the space ID (job parameter or GENIE_SPACE_ID)"
    )

# Release metadata: a deployment sets GIT_SHA; a local run reads the checked-out commit so traces are
# tied to code, and stays "local" where there is no checkout (a job running the wheel).
if "GIT_SHA" not in os.environ:
    try:
        os.environ["GIT_SHA"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        logger.info("no git checkout here: traces are tagged git_sha=local")
git_sha = os.environ.get("GIT_SHA", "local")

# One case at a time: the gateway rate-limits, and Genie answers one question per conversation.
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "2")
# evaluate() would otherwise call the agent once more on the first case just to test for a trace.
os.environ.setdefault("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")

started_at = datetime.now(UTC)
md(
    "# Tracing and evaluation log",
    "",
    f"Run of {started_at:%Y-%m-%d %H:%M} UTC by `notebooks/tracing_evaluation.py`, env `{env}`, as `{mask(me)}`. "
    f"Agent and judge model `{cfg.llm_endpoint}`; code version `git_sha={git_sha}`; MLflow {mlflow.__version__}.",
    "",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## A. Where the traces go, and who can read them

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
experiment = configure_tracing(cfg)
prefix = bound_prefix(experiment)
location = experiment.trace_location
objects = trace_objects(w.tables.list(catalog_name=cfg.catalog, schema_name=cfg.schema), prefix)
logger.info(
    f"experiment {experiment.name} (id {experiment.experiment_id}) → {cfg.catalog}.{cfg.schema}.{prefix}_*; "
    f"{len(objects)} trace objects"
)
md(
    "## A. Trace destination",
    "",
    f"Experiment `{experiment.name}` (id `{experiment.experiment_id}`) is bound to Unity Catalog trace storage in "
    f"`{location.catalog_name}.{location.schema_name}` with table prefix `{prefix}`; trace search runs on SQL "
    f"warehouse `{cfg.warehouse_id}`. Spans are written to `{location.full_otel_spans_table_name}`.",
    "",
    "| Trace object | Kind | Privileges granted directly on it |",
    "| --- | --- | --- |",
)
for obj in objects:
    full_name = f"{cfg.catalog}.{cfg.schema}.{obj.name}"
    try:
        assignments = w.grants.get(securable_type="table", full_name=full_name).privilege_assignments or []
        granted = (
            "; ".join(
                f"{principal_label(a.principal or '?')}: {', '.join(str(getattr(p, 'value', p)) for p in a.privileges or [])}"
                for a in assignments
            )
            or "none (access is inherited from the schema or held by the owner)"
        )
    except Exception as exc:  # noqa: BLE001 - reading grants needs its own privilege; the run goes on
        granted = f"could not be read: {type(exc).__name__}"
    md(f"| `{obj.name}` | {'view' if obj.is_view else 'table'} | {cell(granted, 300)} |")
md("")

writer = parameter("trace_writer_principal", "")
apply_grants = parameter("apply_trace_grants", "false").lower() == "true"
if writer:
    statements = grant_statements(cfg, objects, writer, writer=True, parents=False)
    if apply_grants:
        for statement in statements:
            w.statement_execution.execute_statement(statement=statement, warehouse_id=cfg.warehouse_id)
        logger.info(f"applied {len(statements)} grants to the trace writer")
    md(
        f"Trace writer `{principal_label(writer)}`: {len(statements)} table and view grants "
        f"{'applied in this run' if apply_grants else 'listed in docs/trace_permissions.md, not applied by this run'}.",
        "",
    )
else:
    md(
        "No grant was changed by this run. The intended access, and the statements that give the deployment's service "
        "principal its explicit `SELECT` and `MODIFY`, are in [trace_permissions.md](trace_permissions.md).",
        "",
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## B. A traced request, and a follow-up in the same session

# COMMAND ----------

client = gateway_client(w)
store = LakebaseChunkStore(cfg, workspace=w)
genie = GenieSpace(
    workspace=w,
    space_id=genie_space_id,
    poll_interval_s=cfg.agent.genie_poll_interval_s,
    max_wait_s=cfg.agent.genie_max_wait_s,
)
registry = ToolRegistry().add(
    search_papers_tool(store, settings=cfg.search), genie.query_trials_tool(), resolve_therapy_tool()
)
memory = LakebaseMemory(LakebaseConnector(cfg.lakebase_instance or "", workspace=w), schema=f"{cfg.catalog}_memory")
memory.ensure_schema()


def new_agent() -> EvidenceCuratorAgent:
    """Build a fresh agent from the config's budgets: nothing carried over in the process."""
    return EvidenceCuratorAgent(
        client,
        cfg.llm_endpoint,
        registry,
        memory=memory,
        max_iterations=cfg.agent.max_iterations,
        max_tool_calls=cfg.agent.max_tool_calls,
        history_messages=cfg.agent.history_messages,
    )


def describe(response: AgentResponse) -> str:
    """One line about a turn for the console."""
    return (
        f"{response.finish_reason}, {response.iterations} model calls, tools {response.tools_used}, "
        f"{response.latency_s}s, trace {response.trace_id}"
    )


session_id = f"lecture4-{uuid4().hex[:8]}"
turn1 = new_agent().chat(
    "What did SURMOUNT-J report for body weight change with tirzepatide in Japanese participants?",
    session_id=session_id,
)
logger.info(f"turn 1: {describe(turn1)}\n{turn1.answer}")
turn2 = new_agent().chat("And how many participants did that trial enroll?", session_id=session_id)
logger.info(f"turn 2: {describe(turn2)}\n{turn2.answer}")

EXAMPLES.mkdir(parents=True, exist_ok=True)
md(
    "## B. A traced request",
    "",
    f"Session `{session_id}`: two turns, two traces. Each trace carries the session in `{SESSION_KEY}`, the turn's "
    "ID as `client_request_id`, and the release tags `git_sha`, `deployment_name`, `model_version`, plus "
    "`finish_reason` for the outcome.",
    "",
)
success = fetch_trace(turn1.trace_id)
if success is None:
    md(
        f"Trace `{turn1.trace_id}` was not readable within 90 s of the turn (ingestion delay); open it in the experiment.",
        "",
    )
else:
    shareable = sanitize_trace(success)
    (EXAMPLES / "success_paper_result.json").write_text(json.dumps(shareable, indent=2, ensure_ascii=False) + "\n")
    md(
        f"Turn 1, trace `{shareable['trace_id']}`: state `{shareable['state']}`, {shareable['duration_ms']} ms, "
        f"session `{shareable['session']}`, client_request_id `{shareable['client_request_id']}`, "
        f"tokens `{cell(shareable['token_usage'])}`, tags `{cell(shareable['tags'], 300)}`. "
        "Sanitized copy: [trace_examples/success_paper_result.json](trace_examples/success_paper_result.json).",
        "",
        *span_table(shareable),
        "",
    )
    assert shareable["session"] == session_id and shareable["client_request_id"] == turn1.turn_id
    assert shareable["tags"].get("git_sha") == git_sha and shareable["tags"].get("finish_reason") == turn1.finish_reason

follow_up = fetch_trace(turn2.trace_id)
if follow_up is not None:
    loaded = [s for s in sanitize_trace(follow_up)["spans"] if s["name"] == "memory_load"]
    md(
        f"Turn 2, trace `{turn2.trace_id}`: `memory_load` returned {cell(loaded[0]['outputs']) if loaded else 'no span'}; "
        f"the turn used {turn2.tools_used or 'no tools'} and finished as `{turn2.finish_reason}`. Answer: {cell(turn2.answer, 300)}",
        "",
    )

try:
    found = mlflow.search_traces(
        locations=[experiment.experiment_id], filter_string=f"tags.git_sha = '{git_sha}'", max_results=100
    )
    metadata = found.get("trace_metadata", [])
    in_session = [m for m in metadata if isinstance(m, dict) and m.get(SESSION_KEY) == session_id]
    md(
        f"`mlflow.search_traces(filter_string=\"tags.git_sha = '{git_sha}'\")` returned {len(found)} traces of this "
        f"code version, {len(in_session)} of them in session `{session_id}`.",
        "",
    )
except Exception as exc:  # noqa: BLE001 - search needs the warehouse and SELECT on the views; the traces are written either way
    logger.warning(f"trace search failed: {type(exc).__name__}: {exc}")
    md(
        f"Trace search by tag failed with `{type(exc).__name__}`: check `CAN USE` on warehouse `{cfg.warehouse_id}` "
        "and `SELECT` on the trace views (docs/trace_permissions.md).",
        "",
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## C. The reviewed cases through the checks and the judge

# COMMAND ----------

# mlflow.genai.evaluate switches on auto tracing for every supported library unless it was explicitly
# disabled. For the OpenAI client that adds a `Completions` span with the whole prompt under each
# `model_call`, and an `Embeddings` span with the query vector under each search (seen in the run of
# 2026-11-18): the opposite of recording a chosen digest. The agent's own spans are the record.
mlflow.openai.autolog(disable=True)

judge = evidence_fidelity_judge(f"databricks:/{cfg.llm_endpoint}")
scorers = [*CODE_CHECKS, judge]
check_names = [*(check.name for check in CODE_CHECKS), JUDGE_NAME]


def run_split(title: str, splits: tuple[str, ...]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Evaluate the cases of the given splits and add their table to the report."""
    cases = [case for case in load_cases(CASES) if case["split"] in splits]
    collected: dict[str, dict[str, Any]] = {}
    with mlflow.start_run(
        run_name=f"evidence-curator-{'-'.join(splits)}-{started_at:%Y%m%d-%H%M}", tags={"git_sha": git_sha}
    ):
        mlflow.log_params(
            {
                "cases_file": "eval/cases.yml",
                "splits": ",".join(splits),
                "n_cases": len(cases),
                "agent_model": cfg.llm_endpoint,
                "judge_model": cfg.llm_endpoint,
                "max_iterations": cfg.agent.max_iterations,
                "max_tool_calls": cfg.agent.max_tool_calls,
            }
        )
        results = mlflow.genai.evaluate(
            data=evaluation_rows(cases), predict_fn=make_predict_fn(new_agent, memory, collected), scorers=scorers
        )
    rows = case_results(results.result_df, collected, check_names)
    by_id = {case["id"]: case for case in cases}
    counts = tally(rows, check_names)
    logger.info(f"{title}: {counts}")
    md(
        f"## {title}",
        "",
        f"{len(cases)} cases from `eval/cases.yml` (splits: {', '.join(splits)}), MLflow run `{results.run_id}`. "
        "✓ pass, ✗ fail, ? undecided (the judge's `insufficient_evidence`, or a check that returned no value).",
        "",
        "| Case | Category | Finish | Tools | " + " | ".join(check_names) + " | Judge's rationale | Answer |",
        "| --- | --- | --- | --- | " + " | ".join("---" for _ in check_names) + " | --- | --- |",
    )
    for row in rows:
        out = collected.get(row["case_id"], {})
        marks = [{True: "✓", False: "✗", None: "?"}[passed(row["checks"][name]["value"])] for name in check_names]
        md(
            f"| {row['case_id']} | {by_id.get(row['case_id'], {}).get('category', '')} | {out.get('finish_reason', '')} | "
            f"{', '.join(out.get('tools') or []) or 'none'} | " + " | ".join(marks) + " | "
            f"{cell(row['checks'][JUDGE_NAME]['rationale'], 320)} | {cell(out.get('answer', ''), 320)} |"
        )
    md(
        "",
        "| Check | Pass | Fail | Undecided |",
        "| --- | ---: | ---: | ---: |",
        *[f"| `{name}` | {c['pass']} | {c['fail']} | {c['undecided']} |" for name, c in counts.items()],
        "",
    )
    failing_code = [
        f"{row['case_id']} `{name}`: {cell(row['checks'][name]['rationale'], 200)}"
        for row in rows
        for name in check_names[:-1]
        if passed(row["checks"][name]["value"]) is False
    ]
    if failing_code:
        md("Code checks that failed:", "", *[f"- {line}" for line in failing_code], "")
    shallow = superficial_passes(rows)
    md(
        "Cases a status check would pass and the judge fails (finished as an answer, trace state OK, expectation not "
        f"met): {', '.join(shallow) or 'none in this run'}.",
        "",
    )
    return rows, collected


dev_rows, dev_outputs = run_split("C. Evaluation: dev and regression cases", ("dev", "regression"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## D. One failure, read from its trace

# COMMAND ----------

regression_ids = [case["id"] for case in load_cases(CASES, "regression")]
failed = [row for row in dev_rows if any(passed(check["value"]) is False for check in row["checks"].values())]
chosen = next((r for r in failed if r["case_id"] in regression_ids), failed[0] if failed else None)
md("## D. A failure investigated", "")
if chosen is None:
    md(
        "No dev or regression case failed a check in this run. The failure this homework investigates is the one "
        "recorded on 2026-11-18 (docs/agent_log.md, V5), kept as case R1; "
        "its sanitized trace from the run that showed it is in `trace_examples/` if that run was made with tracing.",
        "",
    )
else:
    case_id = chosen["case_id"]
    out = dev_outputs.get(case_id, {})
    trace = fetch_trace(chosen["trace_id"])
    failed_checks = [name for name, check in chosen["checks"].items() if passed(check["value"]) is False]
    md(
        f"Case `{case_id}`, trace `{chosen['trace_id']}`. Failed: {', '.join(f'`{n}`' for n in failed_checks)}. "
        f"Finish `{out.get('finish_reason')}`; tools called: {', '.join(out.get('tools') or []) or 'none'}.",
        "",
        f"- Judge: {cell(chosen['checks'][JUDGE_NAME]['rationale'], 600)}",
        *[
            f"- `{name}`: {cell(chosen['checks'][name]['rationale'], 300)}"
            for name in failed_checks
            if name != JUDGE_NAME
        ],
        f"- Answer: {cell(out.get('answer', ''), 600)}",
        "",
    )
    if trace is not None:
        shareable = sanitize_trace(trace)
        target = EXAMPLES / f"failure_{case_id}.json"
        target.write_text(json.dumps(shareable, indent=2, ensure_ascii=False) + "\n")
        md(
            f"Sanitized trace: [trace_examples/{target.name}](trace_examples/{target.name}) "
            f"(state `{shareable['state']}`: the trace succeeded, the task did not).",
            "",
            *span_table(shareable, 520),
            "",
        )
    else:
        md("The trace was not readable within 90 s (ingestion delay); open it in the experiment by its ID.", "")

# COMMAND ----------

# MAGIC %md
# MAGIC ## E. Holdout

# COMMAND ----------

holdout_rows, _ = run_split("E. Holdout cases (not used to tune anything)", ("holdout",))

# COMMAND ----------

LOG = DOCS / "tracing_evaluation_log.md"
observations = preserve_observations(
    LOG,
    "_Filled in after the run: which step caused the failure in part D and why; where my reading of an answer "
    "differs from the judge's verdict or rationale; which expectation turned out ambiguous; what changed after "
    "inspection, what still fails, and what to test next._",
)
md("## Observations", "", observations, "")
LOG.write_text("\n".join(log) + "\n")
logger.info(f"\nwrote {LOG}")
