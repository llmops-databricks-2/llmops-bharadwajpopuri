"""MLflow tracing for the Evidence Curator: where traces go, what a trace carries, and how one is shared.

Three concerns of lecture 4 live here so the agent loop stays readable:

- **The destination.** Traces of a GenAI application hold user questions, retrieved passages and
  answers, so they are stored in Unity Catalog tables (governed by data privileges) rather than in
  the workspace experiment. `configure_tracing` selects the experiment of the environment and
  checks that it is bound to this environment's catalog and schema. It never converts an
  experiment that is bound elsewhere or not bound at all: a UC binding is permanent, so that is a
  decision for a person, not a side effect of running a notebook.
- **The context on every trace.** `release_tags` names the code and deployment that produced a
  trace (the same environment variables the course agent reads, with `local` fallbacks), so two
  releases can be compared and a failure can be tied to a commit.
- **What leaves the tables.** `sanitize_trace` reduces a trace to what a reviewer needs (the span
  tree with types, status, timings, bounded inputs and outputs) and masks identities and hosts, so
  an example can be attached to a pull request.

The intended access to the trace tables is written down in docs/trace_permissions.md;
`grant_statements` produces the SQL it lists, so the document and the code cannot drift apart.
"""

import json
import os
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import mlflow
from mlflow.entities import Experiment, Trace
from mlflow.entities.trace_location import UnityCatalog

from evidence_curator.config import ProjectConfig

TABLE_PREFIX = "llmops"  # the prefix the course provisioned the trace tables with (notebook 4.0)
SESSION_KEY = "mlflow.trace.session"  # trace metadata key MLflow groups a conversation by
PREVIEW_CHARS = 240
SANITIZED_VALUE_CHARS = 700

_EMAIL = re.compile(r"[A-Za-z0-9._+-]+(?:@|%40)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_HOST = re.compile(r"https?://[A-Za-z0-9.-]+\.(?:cloud\.databricks\.com|azuredatabricks\.net|gcp\.databricks\.com)")
_SECRET = re.compile(r"(?i)\b(bearer\s+[A-Za-z0-9._-]{12,}|dapi[a-f0-9]{16,}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9._-]+)")


# ---------------------------------------------------------------------- destination


def trace_location(cfg: ProjectConfig, table_prefix: str = TABLE_PREFIX) -> UnityCatalog:
    """Return the Unity Catalog location of this environment's traces."""
    return UnityCatalog(catalog_name=cfg.catalog, schema_name=cfg.schema, table_prefix=table_prefix)


def configure_tracing(cfg: ProjectConfig, table_prefix: str = TABLE_PREFIX) -> Experiment:
    """Select the environment's experiment and make sure its traces go to this environment's schema.

    Creates the experiment with the UC binding when it does not exist. When it exists, its binding
    must already point at `cfg.catalog`.`cfg.schema`; an experiment bound elsewhere, or not bound,
    stops the run with the facts rather than being converted. The SQL warehouse ID is set in this
    process because trace search on UC storage runs through a warehouse.
    """
    os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
    wanted = trace_location(cfg, table_prefix)
    existing = mlflow.get_experiment_by_name(cfg.experiment_path)
    if existing is None:
        return mlflow.set_experiment(experiment_name=cfg.experiment_path, trace_location=wanted)
    bound = getattr(existing, "trace_location", None)
    if not isinstance(bound, UnityCatalog):
        raise ValueError(
            f"Experiment {cfg.experiment_path} exists but is not bound to Unity Catalog trace storage. "
            "Binding is permanent: bind it deliberately (mlflow.set_experiment(experiment_name=..., "
            "trace_location=...)) or configure another experiment_path in project_config.yml."
        )
    if (bound.catalog_name, bound.schema_name) != (cfg.catalog, cfg.schema):
        raise ValueError(
            f"Experiment {cfg.experiment_path} stores traces in {bound.catalog_name}.{bound.schema_name}, "
            f"not in {cfg.catalog}.{cfg.schema}. Configure another experiment_path for this environment."
        )
    return mlflow.set_experiment(experiment_id=existing.experiment_id)


def bound_prefix(experiment: Experiment, default: str = TABLE_PREFIX) -> str:
    """Return the table prefix an experiment's traces are stored under."""
    location = getattr(experiment, "trace_location", None)
    return getattr(location, "table_prefix", None) or default


# ---------------------------------------------------------------------- permissions


@dataclass(frozen=True)
class TraceObject:
    """One table or view of the trace store."""

    name: str
    is_view: bool


def trace_objects(tables: Iterable[Any], table_prefix: str = TABLE_PREFIX) -> list[TraceObject]:
    """Pick the trace tables and views out of a schema listing (`WorkspaceClient().tables.list`)."""
    found = []
    for table in tables:
        name = getattr(table, "name", None) or ""
        if not name.startswith(f"{table_prefix}_"):
            continue
        kind = str(getattr(getattr(table, "table_type", None), "value", getattr(table, "table_type", "")))
        found.append(TraceObject(name=name, is_view="VIEW" in kind.upper()))
    return sorted(found, key=lambda o: o.name)


def grant_statements(
    cfg: ProjectConfig, objects: Iterable[TraceObject], principal: str, writer: bool, parents: bool = True
) -> list[str]:
    """Build the GRANT statements for one principal on the trace store.

    A writer (the identity the agent runs as) needs explicit SELECT and MODIFY on the tables and
    SELECT on the views: ALL PRIVILEGES on the schema does not cover trace ingestion (lecture 4).
    A reader gets SELECT only. Both need USE CATALOG and USE SCHEMA on the parents, and whoever
    searches traces also needs CAN USE on the SQL warehouse, which is a workspace permission and
    not a SQL grant.
    """
    if not re.fullmatch(r"[A-Za-z0-9@._+ -]+", principal or ""):
        raise ValueError(f"not a principal name: {principal!r}")
    statements = []
    if parents:
        statements.append(f"GRANT USE CATALOG ON CATALOG `{cfg.catalog}` TO `{principal}`")
        statements.append(f"GRANT USE SCHEMA ON SCHEMA `{cfg.catalog}`.`{cfg.schema}` TO `{principal}`")
    for obj in objects:
        privileges = "SELECT, MODIFY" if writer and not obj.is_view else "SELECT"
        statements.append(f"GRANT {privileges} ON TABLE `{cfg.catalog}`.`{cfg.schema}`.`{obj.name}` TO `{principal}`")
    return statements


# ---------------------------------------------------------------------- context on a trace


def release_tags() -> dict[str, str]:
    """Name the code and deployment behind a trace; `local` when run from a laptop or a notebook.

    A deployment supplies GIT_SHA and MODEL_VERSION and Databricks sets DATABRICKS_APP_NAME (an app)
    or MODEL_SERVING_ENDPOINT_NAME (Model Serving). A trace tagged `local` is traceable to a person
    and a time, not to a release.
    """
    return {
        "git_sha": os.getenv("GIT_SHA", "local"),
        "deployment_name": os.getenv("DATABRICKS_APP_NAME", os.getenv("MODEL_SERVING_ENDPOINT_NAME", "local")),
        "model_version": os.getenv("MODEL_VERSION", "local"),
    }


def preview(text: object, limit: int = PREVIEW_CHARS) -> str:
    """One bounded line of a value, for span inputs and outputs that should not carry whole prompts."""
    line = " ".join(str(text if text is not None else "").split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def message_digest(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Describe the messages of a model call without copying them: role, size, and a preview.

    The passages a model call received are already recorded once, on the tool span that fetched
    them; repeating every prompt on every model span would multiply the stored text by the number
    of iterations. The digest is enough to see what the call was given and in which order.
    """
    digest = []
    for message in messages:
        content = message.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
        entry: dict[str, Any] = {"role": message.get("role"), "chars": len(text or "")}
        if message.get("role") in ("user", "assistant") and text:
            entry["preview"] = preview(text)
        if message.get("tool_calls"):
            entry["tool_calls"] = [call["function"]["name"] for call in message["tool_calls"]]
        if message.get("tool_call_id"):
            entry["tool_call_id"] = message["tool_call_id"]
        digest.append(entry)
    return digest


def tool_output(result: str) -> object:
    """Record a tool result as structured data when it is JSON, so the trace UI can show its fields."""
    try:
        return json.loads(result)
    except (TypeError, json.JSONDecodeError):
        return result


# ---------------------------------------------------------------------- reading a trace back


def wait_for_trace(trace_id: str | None, wait_s: float = 90.0, poll_s: float = 5.0) -> Trace | None:
    """Read a trace back from the store, allowing for the delay before spans appear in the Unity Catalog tables.

    Returns None when the trace cannot be read within `wait_s`: a missing ID, a trace that was never
    written (the writer lacks `MODIFY` on the tables) or a reader without `SELECT` all look the same
    from here, which is why the release check treats None as a failure and names the three causes.
    """
    if not trace_id:
        return None
    mlflow.flush_trace_async_logging()
    deadline = time.monotonic() + wait_s
    while True:
        try:
            trace = mlflow.get_trace(trace_id, silent=True)
        except Exception:  # noqa: BLE001 - not there yet, or not readable; the caller decides what None means
            trace = None
        if trace is not None and trace.data.spans:
            return trace
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll_s)


# ---------------------------------------------------------------------- sharing a trace


def mask(text: str) -> str:
    """Replace identities, workspace hosts and anything shaped like a credential."""
    text = _SECRET.sub("<credential>", text)
    text = _EMAIL.sub("<user>", text)
    return _HOST.sub("https://<workspace>", text)


def _sanitized(value: object, limit: int) -> object:
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        # Unity Catalog storage returns span inputs and outputs as JSON text: read it back as structure,
        # so values are bounded one by one instead of the whole document being cut mid-field.
        if value[:1] in ("{", "["):
            try:
                return _sanitized(json.loads(value), limit)
            except json.JSONDecodeError:
                pass
        text = mask(value)
        return text if len(text) <= limit else text[: limit - 1] + "…"
    if isinstance(value, Mapping):
        return {mask(str(k)): _sanitized(v, limit) for k, v in value.items()}
    if isinstance(value, list | tuple):
        if len(value) > 8 and all(isinstance(v, int | float) and not isinstance(v, bool) for v in value):
            return f"[{len(value)} numbers]"  # an embedding vector explains nothing to a reader
        kept = [_sanitized(v, limit) for v in value[:6]]
        if len(value) > 6:
            kept.append(f"… {len(value) - 6} more")
        return kept
    return _sanitized(str(value), limit)


def sanitize_trace(trace: Trace, value_chars: int = SANITIZED_VALUE_CHARS) -> dict[str, Any]:
    """Reduce a trace to a shareable example: metadata, tags, and the span tree with bounded values.

    Kept: what explains the outcome (span names and types, status, duration, parent, bounded inputs
    and outputs, token usage). Dropped or masked: user names, the workspace host, artifact paths,
    source paths, anything shaped like a credential, and text beyond `value_chars` per value.
    """
    info = trace.info
    spans = sorted(trace.data.spans, key=lambda s: s.start_time_ns)
    ids = {span.span_id: index for index, span in enumerate(spans)}
    metadata = dict(info.trace_metadata or {})
    kept_tags = {
        k: mask(str(v)) for k, v in (info.tags or {}).items() if not k.startswith("mlflow.") or k == "mlflow.traceName"
    }
    return {
        "trace_id": info.trace_id,
        "client_request_id": info.client_request_id,
        "state": str(getattr(info.state, "value", info.state)),
        "duration_ms": info.execution_duration,
        "session": metadata.get(SESSION_KEY),
        "token_usage": getattr(info, "token_usage", None),
        "tags": kept_tags,
        "spans": [
            {
                "index": ids[span.span_id],
                "parent": ids.get(span.parent_id),
                "name": span.name,
                "type": span.span_type,
                "status": str(getattr(span.status.status_code, "value", span.status.status_code)),
                "duration_ms": round((span.end_time_ns - span.start_time_ns) / 1e6, 1) if span.end_time_ns else None,
                "inputs": _sanitized(span.inputs, value_chars),
                "outputs": _sanitized(span.outputs, value_chars),
                "attributes": {
                    k: _sanitized(v, value_chars)
                    for k, v in (span.attributes or {}).items()
                    if not k.startswith("mlflow.span") and k != "mlflow.traceRequestId"
                },
            }
            for span in spans
        ],
    }


def span_rows(sanitized: Mapping[str, Any], summary_chars: int = 260) -> list[tuple[str, str, str, str, str]]:
    """Flatten a sanitized trace to (indented name, type, status, milliseconds, summary) rows for a table."""
    spans = sanitized["spans"]
    depth: dict[int, int] = {}
    rows = []
    for span in spans:
        level = 0 if span["parent"] is None else depth.get(span["parent"], 0) + 1
        depth[span["index"]] = level
        summary = json.dumps({"in": span["inputs"], "out": span["outputs"]}, ensure_ascii=False, default=str)
        rows.append(
            (
                "  " * level + ("└ " if level else "") + span["name"],
                str(span["type"]),
                span["status"],
                "" if span["duration_ms"] is None else str(span["duration_ms"]),
                preview(summary, summary_chars),
            )
        )
    return rows
