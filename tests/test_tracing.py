"""Tests of the tracing layer: the spans a turn produces, the context on a trace, the destination check, sharing.

The agent runs against the scripted model of test_agent.py and a throwaway MLflow store, so every
assertion is about what a real trace of this code contains. The Unity Catalog destination and the
grants are tested as decisions (which experiment is accepted, which statements are produced); the
live tables are exercised by notebooks/tracing_evaluation.py.
"""

import json
from types import SimpleNamespace
from typing import Any

import mlflow
import pytest
from mlflow.entities.trace_location import UnityCatalog
from test_agent import PASSAGE, StubClient, StubMemory, _answer, _calls, _search_tool, _tool_call

from evidence_curator import tracing
from evidence_curator.agent import EvidenceCuratorAgent
from evidence_curator.config import ProjectConfig
from evidence_curator.tools import ToolRegistry, resolve_therapy_tool

CFG = ProjectConfig(
    catalog="llmops_dev",
    schema="someone",
    volume="v",
    llm_endpoint="course_ops.gateway.chat",
    embedding_endpoint="e",
    embedding_service="s",
    experiment_path="/llmops/someone-dev",
    warehouse_id="wh123",
)


def _traced_turn(
    responses: list[SimpleNamespace],
    question: str = "What did SURMOUNT-OSA report for AHI?",
    **kwargs: Any,  # noqa: ANN401 - agent and chat keyword arguments
) -> tuple[Any, Any]:
    """Run one turn and read its trace back from the store."""
    registry = kwargs.pop("registry", None) or ToolRegistry().add(_search_tool([PASSAGE]), resolve_therapy_tool())
    chat_kwargs = {k: kwargs.pop(k) for k in ("session_id", "turn_id") if k in kwargs}
    agent = EvidenceCuratorAgent(StubClient(responses), "course_ops.gateway.chat", registry, **kwargs)  # type: ignore[arg-type]
    out = agent.chat(question, **chat_kwargs)
    trace = mlflow.get_trace(out.trace_id, flush=True)
    return out, trace


def _spans(trace: Any) -> dict[str, Any]:  # noqa: ANN401 - mlflow Trace
    return {span.name: span for span in sorted(trace.data.spans, key=lambda s: s.start_time_ns)}


# ----------------------------------------------------------------------------- the spans of a turn


def test_a_turn_is_one_trace_with_agent_model_and_tool_spans(trace_store: str) -> None:
    """Root AGENT span; one CHAT_MODEL span per model call; one TOOL span per executed tool, all children of the root."""
    out, trace = _traced_turn(
        [
            _calls(_tool_call("search_papers", {"query": "SURMOUNT-OSA AHI", "therapy": "tirzepatide"}, "call_1")),
            _answer("AHI fell by 25.3 events/h (PMC11111111, NCT05412004)."),
        ]
    )
    spans = sorted(trace.data.spans, key=lambda s: s.start_time_ns)
    assert [(s.name, s.span_type) for s in spans] == [
        ("evidence_curator.chat", "AGENT"),
        ("model_call", "CHAT_MODEL"),
        ("search_papers", "TOOL"),
        ("model_call", "CHAT_MODEL"),
    ]
    root = spans[0]
    assert root.parent_id is None and all(s.parent_id == root.span_id for s in spans[1:])
    assert root.inputs["question"].startswith("What did SURMOUNT-OSA") and root.inputs["turn_id"] == out.turn_id
    assert root.outputs["finish_reason"] == "answer" and root.outputs["tools"] == ["search_papers"]
    assert root.outputs["citations"] == ["PMC11111111", "NCT05412004"]
    tool = spans[2]
    assert tool.inputs == {"query": "SURMOUNT-OSA AHI", "therapy": "tirzepatide"}
    assert tool.outputs["results"][0]["pmcid"] == "PMC11111111"  # the evidence the model was given, recorded once
    assert trace.info.state == "OK" and out.trace_id == trace.info.trace_id


def test_model_spans_record_usage_and_a_digest_not_the_prompt(trace_store: str) -> None:
    """Token usage is on each model span and summed on the trace; the passage text is not copied into model spans."""
    _, trace = _traced_turn(
        [
            _calls(_tool_call("search_papers", {"query": "AHI"}, "call_1")),
            _answer("AHI fell by 25.3 events/h (PMC11111111)."),
        ]
    )
    calls = [s for s in trace.data.spans if s.name == "model_call"]
    calls.sort(key=lambda s: s.start_time_ns)
    assert calls[0].attributes["mlflow.chat.tokenUsage"] == {
        "input_tokens": 120,
        "output_tokens": 30,
        "total_tokens": 150,
    }
    assert calls[0].attributes["mlflow.llm.model"] == "course_ops.gateway.chat"
    assert calls[0].outputs["tool_calls"] == [{"name": "search_papers", "arguments": json.dumps({"query": "AHI"})}]
    assert calls[0].inputs["tools_offered"] == ["search_papers", "resolve_therapy"]
    second = calls[1].inputs["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
    assert second[3]["tool_call_id"] == "call_1" and "preview" not in second[3] and second[3]["chars"] > 0
    assert "25.3 events per hour" not in json.dumps(calls[1].inputs)
    assert trace.info.token_usage == {"input_tokens": 220, "output_tokens": 50, "total_tokens": 270}


def test_session_request_and_release_are_on_the_trace(trace_store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The session is trace metadata, the turn is the client request ID, the release is three tags plus the outcome."""
    monkeypatch.setenv("GIT_SHA", "abc1234")
    monkeypatch.setenv("MODEL_SERVING_ENDPOINT_NAME", "evidence-curator-dev")
    monkeypatch.setenv("MODEL_VERSION", "7")
    memory = StubMemory()
    out, trace = _traced_turn([_answer("a")], memory=memory, session_id="s-1", turn_id="turn-1")
    assert trace.info.trace_metadata[tracing.SESSION_KEY] == "s-1"
    assert trace.info.client_request_id == "turn-1" == out.turn_id
    tags = trace.info.tags
    assert (tags["git_sha"], tags["deployment_name"], tags["model_version"]) == ("abc1234", "evidence-curator-dev", "7")
    assert tags["finish_reason"] == "answer"
    spans = _spans(trace)
    assert spans["memory_load"].span_type == "MEMORY" and spans["memory_load"].outputs["messages"] == 0
    assert spans["memory_save"].span_type == "MEMORY" and spans["memory_save"].outputs == {"rows_written": 2}
    found = mlflow.search_traces(locations=[trace_store], filter_string="tags.git_sha = 'abc1234'")
    assert trace.info.trace_id in set(found["trace_id"])


def test_release_tags_fall_back_to_local(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without deployment variables a trace says it came from a local run rather than naming a release."""
    for name in ("GIT_SHA", "DATABRICKS_APP_NAME", "MODEL_SERVING_ENDPOINT_NAME", "MODEL_VERSION"):
        monkeypatch.delenv(name, raising=False)
    assert tracing.release_tags() == {"git_sha": "local", "deployment_name": "local", "model_version": "local"}
    monkeypatch.setenv("DATABRICKS_APP_NAME", "app")
    monkeypatch.setenv("MODEL_SERVING_ENDPOINT_NAME", "endpoint")
    assert tracing.release_tags()["deployment_name"] == "app"


def test_a_turn_without_a_session_has_no_session_metadata_and_no_memory_spans(trace_store: str) -> None:
    """No session ID: nothing is grouped and memory is not touched."""
    _, trace = _traced_turn([_answer("a")])
    assert tracing.SESSION_KEY not in trace.info.trace_metadata
    assert [s.name for s in trace.data.spans if s.name.startswith("memory")] == []


# ----------------------------------------------------------------------------- failures in a trace


def test_a_tool_error_marks_its_span_while_the_turn_succeeds(trace_store: str) -> None:
    """A rejected tool request is an ERROR span with the structured error; the trace is OK because the turn went on."""
    out, trace = _traced_turn(
        [
            _calls(_tool_call("search_papers", {"query": "x", "num_results": "five"}, "call_1")),
            _answer("I could not search."),
        ]
    )
    tool = _spans(trace)["search_papers"]
    assert tool.status.status_code.value == "ERROR" and "must be a integer" in tool.outputs["error"]
    assert trace.info.state == "OK" and out.finish_reason == "answer"


def test_the_limit_result_is_a_successful_trace_tagged_limit(trace_store: str) -> None:
    """A turn stopped by the budget finishes without an error: only the finish_reason tag tells it apart."""
    out, trace = _traced_turn(
        [_calls(_tool_call("search_papers", {"query": "a"}, "c1")), _answer("Partial: one search only.")],
        max_iterations=2,
    )
    assert out.finish_reason == "limit" and trace.info.state == "OK"
    assert trace.info.tags["finish_reason"] == "limit"
    assert _spans(trace)["evidence_curator.chat"].outputs["finish_reason"] == "limit"


def test_a_model_failure_is_an_error_trace(trace_store: str) -> None:
    """When the model call raises, the exception propagates and the trace records where it happened."""
    registry = ToolRegistry().add(_search_tool([PASSAGE]))
    agent = EvidenceCuratorAgent(StubClient([]), "course_ops.gateway.chat", registry)  # type: ignore[arg-type]
    with pytest.raises(AssertionError, match="more times than scripted"):
        agent.chat("anything", turn_id="turn-err")
    found = mlflow.search_traces(locations=[trace_store], return_type="list", flush=True)
    failed = next(t for t in found if t.info.client_request_id == "turn-err")
    assert failed.info.state == "ERROR"
    assert _spans(failed)["model_call"].status.status_code.value == "ERROR"


# ----------------------------------------------------------------------------- the destination


def _experiment(location: object, experiment_id: str = "42") -> SimpleNamespace:
    return SimpleNamespace(experiment_id=experiment_id, name=CFG.experiment_path, trace_location=location)


def test_configure_creates_a_missing_experiment_with_the_uc_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """No experiment yet: it is created bound to the environment's catalog and schema, and the warehouse is set."""
    calls: list[dict[str, Any]] = []
    monkeypatch.delenv("MLFLOW_TRACING_SQL_WAREHOUSE_ID", raising=False)
    monkeypatch.setattr(mlflow, "get_experiment_by_name", lambda name: None)
    monkeypatch.setattr(mlflow, "set_experiment", lambda **kw: calls.append(kw) or _experiment(kw["trace_location"]))
    tracing.configure_tracing(CFG)
    location = calls[0]["trace_location"]
    assert calls[0]["experiment_name"] == "/llmops/someone-dev"
    assert (location.catalog_name, location.schema_name, location.table_prefix) == ("llmops_dev", "someone", "llmops")
    import os

    assert os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] == "wh123"


def test_configure_uses_an_experiment_bound_to_this_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """An experiment already bound to this environment is selected by ID, whatever its prefix, and not re-bound."""
    bound = UnityCatalog(catalog_name="llmops_dev", schema_name="someone", table_prefix="custom")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(mlflow, "get_experiment_by_name", lambda name: _experiment(bound))
    monkeypatch.setattr(mlflow, "set_experiment", lambda **kw: calls.append(kw) or _experiment(bound))
    experiment = tracing.configure_tracing(CFG)
    assert calls == [{"experiment_id": "42"}]
    assert tracing.bound_prefix(experiment) == "custom"


@pytest.mark.parametrize(
    ("location", "fragment"),
    [
        (None, "not bound to Unity Catalog"),
        (UnityCatalog(catalog_name="llmops_prd", schema_name="someone", table_prefix="llmops"), "llmops_prd.someone"),
    ],
)
def test_configure_refuses_an_unbound_or_foreign_experiment(
    monkeypatch: pytest.MonkeyPatch, location: object, fragment: str
) -> None:
    """A workspace-stored experiment, or one writing to another environment, stops the run instead of being converted."""
    monkeypatch.setattr(mlflow, "get_experiment_by_name", lambda name: _experiment(location))
    monkeypatch.setattr(mlflow, "set_experiment", lambda **kw: pytest.fail("must not select or bind"))
    with pytest.raises(ValueError, match=fragment):
        tracing.configure_tracing(CFG)


def test_trace_objects_and_grants() -> None:
    """Tables get SELECT and MODIFY for a writer, views SELECT; a reader gets SELECT only; parents get USE."""
    listing = [
        SimpleNamespace(name="llmops_otel_spans", table_type=SimpleNamespace(value="MANAGED")),
        SimpleNamespace(name="llmops_trace_unified", table_type=SimpleNamespace(value="VIEW")),
        SimpleNamespace(name="paper_chunks", table_type=SimpleNamespace(value="MANAGED")),
    ]
    objects = tracing.trace_objects(listing)
    assert [(o.name, o.is_view) for o in objects] == [("llmops_otel_spans", False), ("llmops_trace_unified", True)]
    writer = tracing.grant_statements(CFG, objects, "1234-app-id", writer=True)
    assert writer == [
        "GRANT USE CATALOG ON CATALOG `llmops_dev` TO `1234-app-id`",
        "GRANT USE SCHEMA ON SCHEMA `llmops_dev`.`someone` TO `1234-app-id`",
        "GRANT SELECT, MODIFY ON TABLE `llmops_dev`.`someone`.`llmops_otel_spans` TO `1234-app-id`",
        "GRANT SELECT ON TABLE `llmops_dev`.`someone`.`llmops_trace_unified` TO `1234-app-id`",
    ]
    reader = tracing.grant_statements(CFG, objects, "reviewer@example.com", writer=False, parents=False)
    assert all(statement.startswith("GRANT SELECT ON TABLE") for statement in reader) and len(reader) == 2
    with pytest.raises(ValueError, match="not a principal"):
        tracing.grant_statements(CFG, objects, "x`; DROP TABLE t; --", writer=True)


# ----------------------------------------------------------------------------- sharing a trace


def test_sanitize_masks_identities_and_bounds_values(trace_store: str) -> None:
    """A shareable trace keeps the span tree and outcome; users, hosts, credentials and long text do not leave."""
    long_passage = {"pmcid": "PMC11111111", "nct_ids": ["NCT05412004"], "text": "weight " * 400}
    registry = ToolRegistry().add(_search_tool([long_passage]))
    _, trace = _traced_turn(
        [
            _calls(_tool_call("search_papers", {"query": "ask jane.doe@example.com"}, "c1")),
            _answer("See https://dbc-e81ca4d2-f6bd.cloud.databricks.com/x, token Bearer abcdefghijklmnop123456."),
        ],
        registry=registry,
        session_id=None,
    )
    shared = tracing.sanitize_trace(trace)
    text = json.dumps(shared)
    assert "jane.doe" not in text and "dbc-e81ca4d2" not in text and "abcdefghijklmnop" not in text
    assert "<user>" in text and "https://<workspace>" in text and "<credential>" in text
    assert [s["name"] for s in shared["spans"]] == [
        "evidence_curator.chat",
        "model_call",
        "search_papers",
        "model_call",
    ]
    assert [s["parent"] for s in shared["spans"]] == [None, 0, 0, 0]
    assert shared["state"] == "OK" and shared["tags"]["finish_reason"] == "answer"
    assert not any(key.startswith("mlflow.artifact") for key in shared["tags"])
    passage_text = shared["spans"][2]["outputs"]["results"][0]["text"]
    assert len(passage_text) <= tracing.SANITIZED_VALUE_CHARS and passage_text.endswith("…")
    rows = tracing.span_rows(shared)
    assert rows[0][0] == "evidence_curator.chat" and rows[2][0].endswith("└ search_papers") and rows[2][1] == "TOOL"


def test_sanitize_reads_json_text_as_structure_and_collapses_vectors() -> None:
    """Unity Catalog returns span values as JSON text; they are bounded field by field, and an embedding is a count."""
    stored = json.dumps({"query": "x", "results": [{"pmcid": "PMC1", "text": "t" * 2000}], "embedding": [0.5] * 1024})
    shared = tracing._sanitized(stored, 100)
    assert shared["query"] == "x" and shared["embedding"] == "[1024 numbers]"
    assert shared["results"][0]["pmcid"] == "PMC1" and len(shared["results"][0]["text"]) == 100
    assert tracing._sanitized("{not json", 100) == "{not json"
    assert tracing._sanitized([1, 2, 3], 100) == [1, 2, 3]  # a short list of numbers is kept


# ----------------------------------------------------------------------------- reading a trace back


def test_wait_for_trace_returns_the_trace_or_none_when_it_never_arrives(trace_store: str) -> None:
    """A stored trace is returned with its spans; no ID, or an ID nothing was written under, is None after the wait."""
    out, _ = _traced_turn([_answer("I search 24 papers and 30 trial records.")], question="What can you do?")
    found = tracing.wait_for_trace(out.trace_id, wait_s=10, poll_s=0.1)
    assert found is not None and [s.name for s in found.data.spans][0] == "evidence_curator.chat"
    assert tracing.wait_for_trace(None) is None
    assert tracing.wait_for_trace("tr-0000000000000000000000000000dead", wait_s=0.2, poll_s=0.1) is None
