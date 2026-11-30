"""Tests of the monitoring layer: what is selected, what a stored trace yields, what the checks say, what the view reads.

Traces are real: the agent runs against the scripted model of test_agent.py and a throwaway MLflow
store, the checks run through `mlflow.genai.evaluate` on those stored traces, and the feedback is
read back from the same trace. What cannot run here is the SQL: the warehouse and the Unity Catalog
trace tables exist only in the workspace, so the statements are tested as text (which tables, which
filters, which columns) and `run_sql` against a scripted Statement Execution API. The live tables
are exercised by notebooks/agent_monitoring.py.
"""

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import mlflow
import pytest
from databricks.sdk.service.sql import StatementState
from mlflow.entities import Feedback
from test_agent import PASSAGE, StubClient, StubMemory, _answer, _calls, _search_tool, _tool_call

from evidence_curator import monitoring
from evidence_curator.agent import EvidenceCuratorAgent
from evidence_curator.config import ProjectConfig
from evidence_curator.evaluation import GATE_CHECKS, load_cases, passed
from evidence_curator.tools import ToolInfo, ToolRegistry, function_spec, resolve_therapy_tool

CFG = ProjectConfig(
    catalog="llmops_dev",
    schema="someone",
    volume="v",
    llm_endpoint="course_ops.gateway.chat",
    embedding_endpoint="e",
    embedding_service="s",
    experiment_path="/llmops/someone-dev",
    warehouse_id="wh123",
    agent_app_name="curator-someone-dev",
)
APP = "curator-someone-dev"


def _failing_tool() -> ToolInfo:
    def query_trials(question: str) -> str:
        return '{"error": "Genie did not answer", "hint": "try again"}'

    spec = function_spec("query_trials", "Ask the registry.", {"question": {"type": "string"}}, ["question"])
    return ToolInfo(name="query_trials", spec=spec, exec_fn=query_trials)


def _turn(
    responses: list[SimpleNamespace],
    question: str = "What did SURMOUNT-OSA report for AHI?",
    **kwargs: Any,  # noqa: ANN401 - agent and chat keyword arguments
) -> Any:  # noqa: ANN401 - an mlflow Trace
    """Run one turn of the real agent and read its trace back from the store."""
    registry = ToolRegistry().add(_search_tool([PASSAGE]), _failing_tool(), resolve_therapy_tool())
    chat_kwargs = {k: kwargs.pop(k) for k in ("session_id", "turn_id") if k in kwargs}
    agent = EvidenceCuratorAgent(StubClient(responses), "course_ops.gateway.chat", registry, **kwargs)  # type: ignore[arg-type]
    out = agent.chat(question, **chat_kwargs)
    return mlflow.get_trace(out.trace_id, flush=True)


def _searched(answer: str, **kwargs: Any) -> Any:  # noqa: ANN401
    return _turn([_calls(_tool_call("search_papers", {"query": "SURMOUNT-OSA AHI"}, "c1")), _answer(answer)], **kwargs)


# ----------------------------------------------------------------------------- a stored trace as a turn


def test_a_stored_trace_yields_what_the_checks_of_lecture_4_are_given(trace_store: str) -> None:
    """Question, answer and finish reason from the agent's span; the evidence from the tool spans; no history."""
    turn = monitoring.turn_from_trace(_searched("AHI fell by 25.3 events/h (PMC11111111, NCT05412004)."))
    assert turn["question"].startswith("What did SURMOUNT-OSA") and turn["answer"].startswith("AHI fell by 25.3")
    assert (turn["finish_reason"], turn["tools"], turn["tool_errors"]) == ("answer", ["search_papers"], [])
    assert "PMC11111111" in turn["evidence"] and "25.3 events per hour" in turn["evidence"]
    assert (turn["history_loaded"], turn["history_citations"]) == (0, None)  # no session: nothing was replayed
    assert turn["trace_id"].startswith("tr-")


def test_a_failed_tool_is_named_and_the_turn_is_still_read(trace_store: str) -> None:
    """A tool that returned an error marks its span ERROR while the turn goes on: the adapter reports both."""
    trace = _turn(
        [
            _calls(_tool_call("query_trials", {"question": "enrollment of SURMOUNT-OSA"}, "c1")),
            _answer("I could not retrieve registry information for that trial."),
        ]
    )
    turn = monitoring.turn_from_trace(trace)
    assert turn["tools"] == ["query_trials"] and turn["tool_errors"] == ["query_trials"]
    assert turn["finish_reason"] == "answer" and "Genie did not answer" in turn["evidence"]


def test_a_follow_up_records_which_identifiers_its_history_named_and_not_its_text(trace_store: str) -> None:
    """The memory span carries the PMCIDs and NCT IDs of the replayed messages, so a citation check can use them."""
    memory = StubMemory(
        history=[
            {"role": "user", "content": "What did STEP 5 report?"},
            {"role": "assistant", "content": "Weight fell by 15.2% over two years (PMC9556320, NCT03693430)."},
        ]
    )
    trace = _turn(
        [_answer("That trial is NCT03693430.")], question="Which trial was that?", memory=memory, session_id="s"
    )
    loaded = next(span for span in trace.data.spans if span.name == "memory_load")
    assert loaded.outputs == {"messages": 2, "roles": ["user", "assistant"], "citations": ["PMC9556320", "NCT03693430"]}
    assert "15.2%" not in str(loaded.outputs)
    turn = monitoring.turn_from_trace(trace)
    assert (turn["history_loaded"], turn["history_citations"]) == (2, ["PMC9556320", "NCT03693430"])


def test_inputs_and_outputs_stored_as_json_text_are_read_as_structure() -> None:
    """Unity Catalog storage can return a span's inputs and outputs as JSON text; the adapter reads both forms."""

    def span(name: str, kind: str, start: int, inputs: object, outputs: object, code: str = "OK") -> SimpleNamespace:
        status = SimpleNamespace(status_code=SimpleNamespace(value=code))
        return SimpleNamespace(
            name=name, span_type=kind, start_time_ns=start, inputs=inputs, outputs=outputs, status=status
        )

    trace = SimpleNamespace(
        info=SimpleNamespace(trace_id="trace:/llmops_dev.someone.llmops/abc"),
        data=SimpleNamespace(
            spans=[
                span("search_papers", "TOOL", 3, '{"query": "q"}', '{"results": [{"pmcid": "PMC1234567"}]}', "ERROR"),
                span("invoke_handler", "UNKNOWN", 1, "{}", "{}"),
                span(
                    "evidence_curator.chat",
                    "AGENT",
                    2,
                    '{"question": "q?"}',
                    '{"answer": "a (PMC1234567)", "finish_reason": "limit", "history_loaded": 4}',
                ),
            ]
        ),
    )
    turn = monitoring.turn_from_trace(trace)  # type: ignore[arg-type]
    assert (turn["question"], turn["answer"], turn["finish_reason"]) == ("q?", "a (PMC1234567)", "limit")
    assert turn["tools"] == ["search_papers"] == turn["tool_errors"] and "PMC1234567" in turn["evidence"]
    assert turn["history_loaded"] == 4 and turn["history_citations"] is None


def test_a_trace_that_is_not_a_turn_of_this_agent_is_refused() -> None:
    """Without the agent's span there is nothing to score: an error, not a silent pass."""
    other = SimpleNamespace(info=SimpleNamespace(trace_id="t"), data=SimpleNamespace(spans=[]))
    with pytest.raises(ValueError, match="evidence_curator.chat"):
        monitoring.turn_from_trace(other)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- the checks on stored traces


def test_the_production_checks_are_the_release_gate_under_the_same_names() -> None:
    """One definition of each invariant: what gates a release is what every production trace is held to."""
    assert tuple(check.name for check in monitoring.LIVE_CODE_SCORERS) == GATE_CHECKS == monitoring.LIVE_CODE_CHECKS
    assert monitoring.MARKER_CHECK in monitoring.LIVE_CODE_CHECKS
    assert monitoring.LIVE_CHECKS == ("completed", "citations_from_evidence", "evidence_support")
    assert (
        "{{ inputs }}" in monitoring.LIVE_JUDGE_INSTRUCTIONS and "{{ outputs }}" in monitoring.LIVE_JUDGE_INSTRUCTIONS
    )
    assert "{{ expectations }}" not in monitoring.LIVE_JUDGE_INSTRUCTIONS  # nobody wrote a case for a live request


def test_evaluating_stored_traces_writes_feedback_on_the_original_traces(trace_store: str) -> None:
    """No predict_fn: the traces are the data, the feedback lands on them, and an invented citation is caught."""
    good = _searched("AHI fell by 25.3 events/h (PMC11111111, NCT05412004).")
    invented = _searched("AHI fell by 30 events/h (PMC9999999).")
    asked: list[dict[str, Any]] = []

    def stand_in_judge(inputs: dict[str, Any], outputs: dict[str, Any]) -> Feedback:
        asked.append({"inputs": inputs, "outputs": outputs})
        verdict = "yes" if "25.3" in outputs["answer"] else "no"
        return Feedback(name=monitoring.LIVE_JUDGE_NAME, value=verdict, rationale=f"stand-in: {verdict}")

    judge = monitoring.evidence_support_scorer("databricks:/unused", judge=stand_in_judge)
    mlflow.genai.evaluate(data=[good], scorers=[judge])  # the sample first, as the notebook does
    result = mlflow.genai.evaluate(data=[good, invented], scorers=monitoring.LIVE_CODE_SCORERS)

    assert set(result.result_df["trace_id"]) == {good.info.trace_id, invented.info.trace_id}  # no copies were made
    on_good = {name: value for name, value, _, _ in monitoring.feedback_rows(mlflow.get_trace(good.info.trace_id))}
    assert on_good == {"completed": "True", "citations_from_evidence": "True", "evidence_support": "yes"}
    rows = monitoring.feedback_rows(mlflow.get_trace(invented.info.trace_id))
    on_invented = {name: (value, rationale) for name, value, _, rationale in rows}
    assert set(on_invented) == {"completed", "citations_from_evidence"}  # the judge saw only its sample
    assert passed(on_invented["completed"][0]) is True  # it finished normally, which is all `completed` asks
    assert passed(on_invented["citations_from_evidence"][0]) is False
    assert "PMC9999999" in on_invented["citations_from_evidence"][1]
    # The judge was handed the turn rebuilt from the trace: the evidence, not the Responses payload of the root span.
    assert asked[0]["inputs"] == {"question": "What did SURMOUNT-OSA report for AHI?", "history_messages": 0}
    assert set(asked[0]["outputs"]) == {"answer", "tools", "tool_errors", "evidence"}
    assert "25.3 events per hour" in asked[0]["outputs"]["evidence"]


def test_a_follow_up_may_cite_what_an_earlier_turn_established(trace_store: str) -> None:
    """An identifier from the replayed history is known; without the recorded history the check declines to decide."""
    memory = StubMemory(history=[{"role": "assistant", "content": "STEP 5 is NCT03693430 (PMC9556320)."}])
    follow_up = _turn([_answer("It enrolled 304 (NCT03693430).")], question="How many?", memory=memory, session_id="s")
    feedback = monitoring.citations_live(trace=follow_up)
    assert feedback is not None and feedback.value is True

    invented = _turn([_answer("See PMC7777777.")], question="And?", memory=memory, session_id="s")
    feedback = monitoring.citations_live(trace=invented)
    assert feedback is not None and feedback.value is False and "PMC7777777" in feedback.rationale

    # A trace written before the history's identifiers were recorded: the same answer cannot be judged from it.
    before = SimpleNamespace(info=follow_up.info, data=SimpleNamespace(spans=list(follow_up.data.spans)))
    stripped = []
    for span in before.data.spans:
        if span.name == "memory_load":
            span = SimpleNamespace(
                name=span.name,
                span_type=span.span_type,
                start_time_ns=span.start_time_ns,
                inputs=span.inputs,
                outputs={"messages": 1, "roles": ["assistant"]},
                status=span.status,
            )
        stripped.append(span)
    before.data.spans = stripped
    assert monitoring.turn_from_trace(before)["history_citations"] is None  # type: ignore[arg-type]
    assert monitoring.citations_live(trace=before) is None  # type: ignore[arg-type]
    assert monitoring.completed_live(trace=before).value is True  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- selection


def test_the_selection_is_scoped_to_the_app_and_skips_what_was_evaluated() -> None:
    """Root spans that ended OK, tagged with this App, without valid marker feedback; the sample is a stable hash."""
    sql = monitoring.candidates_sql(CFG)
    assert "`llmops_dev`.`someone`.`llmops_otel_spans` root" in sql
    assert sql.count("`llmops_dev`.`someone`.`llmops_otel_annotations`") == 2
    assert "root.parent_span_id IS NULL" in sql and "root.status.code IN ('OK', 'STATUS_CODE_OK')" in sql
    assert "tag.name = 'deployment_name'" in sql and "try_cast(tag.value AS STRING) = :app_name" in sql
    assert "NOT EXISTS" in sql and "feedback.name = :scorer_name" in sql and "feedback.deleted_at IS NULL" in sql
    assert "pmod(xxhash64(root.trace_id), 10000) < :sample_threshold" in sql
    assert APP not in sql  # bound as a parameter, never formatted in


def test_candidates_are_requested_with_the_marker_and_the_sample_as_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    """The warehouse binds the App, the marker check and the threshold; rows come back as text."""
    seen: dict[str, Any] = {}

    def run_sql(workspace: object, warehouse_id: str, statement: str, parameters: dict[str, object]) -> list[dict]:
        seen.update(warehouse=warehouse_id, statement=statement, parameters=parameters)
        return [{"trace_id": "aaa", "llm_sample": "true"}, {"trace_id": "bbb", "llm_sample": "false"}]

    monkeypatch.setattr(monitoring, "run_sql", run_sql)
    found = monitoring.select_candidates(MagicMock(), CFG, APP, sample_percent=25)
    assert found == [monitoring.Candidate("aaa", True), monitoring.Candidate("bbb", False)]
    assert seen["warehouse"] == "wh123" and seen["statement"] == monitoring.candidates_sql(CFG)
    assert seen["parameters"] == {"app_name": APP, "scorer_name": "completed", "sample_threshold": 2500}


def test_the_sample_is_a_percentage_and_ids_compare_without_their_location() -> None:
    """0 samples nothing, 100 everything; a trace ID from a reply and one from the tables name the same trace."""
    assert [monitoring.sample_threshold(p) for p in (0, 10, 12.5, 100)] == [0, 1000, 1250, 10000]
    with pytest.raises(ValueError, match="percentage"):
        monitoring.sample_threshold(101)
    assert monitoring.plain_trace_id("trace:/llmops_dev.someone.llmops/51b5d433") == "51b5d433"
    assert monitoring.plain_trace_id("51b5d433") == "51b5d433" and monitoring.plain_trace_id(None) == ""


# ----------------------------------------------------------------------------- the view and the telemetry queries


def test_the_view_has_one_row_per_app_trace_with_the_columns_the_dashboard_reads() -> None:
    """Scoped by the App's tag, spans aggregated, the latest valid feedback per check, NULL where not assessed."""
    sql = monitoring.monitoring_view_sql(CFG, APP)
    assert sql.startswith("CREATE OR REPLACE VIEW `llmops_dev`.`someone`.`evidence_curator_monitoring_live` AS")
    assert f"try_cast(value AS STRING) = '{APP}'" in sql and "INNER JOIN app_traces" in sql
    assert "name IN ('completed', 'citations_from_evidence', 'evidence_support')" in sql
    assert "coalesce(try_cast(metadata:['mlflow.valid'] AS BOOLEAN), true)" in sql and "WHERE rn = 1" in sql
    assert "s.name = 'model_call'" in sql
    assert "s.name IN ('search_papers', 'query_trials', 'resolve_therapy')" in sql
    final = sql.rsplit("\nSELECT ", 1)[1].split("\nFROM ", 1)[0]
    columns = tuple(re.sub(r"^[a-z]\.", "", column.strip()) for column in final.replace("\n", " ").split(","))
    assert columns == monitoring.VIEW_COLUMNS
    for name in monitoring.LIVE_CHECKS:  # yes/true/pass are 1, no/false/fail are 0, anything else stays NULL
        assert f"WHEN 'yes' THEN 1 WHEN 'false' THEN 0 WHEN 'fail' THEN 0 WHEN 'no' THEN 0 END END) AS {name}" in sql
    assert "'insufficient_evidence'" not in sql  # neither pass nor fail: only the verdict column shows it


def test_the_view_counts_the_tools_the_agent_can_call() -> None:
    """A TOOL span is named after its tool, so the view's list must be the registry's."""
    registry = ToolRegistry().add(_search_tool([]), _failing_tool(), resolve_therapy_tool())
    assert sorted(registry.names()) == sorted(monitoring.TOOL_SPANS)


def test_names_that_end_up_in_a_statement_are_checked() -> None:
    """The App name is written into the view definition and the schema into every statement: neither may carry SQL."""
    with pytest.raises(ValueError, match="App name"):
        monitoring.monitoring_view_sql(CFG, "x' OR '1'='1")
    hostile = CFG.model_copy(update={"db_schema": "someone`; DROP TABLE t; --"})
    with pytest.raises(ValueError, match="identifier"):
        monitoring.candidates_sql(hostile)


def test_the_summary_reports_every_pass_rate_with_the_number_it_was_computed_on() -> None:
    """A sampled judge's rate describes its sample: the count of assessed traces travels with the count that passed."""
    sql = monitoring.view_summary_sql(CFG)
    for name in monitoring.LIVE_CHECKS:
        assert f"COUNT({name}) AS {name}_assessed, SUM({name}) AS {name}_passed" in sql
    assert "FROM `llmops_dev`.`someone`.`evidence_curator_monitoring_live`" in sql


def test_the_telemetry_queries_read_the_apps_own_tables_for_one_app_and_period() -> None:
    """Logs and metrics come from the App's export tables, not from the trace tables, bound to the App and a start time."""
    for kind in ("recent", "requests", "errors", "http_5xx"):
        sql = monitoring.app_log_sql(CFG, kind)  # type: ignore[arg-type]
        assert "FROM `llmops_dev`.`someone`.`app_otel_logs`" in sql and "llmops_otel" not in sql
        assert "service_name = :app_name AND time >= CAST(:since AS TIMESTAMP)" in sql and "LIMIT 50" in sql
    assert "LIKE '%POST /responses%'" in monitoring.app_log_sql(CFG, "requests")
    assert "RLIKE 'HTTP/[0-9.]+\" 5[0-9][0-9] '" in monitoring.app_log_sql(CFG, "http_5xx")
    metrics = monitoring.http_metrics_sql(CFG)
    assert "FROM `llmops_dev`.`someone`.`app_otel_metrics`" in metrics
    assert "name = 'app.http.request.duration'" in metrics and "SUM(histogram.count) AS requests" in metrics
    assert "histogram.attributes:['http.response.status_code']" in metrics
    assert "evidence_curator_monitoring_live" in monitoring.traces_since_sql(CFG)


# ----------------------------------------------------------------------------- SQL through the warehouse


def _response(
    state: StatementState, rows: list[list[Any]] | None = None, message: str = "", next_chunk: int | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        statement_id="st-1",
        status=SimpleNamespace(state=state, error=SimpleNamespace(message=message) if message else None),
        manifest=SimpleNamespace(
            schema=SimpleNamespace(columns=[SimpleNamespace(name="trace_id"), SimpleNamespace(name="n")])
        ),
        result=SimpleNamespace(data_array=rows, next_chunk_index=next_chunk) if rows is not None else None,
    )


def test_run_sql_binds_parameters_waits_for_the_statement_and_reads_every_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Named parameters with their types; a statement still running is polled; a second chunk is fetched."""
    monkeypatch.setattr(monitoring, "pause", lambda seconds: None)
    workspace = MagicMock()
    api = workspace.statement_execution
    api.execute_statement.return_value = _response(StatementState.RUNNING)
    api.get_statement.return_value = _response(StatementState.SUCCEEDED, [["a", "1"]], next_chunk=1)
    api.get_statement_result_chunk_n.return_value = SimpleNamespace(data_array=[["b", None]], next_chunk_index=None)
    since = datetime(2026, 11, 30, 2, 15, tzinfo=timezone(timedelta(hours=-5)))
    rows = monitoring.run_sql(workspace, "wh123", "SELECT 1", {"app_name": APP, "limit": 5, "since": since})
    assert rows == [{"trace_id": "a", "n": "1"}, {"trace_id": "b", "n": None}]
    sent = api.execute_statement.call_args.kwargs
    assert sent["warehouse_id"] == "wh123" and sent["statement"] == "SELECT 1"
    assert [(p.name, p.type, p.value) for p in sent["parameters"]] == [
        ("app_name", "STRING", APP),
        ("limit", "BIGINT", "5"),
        ("since", "STRING", "2026-11-30T07:15:00+00:00"),  # one instant, written in UTC with its offset
    ]
    api.get_statement.assert_called_once_with("st-1")
    api.get_statement_result_chunk_n.assert_called_once_with("st-1", 1)


def test_a_failed_statement_raises_with_the_warehouses_message_and_a_missing_table_is_recognised() -> None:
    """The caller decides what a failure means; a table that does not exist yet is a finding, not a crash."""
    workspace = MagicMock()
    missing = "[TABLE_OR_VIEW_NOT_FOUND] The table or view `llmops_dev`.`someone`.`app_otel_metrics` cannot be found."
    workspace.statement_execution.execute_statement.return_value = _response(StatementState.FAILED, message=missing)
    with pytest.raises(monitoring.SqlFailed, match="TABLE_OR_VIEW_NOT_FOUND") as error:
        monitoring.run_sql(workspace, "wh123", "SELECT 1")
    assert monitoring.is_missing_table(error.value) and not monitoring.is_missing_table(
        RuntimeError("permission denied")
    )
    assert workspace.statement_execution.execute_statement.call_args.kwargs["parameters"] is None
    naive = monitoring._typed(datetime(2026, 11, 30, 7, 15))  # noqa: SLF001 - a naive moment is taken as UTC
    assert naive == ("STRING", "2026-11-30T07:15:00+00:00") and monitoring._typed(True) == ("BOOLEAN", "true")  # noqa: SLF001


def test_the_traffic_covers_the_routes_the_agent_takes() -> None:
    """Enough distinct questions for the default batch, one per kind of request, none of them an evaluation case."""
    kinds = {kind for kind, _ in monitoring.TRAFFIC_QUESTIONS}
    questions = [question for _, question in monitoring.TRAFFIC_QUESTIONS]
    assert len(questions) >= 10 and len(set(questions)) == len(questions)
    assert {"capabilities", "paper_result", "registry_count", "mixed", "missing_evidence", "out_of_scope"} <= kinds
    reviewed = {case["question"] for case in load_cases(Path(__file__).resolve().parents[1] / "eval" / "cases.yml")}
    assert not reviewed & set(questions)  # the holdout stays unseen; production traffic is not the test set


def test_a_log_line_in_a_report_names_no_caller() -> None:
    """The proxy's access lines carry an IP address and a numeric identity; a committed log keeps neither."""
    line = (
        '174.60.155.235 - 75062552685749@7474650248888668 [29/Nov/2026:23:32:36 +0000] "GET /health HTTP/1.1" '
        '502 11545 "-" "python-httpx/0.28.1"'
    )
    scrubbed = monitoring.scrub_log_line(line)
    assert (
        scrubbed.startswith("<ip> - <caller> [29/Nov/2026:23:32:36 +0000]") and '"GET /health HTTP/1.1" 502' in scrubbed
    )
    assert "python-httpx/0.28.1" in scrubbed  # a version number is not an address
    assert monitoring.scrub_log_line('INFO:     10.84.60.101:0 - "POST /responses HTTP/1.1" 200 OK') == (
        'INFO: <ip> - "POST /responses HTTP/1.1" 200 OK'
    )
    assert "someone@example.com" not in monitoring.scrub_log_line("login of someone@example.com")
    assert len(monitoring.scrub_log_line("x" * 500, limit=40)) == 40 and monitoring.scrub_log_line(None) == ""


def test_the_production_judge_is_asked_about_the_rebuilt_turn_and_nothing_about_a_case(
    trace_store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real judge object, its model call replaced: the prompt holds the question and the evidence, no expectations."""
    from mlflow.genai.judges import instructions_judge

    prompts: list[str] = []

    def answer(model_uri: str, prompt: Any, assessment_name: str, **kwargs: Any) -> Feedback:  # noqa: ANN401
        prompts.append(" ".join(str(message.content) for message in prompt))
        return Feedback(name=assessment_name, value="no", rationale="30 events/h is not in the evidence")

    monkeypatch.setattr(instructions_judge, "invoke_judge_model", answer)
    judge = monitoring.evidence_support_scorer("databricks:/course_ops.gateway.chat")
    feedback = judge(trace=_searched("AHI fell by 30 events/h (PMC11111111)."))
    assert (feedback.name, feedback.value) == ("evidence_support", "no") and "30 events/h" in feedback.rationale
    [prompt] = prompts
    assert "What did SURMOUNT-OSA report for AHI?" in prompt and "AHI decreased by 25.3 events per hour" in prompt
    assert "AHI fell by 30 events/h" in prompt and "history_messages" in prompt
    assert "expected_behavior" not in prompt and "Nobody wrote an expected answer" in prompt
