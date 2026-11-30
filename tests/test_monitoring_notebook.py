"""Run the lecture-6 notebook top to bottom with every remote call replaced, to test its order and its endings.

`notebooks/agent_monitoring.py` is the look at a deployed App after the fact. Its pieces are tested
in test_monitoring.py and test_http_metrics.py; what only running the notebook shows is the sequence
(the App is stopped before anything is evaluated, the judge's sample is scored before the marker
check, nothing is evaluated twice), that the stored traces are the data and no agent is run, and
how it ends: a missing telemetry table is a finding in the log, a failed request is an error.
"""

import runpy
import shutil
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import mlflow
import pandas as pd
import pytest
from mlflow.entities import SpanType

from evidence_curator import config, monitoring, release, tracing
from evidence_curator.monitoring import Candidate, SqlFailed
from evidence_curator.release import AppReply, Serving

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "agent_monitoring.py"
APP_NAME = "curator-bharadwajpopuri-acc"
ACCESS_LINE = '174.60.155.235 - 75062552685749@7474650248888668 "POST /responses HTTP/1.1" 200 512 "-" "OpenAI/Python"'


def _stored(trace_id: str) -> SimpleNamespace:
    """Build a stored trace of the App, in the shape MLflow returns one."""
    ok = SimpleNamespace(status_code=SimpleNamespace(value="OK"))
    spans = [
        SimpleNamespace(
            span_id="1", parent_id=None, name="invoke_handler", span_type=SpanType.UNKNOWN, start_time_ns=1,
            end_time_ns=2_000_001, inputs={"input": "x"}, outputs={"output": "y"}, attributes={}, status=ok,
        ),
        SimpleNamespace(
            span_id="2", parent_id="1", name="evidence_curator.chat", span_type=SpanType.AGENT, start_time_ns=2,
            end_time_ns=1_900_002, inputs={"question": "q"}, outputs={"answer": "a", "finish_reason": "answer"},
            attributes={}, status=ok,
        ),
        SimpleNamespace(
            span_id="3", parent_id="2", name="search_papers", span_type=SpanType.TOOL, start_time_ns=3,
            end_time_ns=1_000_003, inputs={"query": "q"}, outputs={"results": []}, attributes={}, status=ok,
        ),
    ]  # fmt: skip
    info = SimpleNamespace(
        trace_id=f"trace:/llmops_acc.bharadwajpopuri.llmops/{trace_id}",
        client_request_id="r",
        state=SimpleNamespace(value="OK"),
        execution_duration=4200,
        trace_metadata={"mlflow.trace.session": "monitor-1"},
        token_usage=None,
        tags={"deployment_name": APP_NAME, "git_sha": "abc1234", "finish_reason": "answer"},
        assessments=[],
    )
    return SimpleNamespace(info=info, data=SimpleNamespace(spans=spans))


class Stage:
    """The collaborators of a notebook run, recording the order in which they are used."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, parameters: dict[str, str]) -> None:
        """Replace everything that would leave the process; `fail` names what should go wrong."""
        self.events: list[str] = []
        self.fail: str | None = None
        self.parameters = {"env": "acc", **parameters}
        self.backlog = ["old00001"]  # a trace of an earlier release check, never evaluated
        self.sampled = {"req00002"}
        self.sent: list[str] = []
        self.evaluated: set[str] = set()
        self.statements: list[tuple[str, dict[str, Any]]] = []
        self.evaluations: list[dict[str, Any]] = []
        self.workspace = MagicMock()
        self.workspace.current_user.me.return_value = SimpleNamespace(user_name="someone@example.com")
        shutil.copy(ROOT / "project_config.yml", tmp_path / "project_config.yml")
        (tmp_path / "docs").mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("MLFLOW_GENAI_EVAL_MAX_WORKERS", raising=False)
        patch = monkeypatch.setattr
        patch("databricks.sdk.WorkspaceClient", lambda: self.workspace)
        patch(config, "parameter", lambda name, default="": self.parameters.get(name, default))
        patch(mlflow, "set_tracking_uri", lambda uri: None)
        patch(mlflow, "start_run", lambda **kwargs: nullcontext())
        patch(mlflow, "log_params", lambda params: None)
        patch(mlflow.openai, "autolog", lambda **kwargs: None)
        patch(mlflow, "get_trace", self.get_trace)
        patch(mlflow.genai, "evaluate", self.evaluate)
        patch(tracing, "configure_tracing", lambda cfg: SimpleNamespace(name="/llmops/someone-acc"))
        patch(tracing, "wait_for_trace", lambda trace_id, **kwargs: _stored(monitoring.plain_trace_id(trace_id)))
        patch(release, "start_app", self.start)
        patch(release, "app_token", lambda w, app: "token")
        patch(release, "wait_until_serving", self.health)
        patch(release, "call_app", self.call)
        patch(release, "stop_app", self.stop)
        patch(monitoring, "select_candidates", self.select)
        patch(monitoring, "run_sql", self.run_sql)
        patch(monitoring, "evidence_support_scorer", lambda model: SimpleNamespace(name="evidence_support"))
        patch(monitoring, "pause", lambda seconds: self.events.append(f"sleep:{seconds}"))

    def start(self, workspace: object, app_name: str) -> SimpleNamespace:
        """Stand in for starting the compute."""
        self.events.append("start")
        return SimpleNamespace(url="https://app.example", name=app_name)

    def health(self, url: str, token: str) -> Serving:
        """Stand in for polling GET /health."""
        self.events.append("health")
        return Serving(healthy=True, seconds=20.0, attempts=5, last_status=200)

    def call(self, url: str, app_name: str, token: str, question: str, **ids: str) -> AppReply:
        """Answer as the App would; the second request fails when the service should."""
        number = len(self.sent) + 1
        self.events.append(f"call:{number}")
        assert ids["session_id"].startswith("monitor-") and ids["request_id"] == f"{ids['session_id']}-1"
        trace_id = f"req{number:05d}"
        if self.fail == "service" and number == 2:
            self.sent.append("")
            return AppReply(status=502, body="upstream not available")
        self.sent.append(trace_id)
        outputs = {"finish_reason": "answer", "tools": ["search_papers"], "tool_errors": [], "citations": ["PMC1"]}
        outputs["trace_id"] = f"trace:/llmops_acc.bharadwajpopuri.llmops/{trace_id}"
        return AppReply(status=200, text="An answer.", custom_outputs=outputs)

    def stop(self, workspace: object, app_name: str) -> bool:
        """Stand in for stopping the compute."""
        self.events.append("stop")
        return True

    def select(self, workspace: object, cfg: object, app_name: str, sample_percent: float) -> list[Candidate]:
        """Return this App's traces without marker feedback: the backlog and this run's, minus what was evaluated."""
        self.events.append(f"select:{sample_percent:g}")
        assert app_name == APP_NAME
        waiting = [t for t in [*self.backlog, *[t for t in self.sent if t]] if t not in self.evaluated]
        return [Candidate(trace_id, trace_id in self.sampled) for trace_id in waiting]

    def get_trace(self, trace_id: str, **kwargs: object) -> SimpleNamespace:
        """Return the stored trace, with the feedback an evaluation has written on it."""
        stored = _stored(monitoring.plain_trace_id(trace_id))
        if monitoring.plain_trace_id(trace_id) in self.evaluated:
            stored.info.assessments = [
                SimpleNamespace(
                    name="completed",
                    feedback=SimpleNamespace(value=True, error=None),
                    rationale="finish_reason='answer'",
                    source=SimpleNamespace(source_type=SimpleNamespace(value="CODE")),
                )
            ]
        return stored

    def evaluate(self, data: list[Any], scorers: list[Any], **kwargs: object) -> SimpleNamespace:
        """Stand in for mlflow.genai.evaluate on stored traces: every check passes, feedback is 'written'."""
        names = [scorer.name for scorer in scorers]
        ids = [monitoring.plain_trace_id(trace.info.trace_id) for trace in data]
        self.events.append(f"evaluate:{'+'.join(names)}:{len(data)}")
        self.evaluations.append({"names": names, "ids": ids, "kwargs": kwargs})
        if "completed" in names:
            self.evaluated |= set(ids)
        frame = pd.DataFrame({"trace_id": [trace.info.trace_id for trace in data]})
        for name in names:
            frame[f"{name}/value"] = "yes" if name == "evidence_support" else True
            frame[f"{name}/rationale"] = f"{name} ok"
        if "citations_from_evidence" in names:  # one invented citation among the traces of the batch
            frame.loc[0, "citations_from_evidence/value"] = False
            frame.loc[0, "citations_from_evidence/rationale"] = "1 cited; not in the evidence: ['PMC9999999']"
        return SimpleNamespace(result_df=frame)

    def run_sql(self, workspace: object, warehouse_id: str, statement: str, parameters: Any = None) -> list[dict]:  # noqa: ANN401
        """Answer each statement of the notebook from its text; the App's telemetry tables may be missing."""
        self.statements.append((statement, dict(parameters or {})))
        if "app_otel_" in statement and self.fail == "no-telemetry":
            name = "app_otel_metrics" if "app_otel_metrics" in statement else "app_otel_logs"
            raise SqlFailed(f"[TABLE_OR_VIEW_NOT_FOUND] The table or view `llmops_acc`.`x`.`{name}` cannot be found.")
        if statement.startswith("CREATE OR REPLACE VIEW"):
            self.events.append("view")
            return []
        if "app_otel_metrics" in statement:
            return [
                {"route": "/responses", "method": "POST", "status": "200", "requests": "3", "avg_duration_seconds": "4.2", "latest": "t"},
                {"route": "/health", "method": "GET", "status": "200", "requests": "2", "avg_duration_seconds": "0.01", "latest": "t"},
            ]  # fmt: skip
        if "app_otel_logs" in statement:
            return (
                [{"time": "2026-11-30 02:00:00", "severity_text": None, "body": ACCESS_LINE}]
                if "POST /responses" in statement
                else []
            )
        if "llmops_otel_annotations" in statement:
            return [{"name": "completed", "value": "true", "created_at": "t"}]
        if statement.startswith("SELECT COUNT(*) AS traces FROM"):
            return [{"traces": "4"}]
        if "AS completed_assessed" in statement:
            return [
                {
                    "traces": "4", "first_request": "2026-11-29 18:00:00", "last_request": "2026-11-30 02:00:00",
                    "avg_latency_seconds": "4.1", "max_latency_seconds": "9.9", "traces_with_error": "1",
                    "tool_errors": "1", "avg_tool_calls": "1.0", "completed_assessed": "4", "completed_passed": "4",
                    "citations_from_evidence_assessed": "4", "citations_from_evidence_passed": "3",
                    "evidence_support_assessed": "1", "evidence_support_passed": "1",
                }
            ]  # fmt: skip
        if "ORDER BY request_time DESC" in statement:
            row = dict.fromkeys(monitoring.VIEW_COLUMNS, "1")
            return [
                {
                    **row,
                    "trace_id": "req00003aaaaaaaaaaaa",
                    "request_time": "2026-11-30 02:00:00.123",
                    "git_sha": "abc1234",
                }
            ]
        raise AssertionError(f"a statement the test does not know: {statement[:120]}")


def test_a_run_sends_requests_stops_the_app_then_evaluates_stored_traces_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Three requests, four traces to score (one older), the judge on its sample first, the marker last, a view, a log."""
    stage = Stage(monkeypatch, tmp_path, {"request_count": "3", "llm_sample_percent": "50"})
    final = runpy.run_path(str(NOTEBOOK))
    assert stage.events == [
        "start",
        "health",
        "call:1",
        "call:2",
        "call:3",
        "sleep:45",  # one export interval of the request histogram before the App goes away
        "stop",  # nothing after this needs a running App
        "select:50",
        "evaluate:evidence_support:1",  # the sample first: if the judge fails, the batch is not marked as evaluated
        "evaluate:completed+citations_from_evidence:4",
        "select:50",  # the second selection finds nothing: the feedback is the marker
        "view",
    ]
    judge, code = stage.evaluations
    assert judge["ids"] == ["req00002"] and code["ids"] == ["old00001", "req00001", "req00002", "req00003"]
    assert "predict_fn" not in judge["kwargs"] and "predict_fn" not in code["kwargs"]  # the agent is not run again
    assert final["problems"] == [] and final["notes"] == []

    text = (tmp_path / "docs" / "agent_monitoring_log.md").read_text()
    assert (
        "## A. Requests to the App" in text
        and "| 3 | registry_count |" in text
        and "`GET /health` answered 200" in text
    )
    assert "The App was stopped 45 s after the last request" in text
    assert "└ evidence_curator.chat | AGENT" in text and "tags.deployment_name = 'curator-bharadwajpopuri-acc'" in text
    assert (
        "Selected: 4 traces" in text
        and "(3 from part A, 1 older)" in text
        and "put 1 of them in the judge's 50%" in text
    )
    assert "| `completed` | code, every selected trace | 4 | 4 | 0 | 0 |" in text
    assert "| `citations_from_evidence` | code, every selected trace | 4 | 3 | 1 | 0 |" in text
    assert "| `evidence_support` | LLM judge, sampled | 1 | 1 | 0 | 0 |" in text
    assert "| `old00001…` | `citations_from_evidence` | 1 cited; not in the evidence: ['PMC9999999'] |" in text
    assert "found none of them: the feedback marks them as evaluated" in text
    assert "Feedback on an original trace, `req00002`" in text and "| `completed` | True | CODE |" in text
    assert "`llmops_acc.bharadwajpopuri.evidence_curator_monitoring_live`" in text
    assert "| `evidence_support` | 1 passed of 1 assessed (3 not assessed) |" in text
    assert "| /responses | POST | 200 | 3 | 4.2 | t |" in text
    assert '| This run, as the caller | 3 sent, by status: {"200": 3} |' in text
    assert "| MLflow traces (the view) | 4 |" in text and '`POST /responses` | {"200": 3} by status' in text
    assert "Service, traces, evaluation and view: no problem found." in text and "## Observations" in text
    # The log is committed to a public repository: no caller address or identity, no user, no workspace.
    assert "174.60.155.235" not in text and "75062552685749" not in text and "<ip> - <caller>" in text
    assert "someone@example.com" not in text and "https://app.example" not in text

    view = next(statement for statement, _ in stage.statements if statement.startswith("CREATE OR REPLACE VIEW"))
    assert "`llmops_acc`.`bharadwajpopuri`.`evidence_curator_monitoring_live`" in view and f"'{APP_NAME}'" in view
    telemetry = [parameters for statement, parameters in stage.statements if "app_otel_" in statement]
    assert len(telemetry) == 5 and all(p["app_name"] == APP_NAME and p["since"] is not None for p in telemetry)


def test_without_requests_the_app_is_never_started_and_the_backlog_is_evaluated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """REQUEST_COUNT=0 is the cheap rerun: stored traces only, no compute; an empty judge sample is said, not hidden."""
    stage = Stage(monkeypatch, tmp_path, {"request_count": "0"})
    final = runpy.run_path(str(NOTEBOOK))
    assert stage.events == ["select:10", "evaluate:completed+citations_from_evidence:1", "select:10", "view"]
    assert final["problems"] == []
    assert any("the judge scored nothing" in note for note in final["notes"])
    text = (tmp_path / "docs" / "agent_monitoring_log.md").read_text()
    assert "No request was sent by this run (`REQUEST_COUNT=0`)" in text and "Selected: 1 traces" in text
    assert "| `evidence_support` | LLM judge, sampled | 0 | 0 | 0 | 0 |" in text and "Findings of this run:" in text
    assert "| This run, as the caller | 0 sent, by status: none |" in text


def test_a_second_run_finds_nothing_to_evaluate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every OK trace already carries the marker: no evaluation, no model call, and the log says why."""
    stage = Stage(monkeypatch, tmp_path, {"request_count": "0"})
    stage.backlog = []
    final = runpy.run_path(str(NOTEBOOK))
    assert stage.events == ["select:10", "view"] and stage.evaluations == []
    assert any("no trace was awaiting evaluation" in note for note in final["notes"])


def test_missing_telemetry_tables_are_a_finding_and_the_rest_of_the_log_is_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An App that never ran with telemetry configured has no tables: the run completes and says what to do."""
    stage = Stage(monkeypatch, tmp_path, {"request_count": "0"})
    stage.fail = "no-telemetry"
    final = runpy.run_path(str(NOTEBOOK))
    assert final["problems"] == []
    missing = [note for note in final["notes"] if "does not exist" in note]
    assert len(missing) == 2 and "app_otel_metrics" in missing[0] and "app_otel_logs" in missing[1]
    text = (tmp_path / "docs" / "agent_monitoring_log.md").read_text()
    assert "release it once with this code" in text and "## C. The live view" in text
    assert (
        "`POST /responses` | no table by status" in text and "| App log lines, `POST /responses` | no table |" in text
    )


def test_a_failed_request_is_logged_the_app_is_stopped_and_the_run_ends_in_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A 502 is exactly what monitoring is for: it is in the log, the evaluation still runs, the run is not green."""
    stage = Stage(monkeypatch, tmp_path, {"request_count": "3"})
    stage.fail = "service"
    with pytest.raises(RuntimeError, match=r"request 2 \(paper_result\): HTTP 502"):
        runpy.run_path(str(NOTEBOOK))
    assert stage.events[:7] == ["start", "health", "call:1", "call:2", "call:3", "sleep:45", "stop"]
    text = (tmp_path / "docs" / "agent_monitoring_log.md").read_text()
    assert "| 2 | paper_result |" in text and "| 502 |" in text and "- request 2 (paper_result): HTTP 502" in text
    assert "Selected: 3 traces" in text and "(2 from part A, 1 older)" in text
    assert '| This run, as the caller | 3 sent, by status: {"200": 2, "502": 1} |' in text


def test_the_request_count_is_bounded_by_the_question_list(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """More requests than distinct questions is a mistake in the parameter, caught before anything is started."""
    stage = Stage(monkeypatch, tmp_path, {"request_count": "99"})
    with pytest.raises(ValueError, match="REQUEST_COUNT must be between 0 and 12"):
        runpy.run_path(str(NOTEBOOK))
    assert stage.events == []
