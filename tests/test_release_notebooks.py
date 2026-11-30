"""Run the two lecture-5 notebooks top to bottom with every remote call replaced, to test their order and their endings.

`resources/deployment_notebooks/evaluate_deploy_app.py` is the release job and
`notebooks/agent_app_invoke.py` the look at the App by hand. Their functions are tested in
test_release.py, test_app_permissions.py and test_serving.py; what only running the notebooks shows
is the sequence (nothing is granted or deployed after a failed gate, the App is stopped whatever
happens once it may have been started) and that a failed check ends in an error, not in a green run.
"""

import json
import runpy
import shutil
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import mlflow
import pytest
from databricks.sdk.service.apps import ApplicationState, ComputeState
from mlflow.entities import SpanType

from evidence_curator import app_permissions, config, evaluation, release, serving, tracing
from evidence_curator.release import AppReply, Serving

ROOT = Path(__file__).resolve().parents[1]
RELEASE_NOTEBOOK = ROOT / "resources" / "deployment_notebooks" / "evaluate_deploy_app.py"
INVOKE_NOTEBOOK = ROOT / "notebooks" / "agent_app_invoke.py"
APP_NAME = "curator-bharadwajpopuri-acc"
ANSWERS = {
    "D2": "Body weight fell by 17.8% at 10 mg (PMC12803658, NCT04844918).",
    "D4": "The registry links 12 PMIDs to NCT03548935.",
}


class Stage:
    """The collaborators of a notebook run, recording the order in which they are used."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, parameters: dict[str, str]) -> None:
        """Replace everything that would leave the process; `fail` names the step that should go wrong."""
        self.events: list[str] = []
        self.fail: str | None = None
        self.parameters = parameters
        self.workspace = MagicMock()
        self.workspace.current_user.me.return_value = SimpleNamespace(user_name="someone@example.com")
        # As the platform reports it: a stopped App has no deployment; starting it resumes the last release, if any.
        self.running = False
        self.released = True
        self.reads_of_deployment_before_health = 0
        self.workspace.apps.get.side_effect = self.app
        # The notebooks find eval/cases.yml and docs/ from the working directory.
        shutil.copytree(ROOT / "eval", tmp_path / "eval")
        shutil.copy(ROOT / "project_config.yml", tmp_path / "project_config.yml")
        (tmp_path / "docs").mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("DATABRICKS_RUNTIME_VERSION", raising=False)
        monkeypatch.delenv("GIT_SHA", raising=False)
        patch = monkeypatch.setattr
        patch("databricks.sdk.WorkspaceClient", lambda: self.workspace)
        patch(config, "parameter", lambda name, default="": self.parameters.get(name, default))
        patch(mlflow, "set_tracking_uri", lambda uri: None)
        patch(mlflow, "start_run", lambda **kwargs: nullcontext())
        patch(mlflow, "log_params", lambda params: None)
        patch(mlflow.openai, "autolog", lambda **kwargs: None)
        patch(mlflow.genai, "evaluate", self.evaluate)
        patch(tracing, "configure_tracing", lambda cfg: SimpleNamespace(name="/llmops/someone-acc"))
        patch(tracing, "wait_for_trace", self.trace)
        patch(serving, "build_runtime", self.build_runtime)
        patch(evaluation, "evidence_fidelity_judge", lambda model: "judge")
        patch(evaluation, "case_results", self.case_results)
        patch(app_permissions, "runtime_principal", lambda w, cfg: "bbbbbbbb-runtime")
        patch(app_permissions, "grant_app_secret_access", self.record("grant:secrets", ["READ_SECRET on secret x"]))
        patch(app_permissions, "grant_runtime_trace_access", self.record("grant:traces", ["SELECT, MODIFY on t"]))
        patch(app_permissions, "grant_genie_run", self.record("grant:genie", True))
        patch(app_permissions, "grant_genie_table_access", self.record("grant:genie-tables", ["SELECT on trials"]))
        patch(release, "deploy_source", self.deploy)
        patch(release, "start_app", self.start)
        patch(release, "app_token", lambda w, app: "token")
        patch(release, "wait_until_serving", self.health)
        patch(release, "app_state", lambda w, name: {"compute": "ACTIVE", "application": "RUNNING"})
        patch(release, "call_app", self.call)
        patch(release, "stop_app", self.stop)

    def app(self, name: str) -> SimpleNamespace:
        """Describe the App as the platform would at this moment."""
        stage = self

        class Described(SimpleNamespace):
            @property
            def active_deployment(self) -> object:
                if stage.running and "health" not in stage.events:
                    stage.reads_of_deployment_before_health += 1
                return self.deployment

        return Described(
            name=name,
            url="https://app.example",
            service_principal_client_id="aaaaaaaa-app",
            oauth2_app_client_id="oauth-client",
            compute_status=SimpleNamespace(state=ComputeState.ACTIVE if self.running else ComputeState.STOPPED),
            app_status=SimpleNamespace(
                state=ApplicationState.RUNNING if self.running else ApplicationState.UNAVAILABLE, message=""
            ),
            deployment=None
            if not (self.running and self.released)
            else SimpleNamespace(
                deployment_id="dep-1",
                create_time="2026-11-29T10:00:00Z",
                command=["uv", "run", "start-server"],
                status=SimpleNamespace(state=SimpleNamespace(value="SUCCEEDED")),
                env_vars=[
                    SimpleNamespace(name="GIT_SHA", value="abc1234"),
                    SimpleNamespace(name="GENIE_SPACE_ID", value="space-1"),
                ],
            ),
        )

    def record(self, event: str, result: object) -> Any:  # noqa: ANN401 - a stand-in for any collaborator
        """Build a collaborator that records its use and returns `result`."""

        def collaborator(*args: object, **kwargs: object) -> object:
            self.events.append(event)
            return result

        return collaborator

    def build_runtime(self, cfg: object, **kwargs: object) -> SimpleNamespace:
        """Record how the runtime was asked for."""
        self.events.append(f"runtime:ddl={kwargs.get('ensure_memory_schema')}")
        return SimpleNamespace(new_agent=lambda: None, memory=None)

    def evaluate(self, data: list[dict[str, Any]], **kwargs: object) -> SimpleNamespace:
        """Stand in for mlflow.genai.evaluate."""
        self.events.append(f"evaluate:{len(data)}")
        if self.fail == "evaluation":
            raise RuntimeError("evaluation failed")
        return SimpleNamespace(result_df=None, run_id="run-1")

    def case_results(self, frame: object, collected: object, names: list[str]) -> list[dict[str, Any]]:
        """Return one row per check name set to pass, or one invented citation when the gate should fail."""
        cited = self.fail != "gate"
        checks = {name: {"value": True, "rationale": "ok"} for name in names}
        checks["citations_from_evidence"] = {"value": cited, "rationale": "1 cited; not in the evidence: ['PMC1']"}
        return [{"case_id": "D2", "trace_id": "t", "checks": checks}]

    def deploy(self, workspace: object, app_name: str, source: str, environment: dict[str, str]) -> SimpleNamespace:
        """Stand in for the Apps SDK deployment."""
        self.events.append(f"deploy:{source}:{environment['EVIDENCE_CURATOR_ENV']}:{environment['GIT_SHA']}")
        self.running = True
        if self.fail == "deployment":
            raise RuntimeError("deployment failed")
        return SimpleNamespace(deployment_id="dep-2")

    def start(self, workspace: object, app_name: str) -> object:
        """Stand in for starting the compute."""
        self.events.append("start")
        self.running = True
        return self.workspace.apps.get(app_name)

    def stop(self, workspace: object, app_name: str) -> bool:
        """Stand in for stopping the compute."""
        self.events.append("stop")
        self.running = False
        return True

    def health(self, url: str, token: str) -> Serving:
        """Stand in for polling GET /health: the process answers, or never does."""
        self.events.append("health")
        if self.fail == "process" or not self.released:
            return Serving(healthy=False, seconds=240.0, attempts=48, last_status=502)
        return Serving(healthy=True, seconds=20.0, attempts=5, last_status=200)

    def call(self, url: str, app_name: str, token: str, question: str, **ids: str) -> AppReply:
        """Answer as the App would for the two release-check cases; anything else is the follow-up turn."""
        case = "D2" if "SURMOUNT-J" in question else "D4" if "NCT03548935" in question else "follow-up"
        self.events.append(f"call:{case}")
        self.session = ids.get("session_id")
        if self.fail == "service":
            return AppReply(status=502, body="upstream not available")
        tools = ["query_trials"] if case != "D2" else ["search_papers"]
        text = "It enrolled 267 participants (NCT04844918)." if case == "follow-up" else ANSWERS[case]
        if self.fail == "answer" and case == "D2":
            text = "I could not search the papers."
        failed = ["query_trials"] if self.fail == "tool" and case == "D4" else []
        if failed:
            text = "I am unable to retrieve registry information for that trial."
        outputs = {
            "finish_reason": "answer",
            "tools": tools,
            "tool_errors": failed,
            "citations": [],
            "trace_id": f"tr-{case}",
        }
        return AppReply(status=200, text=text, custom_outputs=outputs, server_trace_id=f"tr-{case}")

    def trace(self, trace_id: str | None, **kwargs: object) -> object:
        """Return a trace written by this App and revision, or none when traces should be missing."""
        if self.fail == "trace":
            return None
        tool = "search_papers" if trace_id == "tr-D2" else "query_trials"
        denied = self.fail == "tool" and trace_id == "tr-D4"
        tool_outputs = {"error": "PERMISSION_DENIED: no SELECT on table llmops_acc.someone.trials"} if denied else {}
        spans = [
            SimpleNamespace(
                span_id="1", parent_id=None, name="invoke_handler", span_type=SpanType.UNKNOWN, start_time_ns=1,
                end_time_ns=2_000_001, inputs={"q": "x"}, outputs={"a": "y"}, attributes={},
                status=SimpleNamespace(status_code=SimpleNamespace(value="OK")),
            ),
            SimpleNamespace(
                span_id="2", parent_id="1", name="memory_load", span_type=SpanType.MEMORY, start_time_ns=2,
                end_time_ns=1_000_002, inputs={}, outputs={"messages": 2}, attributes={},
                status=SimpleNamespace(status_code=SimpleNamespace(value="OK")),
            ),
            SimpleNamespace(
                span_id="3", parent_id="1", name=tool, span_type=SpanType.TOOL, start_time_ns=3,
                end_time_ns=1_000_003, inputs={}, outputs=tool_outputs, attributes={},
                status=SimpleNamespace(status_code=SimpleNamespace(value="ERROR" if denied else "OK")),
            ),
        ]  # fmt: skip
        info = SimpleNamespace(
            trace_id=trace_id,
            client_request_id="r",
            state=SimpleNamespace(value="OK"),
            execution_duration=5000,
            trace_metadata={"mlflow.trace.session": self.session or "s"},
            token_usage=None,
            tags={"deployment_name": APP_NAME, "git_sha": "abc1234"},
        )
        return SimpleNamespace(info=info, data=SimpleNamespace(spans=spans))

    session: str | None = None


RELEASE_PARAMETERS = {
    "env": "acc",
    "genie_space_id": "space-1",
    "source_code_path": "/Workspace/x/versions/abc1234/files",
    "git_sha": "abc1234",
}
DEV_SOURCE = "/Workspace/Users/someone@example.com/.bundle/dev/x/files"
EVALUATED = ["runtime:ddl=True", "evaluate:10"]
GRANTED = ["grant:secrets", "grant:traces", "grant:genie", "grant:genie-tables"]
DEPLOYED = ["deploy:/Workspace/x/versions/abc1234/files:acc:abc1234"]


def test_a_release_evaluates_grants_deploys_checks_and_stops_in_that_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The whole job on a good day: ten cases, three grants, this commit's folder, both cases asked, the App stopped."""
    stage = Stage(monkeypatch, tmp_path, RELEASE_PARAMETERS)
    final = runpy.run_path(str(RELEASE_NOTEBOOK))
    assert stage.events == [*EVALUATED, *GRANTED, *DEPLOYED, "health", "call:D2", "call:D4", "stop"]
    summary = final["summary"]
    assert summary["problems"] == [] and summary["stopped"] is True and summary["deployment"]["id"] == "dep-2"
    assert summary["serving"] == {"healthy": True, "seconds": 20, "attempts": 5, "last_status": 200}
    assert "app_state" not in summary  # read only when the App does not serve
    assert summary["evaluation"]["gate"] == ["completed", "citations_from_evidence"]
    assert summary["grants"]["app_service_principal"] == "aaaaaaaa…"  # shortened: the log of a public repository
    assert summary["grants"]["genie_tables"] == ["SELECT on trials"]
    assert [call["tool_errors"] for call in summary["calls"]] == [[], []]
    assert [call["http_status"] for call in summary["calls"]] == [200, 200]
    report = json.dumps(summary)
    assert "token" not in report and "example.com" not in report and "https://" not in report


@pytest.mark.parametrize(
    ("failure", "events", "message"),
    [
        ("evaluation", EVALUATED, "evaluation failed"),
        ("gate", EVALUATED, "gating checks failed:\nD2 citations_from_evidence"),
        ("deployment", [*EVALUATED, *GRANTED, *DEPLOYED, "stop"], "deployment failed"),
        ("process", [*EVALUATED, *GRANTED, *DEPLOYED, "health", "stop"], "did not answer 200 within 240 s"),
        ("service", [*EVALUATED, *GRANTED, *DEPLOYED, "health", "call:D2", "call:D4", "stop"], "HTTP 502"),
        ("answer", [*EVALUATED, *GRANTED, *DEPLOYED, "health", "call:D2", "call:D4", "stop"], "D2: required_content"),
        ("trace", [*EVALUATED, *GRANTED, *DEPLOYED, "health", "call:D2", "call:D4", "stop"], "could not be read back"),
    ],
)
def test_a_failed_step_fails_the_job_and_never_leaves_the_app_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str, events: list[str], message: str
) -> None:
    """Before deployment nothing is granted or started; from deployment on, the App is stopped before the error surfaces."""
    stage = Stage(monkeypatch, tmp_path, RELEASE_PARAMETERS)
    stage.fail = failure
    with pytest.raises(RuntimeError, match=message):
        runpy.run_path(str(RELEASE_NOTEBOOK))
    assert stage.events == events


def test_an_app_that_is_running_but_not_serving_is_asked_nothing_and_its_state_is_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The first release in dev: RUNNING, then 502. No model call is spent; the platform's view is read before the stop."""
    stage = Stage(monkeypatch, tmp_path, {**RELEASE_PARAMETERS, "source_code_path": DEV_SOURCE})
    stage.fail = "process"
    with pytest.raises(RuntimeError, match="did not pass its check") as raised:
        runpy.run_path(str(RELEASE_NOTEBOOK))
    report = json.loads(str(raised.value).split("\n", 1)[1])
    assert report["serving"] == {"healthy": False, "seconds": 240, "attempts": 48, "last_status": 502}
    assert report["app_state"] == {"compute": "ACTIVE", "application": "RUNNING"}
    assert report["calls"] == [] and report["stopped"] is True and len(report["problems"]) == 1
    # In dev the files are uploaded to the deployer's user folder: the published summary must not name the user.
    assert report["deployment"]["source_code_path"] == "/Workspace/Users/<user>/.bundle/dev/x/files"


def test_a_tool_that_failed_inside_the_app_is_reported_with_its_own_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The second release in dev: HTTP 200, a polite answer, and query_trials denied. The summary must say by what."""
    stage = Stage(monkeypatch, tmp_path, RELEASE_PARAMETERS)
    stage.fail = "tool"
    with pytest.raises(RuntimeError, match="did not pass its check") as raised:
        runpy.run_path(str(RELEASE_NOTEBOOK))
    report = json.loads(str(raised.value).split("\n", 1)[1])
    d2, d4 = report["calls"]
    assert d2["problems"] == [] and d2["tool_errors"] == []
    assert d4["tool_errors"] == ["query_trials: PERMISSION_DENIED: no SELECT on table llmops_acc.someone.trials"]
    assert any("tools returned an error: ['query_trials']" in problem for problem in d4["problems"])
    assert stage.events[-1] == "stop"


def test_the_release_job_refuses_to_run_without_the_bundle_parameters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acc has no Genie space in project_config.yml and no source path by default: both must come from the bundle."""
    stage = Stage(monkeypatch, tmp_path, {"env": "acc"})
    with pytest.raises(ValueError, match="genie_space_id and source_code_path are required"):
        runpy.run_path(str(RELEASE_NOTEBOOK))
    assert stage.events == []


def test_the_invoke_notebook_resumes_calls_twice_reads_the_traces_stops_and_writes_the_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """By hand: start (no deploy), two turns in one session, both traces, stop; the log holds the evidence, masked."""
    stage = Stage(monkeypatch, tmp_path, {"env": "acc"})
    final = runpy.run_path(str(INVOKE_NOTEBOOK))
    assert stage.events == ["start", "health", "call:D2", "call:follow-up", "stop"]  # no grant, no deployment
    text = (tmp_path / "docs" / "agent_app_log.md").read_text()
    assert "## A. The App" in text and "`abc1234`" in text and "## E. Stop" in text
    # The release job leaves the App stopped, and a stopped App reports no deployment: it is read after the start.
    assert "| Compute before this run | `STOPPED` |" in text and "compute `STOPPED`. The App and its deployment" in text
    assert "resumed the last release as deployment `dep-1`" in text and text.index("## B. Start") < text.index("dep-1")
    # The start returns before the resumed deployment exists: the notebook waits for /health and reads it afterwards.
    assert stage.reads_of_deployment_before_health == 0
    assert "`GET /health`: it answered 200 after 20 s (5 attempts)." in text
    assert "| 1 | What did SURMOUNT-J report" in text and "PMC12803658" in text and "| 2 | And how many" in text
    assert "└ search_papers | TOOL" in text and "`memory_load` returned" in text
    assert "Service, answer and trace: no problem found." in text and "## Observations" in text
    assert "someone@example.com" not in text and "https://app.example" not in text and "<user>" in text
    assert json.loads((tmp_path / "docs" / "trace_examples" / "app_request.json").read_text())["trace_id"] == "tr-D2"
    assert final["problems"] == []


def test_the_invoke_notebook_writes_the_log_then_fails_when_the_answer_does_not_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reply that fails its case is recorded, the App is still stopped, and the run ends in an error."""
    # The App is stopped, so no deployment names the Genie space: with APPLY_GRANTS its ID is given.
    stage = Stage(monkeypatch, tmp_path, {"env": "acc", "apply_grants": "true", "genie_space_id": "space-1"})
    stage.fail = "answer"
    with pytest.raises(RuntimeError, match="turn 1: required_content"):
        runpy.run_path(str(INVOKE_NOTEBOOK))
    assert stage.events == [*GRANTED, "start", "health", "call:D2", "call:follow-up", "stop"]
    text = (tmp_path / "docs" / "agent_app_log.md").read_text()
    assert "- turn 1: required_content: missing citations" in text and "Grants applied by this run (4)" in text


def test_the_invoke_notebook_records_an_app_that_does_not_serve_stops_it_and_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nothing is asked of a process that is not there; the finding is in the log, and the App is not left running."""
    stage = Stage(monkeypatch, tmp_path, {"env": "acc"})
    stage.fail = "process"
    with pytest.raises(RuntimeError, match="did not answer 200 within 240 s"):
        runpy.run_path(str(INVOKE_NOTEBOOK))
    assert stage.events == ["start", "health", "stop"]
    text = (tmp_path / "docs" / "agent_app_log.md").read_text()
    assert "**it did not answer 200** within 240 s (last: 502)" in text and '"application": "RUNNING"' in text
    assert "## C. Two requests" not in text and "## E. Stop" in text and "- the App was reported as started" in text


def test_the_invoke_notebook_says_so_when_nothing_was_ever_released_and_stops_what_it_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An App the bundle created and no release job deployed: starting it resumes nothing, and nothing is asked."""
    stage = Stage(monkeypatch, tmp_path, {"env": "acc"})
    stage.released = False
    with pytest.raises(RuntimeError, match="has no deployment after its compute started"):
        runpy.run_path(str(INVOKE_NOTEBOOK))
    assert stage.events == ["start", "health", "stop"]
    text = (tmp_path / "docs" / "agent_app_log.md").read_text()
    assert "**no deployment is reported**" in text and "bundle run evaluate_deploy_app -t acc" in text
    assert "## C. Two requests" not in text and "## E. Stop" in text
