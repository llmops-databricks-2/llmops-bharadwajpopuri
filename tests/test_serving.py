"""Tests of the serving layer: the agent's assembly, the Responses API adapter, and the App's wire contract.

The adapter is tested twice. As functions, on hand-built requests, for what it reads and returns.
And through the real thing: MLflow's AgentServer with the same two handlers the App registers, called
over HTTP by the same client code the release job uses (`release.call_app`), with the scripted model
of test_agent.py behind it. No workspace, no gateway, no Lakebase: what is proven is the contract
between the caller and the App, which is the part a deployment cannot change without a client noticing.
"""

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mlflow.genai.agent_server import AgentServer, invoke, server, stream
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse, ResponsesAgentStreamEvent
from test_agent import PASSAGE, StubClient, StubMemory, _answer, _calls, _search_tool, _tool_call

from evidence_curator import serving
from evidence_curator.agent import EvidenceCuratorAgent
from evidence_curator.config import ProjectConfig
from evidence_curator.release import call_app, reply_problems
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
    lakebase_instance="lb-someone",
)
QUESTION = "What did SURMOUNT-OSA report for AHI?"
ANSWER = "AHI fell by 25.3 events/h (PMC11111111, NCT05412004)."


def _scripted_agent(memory: StubMemory | None = None) -> EvidenceCuratorAgent:
    """Build an agent whose model searches once and then answers with both citations."""
    responses = [_calls(_tool_call("search_papers", {"query": "SURMOUNT-OSA AHI"}, "c1")), _answer(ANSWER)]
    registry = ToolRegistry().add(_search_tool([PASSAGE]), resolve_therapy_tool())
    return EvidenceCuratorAgent(StubClient(responses), "course_ops.gateway.chat", registry, memory=memory)  # type: ignore[arg-type]


def _request(**fields: Any) -> ResponsesAgentRequest:  # noqa: ANN401 - request fields
    return ResponsesAgentRequest(**{"input": [{"role": "user", "content": QUESTION}], **fields})


# ----------------------------------------------------------------------------- reading the request


def test_the_question_is_the_last_user_message_and_ids_come_from_custom_inputs() -> None:
    """Earlier messages are not replayed (memory holds the conversation); session and request IDs are read as strings."""
    request = ResponsesAgentRequest(
        input=[
            {"role": "user", "content": "an earlier question"},
            {"role": "assistant", "content": "an earlier answer"},
            {"role": "user", "content": [{"type": "input_text", "text": "  the question  "}]},
        ],
        custom_inputs={"session_id": "s-1", "request_id": 42},
    )
    assert serving.request_parts(request) == ("the question", "s-1", "42")


def test_a_chat_front_end_conversation_id_is_the_session_when_custom_inputs_has_none() -> None:
    """`context.conversation_id` is the fallback; without either, the turn has no session and no request ID."""
    with_context = _request(context={"conversation_id": "conv-9", "user_id": "u"})
    assert serving.request_parts(with_context) == (QUESTION, "conv-9", None)
    assert (
        serving.request_parts(_request(custom_inputs={"session_id": "s-2"}, context={"conversation_id": "c"}))[1]
        == "s-2"
    )
    assert serving.request_parts(_request()) == (QUESTION, None, None)


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "assistant", "content": "only an assistant message"}],
        [{"role": "user", "content": "   "}],
    ],
)
def test_a_request_without_a_user_question_is_refused(messages: list[dict[str, Any]]) -> None:
    """No user text is the caller's error, said in words the caller can act on."""
    with pytest.raises(ValueError, match="no user message"):
        serving.request_parts(ResponsesAgentRequest(input=messages))


# ----------------------------------------------------------------------------- answering


def test_respond_runs_one_turn_and_reports_how_the_answer_was_reached() -> None:
    """The answer is one output message; custom_outputs carries the finish reason, tools, citations and IDs."""
    memory = StubMemory()
    response = serving.respond(
        _scripted_agent(memory), _request(custom_inputs={"session_id": "s-1", "request_id": "r-1"})
    )
    assert isinstance(response, ResponsesAgentResponse)
    [item] = response.output
    assert item.type == "message" and item.role == "assistant" and item.id == "msg_r-1"
    assert item.content[0]["text"] == ANSWER
    assert response.custom_outputs == {
        "finish_reason": "answer",
        "tools": ["search_papers"],
        "tool_errors": [],
        "citations": ["PMC11111111", "NCT05412004"],
        "model_calls": 2,
        "session_id": "s-1",
        "turn_id": "r-1",
        "trace_id": None,  # tracing is off in this test; with it on, the trace of this request
    }
    assert memory.loads == [("s-1", 12)] and memory.saves[0][:2] == ("s-1", "r-1")  # the request ID is the turn ID


def test_a_tool_that_failed_is_named_so_a_caller_need_not_read_the_prose() -> None:
    """An unknown tool comes back to the model as a structured error; the reply lists it under tool_errors."""
    responses = [_calls(_tool_call("delete_everything", {}, "c1")), _answer("I cannot do that.")]
    agent = EvidenceCuratorAgent(StubClient(responses), "m", ToolRegistry().add(_search_tool([PASSAGE])))  # type: ignore[arg-type]
    outputs = serving.respond(agent, _request()).custom_outputs
    assert outputs["tools"] == ["delete_everything"] and outputs["tool_errors"] == ["delete_everything"]
    assert outputs["session_id"] is None and len(outputs["turn_id"]) == 32  # no request ID given: one is made


def test_a_streaming_request_gets_the_finished_answer_as_one_event() -> None:
    """One `response.output_item.done` event that MLflow's reducer turns into the same answer."""
    events = list(serving.respond_stream(_scripted_agent(), _request()))
    assert [type(e) for e in events] == [ResponsesAgentStreamEvent]
    assert events[0].type == "response.output_item.done" and events[0].custom_outputs["finish_reason"] == "answer"
    reduced = ResponsesAgent.responses_agent_output_reducer(events)
    assert reduced["output"][0]["content"][0]["text"] == ANSWER


# ----------------------------------------------------------------------------- assembly


def test_the_runtime_assembles_the_three_tools_and_leaves_the_schema_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every caller gets the same tools and an environment-scoped memory schema; DDL runs only when asked for."""
    ensured: list[str] = []
    monkeypatch.setattr(serving.LakebaseMemory, "ensure_schema", lambda self: ensured.append(self.schema))
    workspace = SimpleNamespace(config=SimpleNamespace(host="https://workspace.example/"))
    runtime = serving.build_runtime(CFG, workspace=workspace, genie_space_id="space-1")  # type: ignore[arg-type]
    assert runtime.registry.names() == ["search_papers", "query_trials", "resolve_therapy"]
    assert runtime.memory is not None and runtime.memory.schema == "llmops_dev_memory"
    assert str(runtime.client.base_url) == "https://workspace.example/ai-gateway/mlflow/v1/"
    assert ensured == []  # the App's path: no DDL as the serving identity
    agent = runtime.new_agent()
    assert (agent.model, agent.max_iterations, agent.max_tool_calls) == ("course_ops.gateway.chat", 6, 8)
    assert agent.memory is runtime.memory and runtime.new_agent() is not agent

    serving.build_runtime(CFG, workspace=workspace, genie_space_id="space-1", ensure_memory_schema=True)  # type: ignore[arg-type]
    assert ensured == ["llmops_dev_memory"]  # the release job's path


def test_the_runtime_needs_a_genie_space_and_takes_the_configured_one_as_fallback() -> None:
    """Acc and prd have no space ID in project_config.yml: a deployment that passes none must fail loudly."""
    workspace = SimpleNamespace(config=SimpleNamespace(host="https://workspace.example"))
    with pytest.raises(ValueError, match="no Genie space ID"):
        serving.build_runtime(CFG, workspace=workspace)  # type: ignore[arg-type]
    configured = CFG.model_copy(update={"genie_space_id": "from-config"})
    assert "query_trials" in serving.build_runtime(configured, workspace=workspace).registry.names()  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- over HTTP, as the App serves it


@pytest.fixture
def app_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Serve the adapter with MLflow's AgentServer, registered the way `agent_server.agent` registers it."""
    monkeypatch.setattr(server, "_invoke_function", None)  # the decorators allow one registration per process
    monkeypatch.setattr(server, "_stream_function", None)
    agents: list[EvidenceCuratorAgent] = []

    @invoke()
    def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        if "fail" in serving.request_parts(request)[0]:
            raise PermissionError("READ SECRET denied")
        agents.append(_scripted_agent(StubMemory()))
        return serving.respond(agents[-1], request)

    @stream()
    def stream_handler(request: ResponsesAgentRequest) -> Iterator[ResponsesAgentStreamEvent]:
        yield from serving.respond_stream(_scripted_agent(), request)

    with TestClient(AgentServer("ResponsesAgent").app, base_url="http://app.test") as client:
        client.agents = agents  # type: ignore[attr-defined]
        yield client


def test_the_openai_client_gets_an_answer_its_trace_and_the_custom_outputs(
    app_client: TestClient, trace_store: str
) -> None:
    """POST /responses as the release job sends it: 200, the answer text, custom outputs, and one trace ID twice."""
    reply = call_app(
        "http://app.test", "curator-test", "token", QUESTION, session_id="s-7", request_id="r-7", http_client=app_client
    )
    assert reply.status == 200 and reply.text == ANSWER
    assert reply.custom_outputs["tools"] == ["search_papers"] and reply.custom_outputs["session_id"] == "s-7"
    assert reply.custom_outputs["turn_id"] == "r-7"
    assert reply.trace_id and reply.server_trace_id == reply.custom_outputs["trace_id"]  # server span and agent agree
    memory = app_client.agents[0].memory  # type: ignore[attr-defined]
    assert memory.saves[0][:2] == ("s-7", "r-7")
    expectations = {"tools_required": ["search_papers"], "must_cite": ["PMC11111111"]}
    assert reply_problems(reply, expectations) == []
    assert reply_problems(reply, {"tools_required": ["query_trials"], "must_cite": ["PMC2"]}) == [
        "routed_as_expected: used ['search_papers']; missing ['query_trials']; outside the allowed set none",
        "required_content: missing citations ['PMC2']",
    ]


def test_a_handler_error_reaches_the_caller_as_a_status_and_a_message(app_client: TestClient) -> None:
    """The server turns an exception into HTTP 500 with its text: the release check reports it, it does not crash."""
    reply = call_app("http://app.test", "curator-test", "token", "please fail", http_client=app_client)
    assert reply.status == 500 and "READ SECRET denied" in reply.body and reply.text == ""
    [problem] = reply_problems(reply, {})
    assert problem.startswith("HTTP 500") and "READ SECRET denied" in problem


def test_the_app_serves_health_info_and_streaming(app_client: TestClient) -> None:
    """The other routes a deployment relies on: a health check, the agent's description, and `stream: true`."""
    assert app_client.get("/health").json() == {"status": "healthy"}
    assert app_client.get("/agent/info").json()["agent_api"] == "responses"
    streamed = app_client.post("/responses", json={"input": [{"role": "user", "content": QUESTION}], "stream": True})
    assert streamed.status_code == 200 and "response.output_item.done" in streamed.text
    assert ANSWER in streamed.text and streamed.text.rstrip().endswith("data: [DONE]")
    assert app_client.post("/responses", json={"input": "not a list"}).status_code == 400
