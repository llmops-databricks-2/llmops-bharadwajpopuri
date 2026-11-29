"""Serving the agent: one assembly for every caller, and the Responses API at the edge of the App.

Until lecture 5 each notebook built the agent itself: a gateway client, the chunk store, the Genie
space, the tool registry, the session store. A deployed App, the release job that evaluates before
it deploys and the notebooks must run the *same* agent, so the assembly lives here once
(`build_runtime`) and every caller states only what differs: the environment's configuration, the
Genie space of that environment, and whether this process may create the memory schema.

The second half is the contract of the deployed service. The App speaks the Responses API (MLflow's
`AgentServer` validates a `ResponsesAgentRequest` and expects a `ResponsesAgentResponse`), while the
agent's own interface is `chat(question, session_id, turn_id)`. The adapter is deliberately thin:

- **The question is the last user message of `input`.** Earlier messages in the request are not
  replayed: conversation state lives in session memory (lecture 3), keyed by
  `custom_inputs.session_id`, so the App stays stateless and a request stays small.
- **`custom_inputs.request_id` becomes the turn ID**: the trace's `client_request_id` and the
  idempotency key of the memory write, so a retried request neither duplicates history nor hides.
- **`custom_outputs` carries how the answer was reached**: the finish reason, the tools called, the
  tools that returned an error, the citations and the trace ID. A caller, and the release job's
  check of the deployed App, can tell an answer from a limit result or a failed tool without
  parsing prose, and can open the trace of exactly this request.

The agent is not wrapped in an `mlflow.pyfunc.ResponsesAgent` subclass: nothing here is logged or
registered as a model, which is the Model Serving route the lecture keeps optional. An App deploys
source; the adapter is two functions.

Inside the server a turn runs in a worker thread (`respond_off_loop`), not on the event loop that
MLflow's AgentServer awaits its handlers on. The turn is synchronous code, and some of what it calls
starts an event loop of its own: the Genie client wraps every call in `asyncio.run()`, which Python
refuses in a thread whose loop is already running.
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from databricks.sdk import WorkspaceClient
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse, ResponsesAgentStreamEvent
from openai import OpenAI

from evidence_curator.agent import AgentResponse, EvidenceCuratorAgent
from evidence_curator.config import ProjectConfig
from evidence_curator.gateway import gateway_client
from evidence_curator.lakebase import LakebaseConnector
from evidence_curator.mcp_tools import GenieSpace
from evidence_curator.memory import LakebaseMemory
from evidence_curator.tools import ToolRegistry, resolve_therapy_tool, search_papers_tool
from evidence_curator.vector_store import LakebaseChunkStore

# ---------------------------------------------------------------------- assembly


@dataclass
class AgentRuntime:
    """What the agents of one process share: the configuration, the gateway client, the tools, the session store."""

    cfg: ProjectConfig
    client: OpenAI
    registry: ToolRegistry
    memory: LakebaseMemory | None
    one_turn: asyncio.Lock = field(default_factory=asyncio.Lock)  # the server runs one turn at a time (`_off_loop`)

    def new_agent(self) -> EvidenceCuratorAgent:
        """Build an agent with the configured budgets; it keeps nothing between turns, so one per request is cheap."""
        return EvidenceCuratorAgent(
            self.client,
            self.cfg.llm_endpoint,
            self.registry,
            memory=self.memory,
            max_iterations=self.cfg.agent.max_iterations,
            max_tool_calls=self.cfg.agent.max_tool_calls,
            history_messages=self.cfg.agent.history_messages,
        )


def build_runtime(
    cfg: ProjectConfig,
    workspace: WorkspaceClient | None = None,
    genie_space_id: str | None = None,
    ensure_memory_schema: bool = False,
) -> AgentRuntime:
    """Assemble the agent's parts for one environment, as the identity of `workspace`.

    Args:
        cfg: The environment's configuration.
        workspace: The client whose identity every tool, the gateway and Lakebase are reached as; a
            default one is created otherwise (the acting service principal inside the App, once
            `agent_server.auth.setup_auth` has run; the caller in a notebook or a job).
        genie_space_id: The space deployed for this environment (`GENIE_SPACE_ID` in the App, a job
            parameter in the release job); `cfg.genie_space_id` when not given.
        ensure_memory_schema: Create the memory schema and table if missing. That is DDL: the
            release job and the notebooks do it once, as a deployment step; the App never does, so
            the serving identity needs only to read and append rows.

    """
    w = workspace or WorkspaceClient()
    space_id = genie_space_id or cfg.genie_space_id
    if not space_id:
        raise ValueError(
            "no Genie space ID: pass the deployed space's ID (GENIE_SPACE_ID in the App, the genie_space_id job "
            "parameter) or set genie_space_id in project_config.yml"
        )
    store = LakebaseChunkStore(cfg, workspace=w)
    genie = GenieSpace(
        workspace=w,
        space_id=space_id,
        poll_interval_s=cfg.agent.genie_poll_interval_s,
        max_wait_s=cfg.agent.genie_max_wait_s,
    )
    registry = ToolRegistry().add(
        search_papers_tool(store, settings=cfg.search), genie.query_trials_tool(), resolve_therapy_tool()
    )
    memory = LakebaseMemory(LakebaseConnector(cfg.lakebase_instance or "", workspace=w), schema=f"{cfg.catalog}_memory")
    if ensure_memory_schema:
        memory.ensure_schema()
    return AgentRuntime(cfg=cfg, client=gateway_client(w), registry=registry, memory=memory)


# ---------------------------------------------------------------------- the Responses API adapter


def _text_of(content: object) -> str:
    """Flatten a Responses message content (a string, or parts carrying `text`) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [part.get("text") for part in content if isinstance(part, dict)]
        return "\n".join(text for text in parts if isinstance(text, str))
    return ""


def request_parts(request: ResponsesAgentRequest) -> tuple[str, str | None, str | None]:
    """Read the question, the session ID and the request ID out of a Responses request.

    The session comes from `custom_inputs.session_id`, else from `context.conversation_id` (what a
    chat front end sends); without either the turn runs without memory.
    """
    question = ""
    for item in reversed(request.input):
        message = item if isinstance(item, dict) else item.model_dump()
        if message.get("role") == "user":
            question = _text_of(message.get("content")).strip()
            break
    if not question:
        raise ValueError("the request has no user message with text: send input=[{'role': 'user', 'content': '...'}]")
    custom = request.custom_inputs or {}
    context = request.context
    session_id = custom.get("session_id") or (context.conversation_id if context is not None else None)
    request_id = custom.get("request_id")
    return question, (str(session_id) if session_id else None), (str(request_id) if request_id else None)


def custom_outputs_of(response: AgentResponse) -> dict[str, Any]:
    """Return what the caller is told about a turn besides the answer; no evidence text, the trace has it."""
    return {
        "finish_reason": response.finish_reason,
        "tools": response.tools_used,
        "tool_errors": [call.name for call in response.tool_calls if not call.ok],
        "citations": response.citations,
        "model_calls": response.iterations,
        "session_id": response.session_id,
        "turn_id": response.turn_id,
        "trace_id": response.trace_id,
    }


def _answer_item(response: AgentResponse) -> dict[str, Any]:
    return ResponsesAgent.create_text_output_item(text=response.answer, id=f"msg_{response.turn_id}")


def _turn(agent: EvidenceCuratorAgent, request: ResponsesAgentRequest) -> AgentResponse:
    question, session_id, request_id = request_parts(request)
    return agent.chat(question, session_id=session_id, turn_id=request_id or uuid4().hex)


def respond(agent: EvidenceCuratorAgent, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Answer one Responses request with one agent turn."""
    response = _turn(agent, request)
    return ResponsesAgentResponse(output=[_answer_item(response)], custom_outputs=custom_outputs_of(response))


def respond_stream(agent: EvidenceCuratorAgent, request: ResponsesAgentRequest) -> Iterator[ResponsesAgentStreamEvent]:
    """Answer a streaming Responses request: the finished answer as one event.

    The tool loop is not streamed token by token (each model call is awaited whole so its tool calls
    can be validated), so a streaming client gets the same content as a non-streaming one, in the
    event shape it expects.
    """
    response = _turn(agent, request)
    yield ResponsesAgentStreamEvent(
        type="response.output_item.done", item=_answer_item(response), custom_outputs=custom_outputs_of(response)
    )


# ---------------------------------------------------------------------- inside the server


async def _off_loop[T](runtime: AgentRuntime, turn: Callable[..., T], request: ResponsesAgentRequest) -> T:
    """Run `turn(agent, request)` in a worker thread, one at a time, while the event loop stays free."""
    async with runtime.one_turn:
        return await asyncio.to_thread(turn, runtime.new_agent(), request)


async def respond_off_loop(runtime: AgentRuntime, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Answer one Responses request from inside an asynchronous server.

    MLflow's AgentServer awaits its handler on the event loop. Running the turn there, as the first
    releases did, costs twice. Nothing else is served while a turn runs, not even `/health`. And any
    call that starts its own loop fails: `databricks_mcp` wraps each Genie call in `asyncio.run()`,
    so in the deployed App every `query_trials` call returned "asyncio.run() cannot be called from a
    running event loop", while the same agent worked in the release job, whose notebook patches the
    loop with `nest_asyncio`. A worker thread has no running loop, so nothing has to be patched.

    `asyncio.to_thread` copies the context variables into the thread, so the turn's spans remain
    children of the server's span and the reply still names the request's trace. Turns are taken
    one at a time, as before: the agent's clients are shared and were never used concurrently.
    """
    return await _off_loop(runtime, respond, request)


async def respond_stream_off_loop(
    runtime: AgentRuntime, request: ResponsesAgentRequest
) -> AsyncIterator[ResponsesAgentStreamEvent]:
    """Answer a streaming request from inside an asynchronous server: the turn in a worker thread, then its events."""
    for event in await _off_loop(runtime, lambda agent, req: list(respond_stream(agent, req)), request):
        yield event
