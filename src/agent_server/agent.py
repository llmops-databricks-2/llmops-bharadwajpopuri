"""The request handlers of the Evidence Curator App, and the start-up sequence in front of them.

Importing this module is the App's start-up. Its order is deliberate and the imports below the
hand-over carry a suppression for that reason: configuration first (plain YAML, no Databricks
client), then the credential hand-over, and only then MLflow and the agent's clients, so that
nothing is created under the App's own identity (`agent_server.auth`).

Configuration comes from the App's environment (`config.env` in resources/agent_app.yml):
`EVIDENCE_CURATOR_ENV` selects the block of project_config.yml, `GENIE_SPACE_ID` is the space the
bundle deployed for that environment, and `GIT_SHA` is read by the trace tags. A notebook reads the
same values from widgets; the App runtime has no widgets, no Spark and no `dbutils`.

Start-up fails, visibly in the App's logs, when the secrets cannot be read, when the experiment of
the environment is not bound to this environment's trace tables, or when no Genie space ID is set.
Each step logs a line when it is done, so the log of a process that never listened ends at the step
that stopped it; a failed start shows outside as HTTP 502 on every route and as nothing else.
It does not touch Lakebase or Genie: a missing permission there surfaces on the first request, as
a tool error in the reply and in the trace, where the release check looks for it.
"""

import os
from collections.abc import AsyncIterator

from loguru import logger

from agent_server.auth import setup_auth
from evidence_curator.config import load_config

ENV = os.getenv("EVIDENCE_CURATOR_ENV", "dev")
cfg = load_config("project_config.yml", env=ENV)
logger.info(f"start-up 1/4: configuration of {ENV!r} loaded; revision {os.getenv('GIT_SHA', 'unknown')}")
setup_auth(cfg)
logger.info("start-up 2/4: credentials handed over, the process now acts as the environment's service principal")

# From here on every client authenticates as the environment's service principal.
import mlflow  # noqa: E402 - after the credential hand-over, on purpose
from mlflow.genai.agent_server import invoke, stream  # noqa: E402 - after the credential hand-over
from mlflow.types.responses import (  # noqa: E402 - after the credential hand-over
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from evidence_curator.serving import (  # noqa: E402 - after the credential hand-over
    build_runtime,
    respond_off_loop,
    respond_stream_off_loop,
)
from evidence_curator.tracing import configure_tracing  # noqa: E402 - after the credential hand-over

mlflow.set_tracking_uri("databricks")
experiment = configure_tracing(cfg)
logger.info(f"start-up 3/4: experiment {cfg.experiment_path} selected, traces go to {cfg.full_schema_name}")
runtime = build_runtime(cfg, genie_space_id=os.getenv("GENIE_SPACE_ID"))
logger.info("start-up 4/4: agent assembled; the server binds its port next")


@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Answer a Responses API request with one agent turn (POST /responses, POST /invocations).

    Asynchronous on purpose: the turn runs in a worker thread and this coroutine waits for it, so
    the server's event loop is neither blocked by a turn nor in the way of code that starts a loop.
    """
    return await respond_off_loop(runtime, request)


@stream()
async def stream_handler(request: ResponsesAgentRequest) -> AsyncIterator[ResponsesAgentStreamEvent]:
    """Answer a request sent with `stream: true`: the finished answer as one event."""
    async for event in respond_stream_off_loop(runtime, request):
        yield event
