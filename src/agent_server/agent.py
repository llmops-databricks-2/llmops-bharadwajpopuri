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
It does not touch Lakebase or Genie: a missing permission there surfaces on the first request, as
a tool error in the reply and in the trace, where the release check looks for it.
"""

import os
from collections.abc import Iterator

from agent_server.auth import setup_auth
from evidence_curator.config import load_config

ENV = os.getenv("EVIDENCE_CURATOR_ENV", "dev")
cfg = load_config("project_config.yml", env=ENV)
setup_auth(cfg)

# From here on every client authenticates as the environment's service principal.
import mlflow  # noqa: E402 - after the credential hand-over, on purpose
from mlflow.genai.agent_server import invoke, stream  # noqa: E402 - after the credential hand-over
from mlflow.types.responses import (  # noqa: E402 - after the credential hand-over
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from evidence_curator.serving import build_runtime, respond, respond_stream  # noqa: E402 - after the hand-over
from evidence_curator.tracing import configure_tracing  # noqa: E402 - after the credential hand-over

mlflow.set_tracking_uri("databricks")
experiment = configure_tracing(cfg)
runtime = build_runtime(cfg, genie_space_id=os.getenv("GENIE_SPACE_ID"))


@invoke()
def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Answer a Responses API request with one agent turn (POST /responses, POST /invocations)."""
    return respond(runtime.new_agent(), request)


@stream()
def stream_handler(request: ResponsesAgentRequest) -> Iterator[ResponsesAgentStreamEvent]:
    """Answer a request sent with `stream: true`: the finished answer as one event."""
    yield from respond_stream(runtime.new_agent(), request)
