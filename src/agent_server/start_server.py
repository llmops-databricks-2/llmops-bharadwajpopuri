"""Entry point of the App: `uv run start-server` (`[project.scripts]` in pyproject.toml).

`AgentServer("ResponsesAgent")` is MLflow's FastAPI application: it validates each request as a
Responses API request, calls the registered handler inside a span, and serves `POST /responses`
(what the OpenAI client calls), `POST /invocations`, `GET /health` and `GET /agent/info`. There is
no user interface: the App is an API.
"""

import os
import sys

# The handlers module performs the credential hand-over when it is imported, so it comes first.
# isort: off
import agent_server.agent  # noqa: F401 - imported for its side effects: credentials, tracing, handlers
from mlflow.genai.agent_server import AgentServer
# isort: on

server = AgentServer("ResponsesAgent")
app = server.app


def main() -> None:
    """Run the server on the port the Apps proxy forwards to: `DATABRICKS_APP_PORT`, else 8000, on all interfaces.

    `AgentServer.run` reads `--port` from the command line and defaults to 8000, which is also the
    platform's default. The App states the platform's value instead of relying on two defaults being
    equal: a process on any other port is RUNNING for the platform and a 502 for every caller.
    """
    port = os.environ.get("DATABRICKS_APP_PORT")
    if port and "--port" not in sys.argv:
        sys.argv += ["--port", port]
    server.run(app_import_string="agent_server.start_server:app")
