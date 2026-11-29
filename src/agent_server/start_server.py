"""Entry point of the App: `uv run start-server` (`[project.scripts]` in pyproject.toml).

`AgentServer("ResponsesAgent")` is MLflow's FastAPI application: it validates each request as a
Responses API request, calls the registered handler inside a span, and serves `POST /responses`
(what the OpenAI client calls), `POST /invocations`, `GET /health` and `GET /agent/info`. There is
no user interface: the App is an API.
"""

# The handlers module performs the credential hand-over when it is imported, so it comes first.
# isort: off
import agent_server.agent  # noqa: F401 - imported for its side effects: credentials, tracing, handlers
from mlflow.genai.agent_server import AgentServer
# isort: on

server = AgentServer("ResponsesAgent")
app = server.app


def main() -> None:
    """Run the server on the port Databricks Apps expects (8000 unless `--port` is given)."""
    server.run(app_import_string="agent_server.start_server:app")
