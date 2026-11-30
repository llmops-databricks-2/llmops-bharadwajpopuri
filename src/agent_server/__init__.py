"""The Databricks App that serves the Evidence Curator: MLflow's AgentServer around `evidence_curator`.

Four small modules, in the order they run when the App starts (`uv run start-server`):

- `auth`: read the environment's service principal credentials from Unity Catalog secrets, as the
  App's own identity, and make them the process's Databricks credentials;
- `agent`: load the configuration, call `auth`, then configure tracing, assemble the agent and
  register the two request handlers;
- `start_server`: create the server and expose its entry point;
- `http_metrics` (lecture 6): time every HTTP response the server sends, exported as App telemetry.

The research logic stays in `evidence_curator`; nothing here decides what the agent does.
"""
