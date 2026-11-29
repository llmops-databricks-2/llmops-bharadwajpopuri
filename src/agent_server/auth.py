"""Make the environment's service principal the identity of the App process, before anything else runs.

A Databricks App starts as its own service principal: Databricks creates one with every App and
injects its credentials as `DATABRICKS_CLIENT_ID` and `DATABRICKS_CLIENT_SECRET`. That identity has
no access to the model service, Lakebase, the Genie space or the trace tables, and granting it all
of that would need management rights on shared resources that a project does not have. The course
instead provisioned one service principal per environment with that access, and stored its
credentials as two Unity Catalog secrets in the environment's schema.

So start-up is a hand-over. The App's own identity does exactly one thing, which the release job
granted it: read those two secrets. Their values then replace the injected credentials in this
process, and every client created afterwards (the SDK, the gateway client, MLflow's trace exporter)
authenticates as the environment's service principal. The order matters: a client created before
the hand-over keeps the App's identity, which is why `agent_server.agent` calls this before it
imports MLflow.

What this is not: on-behalf-of-user access. Whoever calls the App, the agent acts as the one service
principal. And the App does not replace its platform identity; it changes which credentials its own
clients use. A failed read stops start-up: an agent running as the wrong identity would answer
without tools and lose its traces, which is worse than not starting.
"""

import os

from databricks.sdk import WorkspaceClient

from evidence_curator.config import CLIENT_ID_SECRET, CLIENT_SECRET_SECRET, ProjectConfig

HANDED_OVER = "EVIDENCE_CURATOR_IDENTITY"  # set once the hand-over is done, so a child process does not repeat it


def setup_auth(cfg: ProjectConfig) -> None:
    """Read the service principal's credentials from the environment's UC secrets and put them in `os.environ`.

    The secret values are never logged or returned. A process that inherits an environment in which
    the hand-over already happened (a server worker) skips it: it would otherwise read the secrets as
    the service principal itself, which holds no grant on them.
    """
    if os.environ.get(HANDED_OVER) == "service-principal":
        return
    workspace = WorkspaceClient()  # the App's own service principal, from the injected credentials
    values = {}
    for key in (CLIENT_ID_SECRET, CLIENT_SECRET_SECRET):
        secret = workspace.secrets_uc.get_secret(full_name=cfg.secret_name(key), include_value=True)
        if not secret.effective_value:
            raise RuntimeError(
                f"{cfg.secret_name(key)} was returned without a value: the App's service principal needs READ SECRET "
                "on it, plus USE CATALOG and USE SCHEMA on its parents (evidence_curator.app_permissions)"
            )
        values[key] = secret.effective_value
    os.environ["DATABRICKS_CLIENT_ID"] = values[CLIENT_ID_SECRET]
    os.environ["DATABRICKS_CLIENT_SECRET"] = values[CLIENT_SECRET_SECRET]
    os.environ["DATABRICKS_HOST"] = workspace.config.host
    os.environ[HANDED_OVER] = "service-principal"
