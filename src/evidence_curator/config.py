"""Configuration of the Evidence Curator: the provisioned ids per environment, and the project's tunables.

`project_config.yml` has two kinds of entry. The `dev`, `acc` and `prd` blocks hold what the course
provisioned for each environment (catalog, schema, model services, warehouse, Lakebase project);
the top-level blocks hold values that are the same everywhere and that the code should not hard-code:
the usage policy, the gateway's rate-limit waits, the search tool's result and excerpt bounds, the
agent's budgets. `ProjectConfig.from_yaml(path, env)` merges one environment block with the shared
blocks; every tunable has a default, so a config file without the block still loads.

This module replaces the course template's `arxiv_curator.config` for the project's own code; the
template package is left as the course ships it (Maria's review of PR #5: course code and project
code apart).
"""

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

ENVIRONMENTS = ("dev", "acc", "prd")
# The two Unity Catalog secrets the course provisioned in every environment's schema: the application ID and
# the OAuth secret of that environment's service principal. The deployed App reads them at start-up
# (agent_server.auth) and the release job grants the App's own identity access to exactly these two
# (evidence_curator.app_permissions).
CLIENT_ID_SECRET = "databricks_client_id"
CLIENT_SECRET_SECRET = "databricks_client_secret"
SHARED_KEYS = ("usage_policy_id", "gateway", "search", "agent")


class GatewaySettings(BaseModel):
    """How the gateway's limits are waited out (lecture 2: the embedding step, lecture 3: query embeddings)."""

    embedding_batch_size: int = Field(32, description="Texts per embeddings call in the processing job")
    rate_limit_first_wait_s: float = Field(15.0, description="First wait after a 429 or a transient 400")
    rate_limit_max_wait_s: float = Field(60.0, description="Longest single wait; waits double up to this")
    rate_limit_budget_s: float = Field(2700.0, description="Total waiting allowed in the batch job before giving up")
    query_wait_budget_s: float = Field(
        90.0, description="Total waiting allowed for one query embedding (a user is waiting)"
    )
    split_after_hits: int = Field(3, description="Consecutive 429s after which a batch is halved")


class SearchSettings(BaseModel):
    """Bounds of the search_papers tool."""

    max_results: int = Field(10, description="Most passages one call may return")
    default_results: int = Field(5, description="Passages returned when the model does not say")
    excerpt_chars: int = Field(600, description="Characters of each passage shown to the model")


class AgentSettings(BaseModel):
    """Budgets of the agent loop and of the Genie tool."""

    max_iterations: int = Field(6, description="Model calls per turn; the last is made without tools")
    max_tool_calls: int = Field(8, description="Tool executions per turn")
    history_messages: int = Field(12, description="Previous messages replayed from session memory")
    genie_poll_interval_s: float = Field(2.0, description="Seconds between polls of a pending Genie answer")
    genie_max_wait_s: float = Field(30.0, description="Seconds to wait for a Genie answer before returning PENDING")


class ProjectConfig(BaseModel):
    """One environment's provisioned settings plus the shared tunables."""

    catalog: str = Field(..., description="Unity Catalog name")
    db_schema: str = Field(..., description="Schema name", alias="schema")
    volume: str = Field(..., description="Volume name")
    llm_endpoint: str = Field(..., description="AI Gateway chat model service name")
    embedding_endpoint: str = Field(
        ..., description="Embedding serving endpoint for ai_query, AI Search and model resources"
    )
    embedding_service: str = Field(..., description="AI Gateway embedding model service name for the OpenAI client")
    experiment_path: str = Field(..., description="MLflow experiment path for this environment")
    warehouse_id: str = Field(..., description="Warehouse ID")
    genie_space_id: str | None = Field(None, description="Genie space ID for MCP integration")
    lakebase_instance: str | None = Field(None, description="Lakebase project provisioned for this student")
    agent_app_name: str | None = Field(None, description="Databricks App that serves the agent in this environment")
    usage_policy_id: str | None = Field(None, description="Usage policy to set on every serverless resource")
    gateway: GatewaySettings = Field(default_factory=GatewaySettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)

    model_config = {"populate_by_name": True}

    @classmethod
    def from_yaml(cls, config_path: str, env: str = "dev") -> "ProjectConfig":
        """Load one environment's block merged with the shared top-level blocks."""
        if env not in ENVIRONMENTS:
            raise ValueError(f"Invalid environment: {env}. Expected one of {ENVIRONMENTS}")
        with open(config_path) as f:
            config_data = yaml.safe_load(f) or {}
        if env not in config_data:
            raise ValueError(f"Environment '{env}' not found in config file")
        merged = dict(config_data[env])
        for key in SHARED_KEYS:
            if key in config_data and key not in merged:
                merged[key] = config_data[key]
        return cls(**merged)

    @property
    def schema(self) -> str:
        """The schema name (the YAML key `schema` is a reserved name in pydantic)."""
        return self.db_schema

    @property
    def full_schema_name(self) -> str:
        """`catalog.schema`."""
        return f"{self.catalog}.{self.db_schema}"

    @property
    def full_volume_path(self) -> str:
        """`catalog.schema.volume`."""
        return f"{self.catalog}.{self.schema}.{self.volume}"

    def secret_name(self, key: str) -> str:
        """Return the three-part name of a Unity Catalog secret in this environment's schema."""
        return f"{self.catalog}.{self.db_schema}.{key}"


def load_config(config_path: str = "project_config.yml", env: str = "dev") -> ProjectConfig:
    """Load the configuration, searching up to three directories up for a relative path (notebooks run below the root)."""
    if not Path(config_path).is_absolute():
        current = Path.cwd()
        for _ in range(3):
            candidate = current / config_path
            if candidate.exists():
                config_path = str(candidate)
                break
            current = current.parent
    return ProjectConfig.from_yaml(config_path, env)


def get_env() -> str:
    """Return the environment name from `ENV`, `dev` by default."""
    return os.getenv("ENV", "dev")


def parameter(name: str, default: str = "") -> str:
    """Read a job parameter: a notebook widget in a Databricks job, the upper-cased environment variable elsewhere.

    The same notebook then runs as a job task (parameters from the bundle) and from a terminal
    (`GENIE_SPACE_ID=... uv run python notebooks/...`). An empty value falls back to the default.
    """
    try:
        from databricks.sdk.runtime import dbutils

        dbutils.widgets.text(name, default)
        return dbutils.widgets.get(name) or default
    except Exception:  # noqa: BLE001 - no notebook context
        return os.environ.get(name.upper(), default)
