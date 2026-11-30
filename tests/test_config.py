"""Tests of the configuration code, not of the provisioned values.

What is checked is how `ProjectConfig.from_yaml` behaves on files written here: which keys are shared
across environments and which are per environment, what a missing environment or an unknown
environment does, that the tunables default when their block is absent and are read when it is
present, and how the derived names compose. The real `project_config.yml` is loaded once at the end
only to prove it parses; its ids are facts of the workspace, not of this code.
"""

import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from evidence_curator.config import ENVIRONMENTS, ProjectConfig, load_config, parameter

PROJECT_CONFIG = Path(__file__).resolve().parents[1] / "project_config.yml"

ENV_BLOCK = {
    "catalog": "cat",
    "schema": "sch",
    "volume": "vol",
    "llm_endpoint": "chat-service",
    "embedding_endpoint": "embed-endpoint",
    "embedding_service": "embed-service",
    "warehouse_id": "wh",
    "experiment_path": "/exp",
}


def write(tmp_path: Path, data: dict) -> str:
    """Write a config file and return its path."""
    path = tmp_path / "project_config.yml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_environment_block_is_loaded_and_names_compose(tmp_path: Path) -> None:
    """The environment's keys load through their aliases and the derived names join catalog, schema, volume."""
    cfg = ProjectConfig.from_yaml(write(tmp_path, {"dev": ENV_BLOCK}), "dev")
    assert cfg.schema == "sch" and cfg.db_schema == "sch"
    assert cfg.full_schema_name == "cat.sch"
    assert cfg.full_volume_path == "cat.sch.vol"
    assert cfg.lakebase_instance is None and cfg.genie_space_id is None


def test_shared_keys_apply_to_every_environment_unless_overridden(tmp_path: Path) -> None:
    """usage_policy_id and the tunable blocks sit at the top level once; an environment may override them."""
    data = {
        "usage_policy_id": "policy-1",
        "search": {"max_results": 7},
        "dev": ENV_BLOCK,
        "acc": {**ENV_BLOCK, "usage_policy_id": "policy-acc"},
        "prd": ENV_BLOCK,
    }
    path = write(tmp_path, data)
    assert ProjectConfig.from_yaml(path, "dev").usage_policy_id == "policy-1"
    assert ProjectConfig.from_yaml(path, "acc").usage_policy_id == "policy-acc"
    assert ProjectConfig.from_yaml(path, "prd").search.max_results == 7


def test_tunables_default_when_their_block_is_absent(tmp_path: Path) -> None:
    """A file with only the provisioned keys still loads; the code's defaults fill the tunables."""
    cfg = ProjectConfig.from_yaml(write(tmp_path, {"dev": ENV_BLOCK}), "dev")
    assert cfg.gateway.embedding_batch_size == 32 and cfg.gateway.query_wait_budget_s == 90.0
    assert cfg.search.max_results == 10 and cfg.search.default_results == 5 and cfg.search.excerpt_chars == 600
    assert cfg.agent.max_iterations == 6 and cfg.agent.max_tool_calls == 8 and cfg.agent.genie_max_wait_s == 30.0


def test_tunables_are_read_and_typed(tmp_path: Path) -> None:
    """Values in the blocks replace the defaults and are coerced to their types; unknown keys are rejected."""
    data = {
        "dev": ENV_BLOCK,
        "gateway": {"rate_limit_first_wait_s": "5", "split_after_hits": 2},
        "agent": {"max_iterations": 3},
    }
    cfg = ProjectConfig.from_yaml(write(tmp_path, data), "dev")
    assert cfg.gateway.rate_limit_first_wait_s == 5.0 and cfg.gateway.split_after_hits == 2
    assert cfg.agent.max_iterations == 3 and cfg.agent.max_tool_calls == 8
    with pytest.raises(ValueError):
        ProjectConfig.from_yaml(write(tmp_path, {"dev": ENV_BLOCK, "search": {"max_results": "many"}}), "dev")


def test_missing_or_unknown_environment_is_an_error(tmp_path: Path) -> None:
    """An environment that is not in the file, or not one of dev/acc/prd, fails loudly."""
    path = write(tmp_path, {"dev": ENV_BLOCK})
    with pytest.raises(ValueError, match="'acc' not found"):
        ProjectConfig.from_yaml(path, "acc")
    with pytest.raises(ValueError, match="Invalid environment"):
        ProjectConfig.from_yaml(path, "test")
    assert ENVIRONMENTS == ("dev", "acc", "prd")


def test_required_keys_are_enforced(tmp_path: Path) -> None:
    """A provisioned key missing from the environment block is a validation error, not a None."""
    incomplete = {k: v for k, v in ENV_BLOCK.items() if k != "warehouse_id"}
    with pytest.raises(ValueError, match="warehouse_id"):
        ProjectConfig.from_yaml(write(tmp_path, {"dev": incomplete}), "dev")


def test_load_config_finds_the_file_above_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A notebook runs from notebooks/, one level below the repo root; the relative name still resolves."""
    write(tmp_path, {"dev": ENV_BLOCK})
    below = tmp_path / "notebooks"
    below.mkdir()
    monkeypatch.chdir(below)
    assert load_config("project_config.yml", "dev").catalog == "cat"


def test_the_repository_config_parses_for_every_environment() -> None:
    """The committed file loads for dev, acc and prd (values are the workspace's; only parsing is checked)."""
    for env in ENVIRONMENTS:
        cfg = ProjectConfig.from_yaml(str(PROJECT_CONFIG), env)
        assert cfg.full_schema_name.startswith(f"llmops_{env}.")


def test_secret_names_and_the_app_name_are_per_environment(tmp_path: Path) -> None:
    """The credential secrets are addressed in the environment's own schema; the App name is optional and per environment."""
    data = {"dev": {**ENV_BLOCK, "agent_app_name": "curator-dev"}, "acc": {**ENV_BLOCK, "catalog": "cat_acc"}}
    dev = ProjectConfig.from_yaml(write(tmp_path, data), "dev")
    acc = ProjectConfig.from_yaml(write(tmp_path, data), "acc")
    assert dev.agent_app_name == "curator-dev" and acc.agent_app_name is None
    assert dev.secret_name("databricks_client_id") == "cat.sch.databricks_client_id"
    assert acc.secret_name("databricks_client_secret") == "cat_acc.sch.databricks_client_secret"


def test_a_job_parameter_falls_back_to_the_environment_variable_then_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside a notebook there are no widgets: the upper-cased variable is read, an unset one gives the default."""
    monkeypatch.setitem(sys.modules, "databricks.sdk.runtime", ModuleType("no_notebook"))  # no dbutils to import
    monkeypatch.setenv("GENIE_SPACE_ID", "from-env")
    monkeypatch.delenv("STOP_AFTER", raising=False)
    assert parameter("genie_space_id", "from-default") == "from-env"
    assert parameter("stop_after", "true") == "true"
