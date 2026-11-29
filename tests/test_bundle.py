"""Tests of the deployment definitions: the YAML files, read as data, agree with each other and with the code.

A bundle is validated for real only against a workspace (`databricks bundle validate`), which these
tests cannot do. What they can do is catch the mistakes that validation does not: two places that
must say the same thing and no longer do (the App's name, its command and variables), an ordering
that was silently dropped (tables before the Genie space), and a lock file that would not reach
the App. The release workflows are read the same way in test_workflows.py.
"""

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from evidence_curator import app_permissions, release
from evidence_curator.config import ENVIRONMENTS, ProjectConfig
from evidence_curator.evaluation import load_cases

ROOT = Path(__file__).resolve().parents[1]


def _yaml(path: str | Path) -> dict[Any, Any]:
    return yaml.safe_load((ROOT / path).read_text())


def _resources(path: str) -> dict[str, Any]:
    return _yaml(path)["resources"]


BUNDLE = _yaml("databricks.yml")
APP = _resources("resources/agent_app.yml")["apps"]["evidence_curator_app"]

# ----------------------------------------------------------------------------- the App


@pytest.mark.parametrize("env", ENVIRONMENTS)
def test_the_app_name_is_the_configured_one_and_a_legal_app_name(env: str) -> None:
    """The bundle creates the App under the name the code looks it up by: unique, lowercase, at most 30 characters."""
    configured = ProjectConfig.from_yaml(str(ROOT / "project_config.yml"), env).agent_app_name
    assert configured == APP["name"].replace("${bundle.target}", env)
    assert re.fullmatch(r"[a-z0-9-]{2,30}", configured)
    assert set(BUNDLE["targets"]) == set(ENVIRONMENTS)


def test_the_bundle_and_the_sdk_deploy_the_app_with_the_same_command_and_variables() -> None:
    """`bundle run` reads agent_app.yml, the release job passes release.app_environment: they must not drift."""
    assert APP["config"]["command"] == release.APP_COMMAND
    declared = {entry["name"]: entry["value"] for entry in APP["config"]["env"]}
    assert set(declared) == set(release.app_environment("dev", "space", "sha"))
    assert declared == {
        "EVIDENCE_CURATOR_ENV": "${bundle.target}",
        "GENIE_SPACE_ID": "${resources.genie_spaces.evidence-curator-space.id}",
        "GIT_SHA": "${var.git_sha}",
    }
    assert APP["source_code_path"] == "../" and APP["usage_policy_id"] == "${var.usage_policy_id}"
    assert "lifecycle" not in APP  # nothing starts on `bundle deploy`: the release job starts and stops the App


def test_the_app_source_installs_with_uv_from_the_lock_file_and_starts_the_server() -> None:
    """pyproject.toml and uv.lock travel with the source, no requirements.txt switches the App to pip."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["project"]["scripts"]["start-server"] == "agent_server.start_server:main"
    assert "agent_server*" in project["tool"]["setuptools"]["packages"]["find"]["include"]
    assert project["project"]["requires-python"] == "==3.12.*"
    assert (ROOT / "uv.lock").exists() and not (ROOT / "requirements.txt").exists()
    ignored = {line.strip() for line in (ROOT / ".gitignore").read_text().splitlines()}
    assert "uv.lock" not in ignored and "*.lock" not in ignored
    assert (ROOT / "src" / "agent_server" / "start_server.py").exists()


# ----------------------------------------------------------------------------- order of deployment


def test_the_genie_space_waits_for_a_run_of_the_initialization_job() -> None:
    """Job, a run of it on every deploy, then the space: without the dependency a fresh environment fails."""
    init = _resources("resources/initialize_data.yml")
    run = init["job_runs"]["initialize-tables"]
    assert run["job_id"] == "${resources.jobs.initialize_data.id}"
    assert run["lifecycle"]["triggers"] == [{"on_bundle_deploy": True}]
    task = init["jobs"]["initialize_data"]["tasks"][0]["notebook_task"]
    assert task["base_parameters"] == {"env": "${bundle.target}", "only_if_missing": "true"}
    assert (ROOT / "resources" / task["notebook_path"]).exists()
    space = _resources("resources/genie_space.yml")["genie_spaces"]["evidence-curator-space"]
    assert space["lifecycle"]["depends_on"] == [{"resource": "job_runs.initialize-tables"}]
    refresh = _resources("resources/prepare_data.job.yml")["jobs"]["prepare_trials"]["tasks"][0]["notebook_task"]
    assert "only_if_missing" not in refresh["base_parameters"]  # the manual refresh still overwrites


def test_the_bundle_requires_a_cli_that_knows_job_runs_and_names_each_release_folder() -> None:
    """lifecycle.depends_on and job_runs need CLI 1.23; acc and prd upload each commit to its own folder."""
    assert BUNDLE["bundle"]["databricks_cli_version"] == ">= 1.23.0"
    assert BUNDLE["variables"]["git_sha"]["default"] == "local"
    for env in ("acc", "prd"):
        target = BUNDLE["targets"][env]
        assert target["mode"] == "production" and target["variables"]["catalog"] == f"llmops_{env}"
        assert target["workspace"]["file_path"] == "${workspace.root_path}/versions/${var.git_sha}/files"
    assert (
        BUNDLE["targets"]["dev"]["mode"] == "development" and "file_path" not in BUNDLE["targets"]["dev"]["workspace"]
    )


def test_the_release_job_gets_its_ids_from_the_bundle() -> None:
    """One task; the environment, the space, the uploaded source and the commit are parameters, not constants."""
    job = _resources("resources/evaluate_deploy_app.job.yml")["jobs"]["evaluate_deploy_app"]
    assert {p["name"]: p["default"] for p in job["parameters"]} == {
        "env": "${bundle.target}",
        "genie_space_id": "${resources.genie_spaces.evidence-curator-space.id}",
        "source_code_path": "${workspace.file_path}",
        "git_sha": "${var.git_sha}",
        "stop_after": "true",
    }
    [task] = job["tasks"]
    assert (ROOT / "resources" / task["notebook_task"]["notebook_path"]).exists()
    assert job["budget_policy_id"] == "${var.usage_policy_id}" and job["max_concurrent_runs"] == 1


def test_the_cases_asked_of_the_deployed_app_need_both_tools() -> None:
    """A release check that never touches Genie, or never touches Lakebase, proves nothing about that grant."""
    checked = [case for case in load_cases(ROOT / "eval" / "cases.yml") if case.get("release_check")]
    assert {case["id"] for case in checked} == {"D2", "D4"}
    needed = {tool for case in checked for tool in case["expectations"]["tools_required"]}
    assert needed == {"search_papers", "query_trials"}
    assert all(case["expectations"].get("must_cite") for case in checked)


def test_the_tables_granted_for_genie_are_the_tables_of_the_space() -> None:
    """Two places name the space's tables: the bundle, which builds the space, and the grant. They must not drift."""
    space = _resources("resources/genie_space.yml")["genie_spaces"]["evidence-curator-space"]
    tables = [table["identifier"] for table in space["serialized_space"]["data_sources"]["tables"]]
    assert tables == [f"${{var.catalog}}.${{var.schema}}.{name}" for name in app_permissions.GENIE_TABLES]
