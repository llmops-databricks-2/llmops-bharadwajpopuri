"""Tests of the GitHub workflows, read as data: what starts a release, in which order, and as whom.

GitHub runs these files, not pytest, so nothing here proves that a release works. The tests pin the
properties that are easy to lose in an edit and expensive to lose in practice: the checks run on
the locked dependencies, a release starts only by hand, production comes after acceptance, the job
runs in the GitHub environment named by its target (which is what makes the reviewers and the
variables of that environment apply), and no secret is involved in authenticating.
"""

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _yaml(path: Path) -> dict[Any, Any]:
    return yaml.safe_load(path.read_text())


def test_ci_installs_from_the_lock_and_runs_the_hooks_and_the_tests() -> None:
    """The checks run on the locked versions the App will install, on every pull request and push to main."""
    ci = _yaml(WORKFLOWS / "ci.yml")
    assert {"pull_request", "push", "workflow_dispatch"} <= set(ci[True])  # PyYAML reads the key `on` as True
    commands = [step["run"] for step in ci["jobs"]["test"]["steps"] if "run" in step]
    assert commands == [
        "uv sync --locked --extra ci",
        "uv run pre-commit run --all-files --show-diff-on-failure",
        "uv run pytest",
    ]


def test_a_release_starts_only_by_hand_and_production_follows_acceptance() -> None:
    """No push trigger; prd needs acc; both call the one reusable workflow with their own target."""
    cd = _yaml(WORKFLOWS / "cd.yml")
    assert list(cd[True]) == ["workflow_dispatch"]
    assert cd["permissions"] == {"contents": "read", "id-token": "write"}
    assert cd["concurrency"] == {"group": "databricks-release", "cancel-in-progress": False}
    assert set(cd["jobs"]) == {"acc", "prd"} and cd["jobs"]["prd"]["needs"] == "acc"
    assert "needs" not in cd["jobs"]["acc"]
    for target in ("acc", "prd"):
        assert cd["jobs"][target]["uses"] == "./.github/workflows/deploy-environment.yml"
        assert cd["jobs"][target]["with"] == {"target": target}


def test_the_deployment_authenticates_by_oidc_into_the_environment_named_by_the_target() -> None:
    """The GitHub environment is the target (its reviewers gate the job, its variables say where and as whom); no secret."""
    text = (WORKFLOWS / "deploy-environment.yml").read_text()
    deploy = yaml.safe_load(text)["jobs"]["deploy"]
    assert deploy["environment"] == "${{ inputs.target }}"
    assert deploy["permissions"] == {"contents": "read", "id-token": "write"}
    assert deploy["env"] == {
        "DATABRICKS_AUTH_TYPE": "github-oidc",
        "DATABRICKS_HOST": "${{ vars.DATABRICKS_HOST }}",
        "DATABRICKS_CLIENT_ID": "${{ vars.DATABRICKS_CLIENT_ID }}",
        "BUNDLE_VAR_git_sha": "${{ github.sha }}",
    }
    assert "secrets." not in text and "DATABRICKS_CLIENT_SECRET" not in text and "DATABRICKS_TOKEN" not in text
    commands = [step["run"] for step in deploy["steps"] if "run" in step]
    assert commands[-2:] == [
        'databricks bundle deploy --target "${{ inputs.target }}"',
        'databricks bundle run evaluate_deploy_app --target "${{ inputs.target }}"',
    ]
    pinned = [step["uses"] for step in deploy["steps"] if "uses" in step]
    assert len(pinned) == 3 and all(re.search(r"@[0-9a-f]{40}$", action) for action in pinned)
