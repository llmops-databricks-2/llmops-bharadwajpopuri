"""Tests of the monitoring definitions: the telemetry destinations, the dashboard resource and its definition file.

A dashboard definition is JSON that nothing compiles: a panel that names a column the view does not
have deploys without complaint and shows an error when someone opens it. So the file is read as
data and held to the code it depends on: every trace panel uses columns of the view
(`monitoring.VIEW_COLUMNS`), every HTTP panel uses columns of its dataset's query, the dataset finds
the App the way the configuration names it, and every pass rate has the number of assessed traces
next to it. The bundle itself is validated only against a workspace (`databricks bundle validate`).
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from agent_server import http_metrics
from evidence_curator import monitoring
from evidence_curator.config import ENVIRONMENTS, ProjectConfig

ROOT = Path(__file__).resolve().parents[1]
RESOURCE = yaml.safe_load((ROOT / "resources" / "monitoring_dashboard.yml").read_text())["resources"]
DASHBOARD = RESOURCE["dashboards"]["evidence_curator_monitoring"]
DEFINITION = json.loads((ROOT / "resources" / DASHBOARD["file_path"]).read_text())
APP = yaml.safe_load((ROOT / "resources" / "agent_app.yml").read_text())["resources"]["apps"]["evidence_curator_app"]
DATASETS = {dataset["name"]: " ".join(dataset["queryLines"]) for dataset in DEFINITION["datasets"]}
WIDGETS = [item["widget"] for page in DEFINITION["pages"] for item in page["layout"]]
HTTP_COLUMNS = {"request_time", "route", "method", "status_code", "request_count", "duration_seconds"}


def _queries(widget: dict[str, Any]) -> list[dict[str, Any]]:
    return [query["query"] for query in widget.get("queries", [])]


def _columns(expression: str) -> set[str]:
    return set(re.findall(r"`([^`]+)`", expression))


def test_the_app_exports_its_telemetry_to_the_three_tables_the_queries_read() -> None:
    """One destination, in the environment's own schema; the names are the ones `monitoring` reads back."""
    [destination] = APP["telemetry_export_destinations"]
    assert destination == {
        "unity_catalog": {
            "logs_table": f"${{var.catalog}}.${{var.schema}}.{monitoring.APP_LOGS_TABLE}",
            "metrics_table": f"${{var.catalog}}.${{var.schema}}.{monitoring.APP_METRICS_TABLE}",
            "traces_table": f"${{var.catalog}}.${{var.schema}}.{monitoring.APP_SPANS_TABLE}",
        }
    }
    # Apart from the experiment's trace tables: a shared name would mix two streams with different schemas.
    assert not any(name.startswith("llmops_") for name in destination["unity_catalog"].values())
    assert http_metrics.METRIC_NAME == monitoring.HTTP_DURATION_METRIC


def test_the_dashboard_is_deployed_per_target_on_the_configured_warehouse() -> None:
    """One definition for every environment: the catalog and schema come from the bundle, not from the file."""
    assert DASHBOARD["warehouse_id"] == "${var.warehouse_id}"
    assert (DASHBOARD["dataset_catalog"], DASHBOARD["dataset_schema"]) == ("${var.catalog}", "${var.schema}")
    assert "${bundle.target}" in DASHBOARD["display_name"]
    text = json.dumps(DEFINITION)
    assert "llmops_dev" not in text and "llmops_acc" not in text and "bharadwajpopuri." not in text


def test_the_two_datasets_read_the_live_view_and_the_apps_request_histogram() -> None:
    """Traces come from the view and only from it; HTTP numbers from the App's metrics table and this metric."""
    assert set(DATASETS) == {"traces", "http_metrics"}
    assert DATASETS["traces"] == f"SELECT * FROM {monitoring.VIEW_NAME}"
    http = DATASETS["http_metrics"]
    assert f"FROM {monitoring.APP_METRICS_TABLE}" in http and f"name = '{monitoring.HTTP_DURATION_METRIC}'" in http
    assert {alias for alias in re.findall(r"AS (\w+)", http) if alias not in ("STRING", "INT")} == HTTP_COLUMNS


@pytest.mark.parametrize("env", ENVIRONMENTS)
def test_the_http_dataset_finds_the_app_from_the_catalog_it_runs_in(env: str) -> None:
    """`current_catalog()` minus `llmops_` is the environment, and the App is named after it: both must stay true."""
    cfg = ProjectConfig.from_yaml(str(ROOT / "project_config.yml"), env)
    prefix = re.search(
        r"concat\('([a-z0-9-]+)', regexp_replace\(current_catalog\(\), '\^llmops_', ''\)\)", DATASETS["http_metrics"]
    )
    assert prefix is not None
    assert cfg.catalog == f"llmops_{env}" and cfg.agent_app_name == prefix.group(1) + env


def test_every_panel_reads_columns_its_dataset_has() -> None:
    """A misspelt column deploys and then shows an error in the browser: catch it here."""
    available = {"traces": set(monitoring.VIEW_COLUMNS), "http_metrics": HTTP_COLUMNS}
    used: dict[str, set[str]] = {"traces": set(), "http_metrics": set()}
    for widget in WIDGETS:
        for query in _queries(widget):
            for field in query["fields"]:
                columns = _columns(field["expression"])
                assert columns <= available[query["datasetName"]], (
                    widget["name"],
                    columns - available[query["datasetName"]],
                )
                used[query["datasetName"]] |= columns
        declared = {field["name"] for query in _queries(widget) for field in query["fields"]}
        encodings = widget.get("spec", {}).get("encodings", {})
        shown = {column["fieldName"] for column in encodings.get("columns", [])}
        shown |= {encodings[axis]["fieldName"] for axis in ("x", "y") if axis in encodings}
        assert shown <= declared, (widget["name"], shown - declared)
    assert set(monitoring.LIVE_CHECKS) <= used["traces"] and used["http_metrics"] == HTTP_COLUMNS


def test_the_dashboard_has_a_time_control_over_both_datasets_and_counts_next_to_rates() -> None:
    """The homework's two asks: a time control, and assessment counts shown with the pass rates."""
    [time_control] = [w for w in WIDGETS if w.get("spec", {}).get("widgetType") == "filter-date-range-picker"]
    assert {query["datasetName"] for query in _queries(time_control)} == {"traces", "http_metrics"}
    [by_release] = [w for w in WIDGETS if w["name"] == "assessments-by-release"]
    expressions = [field["expression"] for field in _queries(by_release)[0]["fields"]]
    for check in monitoring.LIVE_CHECKS:
        assert f"COUNT(`{check}`)" in expressions and f"AVG(`{check}`)" in expressions
    titles = [w["spec"]["frame"]["title"] for w in WIDGETS if "spec" in w]
    assert any("judged sample only" in title for title in titles)  # the judge's rate is not a rate over all requests
    assert len({w["name"] for w in WIDGETS}) == len(WIDGETS)


def test_no_two_panels_overlap_on_the_canvas() -> None:
    """Positions are written by hand in a 12-column grid; an overlap hides a panel without any error."""
    taken: dict[tuple[int, int], str] = {}
    for item in DEFINITION["pages"][0]["layout"]:
        position, name = item["position"], item["widget"]["name"]
        assert position["x"] + position["width"] <= 12, name
        for x in range(position["x"], position["x"] + position["width"]):
            for y in range(position["y"], position["y"] + position["height"]):
                assert (x, y) not in taken, (name, taken.get((x, y)))
                taken[(x, y)] = name
