"""Tests of the deployment grants: which identity receives what, and that nothing wider is given.

The workspace client is a mock, so every assertion is about the requests this code would send. That
a grant is *sufficient* (the App really reads the secret, the trace really arrives) cannot be shown
by a mock: the release job checks it against the running App.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from databricks.sdk.errors import PermissionDenied
from databricks.sdk.service.catalog import Privilege, TableType
from databricks.sdk.service.iam import PermissionLevel

from evidence_curator import app_permissions
from evidence_curator.config import ProjectConfig

CFG = ProjectConfig(
    catalog="llmops_acc",
    schema="someone",
    volume="v",
    llm_endpoint="chat",
    embedding_endpoint="e",
    embedding_service="s",
    experiment_path="/llmops/someone-acc",
    warehouse_id="wh",
)


def test_the_app_identity_may_read_the_two_credential_secrets_and_nothing_else() -> None:
    """Parent usage plus READ_SECRET on exactly two secrets, each as an additive change for the App's principal."""
    workspace = MagicMock()
    granted = app_permissions.grant_app_secret_access(workspace, CFG, "app-sp")
    assert workspace.api_client.do.call_args_list == [
        call(
            "PATCH",
            f"/api/2.1/unity-catalog/permissions/{kind}/{name}",
            body={"changes": [{"principal": "app-sp", "add": [privilege]}]},
        )
        for kind, name, privilege in [
            ("catalog", "llmops_acc", "USE_CATALOG"),
            ("schema", "llmops_acc.someone", "USE_SCHEMA"),
            ("secret", "llmops_acc.someone.databricks_client_id", "READ_SECRET"),
            ("secret", "llmops_acc.someone.databricks_client_secret", "READ_SECRET"),
        ]
    ]
    assert len(granted) == 4 and granted[-1] == "READ_SECRET on secret llmops_acc.someone.databricks_client_secret"
    workspace.grants.update.assert_not_called()  # no table, no trace store: that is the other identity's


def test_a_refused_usage_grant_is_recorded_and_a_refused_secret_grant_stops_the_release() -> None:
    """A schema manager cannot grant on the catalog: that is noted and the secrets are still granted. Not the reverse."""

    def refuse(kind: str) -> MagicMock:
        workspace = MagicMock()
        workspace.api_client.do.side_effect = lambda method, path, body: (
            (_ for _ in ()).throw(PermissionDenied("no MANAGE")) if f"/permissions/{kind}/" in path else {}
        )
        return workspace

    on_catalog = refuse("catalog")
    outcomes = app_permissions.grant_app_secret_access(on_catalog, CFG, "app-sp")
    assert on_catalog.api_client.do.call_count == 4  # the remaining three are still attempted
    assert outcomes[0] == "USE_CATALOG on catalog llmops_acc: NOT granted, the grantor does not manage the catalog"
    assert outcomes[1:] == [
        "USE_SCHEMA on schema llmops_acc.someone",
        "READ_SECRET on secret llmops_acc.someone.databricks_client_id",
        "READ_SECRET on secret llmops_acc.someone.databricks_client_secret",
    ]
    with pytest.raises(PermissionDenied):
        app_permissions.grant_app_secret_access(refuse("secret"), CFG, "app-sp")


def test_the_acting_identity_gets_write_on_trace_tables_and_read_on_trace_views_only() -> None:
    """SELECT and MODIFY by name on `llmops_*` tables, SELECT on the views, no grant on the project's own tables."""
    workspace = MagicMock()
    workspace.tables.list.return_value = [
        SimpleNamespace(name="llmops_otel_spans", table_type=TableType.MANAGED),
        SimpleNamespace(name="llmops_trace_unified", table_type=TableType.VIEW),
        SimpleNamespace(name="trials", table_type=TableType.MANAGED),
        SimpleNamespace(name="llmopsish", table_type=TableType.MANAGED),
    ]
    granted = app_permissions.grant_runtime_trace_access(workspace, CFG, "runtime-sp")
    workspace.tables.list.assert_called_once_with(catalog_name="llmops_acc", schema_name="someone")
    grants = [c.kwargs for c in workspace.grants.update.call_args_list]
    assert [(g["securable_type"], g["full_name"]) for g in grants] == [
        ("table", "llmops_acc.someone.llmops_otel_spans"),
        ("table", "llmops_acc.someone.llmops_trace_unified"),
    ]
    assert grants[0]["changes"][0].add == [Privilege.SELECT, Privilege.MODIFY]
    assert grants[1]["changes"][0].add == [Privilege.SELECT]
    assert all(g["changes"][0].principal == "runtime-sp" and not g["changes"][0].remove for g in grants)
    assert granted == ["SELECT, MODIFY on llmops_otel_spans", "SELECT on llmops_trace_unified"]


def test_genie_is_granted_to_the_acting_identity_unless_it_is_the_one_granting() -> None:
    """In dev I grant the service principal CAN RUN; in acc and prd the job runs as that principal and grants nothing."""
    workspace = MagicMock()
    workspace.current_user.me.return_value = SimpleNamespace(user_name="me@example.com")
    assert app_permissions.grant_genie_run(workspace, "space-1", "runtime-sp") is True
    kwargs = workspace.permissions.update.call_args.kwargs
    assert (kwargs["request_object_type"], kwargs["request_object_id"]) == ("genie", "space-1")
    [entry] = kwargs["access_control_list"]
    assert entry.service_principal_name == "runtime-sp" and entry.permission_level == PermissionLevel.CAN_RUN

    as_itself = MagicMock()
    as_itself.current_user.me.return_value = SimpleNamespace(user_name="runtime-sp")
    assert app_permissions.grant_genie_run(as_itself, "space-1", "runtime-sp") is False
    as_itself.permissions.update.assert_not_called()  # it manages the space it deployed; no lower level is added


def test_the_acting_identity_may_read_the_tables_genie_answers_from_unless_it_owns_them() -> None:
    """CAN RUN lets an identity ask, not see: in dev the three tables are mine and SELECT is granted, one by one."""
    workspace = MagicMock()
    workspace.current_user.me.return_value = SimpleNamespace(user_name="me@example.com")
    assert app_permissions.grant_genie_table_access(workspace, CFG, "runtime-sp") == [
        "SELECT on drug_aliases",
        "SELECT on trial_references",
        "SELECT on trials",
    ]
    calls = [c.kwargs for c in workspace.grants.update.call_args_list]
    assert [(c["securable_type"], c["full_name"]) for c in calls] == [
        ("table", f"{CFG.full_schema_name}.{table}") for table in app_permissions.GENIE_TABLES
    ]
    for made in calls:
        [change] = made["changes"]
        assert change.principal == "runtime-sp" and change.add == [Privilege.SELECT]

    as_itself = MagicMock()
    as_itself.current_user.me.return_value = SimpleNamespace(user_name="runtime-sp")
    assert app_permissions.grant_genie_table_access(as_itself, CFG, "runtime-sp") == []
    as_itself.grants.update.assert_not_called()  # in acc and prd it created the tables and owns them


def test_the_acting_identity_is_read_from_the_client_id_secret() -> None:
    """The ID comes from the environment's secret, with its value requested; an empty value is an error, not a principal."""
    workspace = MagicMock()
    workspace.secrets_uc.get_secret.return_value = SimpleNamespace(effective_value="1234-abcd")
    assert app_permissions.runtime_principal(workspace, CFG) == "1234-abcd"
    workspace.secrets_uc.get_secret.assert_called_once_with(
        full_name="llmops_acc.someone.databricks_client_id", include_value=True
    )
    workspace.secrets_uc.get_secret.return_value = SimpleNamespace(effective_value=None)
    with pytest.raises(ValueError, match="without a value"):
        app_permissions.runtime_principal(workspace, CFG)
