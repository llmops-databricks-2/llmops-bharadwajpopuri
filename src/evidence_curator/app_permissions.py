"""The grants a deployed App needs, given to the identity that actually uses each of them.

Three identities meet in a deployment, and a grant to the wrong one fixes nothing:

- the **App's own service principal**, created by Databricks with the App. In this project it does
  one thing: at start-up it reads the two Unity Catalog secrets holding the credentials of the
  environment's service principal (`agent_server.auth`). So it gets `USE CATALOG`, `USE SCHEMA` and
  `READ SECRET` on those two secrets, and nothing else.
- the **environment's service principal**, the identity the agent then acts as: it calls the model,
  searches Lakebase, asks Genie and writes the traces. The course provisioned its access to the
  warehouse, the gateway and Lakebase; what is specific to this project is granted here: explicit
  `SELECT` and `MODIFY` on the trace tables (`ALL PRIVILEGES` on the schema does not cover trace
  ingestion) and `CAN RUN` on this environment's Genie space.
- the **identity that runs the grants**: me in dev, the same service principal in acc and prd
  (through the release job). It needs `MANAGE` on the schema to grant, which is not the same as
  being able to read the secret or write the table itself.

The grants are code, not bundle YAML, for one reason: the recipients are only known at deployment
time. The App's service principal exists once the bundle has created the App, and the acting
service principal's ID is itself read from a secret of the environment. Every function is additive
and safe to repeat, and none of them reads a secret's value.
"""

from urllib.parse import quote

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import PermissionDenied
from databricks.sdk.service.catalog import PermissionsChange, Privilege
from databricks.sdk.service.iam import AccessControlRequest, PermissionLevel

from evidence_curator.config import CLIENT_ID_SECRET, CLIENT_SECRET_SECRET, ProjectConfig
from evidence_curator.tracing import TABLE_PREFIX, trace_objects


def runtime_principal(workspace: WorkspaceClient, cfg: ProjectConfig) -> str:
    """Return the application ID of the service principal the agent acts as in this environment.

    It is the value of the `databricks_client_id` secret: an identifier, not a credential, but read
    with the same privilege (`READ SECRET`) as the secret next to it, so a failure here says who may
    not read what.
    """
    secret = workspace.secrets_uc.get_secret(full_name=cfg.secret_name(CLIENT_ID_SECRET), include_value=True)
    if not secret.effective_value:
        raise ValueError(f"{cfg.secret_name(CLIENT_ID_SECRET)} was returned without a value")
    return secret.effective_value


def grant_app_secret_access(workspace: WorkspaceClient, cfg: ProjectConfig, principal: str) -> list[str]:
    """Let the App's own service principal read the two credential secrets, and only those.

    `READ_SECRET` is not in the SDK's `Privilege` enum yet, so the Unity Catalog permissions API is
    called directly (as the course's helper does). Returns one line per grant, for the log.

    The two usage grants on the parents are attempted, and a refusal is recorded rather than raised:
    granting on the catalog takes `MANAGE` on the catalog, which someone who manages only their schema
    does not have, and the principal may already hold usage through a group. `READ SECRET` can come
    from nowhere else, so a refusal there stops the release. If usage really is missing, the App
    fails at start-up on the secret read, and the line recorded here says why.
    """
    grants = [
        ("catalog", cfg.catalog, "USE_CATALOG"),
        ("schema", cfg.full_schema_name, "USE_SCHEMA"),
        ("secret", cfg.secret_name(CLIENT_ID_SECRET), "READ_SECRET"),
        ("secret", cfg.secret_name(CLIENT_SECRET_SECRET), "READ_SECRET"),
    ]
    outcomes = []
    for securable_type, full_name, privilege in grants:
        outcome = f"{privilege} on {securable_type} {full_name}"
        try:
            workspace.api_client.do(
                "PATCH",
                f"/api/2.1/unity-catalog/permissions/{securable_type}/{quote(full_name, safe='')}",
                body={"changes": [{"principal": principal, "add": [privilege]}]},
            )
        except PermissionDenied:
            if securable_type == "secret":
                raise
            outcome += f": NOT granted, the grantor does not manage the {securable_type}"
        outcomes.append(outcome)
    return outcomes


def grant_runtime_trace_access(
    workspace: WorkspaceClient, cfg: ProjectConfig, principal: str, table_prefix: str = TABLE_PREFIX
) -> list[str]:
    """Give the acting service principal explicit write access to this environment's trace store.

    `SELECT` and `MODIFY` on each trace table, `SELECT` on each trace view: the access
    docs/trace_permissions.md lists for the trace writer, applied through the grants API so it also
    runs where SQL is not at hand. Tables of the schema that are not trace objects are not touched.
    """
    granted = []
    for obj in trace_objects(workspace.tables.list(catalog_name=cfg.catalog, schema_name=cfg.schema), table_prefix):
        privileges = [Privilege.SELECT] if obj.is_view else [Privilege.SELECT, Privilege.MODIFY]
        workspace.grants.update(
            securable_type="table",
            full_name=f"{cfg.full_schema_name}.{obj.name}",
            changes=[PermissionsChange(principal=principal, add=privileges)],
        )
        granted.append(f"{', '.join(p.value for p in privileges)} on {obj.name}")
    return granted


# The tables the Genie space answers from: data_sources.tables in resources/genie_space.yml (tests keep them equal).
GENIE_TABLES = ("drug_aliases", "trial_references", "trials")


def grant_genie_table_access(workspace: WorkspaceClient, cfg: ProjectConfig, principal: str) -> list[str]:
    """Let the acting service principal read the tables the Genie space queries; empty when nothing had to be granted.

    `CAN RUN` on a space lets an identity ask; it does not let it see. Per Genie's documentation
    every query is evaluated with the asker's own Unity Catalog privileges, and an App's service
    principal needs `SELECT` on the tables behind the space. In acc and prd the acting principal ran
    the job that created the tables and owns them; in dev the tables are mine, so the grant is made
    here. Only the three tables of the space are granted, not the schema. The grant was added when
    `query_trials` failed inside the App; that failure turned out to be an event-loop error
    (`serving.respond_off_loop`), so no run has yet shown what Genie does without this grant.
    """
    if workspace.current_user.me().user_name == principal:
        return []
    granted = []
    for table in GENIE_TABLES:
        workspace.grants.update(
            securable_type="table",
            full_name=f"{cfg.full_schema_name}.{table}",
            changes=[PermissionsChange(principal=principal, add=[Privilege.SELECT])],
        )
        granted.append(f"SELECT on {table}")
    return granted


def grant_genie_run(workspace: WorkspaceClient, space_id: str, principal: str) -> bool:
    """Let the acting service principal ask the Genie space; returns False when nothing had to be granted.

    The identity that deployed the space already manages it. In acc and prd that identity *is* the
    acting service principal, and adding a lower level for it would be noise at best; in dev the space
    is mine and the service principal needs `CAN RUN` to use the `query_trials` tool. The grant is
    on the space only: the tables behind it are `grant_genie_table_access`; the warehouse is reached
    with the compute credentials Genie embeds from whoever configured the space.
    """
    if workspace.current_user.me().user_name == principal:
        return False
    workspace.permissions.update(
        request_object_type="genie",
        request_object_id=space_id,
        access_control_list=[
            AccessControlRequest(service_principal_name=principal, permission_level=PermissionLevel.CAN_RUN)
        ],
    )
    return True
