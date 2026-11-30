# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""The release job: evaluate the agent, grant the App its access, deploy this release's source, check the running App, stop it."""

# COMMAND ----------

# MAGIC %md
# MAGIC # Evaluate, deploy and check the App (lecture 5)
# MAGIC
# MAGIC The one task of the `evaluate_deploy_app` job, run after `databricks bundle deploy` has created or
# MAGIC updated the resources. The same notebook runs in every environment; who runs it differs.
# MAGIC
# MAGIC | Step | What it does | As |
# MAGIC |---|---|---|
# MAGIC | 1 Evaluate | The `dev` and `regression` cases of `eval/cases.yml` through the agent, with the four code checks and the judge. The release stops if a gating check fails. | the job's identity |
# MAGIC | 2 Grant | The App's service principal may read the two credential secrets; the acting service principal may write the trace tables, ask the Genie space and read the tables it answers from. | the job's identity, which needs `MANAGE` on the schema |
# MAGIC | 3 Deploy | Start the App's compute, activate the source this bundle deploy uploaded. | the job's identity, which manages the App it deployed |
# MAGIC | 4 Check | Wait until the App's process answers `/health`, then ask it the `release_check` cases; hold each reply and its trace to the case. | caller: the job's identity; inside the App: the acting service principal |
# MAGIC | 5 Stop | Stop the App, whatever happened. | the job's identity |
# MAGIC
# MAGIC The job's identity is whoever deployed the bundle: me in dev, the environment's service principal
# MAGIC in acc and prd. Step 1 therefore says nothing about the App's own access; step 4 does.
# MAGIC
# MAGIC The notebook ends with a JSON summary (`dbutils.notebook.exit`), which `databricks bundle run`
# MAGIC prints: that is how the result reaches a terminal and the release workflow's log. It holds no
# MAGIC token, no user name and no workspace address.

# COMMAND ----------

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow
import nest_asyncio
from databricks.sdk import WorkspaceClient
from loguru import logger

from evidence_curator.app_permissions import (
    grant_app_secret_access,
    grant_genie_run,
    grant_genie_table_access,
    grant_runtime_trace_access,
    runtime_principal,
)
from evidence_curator.config import load_config, parameter
from evidence_curator.evaluation import (
    CODE_CHECKS,
    GATE_CHECKS,
    JUDGE_NAME,
    case_results,
    evaluation_rows,
    evidence_fidelity_judge,
    gate_failures,
    load_cases,
    make_predict_fn,
    tally,
)
from evidence_curator.release import (
    app_environment,
    app_state,
    app_token,
    call_app,
    deploy_source,
    reply_problems,
    stop_app,
    tool_error_messages,
    trace_problems,
    wait_until_serving,
)
from evidence_curator.serving import build_runtime
from evidence_curator.tracing import configure_tracing, mask, preview, wait_for_trace

nest_asyncio.apply()
env = parameter("env", "dev")
cfg = load_config("project_config.yml", env=env)
genie_space_id = parameter("genie_space_id", cfg.genie_space_id or "")
source_code_path = parameter("source_code_path", "")
git_sha = parameter("git_sha", "local")
stop_after = parameter("stop_after", "true").lower() == "true"
app_name = cfg.agent_app_name
if not app_name:
    raise ValueError(f"project_config.yml has no agent_app_name for {env}")
if not genie_space_id or not source_code_path:
    raise ValueError("genie_space_id and source_code_path are required: the bundle passes both as job parameters")

# The cases file sits at the repository root: two levels up from this notebook in a job, here when run from the root.
ROOT = next((p for p in (Path("."), Path(".."), Path("../..")) if (p / "eval" / "cases.yml").exists()), Path("."))
CASES = ROOT / "eval" / "cases.yml"

w = WorkspaceClient()
summary: dict[str, Any] = {"env": env, "app": app_name, "git_sha": git_sha}
logger.info(f"Release of {app_name} ({env}), source revision {git_sha}")


def short(principal: str | None) -> str:
    """Show a principal by the start of its ID: enough to tell two apart, not enough to publish it."""
    return f"{(principal or '?')[:8]}…"


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Evaluate before anything is started
# MAGIC
# MAGIC The cases, the checks and the judge are lecture 4's, unchanged, so a release's numbers compare
# MAGIC with every earlier run. The gate is narrower than the report: `completed` and
# MAGIC `citations_from_evidence` must pass on every case (`evaluation.GATE_CHECKS`). The other checks
# MAGIC and the judge are logged and returned, and decide nothing here.

# COMMAND ----------

os.environ["GIT_SHA"] = git_sha  # the evaluation's traces carry the revision being released
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "2")  # the gateway rate-limits
os.environ.setdefault("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")  # no extra agent call to probe for a trace
mlflow.set_tracking_uri("databricks")
experiment = configure_tracing(cfg)
# evaluate() would otherwise switch on auto tracing of the OpenAI client: whole prompts and query vectors in spans.
mlflow.openai.autolog(disable=True)

# Creating the memory schema is DDL: done here, at deployment, so the App only ever reads and appends rows.
runtime = build_runtime(cfg, workspace=w, genie_space_id=genie_space_id, ensure_memory_schema=True)
cases = [case for case in load_cases(CASES) if case["split"] in ("dev", "regression")]
check_names = [*(check.name for check in CODE_CHECKS), JUDGE_NAME]
collected: dict[str, dict[str, Any]] = {}
with mlflow.start_run(run_name=f"release-{env}-{git_sha}", tags={"git_sha": git_sha, "stage": "pre-deployment"}):
    mlflow.log_params({"cases_file": "eval/cases.yml", "n_cases": len(cases), "agent_model": cfg.llm_endpoint})
    results = mlflow.genai.evaluate(
        data=evaluation_rows(cases),
        predict_fn=make_predict_fn(runtime.new_agent, runtime.memory, collected),
        scorers=[*CODE_CHECKS, evidence_fidelity_judge(f"databricks:/{cfg.llm_endpoint}")],
    )
rows = case_results(results.result_df, collected, check_names)
counts = tally(rows, check_names)
failures = gate_failures(rows)
summary["evaluation"] = {
    "mlflow_run": results.run_id,
    "cases": len(rows),
    "checks": counts,
    "gate": list(GATE_CHECKS),
    "gate_failures": failures,
}
logger.info(f"Evaluation of {len(rows)} cases: {counts}")
if failures:
    raise RuntimeError("The release stops before deployment; gating checks failed:\n" + "\n".join(failures))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Grant each identity what it uses
# MAGIC
# MAGIC The bundle created the App and, with it, the App's own service principal. That principal reads
# MAGIC two secrets at start-up and nothing else; the service principal whose credentials they hold is
# MAGIC the one that acts, so the trace tables, the Genie space and the space's tables are granted to
# MAGIC that one: Genie runs each query with the asker's own table privileges, `CAN RUN` alone answers
# MAGIC nothing. All grants are additive and safe to repeat (`evidence_curator.app_permissions`).

# COMMAND ----------

app = w.apps.get(name=app_name)
app_principal = app.service_principal_client_id
if not app_principal:
    raise RuntimeError(f"{app_name} has no service principal yet: run `databricks bundle deploy` before this job")
actor = runtime_principal(w, cfg)
secret_grants = grant_app_secret_access(w, cfg, app_principal)
trace_grants = grant_runtime_trace_access(w, cfg, actor)
genie_granted = grant_genie_run(w, genie_space_id, actor)
genie_tables = grant_genie_table_access(w, cfg, actor)
summary["grants"] = {
    "app_service_principal": short(app_principal),
    "acting_service_principal": short(actor),
    "secrets": secret_grants,
    "trace_store": trace_grants,
    "genie_can_run": "granted" if genie_granted else "not needed: the job's identity is the acting principal",
    "genie_tables": genie_tables or "not needed: the job's identity is the acting principal and owns the tables",
}
logger.info(f"Grants: {summary['grants']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3–5. Deploy, check, stop
# MAGIC
# MAGIC `deploy_source` starts stopped compute and then activates the uploaded source: starting alone
# MAGIC would resume the previous release. It returns when the platform reports the App as RUNNING,
# MAGIC which means the command was started, not that the process listens: the first release in dev
# MAGIC was RUNNING and answered 502 to both questions. So the check first waits for `GET /health`
# MAGIC (`wait_until_serving`). If that never answers, no question is asked, and the platform's view of
# MAGIC the App is recorded before the stop erases it; the process's own reason is in the App's log,
# MAGIC which this job cannot read and which is gone once the App is stopped.
# MAGIC
# MAGIC Each `release_check` case is then asked of the running App in its own session, with a request
# MAGIC ID, and three things are checked apart: the service (HTTP 200), the answer (the case's code
# MAGIC checks, and no tool error), the trace (readable in this environment's store, tagged with this
# MAGIC App and revision, with the tool spans the case needs). The App is stopped in `finally`: a
# MAGIC production release would leave a verified App running, a course App that runs costs money.

# COMMAND ----------

problems: list[str] = []
calls: list[dict[str, Any]] = []
try:
    deployment = deploy_source(w, app_name, source_code_path, app_environment(env, genie_space_id, git_sha))
    # In dev the uploaded files sit in the deployer's user folder: the summary is published, the name is not.
    summary["deployment"] = {"id": deployment.deployment_id, "source_code_path": mask(source_code_path)}
    logger.info(f"Deployment {deployment.deployment_id} is reported as running")
    app = w.apps.get(name=app_name)
    token = app_token(w, app)
    serving = wait_until_serving(app.url, token)
    summary["serving"] = {
        "healthy": serving.healthy,
        "seconds": round(serving.seconds),
        "attempts": serving.attempts,
        "last_status": serving.last_status,
    }
    logger.info(f"GET /health: {summary['serving']}")
    if not serving.healthy:
        summary["app_state"] = app_state(w, app_name)
        problems.append(str(serving.problem()))
        logger.error(f"The App does not serve; the platform reports {summary['app_state']}")
    for case in [c for c in load_cases(CASES) if c.get("release_check") and serving.healthy]:
        request_id = f"release-{case['id']}-{uuid4().hex[:8]}"
        reply = call_app(app.url, app_name, token, case["question"], session_id=request_id, request_id=request_id)
        found = reply_problems(reply, case["expectations"])
        failed_tools: list[str] = []
        if reply.status == 200:
            trace = wait_for_trace(reply.trace_id)
            found += trace_problems(
                trace, reply.trace_id, app_name, git_sha, case["expectations"].get("tools_required")
            )
            failed_tools = tool_error_messages(trace)  # the reply names the tools, the trace says why
        calls.append(
            {
                "case": case["id"],
                "question": case["question"],
                "http_status": reply.status,
                "finish_reason": reply.custom_outputs.get("finish_reason"),
                "tools": reply.custom_outputs.get("tools"),
                "citations": reply.custom_outputs.get("citations"),
                "tool_errors": failed_tools,
                "trace_id": reply.trace_id,
                "answer": preview(reply.text, 500),
                "problems": found,
            }
        )
        logger.info(f"{case['id']}: HTTP {reply.status}, {found or 'no problems'}\n{reply.text}")
        problems += [f"{case['id']}: {problem}" for problem in found]
    if serving.healthy and not calls:
        problems.append("no case in eval/cases.yml is marked release_check: the App was deployed and never asked")
finally:
    if stop_after:
        summary["stopped"] = stop_app(w, app_name)
        logger.info(f"Stopped {app_name}")
    else:
        summary["stopped"] = False
        logger.warning(f"{app_name} is left running (stop_after=false): stop it when you are done")
summary["calls"] = calls
summary["problems"] = problems

# COMMAND ----------

report = json.dumps(summary, indent=1, ensure_ascii=False, default=str)
if problems:
    raise RuntimeError("The deployed App did not pass its check:\n" + report)
logger.info(report)
if "DATABRICKS_RUNTIME_VERSION" in os.environ:
    # Not inside try/except: the exit is itself signalled by an exception that a handler would swallow.
    from databricks.sdk.runtime import dbutils

    dbutils.notebook.exit(report)
