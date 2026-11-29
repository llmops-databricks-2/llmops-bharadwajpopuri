# Agent deployment

How the Evidence Curator becomes a callable service, who does what while it is deployed and while it answers, and how a commit travels from a pull request to production. The code is `src/agent_server/`, `src/evidence_curator/{serving,app_permissions,release}.py`, `resources/{agent_app,initialize_data.job,evaluate_deploy_app.job}.yml` and `.github/workflows/`.

## What is deployed

A Databricks App that serves the agent through MLflow's `AgentServer`: an API, not a user interface. A client sends a Responses API request to `POST <app url>/responses`; the handler runs one turn of `EvidenceCuratorAgent.chat` and returns the answer with `custom_outputs` that say how it was reached (finish reason, tools called, tools that returned an error, citations, trace ID). The request carries only the new question. Conversation state stays in session memory in Lakebase, keyed by `custom_inputs.session_id`, so the App holds nothing between requests and `custom_inputs.request_id` is both the trace's request ID and the idempotency key of the memory write.

An App rather than a Model Serving endpoint because the deployable unit of this project is source code with a lock file, not a registered model version: the App installs `pyproject.toml` and `uv.lock` with uv and starts `uv run start-server`, its logs are readable, and a rollback is the same operation as a release (deploy the folder of another commit). The cost of that choice is that nothing scales to zero: an App runs until it is stopped, which is why the release job stops it. The agent is therefore not wrapped as an `mlflow.pyfunc.ResponsesAgent` and not logged or registered; that remains the route to take if a registered version is ever the artifact someone needs.

## Who does what

The caller of the App and the identity the agent acts as are different things, and the App has a third identity of its own.

| Operation | dev | acc and prd |
| --- | --- | --- |
| Deploy the bundle (`bundle deploy`) | me, from VS Code | the environment's service principal, authenticated from GitHub Actions by OIDC |
| Load the registry tables if missing, before the Genie space is created | the `initialize_data` job run, as me | the same job run, as the service principal |
| Run the release job: evaluate, grant, deploy the App's source, call it, stop it | me | the service principal |
| Read the two credential secrets when the App starts | the App's own service principal | the App's own service principal |
| Call the model, search Lakebase, ask Genie, read and write session memory, write traces | the dev service principal, from inside the App | the environment's service principal, from inside the App |
| Call the App | me (I deployed it, so I manage it) | the service principal (the release job) |
| Approve a production release | n/a | a reviewer of the `prd` GitHub environment |

In acc and prd, as the course set the environments up, one service principal deploys, runs the release job and is the identity the agent acts as. That is a simplification and not a production design: the deployment identity can create and replace everything in its environment, and the serving identity inherits all of it. Separated, the serving identity would hold only what the agent uses at run time (below) and could not redeploy itself.

Nothing runs on behalf of the calling user. Every request reads the same data as the service principal, and a session ID is a correlation key inside one identity, not an authorization boundary between callers: lecture 3's owner-scoping of memory separates identities, and through the App every caller is the same identity. Per-user access would need user authorization scopes on the App and request-scoped clients built from the forwarded user token; neither exists here.

## Grants

What the course provisioned for each environment's service principal is not repeated in this repository. Per lecture 5 that is `CAN USE` on the SQL warehouse, access to the model services, the Lakebase project with a Postgres role, and `USE` on its catalog and schema with management of the schema. Whether it covers everything *this* agent calls is not something to assume: the agent embeds queries through the gateway's embedding service, where the course's agent uses the serving endpoint, and it reads a chunk table and a memory table that I created in dev. The check of the running App (below) is what establishes it. What this project adds is applied by the release job on every release (`evidence_curator.app_permissions`), additively:

| Recipient | Grant | Why it is needed | Why it is not implied |
| --- | --- | --- | --- |
| The App's own service principal | `USE CATALOG`, `USE SCHEMA`, and `READ SECRET` on `databricks_client_id` and `databricks_client_secret` | Start-up reads the acting identity's credentials as the App | The principal is created with the App and starts with nothing; `READ SECRET` must be granted by name |
| The acting service principal | `SELECT`, `MODIFY` on the `llmops_*` trace tables, `SELECT` on the trace views | It writes the traces of deployed requests | `ALL PRIVILEGES` on the schema does not cover trace ingestion ([trace_permissions.md](trace_permissions.md)) |
| The acting service principal | `CAN RUN` on the environment's Genie space | The `query_trials` tool | In dev the space is mine; in acc and prd the principal deployed the space and the grant is skipped |
| The acting service principal | `SELECT` on `trials`, `trial_references` and `drug_aliases` | Genie's documentation: each query is evaluated with the asker's own Unity Catalog privileges, so `CAN RUN` lets an identity ask, not see. Not yet shown to be necessary by a run here | In dev the tables are mine; in acc and prd the principal's own job created them and the grant is skipped |

They are code and not bundle YAML because the recipients are only known at release time: the App's principal exists once the bundle has created the App, and the acting principal's ID is the value of a secret in the environment. An App resource declaration cannot stand in for them either: it can reference a workspace secret scope but not a Unity Catalog secret, and it cannot grant table privileges.

The grantor needs `MANAGE` on the schema. That is a different thing from being able to read the secret or write the table: in acc and prd the service principal grants itself `MODIFY` on tables it could not write a moment before. `USE CATALOG` is the one grant a schema manager cannot give (it takes `MANAGE` on the catalog), so that grant and `USE SCHEMA` are attempted and a refusal is recorded in the job's summary instead of failing it: the App's principal may hold usage through a group, and if it does not, the App fails at start-up on the secret read. A refused `READ SECRET` stops the release.

## Start-up

`uv run start-server` imports `agent_server.agent`, whose import is the start-up sequence. It loads `project_config.yml` for `EVIDENCE_CURATOR_ENV`; it reads the two secrets as the App's own identity and puts their values in the process environment as `DATABRICKS_CLIENT_ID` and `DATABRICKS_CLIENT_SECRET` (`agent_server.auth`); only then does it import MLflow, select the environment's experiment after checking its Unity Catalog binding, and assemble the agent with the Genie space named by `GENIE_SPACE_ID`. The order is the point: a client created before the hand-over would keep the App's identity. A failed secret read, an experiment bound elsewhere or a missing space ID stops the start, and the reason is in the App's logs. Each of the four steps logs a line when it is done (`start-up 1/4` to `4/4`), so the log of a process that never listened ends at the step that stopped it. The server then binds `DATABRICKS_APP_PORT` on all interfaces (8000 when run by hand), the port the Apps proxy forwards to; from outside, a process that failed to start and a process on another port look the same: RUNNING, and HTTP 502 on every route.

Start-up does not touch Lakebase or Genie. A missing permission there appears on the first request as a tool error, in `custom_outputs.tool_errors` and on the tool's span, because the agent survives tool errors by design. The serving identity also runs no DDL: the memory schema is created by the release job, so at run time it only reads and appends rows.

## A release

`databricks bundle deploy` creates or updates the resources and uploads the files. Within it, the order is fixed by `lifecycle.depends_on`: the `initialize_data` job, one run of it, then the Genie space, then the App and the jobs that take the space's ID. The job is the `prepare_trials` notebook in a mode that loads the pinned registry snapshot only when the tables are missing or incomplete; a deploy therefore creates what a fresh environment lacks and never refreshes registry facts under the reviewed evaluation cases. Deploying starts no App compute and activates no code.

`databricks bundle run evaluate_deploy_app` then runs the release job, which is the same notebook in every environment:

1. **Evaluate.** The `dev` and `regression` cases with lecture 4's checks and judge. The release stops unless `completed` and `citations_from_evidence` pass on every case. Those two are invariants (a turn that ends without an answer; a cited source no tool returned). Routing, required content and the judge are reported with every release and gate nothing, because they differed between two runs of unchanged code on 2026-11-18; a threshold on them would be a number chosen to pass.
2. **Grant**, as in the table above.
3. **Deploy.** Start the compute if it is stopped, wait for the deployment that resumes, then activate this release's source path with the command and environment of `resources/agent_app.yml`. Starting alone would serve the previous release.
4. **Check the running App.** First wait until `GET /health` answers 200 (up to four minutes): a finished deployment and the status RUNNING mean that the platform started the command, not that the process listens. If it never answers, no question is asked and the platform's view of the App (compute, application and deployment state with their messages) is put in the summary before the stop turns all of it into STOPPED. Then ask the two cases marked `release_check` in `eval/cases.yml`, one that needs `search_papers` and one that needs `query_trials`. Three outcomes are checked apart: the service returns 200; the reply passes the case's `completed`, `routed_as_expected` and `required_content` checks with no tool error; the request's trace can be read back from the environment's trace store, tagged with this App and commit, with the tool's span in it.
5. **Stop** the App, in `finally`.

The wait in step 4 exists because of the first release in dev (2026-11-29, commit `2754bfe`): the evaluation passed, the grants were applied, the deployment finished, the App was RUNNING, and both questions were answered with HTTP 502 by the Apps proxy, 1.5 s after the deployment returned. The App's own log of a later start shows the reason. The platform logged `Deployment successful` 8 seconds before uvicorn logged that it was listening: `uv run start-server` first installs six more packages, and the start-up sequence then takes about six seconds, five of them importing MLflow and selecting the experiment. In that window the proxy answers 502 on every route. The job's summary cannot hold such a log: it is a stream served by the App itself, readable with `databricks apps logs <app>` or in the App's Logs tab, by someone who manages the App, while it runs.

The second release (commit `d62d0c5`) waited, found `/health` answering after 5 s and asked both questions as the dev service principal. The `search_papers` case passed in full: the answer with both citations, and a trace read back from Unity Catalog with this App and commit on it. So the hand-over of credentials, the gateway, Lakebase search, session memory and trace writing all work as that identity. The `query_trials` case did not: the tool returned an error three times and the answer cited nothing. The reply names a failed tool without its message, so that run could not say why. It was taken for a missing grant (the space had been granted, its tables had not), and the next commit added `SELECT` on the three tables, together with a report of each failed tool's own message, read from the trace (`tool_errors` per call).

The third release (commit `6733719`) had the grant and failed the same way, and this time said why: `query_trials failed: RuntimeError: asyncio.run() cannot be called from a running event loop`. It was never a permission. The Genie client (`databricks_mcp`) wraps each call in `asyncio.run()`; MLflow's AgentServer awaits a handler on its event loop, and the handler ran the whole synchronous turn right there, so a loop was already running in that thread. The evaluation before deployment could not see it: the release job's notebook patches the loop with `nest_asyncio`, as every notebook of this project does, and the App did not. The agent was the same; the process around it was not. The handlers are now coroutines that run the turn in a worker thread (`serving.respond_off_loop`), where no loop is running and nothing needs patching. The course's agent takes the other route and calls `nest_asyncio.apply()` when it is built; a thread was chosen here because it also frees the event loop during a turn. The `SELECT` grant stays: Genie's documentation asks for it, but no run of this project has shown it to be necessary.

Step 1 runs as the job's identity and says nothing about the App's access. Step 4 is the only evidence that the acting identity can reach Lakebase, Genie, the gateway and the trace tables, which is why it asks for both tools and reads the trace back instead of trusting the status code.

## From pull request to production

CI (`.github/workflows/ci.yml`) runs on every pull request and push to `main`: `uv sync --locked`, the pre-commit hooks, pytest. The install is locked because the App installs from the same lock file.

CD (`.github/workflows/cd.yml`) is started by hand and calls one reusable workflow twice, for `acc` and then for `prd`, the second only after the first succeeded. Each call runs in the GitHub environment of the same name. The environment supplies two variables, `DATABRICKS_HOST` and `DATABRICKS_CLIENT_ID`, and no secret: the Databricks CLI exchanges the job's GitHub identity token for a short-lived OAuth token, which Databricks accepts only if that service principal has a federation policy naming this repository and environment. Authentication says which workload is calling; what it may do is still the service principal's permissions.

Two controls live in GitHub's settings and not in this repository, so the YAML alone enforces neither: required reviewers on the `prd` environment, which hold the production job until someone approves; and the branch ruleset on `main` (a pull request, one approval, passing CI). A release should be approved on evidence: the acceptance job's summary in the workflow log (evaluation counts, the two replies, their trace IDs), not on a green deploy step.

Rollback is a release of an earlier commit: run CD on that ref, or, since acc and prd keep each commit's files in `versions/<sha>/files`, point the App at that folder with `deploy_source`. The rolled-back App goes through the same check.

## Known limitations

The Lakebase project is shared by dev, acc and prd, as provisioned. The registry tables, the Genie space, the trace tables and the memory schema are per environment; the Postgres copy of the paper chunks (`bharadwajpopuri.paper_chunks_synced`) is the one dev synced, and all three environments search it. A change to chunking or to the corpus is therefore live in production as soon as dev re-syncs, with no release in between. Separating it needs a Lakebase project, or at least a database, per environment.

The release job runs on serverless compute, where Databricks retries a failed task on its own (auto-optimization). A failed release can therefore show more than one attempt in one run, each with its own output, and a retried attempt deploys, starts and stops the App again. The first release in dev had two: one ended in a native abort (SIGABRT) while the job's Python environment was importing the C library of `psycopg`, the other ran the release to its check. The job is safe to repeat (grants are additive, deploying the same source again changes nothing, each check request has its own ID), so the retries are left on instead of setting `disable_auto_optimization` on the task. The abort itself is unexplained: the same environment imported and used `psycopg` in the other attempt.

The check after deployment is two questions with one run each. It proves access and wiring, not quality; quality is the evaluation before deployment, whose judge is the agent's own model.

One turn is processed at a time. Each runs in a worker thread, so the health endpoint answers while a turn is running, but a second request waits for the first: the agent's clients are shared and have never been used concurrently. Acceptable for a course App that is started, checked and stopped; not for concurrent users.

The release stops the App it has just verified, in every environment, because the course asks for it. A production release would leave it running, and stopping would be a separate, deliberate action.

The credentials in the two secrets are read once, at start-up. After a rotation the App has to be redeployed or restarted to pick the new secret up.
