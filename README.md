# llmops-bharadwajpopuri

## Project: Pharma R&D Evidence Curator

An agent that helps a clinical development scientist review the evidence landscape of an indication
(obesity; semaglutide 2.4 mg, tirzepatide, liraglutide 3.0 mg) from open-access papers and
ClinicalTrials.gov records, and writes short briefs in which every claim cites its source. The course's
arXiv curator transposed to pharma: see [docs/use_case.md](docs/use_case.md).

| Where | What |
|---|---|
| `src/evidence_curator/` | project code: pinned trial snapshot (`seed.py`), drug aliases (`aliases.py`), ClinicalTrials.gov API v2 ingestion (`trials.py`), Unity Gateway client and batched embeddings (`gateway.py`), PMC open-access paper acquisition (`papers.py`), the two chunking strategies (`chunking.py`), the Lakebase pgvector store: synced table, indexes, semantic / keyword / hybrid SQL (`vector_store.py`), the document pipeline's logic (`pipeline.py`: parsed documents → chunk rows → vectors attached → write checks; sync status and destination verification), the project's configuration (`config.py`); lecture 3: the agent's tools and their argument gate (`tools.py`), Genie and other managed MCP servers as tools (`mcp_tools.py`), the shared Lakebase connection (`lakebase.py`), owner-scoped session memory (`memory.py`), the tool loop with its budgets (`agent.py`); lecture 4: the trace destination, release tags and trace sanitizing (`tracing.py`), the reviewed cases' loader, four code checks and the `evidence_fidelity` judge (`evaluation.py`); lecture 5: the agent's one assembly and the Responses API adapter (`serving.py`), the grants a deployed App needs (`app_permissions.py`), the App's lifecycle and the check of a deployed App (`release.py`); lecture 6: selection, scoring and the live view of production traces, and the telemetry queries (`monitoring.py`) |
| `resources/prepare_data.job.yml` + `resources/deployment_notebooks/prepare_trials.py` | lecture 1, the structured data: registry snapshot → `trials`, `trial_references`, `drug_aliases` in the target schema |
| `resources/papers.job.yml` + `resources/deployment_notebooks/{ingest_papers,process_papers,sync_paper_chunks}.py` | lecture 2, the documents: registry-linked PMC papers → volume + `papers`; `ai_parse_document` → chunks (two strategies) → gateway embeddings → `paper_chunks`; Lakebase synced table + indexes + verification |
| `resources/genie_space.yml`, `resources/agent_tools.job.yml` + `notebooks/{agent_tools_check,agent_experiments}.py` | lecture 3: the Genie space over the trial tables; the tools checked one layer at a time, then the verification set, the fixed-RAG baseline and session memory through the agent; they write the two agent reports below |
| `notebooks/gateway_experiment.py` | model-service experiment through Unity Gateway, with token usage and latency recorded |
| `eval/cases.yml`, `resources/tracing_evaluation.job.yml` + `notebooks/tracing_evaluation.py` | lecture 4: the reviewed evaluation cases (dev, regression, holdout); a traced session, the cases through `mlflow.genai.evaluate`, and one failure read from its trace; it writes the tracing and evaluation log and the sanitized traces below |
| `src/agent_server/`, `resources/agent_app.yml`, `resources/initialize_data.yml`, `resources/evaluate_deploy_app.job.yml` + `resources/deployment_notebooks/evaluate_deploy_app.py`, `notebooks/agent_app_invoke.py`, `.github/workflows/{cd,deploy-environment}.yml` | lecture 5: the agent as a Databricks App (MLflow AgentServer, Responses API); the job run that loads the registry tables before the Genie space is created; the release job that evaluates, grants, deploys the App's source, checks the running App and its trace, and stops it; the same look by hand; the manual acc → prd release with OIDC |
| `src/evidence_curator/monitoring.py`, `src/agent_server/http_metrics.py`, `notebooks/agent_monitoring.py`, `resources/monitoring_dashboard.yml` + `resources/dashboards/evidence_curator_monitoring.lvdash.json` | lecture 6: the deployed App monitored from three sources. Requests sent to the App; its stored traces selected and scored where they are (the release gate's two checks on every trace, an `evidence_support` judge on a sample), with the feedback written to the original traces; a live view with one row per App trace and the dashboard that reads it; the App's own telemetry (a request-duration histogram and log lines, exported to `app_otel_*` tables); it writes the monitoring log below |
| `notebooks/chunk_inspection.py`, `notebooks/retrieval_experiments.py` | lecture 2 inspection (parsed documents, chunk quality and sizes, the model's token counts) and the retrieval experiments (semantic, filtered, keyword, hybrid on a fixed question set); they write the two reports below |
| `docs/` | [use case](docs/use_case.md), [environment setup](docs/environment_setup.md), [trial snapshot](docs/trial_snapshot.md), [gateway experiment log](docs/gateway_experiment_log.md), [retrieval foundation](docs/retrieval_foundation.md) (decisions), [corpus](docs/corpus.md), [chunking report](docs/chunking_report.md), [retrieval log](docs/retrieval_log.md), [agent orchestration](docs/agent_orchestration.md) (lecture 3 design: tools, loop, memory, permissions), [agent tools log](docs/agent_tools_log.md), [agent log](docs/agent_log.md), [trace permissions](docs/trace_permissions.md) (lecture 4: who writes and reads traces, what a trace records), [tracing and evaluation log](docs/tracing_evaluation_log.md), [sanitized trace examples](docs/trace_examples/), [agent deployment](docs/agent_deployment.md) (lecture 5: identities, grants, start-up, a release, CI/CD, limitations), [agent App log](docs/agent_app_log.md), [agent monitoring](docs/agent_monitoring.md) (lecture 6: what is watched from which source, the checks that transfer to production traces, the view, the dashboard, telemetry, what each source misses), [agent monitoring log](docs/agent_monitoring_log.md) |
| `tests/` | unit tests on hand-built service responses and parser output (no network, no workspace, no Postgres, no data files) |

Course code and project code are kept apart: the template package `arxiv_curator` is exactly as the course
ships it (its `config.py` and the `hello` job), and nothing under `src/evidence_curator/`, `notebooks/` or
`resources/` imports it — the project has its own `evidence_curator.config`, which reads the per-environment
ids plus the shared tunables (`gateway:`, `search:`, `agent:`) from `project_config.yml`. Both packages ship
in the one wheel the bundle builds. The volume is named
`evidence_files` (the template's `arxiv_files` was a suggestion). Run the jobs in development with
`databricks bundle deploy -t dev && databricks bundle run prepare_trials -t dev && databricks bundle run prepare_papers -t dev`.
Release the App in development with `databricks bundle deploy -t dev && databricks bundle run evaluate_deploy_app -t dev`
(it stops the App when it is done); acceptance and production are released only by the `cd` workflow.
Monitor the released App in development with `uv run python notebooks/agent_monitoring.py` (it starts the App, sends ten
questions, stops it, then scores the stored traces and reads the telemetry; `REQUEST_COUNT=0` skips the App).

## Course repository

Your repository for the LLMOps course on Databricks. Everything you need in
the course workspace was provisioned for you before you got this repo, and every id is already in
`project_config.yml`: you configure nothing.

## Join the course Discord

Join the course's Discord server with this invite link:
[https://discord.gg/V4XRYcBFDE](https://discord.gg/V4XRYcBFDE). Join under the
Discord username you wrote in the intake form: the course channels open automatically for members
on the student list.

## What was provisioned for you

| What | Value |
|---|---|
| Workspace, where you sign in | [https://dbc-e81ca4d2-f6bd.cloud.databricks.com](https://dbc-e81ca4d2-f6bd.cloud.databricks.com) |
| Your schema in development, which you manage | `llmops_dev.bharadwajpopuri` |
| Your schema in acceptance, which you read | `llmops_acc.bharadwajpopuri` |
| Your schema in production, which you read | `llmops_prd.bharadwajpopuri` |
| Suggested volume name (create during the course) | `arxiv_files`, such as `llmops_dev.bharadwajpopuri.arxiv_files` |
| SQL warehouse id | `65d92a5dcf046c9d` |
| Usage policy id | `995f545e-7885-3c66-9825-046d051e0122` |
| MLflow experiments | Dev: `/llmops/bharadwajpopuri-dev`; acc: `/llmops/bharadwajpopuri-acc`; prd: `/llmops/bharadwajpopuri-prd` |
| Chat model service | `course_ops.gateway.chat` |
| Embedding serving endpoint | `databricks-gte-large-en` |
| Embedding model service | `course_ops.gateway.embed` |

## Models: which name each call takes

`llm_endpoint` and `embedding_service` name model services of the course's AI Gateway, with a
monthly budget per student. Chat routes to GPT-OSS-120B; embeddings route to GTE Large. Call them
through the gateway with the `databricks-openai` package:

```python
from databricks_openai import DatabricksOpenAI

client = DatabricksOpenAI(use_ai_gateway=True)
client.chat.completions.create(
    model="course_ops.gateway.chat",
    messages=[...],
    reasoning_effort="low",
    max_tokens=1024,
)
client.embeddings.create(model="course_ops.gateway.embed", input="A paper abstract")
```

The `databricks-openai` package is not included in this repo’s dependencies. The same APIs
are available through the installed `openai` client with the workspace base URL
`/ai-gateway/mlflow/v1` and Databricks authentication.

`embedding_endpoint` names the serving endpoint of the same GTE Large model, so its vectors match
the gateway's. Pass it wherever Databricks asks for a serving endpoint: to `ai_query` in SQL, as
an AI Search index's `embedding_model_endpoint_name`, and to `DatabricksServingEndpoint` among
an agent's resources. For example, in a notebook:

```python
spark.sql("SELECT ai_query('databricks-gte-large-en', text) AS embedding FROM chunks")
```

Neither name works in the other's place: the gateway client refuses the serving endpoint, and
`ai_query` refuses the model service.

## Lakebase

The `lakebase_instance` value in `project_config.yml` identifies your Lakebase project.
All three environments share it; your Unity Catalog schemas remain separate.
Onboarding does not create an application database or install pgvector. Create the database
and extensions you need during the course. A Vector Search endpoint is not provisioned.

For a dedicated student project, you and your three deployment service principals have project
management access and OAuth Postgres roles with database administration privileges. The project
carries your usage policy and student cost tag. Its initial compute range is 0.5–2 CU, with
suspension after five idle minutes. Creating extra branches or computes can increase its cost.

## What is in the repo

- `src/arxiv_curator/`: starts with `config.py`, which loads `project_config.yml`.
  Add the other course modules as you work through the lectures.
- `lecture_1/`, `lecture_2/` and so on, when you add them: copy a lecture's folder from the course
  code as it is, to the root of this repo, where its notebooks find `project_config.yml` one level up.
  Commit it with the hooks installed (below): the first commit stops once, after the hooks have
  formatted the notebooks and fixed what ruff can, and goes through when you add their changes and
  commit again. Ruff rules are configured in `pyproject.toml`.
- `databricks.yml` and `resources/`: the bundle, with three targets, `dev` (your sandbox, in
  development mode, the default), `acc` and `prd`. It builds the package as a wheel with `uv build`
  and deploys the `hello` job, named after its target (`job-hello-dev`, `-acc`, `-prd`;
  development mode prepends `[dev bharadwajpopuri]` on top), one serverless notebook task that installs the wheel and writes one row to the
  `hello` table of your schema in the target's catalog, such as
  `llmops_dev.bharadwajpopuri.hello`. The course's onboarding
  does not deploy these jobs yet. Deployment workflows are introduced in a later lecture.
- `pyproject.toml` and `version.txt`: the package and its version, bumped as the lectures ask.
- `tests/`: your tests; `test_config.py` checks that `project_config.yml` loads.
- `.github/workflows/ci.yml`: on every pull request and push to `main`, installs the package with
  uv and runs the pre-commit hooks and the tests.
- `.github/CODEOWNERS`: who reviews a pull request to `main`, which needs one approving review.

## Getting started

```bash
uv sync --extra dev
uvx pre-commit install
databricks bundle validate -t dev
```

Each environment logs to its own MLflow experiment and UC trace tables in its matching catalog. You can manage the dev experiment and write dev traces; acc and prd are read-only for you. Each deploy service principal manages its own environment’s experiment and writes to that environment’s schema.
