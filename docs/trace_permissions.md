# Trace permissions

Who may write and read the agent's traces, and why. A trace of this agent holds the user's question, the passages and registry rows the tools returned, and the answer. That is conversation content, so access to it is decided here as data access, not left to whoever can open the experiment.

## Where traces are stored

One MLflow experiment per environment (`experiment_path` in `project_config.yml`), each bound to Unity Catalog trace storage in that environment's schema with the table prefix `llmops`. Per the lecture, the course provisioned the experiment and the tables for each student; `evidence_curator.tracing.configure_tracing` selects the experiment and stops if it is not bound to this environment's catalog and schema. Part A of the log confirms what exists in dev; acc and prd are listed as configured and are first written by a deployment.

| Environment | Experiment | Trace tables and views |
| --- | --- | --- |
| dev | `/llmops/bharadwajpopuri-dev` | `llmops_dev.bharadwajpopuri.llmops_*` |
| acc | `/llmops/bharadwajpopuri-acc` | `llmops_acc.bharadwajpopuri.llmops_*` |
| prd | `/llmops/bharadwajpopuri-prd` | `llmops_prd.bharadwajpopuri.llmops_*` |

Tables: `llmops_otel_spans`, `llmops_otel_logs`, `llmops_otel_metrics`, `llmops_otel_annotations`. Views: `llmops_trace_metadata`, `llmops_trace_unified`. The experiment is the interface for exploring them; the experiment's name is not an isolation boundary, the grants on the tables are.

## Intended access

| Principal | Environment | On the trace tables | On the trace views | Also needs | Why |
| --- | --- | --- | --- | --- | --- |
| Me | dev | read and write through `MANAGE` on my schema | read | `CAN USE` on the SQL warehouse | I run the agent interactively and investigate its traces |
| The environment's deployment service principal (the identity the agent runs as) | dev, acc, prd | explicit `SELECT`, `MODIFY` | explicit `SELECT` | `USE CATALOG`, `USE SCHEMA` on the parents; `CAN USE` on the warehouse only if it searches traces | It writes the traces of deployed requests. Lecture 4: `ALL PRIVILEGES` on the schema is not enough for trace ingestion, the two privileges must be granted by name |
| Course instructors, as reviewers | dev | none | `SELECT` when a review needs it | `USE CATALOG`, `USE SCHEMA`; `CAN USE` on the warehouse | Reading traces is reading user content: granted for a review, not standing |
| Me | acc, prd | none | `SELECT` | as above | Deploys write these schemas; I read them to investigate, I do not write |
| Any other user or principal | all | none | none | | A workspace role is not a reason to read conversations |

Two things the table does not decide. Workspace administrators: with Unity Catalog storage, a workspace-admin role does not by itself give access to these tables, but ownership, group membership and inherited grants can, so the effective privileges are what to check (the notebook lists the direct grants; `SHOW GRANTS ON TABLE ...` shows the rest). And the service principal for a pull request's own pipeline, which arrives with the deployment lecture.

## State on 2026-11-18 (dev)

Recorded by `notebooks/tracing_evaluation.py` in part A of [tracing_evaluation_log.md](tracing_evaluation_log.md). On each of the four tables: I hold `SELECT` and `MODIFY`; the deployment service principal holds `SELECT` only. On the two views: no direct grant to anyone. So the intended state above is not yet the actual one: the service principal can read spans but cannot write them, and a deployed agent would lose its traces. Nothing was granted in this homework; the statements below are the change to make before the agent first runs as that identity.

## Since lecture 5

The grant is no longer a manual step: the release job applies it before it deploys the App (`evidence_curator.app_permissions.grant_runtime_trace_access`, the same privileges on the same objects as the statements below), and then proves it the only way that counts, by reading back the trace of a request the App answered as the service principal ([agent_deployment.md](agent_deployment.md)). The App's own service principal gets no access to the trace store: it never writes a trace.

A trace of a deployed request has one more span than the table below lists. MLflow's `AgentServer` opens the root span, named after the handler (`invoke_handler`), and records the whole request and response on it, including `custom_inputs` and `custom_outputs`; `evidence_curator.chat` is its child.

## Granting the trace writer its access

Not applied by default: a grant changes who can read conversation content, so it is a deliberate step. The statements are produced by `evidence_curator.tracing.grant_statements` (tested in `tests/test_tracing.py`); for dev, with `<application-id>` the deployment service principal's application ID (the `databricks_client_id` secret in the schema):

```sql
GRANT USE CATALOG ON CATALOG `llmops_dev` TO `<application-id>`;
GRANT USE SCHEMA ON SCHEMA `llmops_dev`.`bharadwajpopuri` TO `<application-id>`;
GRANT SELECT, MODIFY ON TABLE `llmops_dev`.`bharadwajpopuri`.`llmops_otel_annotations` TO `<application-id>`;
GRANT SELECT, MODIFY ON TABLE `llmops_dev`.`bharadwajpopuri`.`llmops_otel_logs` TO `<application-id>`;
GRANT SELECT, MODIFY ON TABLE `llmops_dev`.`bharadwajpopuri`.`llmops_otel_metrics` TO `<application-id>`;
GRANT SELECT, MODIFY ON TABLE `llmops_dev`.`bharadwajpopuri`.`llmops_otel_spans` TO `<application-id>`;
GRANT SELECT ON TABLE `llmops_dev`.`bharadwajpopuri`.`llmops_trace_metadata` TO `<application-id>`;
GRANT SELECT ON TABLE `llmops_dev`.`bharadwajpopuri`.`llmops_trace_unified` TO `<application-id>`;
```

To have the notebook run the table and view grants: `TRACE_WRITER_PRINCIPAL=<application-id> APPLY_TRACE_GRANTS=true`. A successful interactive run proves nothing about the deployed identity: after granting, the check is a trace written by a request that ran as the service principal.

## What a trace records

Chosen in `evidence_curator.agent` and `evidence_curator.tracing`, so that what is stored is what a diagnosis needs:

| Span | Recorded | Not recorded |
| --- | --- | --- |
| `evidence_curator.chat` (AGENT) | the question, session ID, turn ID; the answer, finish reason, tools used, citations | the caller's identity (MLflow adds its own `mlflow.user` to the trace metadata) |
| `model_call` (CHAT_MODEL) | model, tools offered, per message its role, size and a 240-character preview of user and assistant text; the tool calls requested, a 600-character preview of the text; token usage when the gateway returns it | the system prompt and the tool results a call was given (they are on the tool spans, once) |
| tool spans (TOOL) | the arguments and the result the model was given (passages are cut to 600 characters by the tool itself) | anything the tool fetched and did not return |
| `memory_load`, `memory_save` (MEMORY) | session ID, message count and roles, rows written; since lecture 6 the PMCIDs and NCT IDs named in the replayed history, so the citation check can run on a stored follow-up turn | the history text (it is in the earlier turns' traces) and the memory owner |

One exception found on 2026-11-18: `mlflow.genai.evaluate` turns on MLflow's auto tracing of the OpenAI client, which added `Completions` and `Embeddings` spans holding the full prompt and the query vector to the traces made during evaluation. The notebook now disables that before evaluating, so evaluation traces follow the same table.

No credential reaches a span: the gateway client adds its token per request inside the HTTP layer, and Lakebase credentials are minted inside the connector. The corpus is open-access papers and public registry records; the sensitive part of a trace is the question.

## Sharing a trace outside the tables

`evidence_curator.tracing.sanitize_trace` produces the copies in `docs/trace_examples/`: the span tree with types, status, timings and bounded values; user names, the workspace host and anything shaped like a credential are masked, and artifact and source paths are dropped. A sanitized example is still a question someone asked: the ones committed here are my own test questions.
