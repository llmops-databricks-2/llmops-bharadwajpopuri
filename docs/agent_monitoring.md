# Agent monitoring

What is watched once the Evidence Curator is deployed, from which source, and what each source cannot see. The code is `src/evidence_curator/monitoring.py`, `src/agent_server/http_metrics.py`, `notebooks/agent_monitoring.py`, `resources/monitoring_dashboard.yml` with `resources/dashboards/evidence_curator_monitoring.lvdash.json`, and the telemetry destinations in `resources/agent_app.yml`. A run of it in dev is recorded in [agent_monitoring_log.md](agent_monitoring_log.md).

## What changes after deployment

Everything before lecture 6 judged the agent on cases somebody wrote: `eval/cases.yml` states a question and what a reviewer expects, the release job runs the agent on them and refuses to deploy when an invariant fails. A deployed App answers requests nobody wrote a case for. Monitoring therefore starts from what the App leaves behind and asks three questions that have different sources and different blind spots.

| Question | Source | Blind spot |
| --- | --- | --- |
| Did the agent answer well? | the App's MLflow traces and the feedback scored on them: `llmops_otel_spans`, `llmops_otel_annotations` | a request that never reached the agent's code leaves no trace |
| Did the request reach the App, and what did the App return? | the App's own telemetry: the request-duration histogram in `app_otel_metrics`, the log lines in `app_otel_logs` | a request the proxy rejected, a 502 while the App was starting or stopped: nothing in the process saw it |
| Could anyone reach the service at all? | a caller outside the App: the release check's `GET /health` | says nothing about whether an answer was right |

The first and second are two separate streams that happen to use similar table names. The trace tables belong to the MLflow experiment (lecture 4) and are written by MLflow from inside the agent. The `app_otel_*` tables belong to the App and are written by the platform's telemetry export. They do not hold the same records and should not be expected to agree row for row.

## Production traces as evaluation data

`mlflow.genai.evaluate` takes stored traces as its data. No `predict_fn` is given, so the agent is not run again; each check reads the trace, and its result is written as feedback on that same trace. That is the whole mechanism, and three decisions sit around it.

**Which traces.** `monitoring.candidates_sql` is the course's selection: root spans that ended OK, whose trace carries this App's `deployment_name` tag, and that have no valid `completed` feedback yet. The tag is set by the agent on every turn (`tracing.release_tags`, from `DATABRICKS_APP_NAME`), which is why selection does not depend on the experiment: several experiments can share a trace location. `completed` runs on every selected trace, so its feedback doubles as the marker that a trace has been evaluated, and a second run selects nothing that the first one scored. There is no lookback and no batch size: fine for a course App, and the first thing to add at volume.

**Which checks.** A live request has no reviewed case, so only checks that need no expectation transfer from lecture 4.

| Check | In the release gate | On production traces | Why |
| --- | --- | --- | --- |
| `completed` | yes | every selected trace | needs only the finish reason and the answer |
| `citations_from_evidence` | yes | every selected trace | needs only the answer and the evidence of the turn |
| `routed_as_expected`, `required_content` | reported | no | both read a reviewer's expectations for the case |
| `evidence_fidelity` (judge) | reported | no | its instructions read `expected_behavior` |
| `evidence_support` (judge) | no | a sample | new: is what the answer states in the evidence the agent was given on that turn |

The two that transfer are the release gate's invariants, under the same names and from the same functions (`evaluation.completed`, `evaluation.citations_from_evidence`): what a release may not fail is what every production trace is held to. They were written for the dict `evaluation.output_of` builds from a live turn; `monitoring.turn_from_trace` rebuilds that dict from a stored trace, taking the question, answer and finish reason from the agent's `evidence_curator.chat` span and the evidence from the TOOL spans. The root span of an App trace is the Responses payload, which has the answer and not the evidence, so a judge handed the trace directly would judge without the passages; `evidence_support` is therefore a scorer that rebuilds the turn first and then asks the judge.

One thing a stored trace did not hold was the conversation: the text of earlier turns is deliberately not copied into each trace. A follow-up may rightly cite a trial an earlier turn established, and the citation check could not tell that from an invented identifier. Since this lecture the `memory_load` span records which PMCIDs and NCT IDs the replayed history named (identifiers, not text). For a follow-up traced before that change the check writes no feedback rather than a failure that may be false, and the view shows the trace as not assessed.

**How many.** Code checks cost nothing and run on everything selected. The judge costs a model call per trace, so it sees a share of each new batch: a stable hash of the trace ID against a threshold (`LLM_SAMPLE_PERCENT`, 10 by default, the course's rate). A trace is in or out of the sample for good, and a batch of a dozen traces at 10% is often an empty sample; the notebook says so when it happens. The sample is random, not stratified: rare, high-risk requests are no more likely to be judged than greetings, which is the next improvement and not built. The judge is the agent's own model, the limitation already recorded in lecture 4, and its verdicts are read with their rationales.

## The live view

`llmops_<env>.bharadwajpopuri.evidence_curator_monitoring_live` (`monitoring.monitoring_view_sql`) is a view over the span and annotation tables with one row per App trace: request time, latency, model calls, tool calls, failed tool calls, whether any span ended in error, the `finish_reason` and `git_sha` tags, and for each check the latest valid feedback as 1, 0 or NULL. It copies nothing and evaluates nothing, so it is as current as the tables and costs only the query that reads it.

NULL means not assessed. It is never a failure: most traces have no judge verdict because the judge sees a sample, and the judge's third verdict, `insufficient_evidence`, is neither pass nor fail and stays visible in its own column. Every rate on the dashboard is therefore shown with the number of traces it was computed on.

This agent records more than the course's, and the view uses it. Model calls and tool calls are spans of their own, so both are counted where the course's view has no model-call count. A tool that returns an error marks its span ERROR while the turn continues to an answer, so `tool_error_count` separates a failed tool inside a successful request from a failed request; that is exactly the shape of the second and third releases in dev, where the App answered 200 while `query_trials` failed.

The view is created by part C of the notebook, in the environment the notebook runs in. In dev that is me. In acc and prd nothing creates it yet (see Limitations).

## The dashboard

One definition for every environment, deployed by the bundle on the existing SQL warehouse. Its trace panels read the view and nothing else: requests traced, latency, share of traces with an error span, failed tool calls, the pass rate of each check, the share of traces evaluated, the traces themselves, and a table by release (`git_sha`) that puts the number assessed next to each pass rate. Its HTTP panels read the App's request histogram. One time control filters both datasets. Queries name no catalog: the bundle supplies it, and the HTTP dataset derives the App's name from the catalog it runs in.

A dashboard definition is JSON that nothing compiles, so `tests/test_monitoring_resources.py` holds every panel to the columns its dataset really has.

## The App's own telemetry

`telemetry_export_destinations` on the App resource sends the App's telemetry to three tables in the environment's schema. The platform fills `app_otel_logs` once the setting is in place and the App has been deployed again. `app_otel_metrics` and `app_otel_spans` receive only what the process itself exports. This project exports one metric: `agent_server.http_metrics` records a duration for every HTTP response the server sends, with the route, the method and the status code, and exports it every 30 seconds as a delta histogram. Counts add up to request totals; sum over count is the mean duration. No request or response body is recorded, and a path no route matched is recorded as `<unmatched>`, because its text is the caller's.

Two properties were checked rather than assumed. The metric uses a meter provider of its own and never touches the trace provider MLflow owns. And when the platform sets `OTEL_EXPORTER_OTLP_ENDPOINT`, MLflow does not redirect the agent's traces there: with a Unity Catalog trace destination, MLflow 3.16.1 keeps that destination and ignores the OTLP endpoint unless dual export is switched on (`mlflow.tracing.provider`). If that ever changed, the release check would fail on the first deployment, because it reads each check request's trace back from the trace tables.

Setting the metric up can fail (an exporter that cannot be built), and that must not decide whether the agent serves: the failure is logged and the server starts without metrics.

Logs are for reading, not counting. The table mixes build, application and access lines; one request can appear in the server's format and in the proxy's; a status is in the text of a line, not in its severity; and lines can be dropped under load. They also name callers: the proxy's access lines carry an IP address and a numeric identity. `monitoring.scrub_log_line` removes both before a line reaches the committed log.

## What each source would miss

| Failure | Traces and feedback | App request histogram | App logs | A caller outside |
| --- | --- | --- | --- | --- |
| The answer cites a paper no tool returned | `citations_from_evidence` fails | 200, looks healthy | 200, looks healthy | 200, looks healthy |
| The answer misreads a number in a passage it did retrieve | only if the trace is in the judge's sample | 200 | 200 | 200 |
| A tool fails and the agent answers that it could not look it up | tool span ERROR, `tool_error_count` | 200 | 200 | 200 |
| The handler raises | root span ERROR | 500 on `/responses` | error line | 500 |
| The request is malformed | no trace: the handler never ran | 4xx on `/responses` | access line | 4xx |
| The App is starting, stopped, or its process never listened | nothing | nothing: no process | proxy lines with 502, if any | 502, the only signal |

The last row is the first release of lecture 5: RUNNING for the platform and a 502 for every caller. Only something outside the process sees that, which here is the release check and, in the course's repository, a scheduled probe.

## Running it

After a release has deployed the App with this code (`databricks bundle deploy -t dev`, then `databricks bundle run evaluate_deploy_app -t dev`):

```bash
LLM_SAMPLE_PERCENT=50 uv run python notebooks/agent_monitoring.py
```

It starts the App, sends ten questions, waits one export interval, stops the App, evaluates the stored traces, creates the view, reads the telemetry and writes `docs/agent_monitoring_log.md`. `REQUEST_COUNT=0` sends nothing and never starts the App: it evaluates and reports what is already stored, which is how to rerun parts B to D cheaply.

What it costs: model calls for the questions and for each judged trace through the gateway's budget, App compute for the few minutes of part A, warehouse time for the statements and for the dashboard when it is open, and telemetry ingestion, which Databricks bills separately from the App's compute.

## Limitations, and what is not built

Nothing here is scheduled. The evaluation runs when the notebook is run, so "production monitoring" in this repository is a procedure and not yet a service. The course's repository adds a scheduled evaluation job, two alerts (trace error rate, App 5xx rate) and a health probe every 15 minutes, all paused in dev; none of them is in this project, by the homework's scope and the course's instruction not to enable schedules or alerts in dev.

In acc and prd the dashboard is deployed and the view is not created: I can read those schemas and not write them, and the release job does not create the view. The trace panels there show "table or view not found" until it does. The fix is one statement in the release job after its check has written the first traces.

Input drift is not measured: there is no baseline period to compare request mix against, and with a dozen requests there is nothing to compare.

Thresholds are absent on purpose. With this little traffic any error rate is a ratio of small numbers, and a number without a count is the mistake the dashboard is built to avoid.

Traces and log lines hold questions and answers. The corpus is public; the questions are not necessarily. Access to the trace tables is in [trace_permissions.md](trace_permissions.md); the `app_otel_*` tables are created in the same schema and inherit its grants, which has not been reviewed separately.
