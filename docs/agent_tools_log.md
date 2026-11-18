# Agent tools check

Run of 2026-11-18 15:45 UTC by `notebooks/agent_tools_check.py`, env `dev`, as `bharadwajpopuri@live.com` (workspace `https://dbc-e81ca4d2-f6bd.cloud.databricks.com`). Every tool of [the orchestration design](agent_orchestration.md) called directly, no model involved: the layer-by-layer check the lecture asks for before a model is allowed to choose a tool. Timings are wall-clock seconds from the laptop, including the Lakebase and gateway round trips.

## 1. `resolve_therapy`

| Input | Therapy | Matched |
| --- | --- | --- |
| Wegovy | semaglutide | True |
| LY3298176 | tirzepatide | True |
| Semaglutide 2.4 mg | semaglutide | True |
| Saxenda | liraglutide | True |
| Placebo | None | False |
| GLP-1 receptor agonist | None | False |

## 2. `search_papers`

Hybrid search on `llmops_dev.bharadwajpopuri.paper_chunks_synced` in `projects/lb-llmops-bharadwajpopuri`, `section` chunks, query embedded by `course_ops.gateway.embed`.

| Check | Arguments | Seconds | Outcome |
| --- | --- | --- | --- |
| V2 SURMOUNT-J, therapy filter from a brand name | `{"query": "SURMOUNT-J body weight change tirzepatide Japanese participants", "therapy": "Zepbound", "num_results": 3}` | 2.51 | 3 passages; filters applied {"therapy": "tirzepatide"} |
| quality of life, year_from=2024 | `{"query": "health-related quality of life and physical functioning improvements", "year_from": 2024, "num_results": 3}` | 1.96 | 3 passages; filters applied {"year_from": 2024} |
| malformed nct_id | `{"query": "weight loss", "nct_id": "NCT123"}` | 0.0 | error: 'NCT123' is not an NCT ID — hint: NCT followed by eight digits, e.g. NCT04184622 |
| unknown therapy | `{"query": "weight loss", "therapy": "orforglipron"}` | 0.0 | error: unknown therapy 'orforglipron' — hint: use one of ['liraglutide', 'semaglutide', 'tirzepatide'], or call resolve_therapy on a brand or code name |
| V5 out of corpus: OASIS 1 | `{"query": "oral semaglutide 50 mg OASIS 1 trial weight loss results", "num_results": 3}` | 2.06 | 3 passages; filters applied {} |

**V2 SURMOUNT-J, therapy filter from a brand name**

| Score | PMCID | Year | Trials | Section | Excerpt |
| --- | --- | --- | --- | --- | --- |
| 0.0155 | PMC12803658 | 2026 | NCT04844918 | 1 / INTRODUCTION | In the global phase 3 SURMOUNT clinical studies, participants with obe-sity or overweight had clinically meaningful improvements in body we… |
| 0.0150 | PMC12933229 | 2026 | NCT04184622 | 4 / Discussion | In conjunction with lifestyle interventions, Japanese adults with obesity or overweight from the SURMOUNT-­1 trial demonstrated significant… |
| 0.0142 | PMC12933229 | 2026 | NCT04184622 | ABSTRACT | Objective: This prespecified subpopulation analysis aimed to assess the efficacy and safety of once-­weekly tirzepatide versus placebo alon… |

**quality of life, year_from=2024**

| Score | PMCID | Year | Trials | Section | Excerpt |
| --- | --- | --- | --- | --- | --- |
| 0.0161 | PMC12724063 | 2026 | NCT04184622, NCT04657016, NCT04660643 | 4 / Discussion | This post hoc analysis found that tirzepatide treatment was as-sociated with substantial weight reduction across all levels of baseline phy… |
| 0.0159 | PMC12724063 | 2026 | NCT04184622, NCT04657016, NCT04660643 | 2.3 / Study Outcomes and Assessments | Patient-­reported physical function was assessed through Short Form-­36 Version 2 Health Survey acute form (SF-­36v2) Physical Functioning … |
| 0.0158 | PMC12724063 | 2026 | NCT04184622, NCT04657016, NCT04660643 | 4.2 / Limitations | As this was a post hoc analysis, the findings are hypothesis generating rather than confirming. The study relied on self-­reported physical… |

**V5 out of corpus: OASIS 1**

| Score | PMCID | Year | Trials | Section | Excerpt |
| --- | --- | --- | --- | --- | --- |
| 0.0159 | PMC9556320 | 2022 | NCT03693430 | Discussion | Thus, our findings indicate that the substantial weight losses reported during 68 weeks’ treatment with semaglutide 2.4 mg in prior STEP tr… |
| 0.0152 | PMC9556320 | 2022 | NCT03693430 | Two-year effects of semaglutide in adul… | 1 / Flow chart of trial participants in the STEP 5 clinical trial. s.c., subcutaneous. (BMI ≥ 27 kg m–2 with at least one weight-related co… |
| 0.0146 | PMC9556320 | 2022 | NCT03693430 | Discussion | Obesity is a chronic, relapsing disease that requires continuous effort to control6,17. With all nonsurgical interventions and to some exte… |

V5 entity check: a returned passage mentions OASIS — **False**. The search returns the nearest semaglutide passages (top score 0.015877) for a trial the corpus does not hold; the agent's instruction to check the named trial against `nct_ids` and the text is what turns this into an honest 'not in the corpus' answer.

## 3. The registry gate

| Request | Result |
| --- | --- |
| unknown tool: `delete_everything` `{}` | {"error": "unknown tool 'delete_everything'", "hint": "available tools: search_papers, resolve_therapy"} |
| bad JSON: `search_papers` `{not json` | {"error": "arguments are not valid JSON: Expecting property name enclosed in double quotes", "hint": "send a JSON object"} |
| unknown argument: `search_papers` `{"query": "x", "top_k": 3}` | {"error": "unknown argument 'top_k'", "hint": "fix the arguments and call the tool again", "tool": "search_papers"} |
| wrong type: `search_papers` `{"query": "x", "num_results": "three"}` | {"error": "'num_results' must be a integer, got str", "hint": "fix the arguments and call the tool again", "tool": "search_papers"} |
| valid call: `resolve_therapy` `{"name": "Mounjaro"}` | {"name": "Mounjaro", "therapy": "tirzepatide", "matched": true, "known_therapies": ["liraglutide", "semaglutide", "tirzepatide"]} |

## 4. `query_trials` (Genie through MCP)

Space `01f1d85842091cd7aca6f21d42cf7d67`, server `https://dbc-e81ca4d2-f6bd.cloud.databricks.com/api/2.0/mcp/genie/01f1d85842091cd7aca6f21d42cf7d67`. Tools the server publishes:

- `query_space_01f1d85842091cd7aca6f21d42cf7d67` — Query the [dev bharadwajpopuri] evidence-curator-space-dev genie space for data insights. You can ask natural language questions and will receive responses in natural language or as SQL query results…; input schema `{"type": "object", "required": ["query"], "properties": {"query": {"type": "string", "description": "Query for genie space"}, "conversation_id": {"type": "string", "description": "Optional conversation ID to continue an existing conversation"}}}`
- `poll_response_01f1d85842091cd7aca6f21d42cf7d67` — Poll for the response of a previously initiated message in the [dev bharadwajpopuri] evidence-curator-space-dev genie space. Use this tool to retrieve results for a message that was started but not y…; input schema `{"type": "object", "required": ["conversation_id", "message_id"], "properties": {"conversation_id": {"type": "string", "description": "The conversation ID from the genie space"}, "message_id": {"type": "string", "description": "The message ID to poll for the response of"}}}`

| Question | Seconds | Status | Answer | SQL | Rows |
| --- | --- | --- | --- | --- | --- |
| V3 phase 3 per therapy, with posted results | 24.1 | error | null | | |
| follow-up, same conversation: which started after 2022 | 29.5 | error | null | | |
| V6 publications linked to NCT03548935 | 29.1 | error | null | | |

Through the gate with an empty question: {"error": "question is empty", "hint": "ask a question about the trial tables in plain words"}

## 5. The same space through the SDK

`w.genie.start_conversation_and_wait` on space `[dev bharadwajpopuri] evidence-curator-space-dev` (warehouse `65d92a5dcf046c9d`): "Which trials compare two therapies head to head?" → status `COMPLETED` in 13.0 s; SQL `SELECT `nct_id`, COALESCE(NULLIF(`acronym`, ''), `seed_note`) AS `trial`, `intervention_therapies`, `phase`, `overall_status` FROM `llmops_dev`.`bharadwajpopuri`.`trials` WHERE `intervention_therapie…`; text: There are **3** head-to-head trials in the data, and all are **completed**. - **NCT02453711** — **Phase 2 dose-finding of once-daily semaglutide in obesity**: compared **liraglutide vs semaglutide** …

## Observations

_Filled in after the run: what the discovered Genie schema looked like, where a tool misbehaved, what the search returned for the out-of-corpus question._
