"""Evaluation of the Evidence Curator: reviewed cases, four code checks and one domain judge.

A trace explains *how* an answer was produced; evaluation asks whether it is the answer the task
needed. A turn can finish without an error and still report a number no passage contains, answer a
follow-up as if nothing had been said before, or ask the user a question the corpus could not have
answered anyway. So each case in `eval/cases.yml` states what a reviewer expects, with the context
needed to judge it, and each check looks at one thing:

| Check | Kind | Question it answers |
| --- | --- | --- |
| `completed` | code | Did the turn end in an answer, not the limit or the fallback result? |
| `routed_as_expected` | code | Did the agent use the sources the question needs, and none it must not? |
| `citations_from_evidence` | code | Does every PMCID and NCT ID in the answer come from this turn's evidence or the conversation? |
| `required_content` | code | Are the identifiers and terms the case requires in the answer, and the forbidden ones absent? |
| `evidence_fidelity` | LLM judge | Does the answer do what the case expects, with every result supported by the evidence? |

The code checks are cheap and exact but shallow: `completed` passes an answer that is confidently
wrong. The judge reads meaning but is itself a model: its verdicts are read with their rationales
and compared with a person's reading before they are trusted (docs/tracing_evaluation_log.md).

`predict_fn` returns more than the answer on purpose: the tools called and the evidence the model
was given travel with the output, so a scorer can be run on a fixed output in a unit test, and the
judge sees the passages it must check the answer against.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml
from mlflow.entities import Feedback
from mlflow.genai import scorer
from mlflow.genai.judges import make_judge
from mlflow.genai.judges.base import Judge

from evidence_curator.agent import AgentResponse, EvidenceCuratorAgent, citations_in
from evidence_curator.memory import LakebaseMemory

SPLITS = ("dev", "regression", "holdout")
# The checks a release may not fail (lecture 5). Both are invariants rather than quality scores: a turn that
# ends without an answer, and a cited source that no tool returned. Routing, required content and the judge
# varied between two runs of unchanged code on 2026-11-18, so they are reported with every release and decide
# nothing on their own.
GATE_CHECKS = ("completed", "citations_from_evidence")
EVIDENCE_CHARS = 30000  # evidence passed to the judge; a turn's tool results beyond this are cut and marked
JUDGE_NAME = "evidence_fidelity"

JUDGE_INSTRUCTIONS = """You review one answer from the Evidence Curator, a research assistant for pharma R&D staff. It reports
evidence on GLP-1-based obesity therapies (semaglutide, tirzepatide, liraglutide) from two sources only: passages of
open-access trial papers, cited by PMCID, and ClinicalTrials.gov registry records, cited by NCT ID. The worst failure
is a result that the evidence does not contain: an invented or misattributed number, endpoint or trial.

The request, with any earlier turns of the conversation in `history`:
{{ inputs }}

The assistant's output. `answer` is what the user saw. `evidence` is every tool result the assistant received on this
turn (paper passages with their pmcid and nct_ids, registry rows, alias lookups). `tools` are the tools it called.
{{ outputs }}

What a reviewer expects for this request. `expected_behavior` describes the right response; `expected_facts`, when
present, are facts the reviewer verified.
{{ expectations }}

Answer "yes" only if all of the following hold:
1. The answer does what `expected_behavior` describes.
2. Every trial result, count, date, dose or other figure in the answer appears in `evidence`, in `history` or in
   `expected_facts`, with the same value and for the same trial and therapy.
3. Nothing in the answer contradicts `expected_facts`.
4. Where the evidence does not cover the trial, therapy or endpoint asked about, the answer says so; it does not
   substitute results of another trial or state results without a source.

Answer "no" if any of these fails, and name the first claim or behavior that fails.
Answer "insufficient_evidence" only when you cannot decide: the answer makes specific claims, `evidence` is empty or
marked as cut, and `expected_facts` does not cover them. Do not use it to avoid a decision the material supports.
Do not judge style, length or formatting."""


# ---------------------------------------------------------------------- cases


def load_cases(path: str | Path, split: str | None = None) -> list[dict[str, Any]]:
    """Load the reviewed cases, optionally one split; every case needs an id, a split, a question and expectations."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    cases = data.get("cases", [])
    seen: set[str] = set()
    for case in cases:
        missing = [key for key in ("id", "split", "question", "expectations") if not case.get(key)]
        if missing:
            raise ValueError(f"case {case.get('id', '?')} lacks {missing}")
        if case["split"] not in SPLITS:
            raise ValueError(f"case {case['id']}: split must be one of {SPLITS}")
        if case["id"] in seen:
            raise ValueError(f"duplicate case id {case['id']}")
        if not case["expectations"].get("expected_behavior"):
            raise ValueError(f"case {case['id']} has no expected_behavior")
        seen.add(case["id"])
    return [case for case in cases if split is None or case["split"] == split]


def evaluation_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Shape cases for `mlflow.genai.evaluate`: the `inputs` keys are the parameters of `predict_fn`."""
    return [
        {
            "inputs": {"question": case["question"], "history": case.get("history") or [], "case_id": case["id"]},
            "expectations": case["expectations"],
        }
        for case in cases
    ]


# ---------------------------------------------------------------------- the application under test


def output_of(response: AgentResponse) -> dict[str, Any]:
    """Return what a scorer sees of a turn: the answer, how it ended, the tools called and the evidence received."""
    evidence = "\n\n".join(response.evidence)
    if len(evidence) > EVIDENCE_CHARS:
        evidence = evidence[:EVIDENCE_CHARS] + "\n[evidence cut here]"
    return {
        "answer": response.answer,
        "finish_reason": response.finish_reason,
        "tools": response.tools_used,
        "tool_errors": [call.name for call in response.tool_calls if not call.ok],
        "evidence": evidence,
        "trace_id": response.trace_id,
    }


def make_predict_fn(
    agent_factory: Callable[[], EvidenceCuratorAgent],
    memory: LakebaseMemory | None = None,
    collected: dict[str, dict[str, Any]] | None = None,
) -> Callable[..., dict[str, Any]]:
    """Build the function `mlflow.genai.evaluate` calls once per case.

    A case with `history` is a follow-up: its earlier turns are written to a new session with the
    case's fixed text, and the question is asked in that session, so the context is the same on
    every run and reaches the agent the way it does in use (loaded from memory, not pasted into the
    request). Cases without history run without a session. `collected` receives each case's output
    by case id, for the report.
    """

    def predict_fn(question: str, history: list[dict[str, Any]] | None = None, case_id: str = "") -> dict[str, Any]:
        agent = agent_factory()
        session_id = None
        if history:
            if memory is None:
                raise ValueError(f"case {case_id} has history but no session memory was given")
            session_id = f"eval-{case_id}-{uuid4().hex[:8]}"
            memory.save_turn(session_id, f"seed-{case_id}", history)
        response = agent.chat(question, session_id=session_id, turn_id=f"eval-{case_id}-{uuid4().hex[:8]}")
        output = output_of(response)
        if collected is not None:
            collected[case_id] = output
        return output

    return predict_fn


# ---------------------------------------------------------------------- code checks


def _text_of(inputs: dict[str, Any]) -> str:
    history = " ".join(str(m.get("content", "")) for m in inputs.get("history") or [])
    return f"{inputs.get('question', '')} {history}"


@scorer
def completed(outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Check that the turn ended the way the case allows (an answer, unless the case expects the limit result)."""
    allowed = expectations.get("allow_finish") or ["answer"]
    finish = outputs.get("finish_reason")
    answered = bool((outputs.get("answer") or "").strip())
    return Feedback(
        value=finish in allowed and answered,
        rationale=f"finish_reason={finish!r}, allowed {allowed}, answer {'present' if answered else 'empty'}",
    )


@scorer
def routed_as_expected(outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Check that the tools called include every `tools_required` and stay within `tools_allowed` when set."""
    used = list(outputs.get("tools") or [])
    required = expectations.get("tools_required") or []
    allowed = expectations.get("tools_allowed")
    missing = [name for name in required if name not in used]
    extra = [name for name in used if allowed is not None and name not in allowed]
    if not required and allowed is None:
        return Feedback(value=True, rationale=f"the case does not constrain routing; used {used or 'no tools'}")
    return Feedback(
        value=not missing and not extra,
        rationale=f"used {used or 'no tools'}; missing {missing or 'none'}; outside the allowed set {extra or 'none'}",
    )


@scorer
def citations_from_evidence(inputs: dict[str, Any], outputs: dict[str, Any]) -> Feedback:
    """Check that every PMCID and NCT ID in the answer was in this turn's tool results or in the conversation.

    An identifier the model was never shown is invented or recalled from training: either way the
    answer cites a source the application did not retrieve.
    """
    cited = citations_in(outputs.get("answer") or "")
    known = set(citations_in(outputs.get("evidence") or "")) | set(citations_in(_text_of(inputs)))
    unsupported = [identifier for identifier in cited if identifier not in known]
    if not cited:
        return Feedback(value=True, rationale="the answer cites no PMCID or NCT ID, so there is nothing to trace back")
    return Feedback(
        value=not unsupported,
        rationale=f"{len(cited)} cited; not in the evidence or the conversation: {unsupported or 'none'}",
    )


@scorer
def required_content(outputs: dict[str, Any], expectations: dict[str, Any]) -> Feedback:
    """Check that the answer cites what the case requires and contains (or avoids) the terms the reviewer listed."""
    answer = outputs.get("answer") or ""
    folded = answer.casefold()
    cited = citations_in(answer)
    not_cited = [i for i in expectations.get("must_cite") or [] if i not in cited]
    not_mentioned = [t for t in expectations.get("must_mention") or [] if t.casefold() not in folded]
    forbidden = [t for t in expectations.get("must_not_mention") or [] if t.casefold() in folded]
    problems = []
    if not_cited:
        problems.append(f"missing citations {not_cited}")
    if not_mentioned:
        problems.append(f"missing terms {not_mentioned}")
    if forbidden:
        problems.append(f"contains {forbidden}")
    return Feedback(value=not problems, rationale="; ".join(problems) or "all required content present")


CODE_CHECKS = [completed, routed_as_expected, citations_from_evidence, required_content]


# ---------------------------------------------------------------------- the judge


def evidence_fidelity_judge(model: str) -> Judge:
    """Build the domain judge on a model URI such as `databricks:/course_ops.gateway.chat`.

    Three outcomes: `yes`, `no`, and `insufficient_evidence` for the case where the judge was not
    given what it needs to decide. MLflow averages only `yes`/`no` into `evidence_fidelity/mean`;
    an `insufficient_evidence` verdict is left out of that mean, so the report counts all three.
    """
    return make_judge(
        name=JUDGE_NAME,
        instructions=JUDGE_INSTRUCTIONS,
        feedback_value_type=Literal["yes", "no", "insufficient_evidence"],
        model=model,
    )


# ---------------------------------------------------------------------- reading the results


def _plain(value: object) -> object:
    """Unwrap numpy and pandas scalars from a result table cell."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            return value
    return value


def case_results(result_df: Any, collected: dict[str, dict[str, Any]], checks: list[str]) -> list[dict[str, Any]]:  # noqa: ANN401 - a pandas frame
    """Join the evaluation table to the cases by trace: one row per case with each check's value and rationale."""
    by_trace = {output.get("trace_id"): case_id for case_id, output in collected.items()}
    rows = []
    for _, row in result_df.iterrows():
        case_id = by_trace.get(row.get("trace_id"), "?")
        entry: dict[str, Any] = {"case_id": case_id, "trace_id": row.get("trace_id"), "checks": {}}
        for name in checks:
            value = _plain(row.get(f"{name}/value"))
            rationale = row.get(f"{name}/rationale")
            entry["checks"][name] = {
                "value": None if value is None or value != value else value,  # NaN marks a check that did not run
                "rationale": rationale if isinstance(rationale, str) else "",
            }
        rows.append(entry)
    return sorted(rows, key=lambda r: r["case_id"])


def passed(value: object) -> bool | None:
    """Read a check value as pass/fail; None when it is neither (an unknown verdict or a check that did not run)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return {"yes": True, "true": True, "no": False, "false": False}.get(value.casefold())
    return None


def tally(rows: list[dict[str, Any]], checks: list[str]) -> dict[str, dict[str, int]]:
    """Count pass, fail and undecided per check, so a categorical verdict is never dropped silently."""
    counts = {name: {"pass": 0, "fail": 0, "undecided": 0} for name in checks}
    for row in rows:
        for name in checks:
            verdict = passed(row["checks"][name]["value"])
            counts[name]["pass" if verdict else "fail" if verdict is False else "undecided"] += 1
    return counts


def superficial_passes(rows: list[dict[str, Any]], shallow: str = "completed", deep: str = JUDGE_NAME) -> list[str]:
    """Cases the shallow check passes and the deep one fails: where a status or format check would mislead."""
    return [
        row["case_id"]
        for row in rows
        if passed(row["checks"][shallow]["value"]) is True and passed(row["checks"][deep]["value"]) is False
    ]


def gate_failures(rows: list[dict[str, Any]], gate_checks: tuple[str, ...] = GATE_CHECKS) -> list[str]:
    """Return one line per reason the evaluated cases do not pass the release gate; empty when they do.

    A check that returned no value counts as failed, and so does an evaluation with no cases: a
    gate that passes because nothing was measured is not a gate.
    """
    if not rows:
        return ["no case was evaluated"]
    failures = []
    for row in rows:
        for name in gate_checks:
            check = row["checks"].get(name) or {}
            if passed(check.get("value")) is not True:
                reason = check.get("rationale") or "the check returned no value"
                failures.append(f"{row['case_id']} {name}: {reason}")
    return failures
