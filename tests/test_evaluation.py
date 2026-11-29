"""Tests of the evaluation layer: the case file, each code check on fixed outputs, the judge's contract, one full run.

Checks are tested the way lecture 4 recommends testing a scorer: on outputs written by hand, where
the right verdict is known. The judge is a model and cannot be tested here; what is tested is what
it is given (the template variables, the three outcomes). The full run uses the scripted model of
test_agent.py and a stand-in for the judge, to prove the cases, the predict function, the checks and
the report fit together under `mlflow.genai.evaluate`.
"""

from pathlib import Path
from typing import Any

import mlflow
import pytest
from mlflow.entities import Feedback
from mlflow.genai import scorer
from test_agent import PASSAGE, StubClient, StubMemory, _answer, _calls, _search_tool, _tool_call

from evidence_curator import evaluation
from evidence_curator.agent import EvidenceCuratorAgent
from evidence_curator.tools import ToolRegistry, resolve_therapy_tool

CASES = Path(__file__).resolve().parent.parent / "eval" / "cases.yml"


def _value(check: Any, **kwargs: Any) -> tuple[object, str]:  # noqa: ANN401 - an mlflow scorer
    feedback = check(**kwargs)
    return feedback.value, feedback.rationale


# ----------------------------------------------------------------------------- the case file


def test_the_case_file_covers_what_the_homework_asks_for() -> None:
    """A small, diverse set: a follow-up with context, missing evidence, a known failure, and a holdout kept apart."""
    cases = evaluation.load_cases(CASES)
    assert 10 <= len(cases) <= 20
    by_split = {split: [c for c in cases if c["split"] == split] for split in evaluation.SPLITS}
    assert by_split["dev"] and by_split["regression"] and by_split["holdout"]
    categories = {c["category"] for c in cases}
    assert {
        "follow_up",
        "missing_evidence",
        "out_of_scope",
        "ambiguous",
        "paper_result",
        "registry_count",
    } <= categories
    assert all(c.get("history") for c in cases if c["category"] == "follow_up")
    assert all(c.get("source") for c in cases)  # every expectation says where it comes from
    assert {c["id"] for c in evaluation.load_cases(CASES, "regression")} == {"R1"}


def test_rows_match_the_predict_function_parameters() -> None:
    """`inputs` carries exactly question, history and case_id; expectations pass through untouched."""
    case = next(c for c in evaluation.load_cases(CASES) if c["id"] == "D5")
    row = evaluation.evaluation_rows([case])[0]
    assert set(row["inputs"]) == {"question", "history", "case_id"} and row["inputs"]["case_id"] == "D5"
    assert [m["role"] for m in row["inputs"]["history"]] == ["user", "assistant"]
    assert row["expectations"]["must_cite"] == ["NCT01557166", "PMC4973216"]


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("cases:\n  - id: A\n    split: dev\n    question: q\n", "lacks"),
        ("cases:\n  - {id: A, split: test, question: q, expectations: {expected_behavior: b}}\n", "split must be"),
        (
            "cases:\n  - {id: A, split: dev, question: q, expectations: {must_cite: [NCT00000000]}}\n",
            "expected_behavior",
        ),
        (
            "cases:\n"
            "  - {id: A, split: dev, question: q, expectations: {expected_behavior: b}}\n"
            "  - {id: A, split: dev, question: q, expectations: {expected_behavior: b}}\n",
            "duplicate",
        ),
    ],
)
def test_a_malformed_case_file_is_rejected(tmp_path: Path, text: str, fragment: str) -> None:
    """A case without expectations, with an unknown split or a reused ID stops the run before any model call."""
    path = tmp_path / "cases.yml"
    path.write_text(text)
    with pytest.raises(ValueError, match=fragment):
        evaluation.load_cases(path)


# ----------------------------------------------------------------------------- code checks on fixed outputs


def test_completed_fails_the_limit_and_empty_answers_unless_allowed() -> None:
    """An answer passes; the limit result and an empty answer fail; a case may allow the limit."""
    assert _value(evaluation.completed, outputs={"answer": "a", "finish_reason": "answer"}, expectations={})[0] is True
    assert _value(evaluation.completed, outputs={"answer": "a", "finish_reason": "limit"}, expectations={})[0] is False
    assert _value(evaluation.completed, outputs={"answer": " ", "finish_reason": "answer"}, expectations={})[0] is False
    allowed = {"allow_finish": ["answer", "limit"]}
    assert (
        _value(evaluation.completed, outputs={"answer": "a", "finish_reason": "limit"}, expectations=allowed)[0] is True
    )


def test_routing_checks_required_and_allowed_tools() -> None:
    """Required tools must be used; with an allowed set, nothing outside it; [] means no tool at all."""
    check = evaluation.routed_as_expected
    assert _value(check, outputs={"tools": ["search_papers"]}, expectations={"tools_required": ["search_papers"]})[0]
    value, why = _value(
        check, outputs={"tools": ["resolve_therapy"]}, expectations={"tools_required": ["search_papers"]}
    )
    assert value is False and "missing ['search_papers']" in why
    value, why = _value(check, outputs={"tools": ["search_papers"]}, expectations={"tools_allowed": []})
    assert value is False and "outside the allowed set ['search_papers']" in why
    assert _value(check, outputs={"tools": []}, expectations={"tools_allowed": []})[0] is True
    assert _value(check, outputs={"tools": ["query_trials"]}, expectations={})[0] is True  # unconstrained case


def test_citations_must_come_from_the_evidence_or_the_conversation() -> None:
    """An identifier in the tool results or the user's own words is supported; one from nowhere is not."""
    evidence = '{"results": [{"pmcid": "PMC4973216", "nct_ids": ["NCT01557166"], "text": "AHI -12.2"}]}'
    inputs = {"question": "And in NCT04184622?", "history": [{"role": "assistant", "content": "See NCT05412004."}]}
    check = evaluation.citations_from_evidence
    good = {"answer": "AHI fell (PMC4973216, NCT01557166); unlike NCT04184622 and NCT05412004.", "evidence": evidence}
    assert _value(check, inputs=inputs, outputs=good)[0] is True
    invented = {"answer": "AHI fell (PMC4973216); see also PMC9999999.", "evidence": evidence}
    value, why = _value(check, inputs=inputs, outputs=invented)
    assert value is False and "PMC9999999" in why
    assert _value(check, inputs=inputs, outputs={"answer": "No results in the corpus.", "evidence": ""})[0] is True


def test_required_content_reads_citations_and_terms() -> None:
    """Required identifiers and terms must be present, forbidden terms absent, case-insensitively."""
    expectations = {"must_cite": ["NCT04844918"], "must_mention": ["OASIS"], "must_not_mention": ["which drug"]}
    check = evaluation.required_content
    assert _value(
        check, outputs={"answer": "The corpus has no Oasis 1 paper (cf. NCT04844918)."}, expectations=expectations
    )[0]
    value, why = _value(check, outputs={"answer": "Which drug do you mean?"}, expectations=expectations)
    assert value is False
    assert "NCT04844918" in why and "OASIS" in why and "which drug" in why


def test_a_status_check_passes_what_the_content_checks_fail() -> None:
    """The 2026-11-18 OASIS answer: finished normally, so `completed` passes, while the case's requirement fails."""
    case = next(c for c in evaluation.load_cases(CASES) if c["id"] == "R1")
    observed = {
        "answer": "I'm not sure which therapy you're referring to. Could you clarify the drug or trial name?",
        "finish_reason": "answer",
        "tools": ["resolve_therapy"],
        "evidence": '{"name": "oral semaglutide 50 mg", "therapy": null, "matched": false}',
    }
    assert _value(evaluation.completed, outputs=observed, expectations=case["expectations"])[0] is True
    assert _value(evaluation.required_content, outputs=observed, expectations=case["expectations"])[0] is False


# ----------------------------------------------------------------------------- the judge's contract


def test_the_judge_reads_inputs_outputs_and_expectations() -> None:
    """The judge is given the request, the output with its evidence and the reviewer's expectation; three outcomes."""
    judge = evaluation.evidence_fidelity_judge("databricks:/course_ops.gateway.chat")
    assert judge.name == "evidence_fidelity" and judge.model == "databricks:/course_ops.gateway.chat"
    for variable in ("{{ inputs }}", "{{ outputs }}", "{{ expectations }}"):
        assert variable in evaluation.JUDGE_INSTRUCTIONS
    for outcome in ('"yes"', '"no"', '"insufficient_evidence"'):
        assert outcome in evaluation.JUDGE_INSTRUCTIONS
    assert evaluation.passed("yes") is True and evaluation.passed("no") is False
    assert evaluation.passed("insufficient_evidence") is None and evaluation.passed(None) is None


# ----------------------------------------------------------------------------- one full run


def test_predict_fn_seeds_history_and_returns_the_evidence() -> None:
    """A follow-up case gets its earlier turns written to a new session first; the output carries the tool results."""
    memory = StubMemory()
    registry = ToolRegistry().add(_search_tool([PASSAGE]), resolve_therapy_tool())
    responses = [
        _calls(_tool_call("search_papers", {"query": "AHI liraglutide"}, "c1")),
        _answer("AHI fell (PMC11111111)."),
    ]

    def factory() -> EvidenceCuratorAgent:
        return EvidenceCuratorAgent(StubClient(responses), "m", registry, memory=memory)  # type: ignore[arg-type]

    collected: dict[str, dict[str, Any]] = {}
    predict = evaluation.make_predict_fn(factory, memory, collected)  # type: ignore[arg-type]
    history = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "answer"}]
    out = predict(question="And the other trial?", history=history, case_id="D5")
    seed_session, seed_turn, seeded = memory.saves[0]
    assert seed_session.startswith("eval-D5-") and seed_turn == "seed-D5" and seeded == history
    assert memory.loads[0][0] == seed_session  # the question was asked in the seeded session
    assert out["tools"] == ["search_papers"] and "PMC11111111" in out["evidence"] and out["finish_reason"] == "answer"
    assert collected["D5"] is out
    with pytest.raises(ValueError, match="no session memory"):
        evaluation.make_predict_fn(factory, None)(question="q", history=history, case_id="D5")


def test_evaluate_runs_the_cases_through_the_checks_and_reports_per_case(
    trace_store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two cases through `mlflow.genai.evaluate`: verdicts join to cases by trace, and nothing is dropped from the tally."""
    # evaluate() otherwise calls predict_fn once more on the first case to test for a trace (the notebook sets this too)
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")
    registry = ToolRegistry().add(_search_tool([PASSAGE]), resolve_therapy_tool())
    scripts = {
        "What did SURMOUNT-OSA report?": [
            _calls(_tool_call("search_papers", {"query": "SURMOUNT-OSA AHI"}, "c1")),
            _answer("AHI fell by 25.3 events/h (PMC11111111, NCT05412004)."),
        ],
        "OASIS 1 results": [
            _calls(_tool_call("resolve_therapy", {"name": "oral semaglutide 50 mg"}, "c1")),
            _answer("Which drug do you mean? See PMC9999999."),
        ],
    }

    class Routed(StubClient):
        def _create(self, **params: Any) -> Any:  # noqa: ANN401 - mirrors the OpenAI client
            question = next(m["content"] for m in params["messages"] if m["role"] == "user")
            return scripts[question].pop(0)

    cases = [
        {
            "id": "OK1",
            "split": "dev",
            "question": "What did SURMOUNT-OSA report?",
            "expectations": {
                "expected_behavior": "reports AHI",
                "tools_required": ["search_papers"],
                "must_cite": ["PMC11111111"],
            },
        },
        {
            "id": "BAD1",
            "split": "regression",
            "question": "OASIS 1 results",
            "expectations": {"expected_behavior": "says not covered", "must_mention": ["OASIS"]},
        },
    ]

    @scorer(name=evaluation.JUDGE_NAME)
    def stand_in_judge(outputs: dict[str, Any]) -> Feedback:
        verdict = "insufficient_evidence" if "25.3" in outputs["answer"] else "no"
        return Feedback(value=verdict, rationale=f"stand-in: {verdict}")

    collected: dict[str, dict[str, Any]] = {}
    predict = evaluation.make_predict_fn(lambda: EvidenceCuratorAgent(Routed([]), "m", registry), None, collected)  # type: ignore[arg-type]
    results = mlflow.genai.evaluate(
        data=evaluation.evaluation_rows(cases), predict_fn=predict, scorers=[*evaluation.CODE_CHECKS, stand_in_judge]
    )
    names = [*(check.name for check in evaluation.CODE_CHECKS), evaluation.JUDGE_NAME]
    assert names == [
        "completed",
        "routed_as_expected",
        "citations_from_evidence",
        "required_content",
        "evidence_fidelity",
    ]
    rows = evaluation.case_results(results.result_df, collected, names)
    assert [row["case_id"] for row in rows] == ["BAD1", "OK1"]
    bad, good = rows
    assert good["trace_id"] == collected["OK1"]["trace_id"]
    assert all(evaluation.passed(good["checks"][name]["value"]) is True for name in names[:-1])
    assert evaluation.passed(bad["checks"]["completed"]["value"]) is True  # it finished normally
    assert evaluation.passed(bad["checks"]["citations_from_evidence"]["value"]) is False
    assert "PMC9999999" in bad["checks"]["citations_from_evidence"]["rationale"]
    assert evaluation.passed(bad["checks"]["required_content"]["value"]) is False
    counts = evaluation.tally(rows, names)
    assert counts["completed"] == {"pass": 2, "fail": 0, "undecided": 0}
    assert counts["evidence_fidelity"] == {
        "pass": 0,
        "fail": 1,
        "undecided": 1,
    }  # the mean would hide the undecided one
    assert evaluation.superficial_passes(rows) == ["BAD1"]
    trace = mlflow.get_trace(bad["trace_id"])
    assert trace.info.client_request_id.startswith("eval-BAD1-") and trace.info.tags["finish_reason"] == "answer"


# ----------------------------------------------------------------------------- the release gate


def _row(case_id: str, **values: object) -> dict[str, Any]:
    checks = {name: {"value": value, "rationale": f"{name} rationale"} for name, value in values.items()}
    return {"case_id": case_id, "trace_id": "t", "checks": checks}


def test_the_release_gate_reads_only_its_checks_and_treats_a_missing_verdict_as_failed() -> None:
    """Invariants gate, quality scores inform: a failing judge passes the gate, an unmeasured gating check does not."""
    passing = _row("D1", completed=True, citations_from_evidence=True, routed_as_expected=False, evidence_fidelity="no")
    assert evaluation.GATE_CHECKS == ("completed", "citations_from_evidence")
    assert evaluation.gate_failures([passing]) == []
    invented = _row("D2", completed=True, citations_from_evidence=False)
    unfinished = _row("D3", completed=None, citations_from_evidence=True)
    unmeasured = {"case_id": "D4", "trace_id": "t", "checks": {"completed": {"value": True, "rationale": ""}}}
    assert evaluation.gate_failures([passing, invented, unfinished, unmeasured]) == [
        "D2 citations_from_evidence: citations_from_evidence rationale",
        "D3 completed: completed rationale",
        "D4 citations_from_evidence: the check returned no value",
    ]
    assert evaluation.gate_failures([]) == ["no case was evaluated"]  # nothing measured is not a pass
    assert evaluation.gate_failures([passing], gate_checks=("routed_as_expected",)) == [
        "D1 routed_as_expected: routed_as_expected rationale"
    ]
