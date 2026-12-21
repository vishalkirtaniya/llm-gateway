"""Stage 39 tests: the metric formulas against scripted judges, then failure handling, then comparison with manual review."""

import asyncio
import json
import math

import pytest

from app.rag import evaluators as ev
from app.rag.evaluation import RunOutput, load_dataset
from app.rag.evaluators import (
    CANONICAL, CORRECTNESS, Backend, ComparisonReport, DeepEvalEvaluator, EvalCase, GEvalEvaluator, LexicalBackend, LLMBackend,
    MetricResult, NumberAwareJudge, RagasEvaluator, Rubric, answer_relevancy_from_questions, answer_relevancy_from_statements,
    bottom_cases, cases_from_pipeline, compare_with_manual, context_precision, context_recall, default_evaluators, faithfulness, gate,
    load_review_cases, numbers_in, parse_json_object, run_evaluation, spearman,
)

CASES, MANUAL = load_review_cases()
BY_ID = {c.id: c for c in CASES}


def run(coro):
    return asyncio.run(coro)


class Script(Backend):
    """A judge whose answers are written out in the test, so every formula can be checked by hand."""

    id = "script"

    def __init__(self, claims=None, verdicts=(), questions=(), sims=(), rubric=None):
        super().__init__()
        self._claims, self._verdicts, self._questions = claims or {}, list(verdicts), list(questions)
        self._sims, self._rubric = list(sims), rubric
        self.calls = 0

    async def claims(self, text):
        return list(self._claims.get(text, [text]))

    async def supported(self, claim, context):
        self.calls += 1
        return self._verdicts.pop(0)

    async def relevant(self, question, text, reference=None):
        self.calls += 1
        return self._verdicts.pop(0)

    async def questions(self, answer, n):
        return self._questions[:n]

    async def similarity(self, a, b):
        return self._sims.pop(0)

    async def steps(self, criteria):
        return ["step"]

    async def rubric(self, name, criteria, steps, fields):
        return self._rubric


def case(**kw):
    base = dict(id="c", question="q?", answer="a", contexts=("ctx1", "ctx2"), reference="ref")
    return EvalCase(**{**base, **kw})


# ----- metric formulas by hand
def test_faithfulness_is_the_share_of_supported_claims():
    backend = Script({"a": ["c1", "c2", "c3", "c4"]}, [True, True, False, True])
    m = run(faithfulness(backend, case()))
    assert m.score == 0.75 and m.unjudged == 0


def test_per_chunk_faithfulness_needs_one_chunk_to_support_the_claim():
    backend = Script({"a": ["c1"]}, [False, True])  # chunk 1 says no, chunk 2 says yes
    assert run(faithfulness(backend, case(), per_chunk=True)).score == 1.0
    assert run(faithfulness(Script({"a": ["c1"]}, [False, False]), case(), per_chunk=True)).score == 0.0


def test_unjudged_claims_are_left_out_of_the_denominator_not_counted_as_false():
    m = run(faithfulness(Script({"a": ["c1", "c2", "c3"]}, [True, None, False]), case()))
    assert m.score == 0.5 and m.unjudged == 1  # 1 of the 2 judged claims
    assert run(faithfulness(Script({"a": ["c1"]}, [None]), case())).score is None


def test_answer_relevancy_questions_average_similarity():
    assert run(answer_relevancy_from_questions(Script(questions=["x", "y"], sims=[0.5, 1.0]), case())).score == 0.75
    assert run(answer_relevancy_from_questions(Script(questions=[]), case())).score is None


def test_answer_relevancy_statements_share_relevant():
    assert run(answer_relevancy_from_statements(Script({"a": ["s1", "s2"]}, [True, False]), case())).score == 0.5


@pytest.mark.parametrize(
    "verdicts, expected",
    [
        ([True, False, True], (1 / 1 + 2 / 3) / 2),  # precision@1 = 1, precision@3 = 2/3 at the two relevant ranks
        ([False, True], 1 / 2),  # one relevant chunk, ranked second
        ([True, False], 1.0),
        ([True, True], 1.0),
        ([False, False], 0.0),  # judged, and nothing relevant: a real zero
    ],
)
def test_context_precision_by_hand(verdicts, expected):
    got = run(context_precision(Script(verdicts=verdicts), case(contexts=("a", "b", "c")[: len(verdicts)])))
    assert got.score == pytest.approx(expected)


def test_context_precision_and_recall_skip_when_not_applicable():
    assert run(context_precision(Script(), case(contexts=()))).skipped
    assert run(context_recall(Script(), case(reference=None))).skipped


def test_context_recall_is_the_share_of_reference_claims_found():
    backend = Script({"ref": ["r1", "r2", "r3", "r4"]}, [True, True, True, False])
    assert run(context_recall(backend, case())).score == 0.75


def test_ragas_and_deepeval_methods_really_differ():
    both = EvalCase("r10", "q", "a", ("The abort threshold is three failed parts.", "The worker pool is sized by p95 demand."), "three failed parts; the worker pool is sized by p95 demand")
    ragas = run(RagasEvaluator(LexicalBackend()).evaluate(both))
    deep = run(DeepEvalEvaluator(LexicalBackend()).evaluate(both))
    pick = lambda rs: next(r.score for r in rs if r.metric == "context_recall")
    assert pick(ragas) == 1.0 and pick(deep) == 0.0  # facts spread over two chunks: whole context vs one chunk


def test_deepeval_faithfulness_needs_one_chunk_to_hold_the_whole_claim():
    spread = EvalCase("s", "q", "The abort threshold is three and the pool is sized by p95 demand.",
                      ("The abort threshold is three failed parts.", "The worker pool is sized by p95 demand."), None)
    pick = lambda rs: next(r.score for r in rs if r.metric == "faithfulness")
    assert pick(run(RagasEvaluator(LexicalBackend()).evaluate(spread))) == 1.0  # the whole context supports it
    assert pick(run(DeepEvalEvaluator(LexicalBackend()).evaluate(spread))) == 0.0  # no single chunk does


def test_a_worse_ranking_of_the_same_chunks_lowers_context_precision():
    good = run(RagasEvaluator(LexicalBackend()).evaluate(BY_ID["r04"]))
    swapped = run(RagasEvaluator(LexicalBackend()).evaluate(BY_ID["r11"]))
    pick = lambda rs: next(r.score for r in rs if r.metric == "context_precision")
    assert pick(good) == 1.0 and pick(swapped) == 0.5


# ----- G-Eval
def test_geval_normalises_the_judge_score_to_0_1():
    backend = Script(rubric=(0.7, "mostly right"))
    (res,) = run(GEvalEvaluator(backend, rubrics=[CORRECTNESS]).evaluate(case()))
    assert res.score == 0.7 and res.reason == "mostly right" and res.passed is True and res.threshold == 0.5


def test_geval_llm_path_writes_steps_and_parses_the_score():
    seen = []

    async def complete(system, user, max_tokens):
        seen.append(user)
        return "1. read it\n2. judge it" if "Write 3 to 5" in system else '{"score": 7, "reason": "close"}'

    backend = LLMBackend(complete, "judge-1")
    (res,) = run(GEvalEvaluator(backend, rubrics=[Rubric("tone", "The answer is polite.")]).evaluate(case()))
    assert res.score == 0.7 and res.reason == "close" and res.judge == "llm:judge-1"
    assert [p["kind"] for p in res.prompts] == ["steps", "rubric"] and "1. read it" in seen[-1]


@pytest.mark.parametrize("reply", ['{"score": 11, "reason": "x"}', '{"score": -1}', "I think it is good", '{"reason": "no score"}', '{"score": "high"}', ""])
def test_unusable_judge_scores_are_unjudged_never_zero(reply):
    async def complete(system, user, max_tokens):
        return reply

    (res,) = run(GEvalEvaluator(LLMBackend(complete, "j"), rubrics=[Rubric("x", "c", ("s",))]).evaluate(case()))
    assert res.score is None and res.status == "unjudged" and res.passed is None


def test_parse_json_object():
    assert parse_json_object('noise {"a": 1} noise') == {"a": 1}
    assert parse_json_object("no json") is None and parse_json_object("{bad}") is None


# ----- failures are unjudged, not zero
def test_all_calls_failing_leaves_the_metric_unjudged():
    async def broken(system, user, max_tokens):
        raise RuntimeError("API down")

    results = run(RagasEvaluator(LLMBackend(broken, "j")).evaluate(case(answer="Refunds take 60 days.", reference="60 days")))
    by = {r.metric: r for r in results}
    assert by["faithfulness"].score is None and by["faithfulness"].status == "unjudged"
    assert by["context_recall"].score is None and by["answer_relevancy"].score is None
    assert any("API down" in (p["error"] or "") for p in by["context_recall"].prompts)  # the failure is on record


def test_partial_results_are_flagged():
    results = run(RagasEvaluator(Script({"a": ["c1", "c2"]}, [True, None])).evaluate(case(contexts=(), reference=None)))
    res = next(r for r in results if r.metric == "faithfulness")
    assert res.status == "partial" and res.score == 1.0 and res.unjudged_items == 1


def test_a_metric_that_raises_does_not_stop_the_others():
    class Boom(Script):
        async def questions(self, answer, n):
            raise ValueError("bug")

    results = run(RagasEvaluator(Boom({"a": ["c"]}, [True, True, True, True, True])).evaluate(case()))
    by = {r.metric: r for r in results}
    assert by["answer_relevancy"].score is None and "ValueError: bug" in by["answer_relevancy"].error
    assert by["faithfulness"].status == "scored"


def test_a_slow_judge_times_out_as_unjudged():
    class Slow(Script):
        async def claims(self, text):
            await asyncio.sleep(1.0)
            return ["c"]

    (res, *_) = run(RagasEvaluator(Slow(), timeout=0.05).evaluate(case()))
    assert res.score is None and res.status == "unjudged" and "timeout" in res.error


def test_rubrics_the_offline_judge_cannot_grade_are_unjudged():
    results = run(GEvalEvaluator(LexicalBackend()).evaluate(BY_ID["r01"]))
    by = {r.metric: r for r in results}
    assert by["correctness"].status == "scored" and by["correctness"].score == 1.0
    assert by["source_citation"].status == "unjudged" and by["source_citation"].score is None


def test_not_applicable_metrics_are_skipped_not_failed():
    results = run(default_evaluators()[2].evaluate(case(reference=None)))
    assert next(r for r in results if r.metric == "correctness").status == "skipped"
    abstaining = case(answer="I don't have enough information to answer that.")
    assert {r.status for r in run(RagasEvaluator(LexicalBackend()).evaluate(abstaining)) if r.metric != "context_precision"} == {"skipped"}


# ----- the LLM backend
def test_the_judge_may_not_be_the_generator():
    with pytest.raises(ValueError, match="self-evaluation"):
        LLMBackend(lambda *a: None, "model-a", generator_model="model-a")
    assert LLMBackend(lambda *a: None, "model-a", generator_model="model-b").id == "llm:model-a"


@pytest.mark.parametrize("reply, expected", [("Yes.", True), ("no", False), ("yes, because", True), ("Maybe", None), ("", None)])
def test_yes_no_verdicts(reply, expected):
    async def complete(system, user, max_tokens):
        return reply

    assert run(LLMBackend(complete, "j").supported("claim", "context")) is expected


def test_claim_lists_are_cleaned_and_fall_back_to_sentences():
    async def listy(system, user, max_tokens):
        return "- first claim\n2) second claim\n\n"

    async def broken(system, user, max_tokens):
        raise RuntimeError("x")

    assert run(LLMBackend(listy, "j").claims("anything")) == ["first claim", "second claim"]
    assert run(LLMBackend(broken, "j").claims("One. Two.")) == ["One.", "Two."]


def test_every_judge_call_is_recorded_with_its_prompt():
    async def complete(system, user, max_tokens):
        return "yes"

    backend = LLMBackend(complete, "j")
    (res, *_) = run(RagasEvaluator(backend).evaluate(case(answer="Refunds take 60 days.", reference=None)))
    assert res.prompts and all({"kind", "prompt", "response", "error"} <= set(p) for p in res.prompts)
    assert "Refunds take 60 days." in res.prompts[0]["prompt"] or "Break the answer" in res.prompts[0]["prompt"]


# ----- common format, one run, same cases
def test_every_evaluator_runs_on_the_same_cases_in_one_format():
    report = run(run_evaluation(CASES, default_evaluators()))
    assert report.cases == [c.id for c in CASES] and set(report.judges) == {"ragas", "deepeval", "geval"}
    for name, metrics in (("ragas", 4), ("deepeval", 4), ("geval", 2)):
        mine = [r for r in report.results if r.evaluator == name]
        assert len(mine) == len(CASES) * metrics and {r.case_id for r in mine} == set(report.cases)
    assert all(isinstance(r, MetricResult) and r.judge == "lexical-v1" and r.elapsed_ms >= 0 for r in report.results)
    assert {r.metric for r in report.results} - {"source_citation"} <= set(CANONICAL)
    assert all(r.score is None or 0.0 <= r.score <= 1.0 for r in report.results)


def test_reports_are_reproducible_apart_from_timing():
    a, b = run(run_evaluation(CASES, default_evaluators())), run(run_evaluation(CASES, default_evaluators()))
    assert a.to_json() == b.to_json() and "elapsed_ms" not in a.to_json()
    assert "elapsed_ms" in json.loads(a.to_json(include_timing=True))["results"][0]


def test_duplicate_case_ids_are_refused():
    with pytest.raises(ValueError):
        run(run_evaluation([case(), case()], default_evaluators()))


def test_summary_counts_unjudged_and_skipped_separately():
    summary = run(run_evaluation(CASES, default_evaluators())).summary()
    cell = summary["geval"]["source_citation"]
    assert cell["mean"] is None and cell["n"] == 0 and cell["unjudged"] == len(CASES)
    assert summary["ragas"]["faithfulness"]["n"] == len(CASES) and summary["ragas"]["faithfulness"]["unjudged"] == 0


# ----- DeepEval-style thresholds and the CI gate
def test_deepeval_results_carry_thresholds_and_pass_flags():
    results = run(DeepEvalEvaluator(LexicalBackend()).evaluate(BY_ID["r03"]))  # off-topic answer
    faith = next(r for r in results if r.metric == "faithfulness")
    assert faith.threshold == 0.85 and faith.score == 0.0 and faith.passed is False
    assert all(r.passed is None for r in run(RagasEvaluator(LexicalBackend()).evaluate(BY_ID["r03"])))  # no thresholds there


def test_the_gate_lists_failures_and_can_be_tightened():
    report = run(run_evaluation(CASES, [DeepEvalEvaluator(LexicalBackend())]))
    failed = gate(report)
    assert failed and all(r.passed is False and r.evaluator == "deepeval" for r in failed)
    assert {"r02", "r03", "r06", "r09"} <= {r.case_id for r in failed if r.metric == "faithfulness"}  # the bad answers fail
    relaxed = run(run_evaluation(CASES, [DeepEvalEvaluator(LexicalBackend(), thresholds={m: 0.0 for m in ev.CANONICAL})]))
    assert gate(relaxed) == []


def test_a_gate_failure_can_be_seen_after_a_regression():
    worse = [EvalCase("x", "q", "Plan for one kilobyte per vector.", ("The abort threshold is three failed parts.",), "three failed parts")]
    assert any(r.metric == "faithfulness" for r in gate(run(run_evaluation(worse, [DeepEvalEvaluator(LexicalBackend())]))))


def test_bottom_cases_surface_the_worst_scores():
    report = run(run_evaluation(CASES, [RagasEvaluator(LexicalBackend())]))
    worst = bottom_cases(report, "ragas", "faithfulness", 0.2)
    assert [r.case_id for r in worst] == ["r02", "r03", "r06"] and all(r.score == 0.0 for r in worst)
    assert len(bottom_cases(report, "ragas", "faithfulness", 0.0001)) == 1
    assert bottom_cases(report, "ragas", "nonexistent") == []


# ----- the offline judge's number handling
def test_spelled_out_numbers_are_compared_like_digits():
    assert numbers_in("five failed parts and 60 days") == {"5", "60"}
    judge = NumberAwareJudge()
    ctx = "The abort threshold is three failed parts per bucket."
    assert judge.supported("The abort threshold is three failed parts per bucket", ctx)
    assert not judge.supported("The abort threshold is five failed parts per bucket", ctx)
    assert not judge.supported("The abort threshold is 5 failed parts per bucket", ctx)
    assert judge.supported("The abort threshold is 3 failed parts per bucket", ctx)


# ----- comparison with manual review
def test_spearman_by_hand():
    assert spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)  # 1 - 6 * 4 / (5 * 24)
    assert spearman([1, 2, 3, 4], [1, 1, 2, 2]) == pytest.approx(4 / math.sqrt(5 * 4))  # ties share average ranks
    assert spearman([1, 2, 3, 4], [1, 2, 2, 3]) == pytest.approx(4.5 / math.sqrt(5 * 4.5))  # asymmetric ties: ranks 1, 2.5, 2.5, 4
    assert spearman([1, 2, 3], [5, 5, 5]) is None and spearman([1], [1]) is None
    with pytest.raises(ValueError):
        spearman([1, 2], [1])


def _report(scores, status=None):
    rs = [MetricResult(cid, "e", "faithfulness", s, "unjudged" if s is None else "scored", "", None, "j", [], 0.0) for cid, s in scores.items()]
    return ComparisonReport({"e": "j"}, list(scores), rs)


def test_comparison_numbers_by_hand():
    human = {"a": {"faithfulness": 1.0}, "b": {"faithfulness": 0.0}, "c": {"faithfulness": 0.5}, "d": {"faithfulness": 1.0}}
    (row,) = compare_with_manual(_report({"a": 0.9, "b": 0.4, "c": 0.5, "d": None}), human)
    assert row["n"] == 3 and row["left_out"] == 1  # the unjudged case is excluded and counted
    assert row["mae"] == pytest.approx((0.1 + 0.4 + 0.0) / 3, abs=1e-4)  # reported to 4 decimals
    assert row["within_tolerance"] == pytest.approx(2 / 3, abs=1e-4)  # |0.9-1| and |0.5-0.5| are within 0.25; |0.4-0| is not
    assert row["pass_agreement"] == 1.0  # both sides call a pass, b fail, c pass: the judge and the human always land on the same side of 0.5
    assert row["spearman"] == pytest.approx(1.0) and row["calibrated"] is False  # perfect rank order, but only 3 labels


def test_calibration_needs_enough_labels_as_well_as_a_high_correlation():
    ids = {f"c{i}": i / 60 for i in range(60)}
    human = {k: {"faithfulness": v} for k, v in ids.items()}
    assert compare_with_manual(_report(ids), human)[0]["calibrated"] is True
    few = {k: v for k, v in list(ids.items())[:20]}
    assert compare_with_manual(_report(few), {k: human[k] for k in few})[0]["calibrated"] is False


def test_the_shipped_review_set_is_valid():
    assert len(CASES) == 11 and all(set(m) == set(CANONICAL) for m in MANUAL.values())
    assert all(0 <= v <= 1 for m in MANUAL.values() for v in m.values())


@pytest.mark.parametrize("payload, message", [
    ({"id": "a", "question": "q", "answer": "a", "contexts": [], "human": {"bogus": 1}}, "invalid human labels"),
    ({"id": "a", "question": "q", "answer": "a", "contexts": [], "human": {"faithfulness": 2}}, "invalid human labels"),
])
def test_bad_review_labels_are_rejected(tmp_path, payload, message):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [payload]}))
    with pytest.raises(ValueError, match=message):
        load_review_cases(path)


def test_duplicate_review_ids_are_rejected(tmp_path):
    item = {"id": "a", "question": "q", "answer": "a", "contexts": []}
    (tmp_path / "c.json").write_text(json.dumps({"cases": [item, item]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_review_cases(tmp_path / "c.json")


def test_automated_judges_track_manual_review_where_a_word_judge_can():
    rows = {(r["evaluator"], r["metric"]): r for r in compare_with_manual(run(run_evaluation(CASES, default_evaluators())), MANUAL)}
    assert rows[("ragas", "faithfulness")]["spearman"] >= 0.9 and rows[("ragas", "faithfulness")]["mae"] <= 0.1
    assert rows[("ragas", "context_recall")]["spearman"] >= 0.9
    assert all(r["calibrated"] is False for r in rows.values())  # 11 labels is not enough to trust anything
    assert rows[("geval", "source_citation")]["n"] == 0 and rows[("geval", "source_citation")]["spearman"] is None


# ----- plugging in the Stage 37 pipelines
def test_cases_can_be_built_from_a_stage_37_pipeline():
    dataset = load_dataset()

    async def pipeline(query):
        return RunOutput(["d3"], ["The abort threshold is three failed parts."], "The abort threshold is three failed parts. [1]", False)

    cases = run(cases_from_pipeline(pipeline, dataset))
    assert [c.id for c in cases] == [q.qid for q in dataset.qrels if q.answerable]  # unanswerable questions are left out
    assert cases[0].reference == "three failed parts" and cases[0].contexts == ("The abort threshold is three failed parts.",)
    report = run(run_evaluation(cases, default_evaluators()))
    assert len(report.results) == len(cases) * 10


def test_a_real_system_can_be_evaluated_end_to_end():
    from app.rag.evaluation import system_pipeline
    from app.rag.system import RagSystem, SystemConfig

    dataset = load_dataset()

    async def go():
        system = RagSystem(config=SystemConfig(top_k=3, retrieval_pool=10))
        await system.ingest(dict(dataset.corpus))
        cases = await cases_from_pipeline(system_pipeline(system), dataset)
        return await run_evaluation(cases, default_evaluators())

    report = run(go())
    assert report.results and all(r.error is None for r in report.results)


# ----- command line
def test_cli_reports_saves_and_gates(tmp_path, capsys):
    out = tmp_path / "report.json"
    assert ev.main(["--save", str(out)]) == 0
    text = capsys.readouterr().out
    assert "against manual review" in text and "gate:" in text and out.exists()
    assert json.loads(out.read_text())["judges"] == {"deepeval": "lexical-v1", "geval": "lexical-v1", "ragas": "lexical-v1"}
    assert ev.main(["--gate"]) == 1  # the shipped cases include bad answers, so the thresholds must fail
