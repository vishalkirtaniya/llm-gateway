"""Stage 37 tests: retrieval metrics against hand-calculated values, then the harness around them."""

import asyncio
import json
import math
import shutil
from pathlib import Path

import pytest

from app.rag import evaluation as ev
from app.rag.evaluation import (
    EvalReport, LLMJudge, MockJudge, QueryResult, Qrel, RunOutput, dedupe, diagnose, evaluate_pipeline, extract_claims,
    find_regressions, format_comparison, hit_rate_at_k, load_dataset, load_report, mean_reciprocal_rank, ndcg_at_k,
    newly_failing, precision_at_k, recall_at_k, reciprocal_rank, report_filename, save_reports,
)

DATASET = load_dataset()
BY_QUERY = {q.query: q for q in DATASET.qrels}


def run(coro):
    return asyncio.run(coro)


# ----- retrieval metrics, hand calculated
#   retrieved = [a, x, b, y]   gold = {a, b}
RET, GOLD = ["a", "x", "b", "y"], {"a", "b"}


def test_precision_at_k_by_hand():
    assert precision_at_k(RET, GOLD, 1) == 1.0  # a
    assert precision_at_k(RET, GOLD, 2) == 0.5  # a, x -> 1/2
    assert precision_at_k(RET, GOLD, 3) == pytest.approx(2 / 3)  # a, x, b
    assert precision_at_k(RET, GOLD, 4) == 0.5
    assert precision_at_k(["a"], GOLD, 3) == pytest.approx(1 / 3)  # a short list still divides by k


def test_recall_and_hit_rate_by_hand():
    assert recall_at_k(RET, GOLD, 1) == 0.5  # found a of {a, b}
    assert recall_at_k(RET, GOLD, 3) == 1.0
    assert recall_at_k(["x", "y"], GOLD, 5) == 0.0
    assert hit_rate_at_k(RET, GOLD, 1) == 1.0
    assert hit_rate_at_k(["x", "a"], GOLD, 1) == 0.0
    assert recall_at_k(RET, GOLD, 1) != hit_rate_at_k(RET, GOLD, 1)  # they differ when gold has several documents


def test_mrr_by_hand():
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0
    ranks = [["a"], ["x", "a"], ["x", "y", "z", "a"]]  # gold at positions 1, 2, 4
    assert mean_reciprocal_rank(ranks, [{"a"}] * 3) == pytest.approx((1 + 1 / 2 + 1 / 4) / 3)  # 0.58333
    with pytest.raises(ValueError):
        mean_reciprocal_rank(ranks, [{"a"}])


def test_ndcg_by_hand():
    gains = {"a": 3, "b": 2, "c": 1}
    # retrieved [b, a, x]: DCG = (2^2-1)/log2(2) + (2^3-1)/log2(3);  ideal [a, b, c]: 7/log2(2) + 3/log2(3) + 1/log2(4)
    expected = (3 + 7 / math.log2(3)) / (7 + 3 / math.log2(3) + 1 / 2)
    assert ndcg_at_k(["b", "a", "x"], gains, 3) == pytest.approx(expected)
    assert ndcg_at_k(["b", "a", "x"], gains, 3) == pytest.approx(0.7896, abs=1e-4)
    assert ndcg_at_k(["a", "b", "c"], gains, 3) == pytest.approx(1.0)  # ideal order
    assert ndcg_at_k(["x", "a"], gains, 1) == 0.0  # the cutoff hides a
    assert ndcg_at_k(["x", "y"], gains, 5) == 0.0
    assert ndcg_at_k(["a"], {"a": 1}, 10) == 1.0  # binary gains


def test_metrics_refuse_nonsense():
    for fn in (precision_at_k, recall_at_k, hit_rate_at_k, ndcg_at_k):
        with pytest.raises(ValueError):
            fn(RET, GOLD if fn is not ndcg_at_k else {"a": 1}, 0)
    with pytest.raises(ValueError):
        recall_at_k(RET, set(), 3)
    with pytest.raises(ValueError):
        reciprocal_rank(RET, set())


def test_chunks_of_one_document_count_once():
    assert dedupe(["d1", "d1", "d2", "d1", "d3"]) == ["d1", "d2", "d3"]


# ----- the fixed dataset
def test_shipped_dataset_is_consistent():
    assert len(DATASET.corpus) == 12 and len(DATASET.qrels) == 9
    assert {q.slice for q in DATASET.qrels} == {"paraphrased", "literal", "multi-topic", "unanswerable"}
    assert [q.qid for q in DATASET.qrels if not q.answerable] == ["u1", "u2"]
    assert DATASET.digest() == load_dataset().digest()  # stable


def _write(tmp_path, qrels, corpus=None):
    (tmp_path / "corpus.json").write_text(json.dumps(corpus or {"d1": {"title": "T", "body": "B"}}))
    (tmp_path / "qrels.json").write_text(json.dumps(qrels))
    return tmp_path


def _q(**kw):
    return {"qid": "q1", "query": "q", "gold_doc_ids": ["d1"], **kw}


@pytest.mark.parametrize(
    "qrels, message",
    [
        ([_q(gold_doc_ids=["nope"])], "not in the corpus"),
        ([_q(), _q()], "duplicate"),
        ([_q(gold_doc_ids=[])], "needs gold"),
        ([_q(answerable=False)], "must have no gold"),
        ([_q(graded_relevance={"zzz": 1})], "not in the corpus"),
    ],
)
def test_bad_datasets_are_rejected(tmp_path, qrels, message):
    with pytest.raises(ValueError, match=message):
        load_dataset(_write(tmp_path, qrels))


def test_digest_changes_when_the_labels_change(tmp_path):
    a = load_dataset(_write(tmp_path, [_q()])).digest()
    b = load_dataset(_write(tmp_path, [_q(gold_answer_substring="x")])).digest()
    assert a != b


# ----- the harness, with scripted pipelines
def oracle(query):
    q = BY_QUERY[query]
    if not q.answerable:
        return RunOutput(["d8", "d5"], ["unrelated"], "I don't have enough information to answer that.", True)
    text = f"{q.gold_answer_substring} is the answer. [1]"
    ideal = sorted(q.gains(), key=lambda d: -q.gains()[d])  # a perfect ranking includes the partially relevant documents
    return RunOutput(ideal, [DATASET.corpus[d] for d in q.gold_doc_ids] + [text], text)


def pipeline(fn):
    async def go(query):
        return fn(query)

    return go


def test_a_perfect_pipeline_scores_perfectly():
    report = run(evaluate_pipeline(pipeline(oracle), DATASET, "oracle"))
    a = report.aggregates
    assert a["recall@5"] == a["precision@1"] == a["hit@1"] == a["mrr"] == 1.0 and a["ndcg@10"] == pytest.approx(1.0)
    assert a["answer_correct"] == 1.0 and a["abstention_accuracy"] == 1.0 and a["false_abstention_rate"] == 0.0
    assert report.failures() == [] and report.dataset == DATASET.digest()


def test_a_pipeline_that_retrieves_the_wrong_documents_fails_every_query():
    bad = pipeline(lambda q: RunOutput(["d8", "d5"], ["x"], "Plan for one kilobyte per vector. [1]"))
    report = run(evaluate_pipeline(bad, DATASET, "bad"))
    assert report.aggregates["recall@5"] == 0.0 and report.aggregates["mrr"] == 0.0
    assert all("gold_not_retrieved" in q.failures for q in report.queries if q.answerable)
    assert [q.qid for q in report.queries if "should_have_abstained" in q.failures] == ["u1", "u2"]
    assert report.aggregates["abstention_accuracy"] == 0.0


def test_gold_at_rank_two_is_reported_as_not_first():
    def second(query):
        out = oracle(query)
        return RunOutput(["d8"] + out.retrieved, out.context, out.answer, out.abstained) if BY_QUERY[query].answerable else out

    report = run(evaluate_pipeline(pipeline(second), DATASET, "second"))
    q2 = next(q for q in report.queries if q.qid == "q2")
    assert q2.metrics["mrr"] == 0.5 and q2.metrics["precision@1"] == 0.0 and "gold_not_first" in q2.failures
    assert q2.metrics["recall@3"] == 1.0  # still retrieved


def test_duplicate_chunks_do_not_inflate_precision_or_dcg():
    def chunky(query):
        out = oracle(query)
        return RunOutput([d for d in out.retrieved for _ in range(3)], out.context, out.answer, out.abstained)

    assert run(evaluate_pipeline(pipeline(chunky), DATASET)).aggregates["precision@1"] == 1.0
    q1 = next(q for q in run(evaluate_pipeline(pipeline(chunky), DATASET)).queries if q.qid == "q1")
    assert q1.retrieved == ["d3", "d1", "d2"] and q1.metrics["precision@3"] == pytest.approx(2 / 3)


def test_abstaining_on_an_answerable_question_is_a_failure_with_no_answer_scores():
    refuse = pipeline(lambda q: RunOutput(["d3"], [], "I don't have enough information to answer that.", True))
    report = run(evaluate_pipeline(refuse, DATASET, "refuse"))
    q1 = next(q for q in report.queries if q.qid == "q1")
    assert "false_abstention" in q1.failures and "faithfulness" not in q1.metrics
    assert report.aggregates["false_abstention_rate"] == 1.0 and report.aggregates["faithfulness"] is None
    assert report.aggregates["abstention_accuracy"] == 1.0


def test_slices_are_reported_separately():
    def only_literal(query):
        q = BY_QUERY[query]
        return oracle(query) if q.slice == "literal" or not q.answerable else RunOutput(["d8"], ["x"], "Plan for one kilobyte. [1]")

    report = run(evaluate_pipeline(pipeline(only_literal), DATASET))
    assert report.slices["literal"]["mrr"] == 1.0 and report.slices["paraphrased"]["mrr"] == 0.0
    assert report.aggregates["mrr"] == pytest.approx(2 / 7)  # 2 of 7 answerable queries are literal


# ----- answer metrics and judges
def test_claims_drop_citation_markers():
    assert extract_claims("Refunds take 60 days [1]. Cards are refunded [2].") == ["Refunds take 60 days.", "Cards are refunded."]
    assert extract_claims("") == []


def test_mock_judge_catches_wrong_numbers_and_invented_content():
    judge, ctx = MockJudge(), "Enterprise customers receive a 60-day refund window."
    assert judge.supported("Enterprise customers receive a 60-day refund window", ctx)
    assert not judge.supported("Enterprise customers receive a 90-day refund window", ctx)
    assert not judge.supported("Support offers free onboarding webinars", ctx)
    assert MockJudge(require_numbers=False).supported("Enterprise customers receive a 90-day refund window", ctx)
    assert judge.relevant("how long is the refund window", ctx) and not judge.relevant("what is the capital of France", ctx)


def test_faithfulness_drops_for_an_ungrounded_answer():
    def lying(query):
        out = oracle(query)
        return RunOutput(out.retrieved, out.context[:1], "The system uses quantum entanglement for caching. [1]", False) if out.retrieved else out

    report = run(evaluate_pipeline(pipeline(lying), DATASET))
    assert report.aggregates["faithfulness"] == 0.0
    assert all("unfaithful" in q.failures for q in report.queries if q.answerable)


@pytest.mark.parametrize("reply, expected", [("Yes.", True), ("no", False), ("yes, because", True), ("Maybe?", None), ("", None)])
def test_llm_judge_parses_verdicts(reply, expected):
    async def complete(system, user, max_tokens):
        return reply

    assert run(LLMJudge(complete).supported("claim", "context")) is expected


def test_judge_failures_are_unjudged_not_zero():
    class Flaky:
        async def supported(self, claim, context):
            raise RuntimeError("judge down")

        def relevant(self, question, text):
            return True

    report = run(evaluate_pipeline(pipeline(oracle), DATASET, "flaky", judge=Flaky()))
    assert report.aggregates["faithfulness"] is None  # not 0.0
    assert report.unjudged > 0 and report.aggregates["answer_relevance"] == 1.0
    assert not any("unfaithful" in q.failures for q in report.queries)


# ----- reports: reproducible, comparable, regression-aware
def test_results_are_reproducible_and_survive_a_round_trip(tmp_path):
    first = run(evaluate_pipeline(pipeline(oracle), DATASET, "oracle"))
    second = run(evaluate_pipeline(pipeline(oracle), DATASET, "oracle"))
    assert first.to_json() == second.to_json()
    (path,) = save_reports([first], tmp_path)
    assert load_report(path).to_json() == first.to_json()


def _fake(config="x", dataset="D", **agg):
    base = {"recall@5": 1.0, "mrr": 1.0, "false_abstention_rate": 0.0, "faithfulness": None}
    return EvalReport(config, dataset, [1], [QueryResult("q1", "q", "s", True, [], "", False, {}, 0, [])], {**base, **agg}, {}, 0)


def test_regressions_are_found_in_both_directions():
    base = _fake()
    assert find_regressions(base, _fake(mrr=0.9), tolerance=0.02) == [{"metric": "mrr", "baseline": 1.0, "current": 0.9, "delta": -0.1}]
    assert find_regressions(base, _fake(mrr=0.99)) == []  # inside the tolerance
    assert [r["metric"] for r in find_regressions(base, _fake(false_abstention_rate=0.2))] == ["false_abstention_rate"]
    assert find_regressions(_fake(mrr=0.5), _fake(mrr=0.9)) == []  # improvements are not regressions
    assert find_regressions(base, _fake(faithfulness=0.1)) == []  # no baseline value, nothing to compare


def test_reports_from_different_datasets_are_not_comparable():
    with pytest.raises(ValueError, match="datasets differ"):
        find_regressions(_fake(dataset="A"), _fake(dataset="B"))


def test_newly_failing_queries_are_listed():
    def report(failures):
        qs = [QueryResult(q, "q", "s", True, [], "", False, {}, 0, failures.get(q, [])) for q in ("q1", "q2", "q3")]
        return EvalReport("c", "D", [1], qs, {}, {}, 0)

    assert newly_failing(report({"q3": ["x"]}), report({"q2": ["gold_not_first"], "q3": ["x"]})) == ["q2"]


@pytest.mark.parametrize(
    "agg, expected",
    [
        ({"recall@5": 0.5}, "recall@5"),
        ({"recall@5": 0.95, "mrr": 0.4}, "MRR"),
        ({"recall@5": 1.0, "mrr": 0.9, "faithfulness": 0.5}, "faithfulness"),
        ({"recall@5": 1.0, "mrr": 0.9, "faithfulness": 0.95, "answer_relevance": 0.4}, "answer relevance"),
        ({"recall@5": 1.0, "mrr": 0.9, "faithfulness": 0.95, "answer_relevance": 0.95}, "no weak spot"),
    ],
)
def test_diagnosis_follows_the_symptom_table(agg, expected):
    assert expected in " ".join(diagnose(agg))


def test_comparison_table_lists_every_config_and_marks_missing_values():
    table = format_comparison([_fake("alpha", mrr=0.5), _fake("beta-long-name")], ["mrr", "faithfulness"])
    assert "alpha" in table and "beta-long-name" in table and "0.500" in table and "n/a" in table


# ----- the real configurations on the fixed dataset
@pytest.fixture(scope="module")
def reports():
    return {r.config: r for r in run(ev.run_all(DATASET))[1]}


def test_changing_the_configuration_changes_the_comparable_report(reports):
    assert {"dense-tfidf", "hybrid", "hybrid+rerank", "hybrid+chunk=12w"} <= set(reports)
    assert len({r.dataset for r in reports.values()}) == 1
    assert reports["hybrid+rerank"].aggregates["mrr"] > reports["hybrid"].aggregates["mrr"]
    assert reports["hybrid+rerank"].aggregates["precision@1"] > reports["hybrid"].aggregates["precision@1"]
    assert reports["hybrid"].aggregates["mrr"] > reports["dense-hash"].aggregates["mrr"]
    assert reports["hybrid+chunk=12w"].aggregates["precision@1"] < reports["hybrid"].aggregates["precision@1"]


def test_failures_can_be_inspected_per_query(reports):
    worst = reports["dense-hash"]
    failed = worst.failures()
    assert failed and all(q.failures and q.retrieved is not None and q.query for q in failed)
    assert any(q.slice in {"paraphrased", "literal", "multi-topic"} for q in failed)


def test_every_configuration_abstains_on_unanswerable_questions(reports):
    assert all(r.aggregates["abstention_accuracy"] == 1.0 for r in reports.values())


def test_rerank_training_questions_do_not_leak_into_the_evaluation():
    from app.rag.system import TRAIN

    assert {t.query for t in TRAIN}.isdisjoint(BY_QUERY)


def test_current_results_match_the_saved_baseline(reports):
    baseline_dir = ev.DATA_DIR / "baseline"
    for name, report in reports.items():
        assert find_regressions(load_report(baseline_dir / report_filename(name)), report) == [], name


def test_cli_gates_on_the_baseline(tmp_path, capsys):
    assert ev.main(["--baseline", str(ev.DATA_DIR / "baseline")]) == 0
    tampered = tmp_path / "baseline"
    shutil.copytree(ev.DATA_DIR / "baseline", tampered)
    path = tampered / report_filename("hybrid+rerank")
    data = json.loads(path.read_text())
    data["aggregates"]["mrr"] = 1.0
    data["aggregates"]["recall@5"] = 1.0
    data["aggregates"]["precision@1"] = 1.0
    data["aggregates"]["ndcg@10"] = 1.0
    data["aggregates"]["answer_correct"] = 1.0
    path.write_text(json.dumps(data))
    assert ev.main(["--baseline", str(tampered)]) == 1
    assert "REGRESSION hybrid+rerank" in capsys.readouterr().out
