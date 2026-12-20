"""Stage 38 tests: the end-to-end system. Offline: scripted models, TF-IDF embeddings, numpy cross-encoder."""

import asyncio

import pytest

from app.rag.chunking_strategies import chunk_parent_child
from app.rag.rag_pipeline import ABSTAIN, RAG
from app.rag.system import (
    FIXTURE_CASES, FIXTURE_DOCS, FIXTURE_META, OFF_TOPIC, THRESHOLDS, BlendedReranker, RagSystem, SystemCase,
    SystemConfig, check_thresholds, pick_strategy, ranked_extractive_generator, run_demo,
)

SMALL = {
    "refund": "Enterprise customers receive a 60-day refund window. Refunds are processed within 5-7 business days.",
    "earnings": "Total revenue for Q3 2025 was $47.2 million, up 23% year-over-year.",
    "security": "All customer data is encrypted at rest using AES-256 and in transit using TLS 1.3.",
}


def run(coro):
    return asyncio.run(coro)


def build(docs=SMALL, metadata=None, **kwargs):
    system = RagSystem(**{k: v for k, v in kwargs.items() if k != "config"}, config=kwargs.get("config"))
    run(system.ingest(docs, metadata))
    return system


def scripted(reply):
    async def complete(system, user, max_tokens=200):
        if isinstance(reply, Exception):
            raise reply
        return reply

    return complete


class FakeReranker:
    def __init__(self, favour=None, error=None, delay=0.0, short=False):
        self.favour, self.error, self.delay, self.short, self.calls = favour, error, delay, short, 0

    async def score(self, query, docs):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        if self.short:
            return [0.0]
        return [1.0 if self.favour and self.favour in d else 0.0 for d in docs]


class CountingGenerator:
    def __init__(self, reply=None, error=None, delay=0.0):
        self.reply, self.error, self.delay, self.calls = reply, error, delay, 0

    async def __call__(self, question, ctx, prompt):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.reply


# ----- configuration and strategy selection
def test_config_is_validated():
    for bad in ({"top_k": 0}, {"retrieval_pool": 1, "top_k": 3}, {"rerank_timeout": 0}, {"context_tokens": 0}):
        with pytest.raises(ValueError):
            SystemConfig(**bad)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("how is auth handled and how do policies get evaluated", "decompose"),
        ("what does check_permission do", "hyde"),
        ("what is the api rate limit", "hyde"),
        ("how do we stop a worker", "multi_query"),
    ],
)
def test_strategy_heuristics(question, expected):
    assert pick_strategy(question) == expected
    assert pick_strategy(question, has_model=False) == "none"


# ----- the happy path: answer, attribution, trace
def test_answers_from_retrieved_evidence_with_attributed_sources():
    res = run(build().ask("how long is the enterprise refund window"))
    assert not res.abstained and "60-day" in res.answer
    assert [s["source"] for s in res.sources] == ["refund"] and res.sources[0]["n"] == 1
    assert res.sources[0]["anchor"] == "refund:0" and "refund window" in res.sources[0]["snippet"]
    assert res.faithfulness == 1.0 and res.warnings == []
    assert set(res.trace.latency_ms) >= {"rewrite", "retrieve", "rerank", "context", "generate"}
    assert res.trace.candidates and res.trace.retrieved and "refund" in res.prompt


def test_each_citation_points_at_the_chunk_it_quotes():
    system = build(FIXTURE_DOCS, FIXTURE_META)
    res = run(system.ask("where is the central permission gate"))
    for source in res.sources:
        quoted = res.context[source["n"] - 1]
        assert quoted["anchor"] == source["anchor"]
        assert quoted["snippet"][:30] in system.rag.docs[source["source"]]


def test_invalid_or_missing_citations_are_reported_not_trusted():
    bad = run(build(generator=CountingGenerator("Refunds take 60 days [9].")).ask("refund window"))
    assert bad.sources == [] and {"no_valid_citation", "invalid_citation_numbers"} <= set(bad.warnings)
    none = run(build(generator=CountingGenerator("Refunds take 60 days.")).ask("refund window"))
    assert none.sources == [] and "no_valid_citation" in none.warnings


def test_an_invented_number_is_flagged_as_ungrounded():
    res = run(build(generator=CountingGenerator("The refund window is 90 days [1].")).ask("refund window"))
    assert res.faithfulness == 0.0 and res.ungrounded and "ungrounded_sentences" in res.warnings


# ----- abstention
def test_irrelevant_questions_abstain_without_calling_the_model():
    gen = CountingGenerator("should not run")
    system = build(generator=gen)
    res = run(system.ask("what is the capital of France"))
    assert res.abstained and res.abstain_reason == "no_candidates" and res.answer == ABSTAIN
    assert gen.calls == 0 and res.sources == [] and res.faithfulness is None


def test_empty_index_abstains():
    res = run(RagSystem().ask("anything at all"))
    assert res.abstained and res.abstain_reason == "no_index"


def test_model_abstention_is_reported():
    res = run(build(generator=CountingGenerator(ABSTAIN)).ask("refund window"))
    assert res.abstained and res.abstain_reason == "model_abstained" and res.sources == []


# ----- metadata filtering
def test_filter_applies_before_ranking():
    system = build(FIXTURE_DOCS, FIXTURE_META)
    res = run(system.ask("permission authorization policy abort upload", where={"category": "auth"}))
    assert {r["source"] for r in res.trace.candidates} <= {"d4", "d5", "d11"}
    assert run(system.ask("refund", where={"category": "legal"})).abstain_reason == "no_candidates"


def test_filters_follow_updates_and_removals():
    system = build(FIXTURE_DOCS, FIXTURE_META)
    first = run(system.ask("authorization policy", where={"category": "auth"}))
    assert any(r["source"] == "d4" for r in first.trace.candidates)
    run(system.remove("d4"))
    after = run(system.ask("authorization policy", where={"category": "auth"}))
    assert all(r["source"] != "d4" for r in after.trace.candidates) and "d4" not in system.metadata
    run(system.update("d4", "Authorization uses check_permission policy evaluation.", {"category": "auth"}))
    assert any(r["source"] == "d4" for r in run(system.ask("authorization policy", where={"category": "auth"})).trace.candidates)


# ----- reranking and its fallbacks
def test_reranker_reorders_candidates():
    system = build(FIXTURE_DOCS, FIXTURE_META, reranker=FakeReranker(favour="does not describe"))
    res = run(system.ask("where is the central permission gate"))
    assert res.trace.reranked and res.trace.retrieved[0]["source"] == "d11" and res.trace.top_rerank_score == 1.0


def test_reranker_error_timeout_and_bad_output_fall_back_to_fused_order():
    plain = run(build(FIXTURE_DOCS, FIXTURE_META).ask("where is the central permission gate"))
    for reranker, why in [(FakeReranker(error=RuntimeError("down")), "RuntimeError"), (FakeReranker(delay=1.0), "timeout"), (FakeReranker(short=True), "wrong number")]:
        system = build(FIXTURE_DOCS, FIXTURE_META, reranker=reranker, config=SystemConfig(rerank_timeout=0.05))
        res = run(system.ask("where is the central permission gate"))
        assert "rerank" in res.trace.fallbacks and why in res.trace.errors["rerank"]
        assert not res.abstained and [r["anchor"] for r in res.trace.retrieved] == [r["anchor"] for r in plain.trace.retrieved]


def test_rerank_limit_caps_what_the_reranker_sees():
    seen = []

    class Spy:
        async def score(self, query, docs):
            seen.append(len(docs))
            return [0.0] * len(docs)

    run(build(FIXTURE_DOCS, FIXTURE_META, reranker=Spy(), config=SystemConfig(rerank_limit=2, top_k=3, retrieval_pool=10)).ask("upload abort threshold worker"))
    assert seen == [2]


def test_low_rerank_confidence_abstains():
    system = build(reranker=FakeReranker(), config=SystemConfig(min_rerank_score=0.5))
    res = run(system.ask("refund window"))
    assert res.abstained and res.abstain_reason == "low_rerank_confidence"


# ----- query rewriting and its fallbacks
def test_multi_query_rewrite_recovers_a_vocabulary_gap():
    question = "how much money did the company make"
    assert run(build().ask(question)).abstained
    # A scripted model plays the generator: the offline extractive one only matches the user's own words.
    system = build(complete=scripted("total revenue Q3 2025"), generator=CountingGenerator("Revenue was $47.2 million [1]."), config=SystemConfig(rewriter="multi_query"))
    res = run(system.ask(question))
    assert not res.abstained and res.trace.strategy == "multi_query" and res.sources[0]["source"] == "earnings"
    assert res.trace.queries[0] == question and len(res.trace.queries) > 1


def test_hyde_embeds_the_fake_answer_but_keeps_bm25_on_the_question():
    system = build(complete=scripted("Total revenue for Q3 was 47 million."), config=SystemConfig(rewriter="hyde"))
    calls = []
    original = system._search

    async def spy(stack, bm25_text, dense_text):
        calls.append((bm25_text, dense_text))
        return await original(stack, bm25_text, dense_text)

    system._search = spy
    run(system.ask("how much money did the company make"))
    assert ("how much money did the company make", "how much money did the company make") in calls
    assert ("how much money did the company make", "Total revenue for Q3 was 47 million.") in calls


def test_rewriter_failures_fall_back_to_the_original_question():
    for complete in (scripted(RuntimeError("llm down")), None):
        system = build(complete=complete, config=SystemConfig(rewriter="multi_query"))
        res = run(system.ask("how long is the enterprise refund window"))
        assert "rewrite" in res.trace.fallbacks and res.trace.queries == ["how long is the enterprise refund window"]
        assert not res.abstained and "60-day" in res.answer


def test_slow_rewriter_times_out():
    async def slow(system, user, max_tokens=200):
        await asyncio.sleep(1.0)
        return "x"

    system = build(complete=slow, config=SystemConfig(rewriter="multi_query", rewrite_timeout=0.05))
    res = run(system.ask("how long is the enterprise refund window"))
    assert "timeout" in res.trace.errors["rewrite"] and not res.abstained


def test_auto_strategy_uses_the_heuristic():
    system = build(complete=scripted("refund window"), config=SystemConfig(rewriter="auto"))
    assert run(system.ask("refund window and encryption")).trace.strategy == "decompose"
    assert run(build(config=SystemConfig(rewriter="auto")).ask("refund window")).trace.strategy == "none"


# ----- generation fallbacks, budgets
def test_generator_failure_and_timeout_fall_back_to_extractive():
    for gen in (CountingGenerator(error=RuntimeError("boom")), CountingGenerator(delay=1.0)):
        res = run(build(generator=gen, config=SystemConfig(generate_timeout=0.05)).ask("refund window"))
        assert "generate" in res.trace.fallbacks and not res.abstained and "60-day" in res.answer and res.sources


def test_generation_failure_everywhere_abstains(monkeypatch):
    async def broken(question, ctx, prompt):
        raise RuntimeError("no")

    monkeypatch.setattr("app.rag.system.extractive_generator", broken)
    res = run(build(generator=CountingGenerator(error=RuntimeError("boom"))).ask("refund window"))
    assert res.abstained and res.abstain_reason == "generation_failed"


def test_token_budget_limits_the_context():
    wide = run(build(FIXTURE_DOCS, config=SystemConfig(top_k=5, retrieval_pool=10)).ask("upload abort threshold parts"))
    tight = run(build(FIXTURE_DOCS, config=SystemConfig(top_k=5, retrieval_pool=10, context_tokens=25)).ask("upload abort threshold parts"))
    assert len(tight.context) < len(wide.context) and tight.context_tokens <= 25


def test_top_k_limits_the_retrieved_chunks():
    res = run(build(FIXTURE_DOCS, config=SystemConfig(top_k=2, retrieval_pool=10)).ask("upload abort threshold parts"))
    assert len(res.trace.retrieved) == 2 and len(res.trace.candidates) > 2


def test_parent_child_chunks_give_one_context_block_per_parent():
    text = "Refunds take five days. Refunds need a ticket. Refunds go to the original card."
    rag = RAG(chunker=lambda t, s: chunk_parent_child(t, s, 200, 30), generator=ranked_extractive_generator)
    system = RagSystem(rag=rag)
    run(system.ingest({"p": text}))
    res = run(system.ask("refunds"))
    assert len(res.trace.candidates) == 1 and len(res.context) == 1 and "original card" in res.prompt


# ----- evaluation and the demo
def test_evaluate_reports_metrics_and_inspectable_failures():
    system = build(FIXTURE_DOCS, FIXTURE_META, config=SystemConfig(top_k=3, retrieval_pool=10))
    metrics = run(system.evaluate(FIXTURE_CASES, OFF_TOPIC))
    assert metrics["recall@k"] == 1.0 and metrics["abstention_rate"] == 1.0 and metrics["false_abstention"] == 0.0
    assert 0.0 <= metrics["mrr"] <= 1.0 and all("question" in f and "retrieved" in f for f in metrics["failures"])


def test_a_wrong_gold_label_shows_up_as_a_failure():
    cases = [SystemCase("x", "where is the central permission gate", {"d6"}, "never appears")]
    metrics = run(build(FIXTURE_DOCS, config=SystemConfig(top_k=3, retrieval_pool=10)).evaluate(cases))
    assert metrics["recall@k"] == 0.0 and metrics["answer_correct"] == 0.0 and metrics["failures"][0]["qid"] == "x"


def test_threshold_check_treats_false_abstention_as_a_ceiling():
    assert check_thresholds({"mrr": 0.9, "false_abstention": 0.0}, {"mrr": 0.6, "false_abstention": 0.0}) == []
    got = check_thresholds({"mrr": 0.5, "false_abstention": 0.25}, {"mrr": 0.6, "false_abstention": 0.0})
    assert len(got) == 2


def test_reranker_improves_ranking_on_the_fixture():
    from app.rag.system import build_demo_system

    async def both():
        base = await (await build_demo_system(False)).evaluate(FIXTURE_CASES, OFF_TOPIC)
        full = await (await build_demo_system(True)).evaluate(FIXTURE_CASES, OFF_TOPIC)
        return base, full

    base, full = run(both())
    assert full["precision@1"] > base["precision@1"] and full["mrr"] > base["mrr"]
    assert check_thresholds(full, THRESHOLDS) == []


def test_demo_exits_zero():
    assert run(run_demo()) == 0
