"""Stage 36 tests. Offline and deterministic: the mock LLM and the hash embedder need no model or network."""

import asyncio  # the code under test is async; each test drives it with asyncio.run

import pytest  # fixtures, parametrize and pytest.raises

from app.config import settings  # the call/timeout limits come from settings
from app.rag.hybrid_fusion import Doc, HybridIndex  # the index the rewriters search
from app.rag.query_rewriting import (  # everything Stage 36 adds
    CASES,
    CORPUS,
    REWRITERS,
    AllRewriter,
    CallBudget,
    DecomposeRewriter,
    HyDERewriter,
    IdentityRewriter,
    MockLLM,
    MultiQueryRewriter,
    evaluate_rewriters,
    make_rewriter,
    recall_at_k,
    reciprocal_rank,
    retrieve_with_rewriter,
)

LLM = MockLLM()  # one shared deterministic model
CASE = {name: (q, rel) for q, rel, name in CASES}  # strategy name -> (question, relevant ids) from the lesson


def run(coro):
    return asyncio.run(coro)  # short alias used by every test


def fresh_index(docs=CORPUS):
    return run(HybridIndex(docs).build())  # a built index over the given documents


def search(query, rewriter, docs=CORPUS, **kwargs):
    return run(retrieve_with_rewriter(fresh_index(docs), query, rewriter, **kwargs))  # one rewritten retrieval


def rank(got, doc_id):
    return got.doc_ids.index(doc_id) + 1 if doc_id in got.doc_ids else 99  # 1-based rank, 99 = not retrieved


def scripted(reply):
    """An LLM that always returns `reply`, and counts how often it was called."""
    calls = []  # one entry per call

    async def complete(system, user, max_tokens):
        calls.append(user)  # record the call
        return reply  # canned answer

    complete.calls = calls  # let the test read the count
    return complete


async def broken(system, user, max_tokens):
    raise RuntimeError("model down")  # an LLM that always fails


# ---- the three strategies do what the lesson says ----


def test_multi_query_retrieves_a_document_the_original_ranks_lower():
    q, rel = CASE["multi_query"]  # the vague-phrasing question
    base = search(q, IdentityRewriter(), k_each=8, k_out=8)  # no rewriting
    better = search(q, MultiQueryRewriter(LLM), k_each=8, k_out=8)  # with paraphrases
    assert rank(better, "d1") < rank(base, "d1")  # the gold document moved up
    assert better.doc_ids[0] == "d1"  # and it is first


def test_hyde_improves_the_vocabulary_gap_question():
    q, rel = CASE["hyde"]  # "merge two retrievers" vs "rank fusion"
    base = search(q, IdentityRewriter(), k_each=8, k_out=8)  # no rewriting
    got = search(q, HyDERewriter(LLM), k_each=8, k_out=8)  # with the hypothetical passage
    assert rank(got, "d6") < rank(base, "d6")  # the fusion document moved up
    assert "hyde" in {label for h in got.hits for label in h.found_by}  # the hyde search contributed


def test_hyde_searches_the_original_text_for_bm25_and_the_fake_answer_for_dense():
    got = search("how does the search service merge two retrievers", HyDERewriter(LLM))
    assert got.rewrite.queries == ("how does the search service merge two retrievers",)  # no extra text queries
    assert got.rewrite.hypothetical and "reciprocal rank fusion" in got.rewrite.hypothetical  # the fake answer


def test_decomposition_searches_each_sub_question_and_surfaces_the_second_topic():
    docs = [Doc(f"a{i}", f"Cache policy {i}", "cache eviction policy for the session store controls expiry and cache size limits") for i in range(6)]  # topic A
    docs.append(Doc("b", "Invoice export", "Finance can export an invoice as a csv file from the billing page."))  # topic B
    q = "how does cache eviction policy expiry and cache size limits work and how do I export an invoice"  # two topics
    complete = scripted("how does cache eviction policy work\nhow do I export an invoice")  # a good decomposition
    base = search(q, IdentityRewriter(), docs, k_each=8, k_out=8)  # no rewriting
    got = search(q, DecomposeRewriter(complete), docs, k_each=8, k_out=8)  # with sub-questions
    assert got.rewrite.queries[1:] == ("how does cache eviction policy work", "how do I export an invoice")  # both kept
    b = next(h for h in got.hits if h.doc.doc_id == "b")  # the topic-B document
    assert "how do I export an invoice" in b.found_by  # the sub-question found it
    assert rank(got, "b") <= rank(base, "b")  # never worse than the original


def test_atomic_question_is_not_split():
    complete = scripted("how do uploads work")  # the model returns the question unchanged
    got = search("how do uploads work", DecomposeRewriter(complete))
    assert got.rewrite.queries == ("how do uploads work",) and not got.rewrite.fell_back  # nothing invented


def test_identical_sub_questions_count_as_an_over_split():
    complete = scripted("what is the retry quota\nwhat is the retry quota?\nWhat is the retry quota")  # three copies
    got = search("what is the retry quota and the retry quota", DecomposeRewriter(complete))
    assert len(got.rewrite.queries) == 1  # collapsed to the original only


def test_sub_questions_are_capped():
    complete = scripted("\n".join(f"unique topic{i} question{i}" for i in range(9)))  # nine different sub-questions
    got = search("a b", DecomposeRewriter(complete, max_sub=3))
    assert len(got.rewrite.queries) - 1 <= 3  # at most max_sub added to the original


# ---- original preserved, duplicates removed ----


@pytest.mark.parametrize("name", REWRITERS)
def test_original_query_is_always_first(name):
    q = "what do we do when a transfer breaks halfway"
    assert search(q, make_rewriter(name, LLM)).rewrite.queries[0] == q  # a rewrite can add queries, never replace


@pytest.mark.parametrize("name", REWRITERS)
def test_results_have_one_hit_per_document(name):
    for q, _, _ in CASES:  # every fixture question
        ids = search(q, make_rewriter(name, LLM), k_each=8, k_out=8).doc_ids
        assert len(ids) == len(set(ids))  # no duplicates


def test_duplicate_chunks_of_one_document_collapse_to_one_hit():
    docs = [Doc("x", "Quota", "retry quota cooldown"), Doc("x", "Quota again", "retry quota cooldown window"), Doc("y", "Other", "vector memory")]
    ids = search("retry quota", IdentityRewriter(), docs).doc_ids
    assert ids.count("x") == 1  # same doc_id twice in the index, once in the result


def test_near_duplicate_paraphrases_are_dropped():
    complete = scripted("how is the retry quota used\nHow is the retry quota used?\nhow is the retry quota used.")  # all copies
    got = search("how is the retry quota used", MultiQueryRewriter(complete))
    assert got.rewrite.fell_back and got.rewrite.queries == ("how is the retry quota used",)  # nothing new, so fall back


def test_paraphrase_count_is_capped_and_numbering_is_stripped():
    complete = scripted("1. alpha one\n2) beta two\n- gamma three\n* delta four\n5. epsilon five")  # five bulleted lines
    got = search("retry quota", MultiQueryRewriter(complete, n=3))
    assert got.rewrite.queries == ("retry quota", "alpha one", "beta two", "gamma three")  # three, clean, in order


def test_found_by_records_which_searches_returned_a_document():
    q, _ = CASE["multi_query"]
    got = search(q, MultiQueryRewriter(LLM), k_each=8, k_out=8)
    d1 = next(h for h in got.hits if h.doc.doc_id == "d1")  # the gold document
    assert "original" in d1.found_by  # the original query searched too
    assert any(label in got.rewrite.queries[1:] for label in d1.found_by)  # and at least one paraphrase found it
    assert all(h.found_by for h in got.hits)  # every hit was found by at least one search


# ---- limits and fallbacks ----


@pytest.mark.parametrize("name", ["hyde", "multi_query", "decompose", "all"])
def test_failed_model_falls_back_to_the_original_query(name):
    q, _ = CASE["multi_query"]
    got = search(q, make_rewriter(name, broken), k_each=8, k_out=8)
    base = search(q, IdentityRewriter(), k_each=8, k_out=8)
    assert got.rewrite.fell_back and got.rewrite.queries == (q,)  # only the original
    assert got.doc_ids == base.doc_ids  # identical to not rewriting at all


@pytest.mark.parametrize("reply", ["", "   \n  "])
def test_empty_model_output_falls_back(reply):
    got = search("retry quota", MultiQueryRewriter(scripted(reply)))
    assert got.rewrite.fell_back and got.rewrite.queries == ("retry quota",)


def test_slow_model_times_out_and_falls_back(monkeypatch):
    monkeypatch.setattr(settings, "REWRITE_TIMEOUT_S", 0.05)  # tiny timeout

    async def slow(system, user, max_tokens):
        await asyncio.sleep(1)  # far longer than the timeout
        return "never used"

    got = search("retry quota", HyDERewriter(slow))
    assert got.rewrite.fell_back and got.rewrite.llm_calls == 1  # the call was spent and gave nothing


def test_no_model_means_no_rewrite_and_no_calls():
    got = search("retry quota", MultiQueryRewriter(None))
    assert got.rewrite.fell_back and got.rewrite.llm_calls == 0


def test_a_rewriter_that_raises_cannot_break_retrieval():
    class Bad(IdentityRewriter):
        async def rewrite(self, query, budget=None):
            raise RuntimeError("bug")  # a programming error inside a rewriter

    got = search("retry quota", Bad())
    assert got.rewrite.fell_back and got.hits  # still returns results for the original


def test_call_budget_caps_the_total_number_of_llm_calls():
    complete = scripted("some rewritten query")  # counts calls
    got = search("retry quota", AllRewriter(complete), budget=CallBudget(limit=2))
    assert len(complete.calls) == 2 and got.rewrite.llm_calls == 2  # the third rewriter got no call


def test_all_rewriter_uses_three_calls_by_default_and_merges_the_queries():
    q, _ = CASE["multi_query"]
    got = search(q, AllRewriter(LLM))
    assert got.rewrite.llm_calls == 3 and not got.rewrite.fell_back  # one call per strategy
    assert got.rewrite.hypothetical  # HyDE's passage is kept
    assert len(got.rewrite.queries) > 1 and len(set(got.rewrite.queries)) == len(got.rewrite.queries)  # merged, unique


def test_budget_object_basics():
    budget = CallBudget(limit=1)
    assert budget.take() is True and budget.take() is False and budget.used == 1  # second call refused


def test_invalid_arguments_are_refused():
    with pytest.raises(ValueError):
        make_rewriter("nope", LLM)  # unknown strategy
    with pytest.raises(ValueError):
        MultiQueryRewriter(LLM, n=0)  # zero paraphrases
    with pytest.raises(ValueError):
        DecomposeRewriter(LLM, max_sub=1)  # one sub-question is not a decomposition
    with pytest.raises(ValueError):
        search("q", IdentityRewriter(), k_out=0)  # k must be positive


def test_mock_llm_is_deterministic_and_has_offline_fallbacks():
    a = run(LLM("Rewrite the question in 3 different ways.", "how do we abort an upload", 200))
    b = run(LLM("Rewrite the question in 3 different ways.", "how do we abort an upload", 200))
    assert a == b and len(a.splitlines()) == 3  # same input, same output
    assert run(LLM("Decompose the question into x", "cats and dogs", 200)).splitlines() == ["cats", "dogs"]  # " and " split
    assert "cancel" in run(LLM("Write a short passage", "abort the job", 100))  # synonym-expanded HyDE fallback
    with pytest.raises(ValueError):
        run(LLM("something else", "q", 10))  # unknown task


# ---- metrics ----


def test_recall_and_reciprocal_rank_match_hand_calculation():
    ranked = ["x", "d1", "y", "d3"]  # d1 at rank 2, d3 at rank 4
    assert recall_at_k(ranked, {"d1", "d3"}, 3) == 0.5  # only d1 is in the top 3
    assert recall_at_k(ranked, {"d1", "d3"}, 4) == 1.0  # both in the top 4
    assert reciprocal_rank(ranked, {"d3"}) == 0.25  # first relevant at rank 4
    assert reciprocal_rank(ranked, {"zzz"}) == 0.0  # not retrieved
    with pytest.raises(ValueError):
        recall_at_k(ranked, set(), 3)  # undefined without a gold set


def test_rewriting_beats_no_rewriting_on_the_lesson_cases():
    index = fresh_index()
    cases = [(q, rel) for q, rel, _ in CASES]
    report = run(evaluate_rewriters(index, cases, {n: make_rewriter(n, LLM) for n in REWRITERS}))
    base = report["none"]
    assert report["multi_query"]["mrr"] > base["mrr"]  # paraphrases help ranking
    assert report["hyde"]["recall@3"] > base["recall@3"]  # the fake answer finds what the question missed
    assert report["all"]["recall@3"] >= base["recall@3"] and report["all"]["mrr"] >= base["mrr"]  # never worse here
    assert base["llm_calls"] == 0 and report["all"]["llm_calls"] == 3  # cost is reported


def test_evaluation_is_reproducible_and_needs_cases():
    cases = [(q, rel) for q, rel, _ in CASES]
    make = lambda: {n: make_rewriter(n, LLM) for n in REWRITERS}  # noqa: E731 - fresh rewriters each time
    assert run(evaluate_rewriters(fresh_index(), cases, make())) == run(evaluate_rewriters(fresh_index(), cases, make()))
    with pytest.raises(ValueError):
        run(evaluate_rewriters(fresh_index(), [], make()))
