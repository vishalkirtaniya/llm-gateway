"""Stage 33 tests. Offline: the model is scripted, embeddings are TF-IDF."""

import asyncio

import pytest

from app.rag.advanced_rag import AdvancedRetriever, check_claims, matches, transform_query
from app.rag.chunking_strategies import chunk_parent_child
from app.rag.rag_pipeline import RAG
from app.rag.retrieval import CoverageReranker

DOCS = {
    "refund.md": "Enterprise customers receive a 60-day refund window. Refunds are processed within 5-7 business days.",
    "security.md": "All data is encrypted at rest using AES-256 and in transit using TLS 1.3.",
    "api.md": "Exceeding the rate limit returns HTTP 429 with a Retry-After header.",
    "earnings.md": "Total revenue for Q3 2025 was $47.2 million, up 23% year-over-year.",
}
META = {name: {"category": name.removesuffix(".md")} for name in DOCS}


def scripted(reply):
    async def complete(system, user, max_tokens):
        if isinstance(reply, Exception):
            raise reply
        return reply

    return complete


def run(question, docs=DOCS, k=3, rag_kwargs=None, **retriever_kwargs):
    async def go():
        rag = RAG(**(rag_kwargs or {}))
        await rag.index(docs)
        rag.retriever = AdvancedRetriever(rag, **retriever_kwargs)
        return await rag.retrieve(question, k=k)

    return asyncio.run(go())


def sources(hits):
    return [h.chunk.source for h in hits]


@pytest.mark.parametrize(
    "question, expected",
    [
        ("enterprise refund window", "refund.md"),
        ("how is data encrypted", "security.md"),
        ("HTTP 429 rate limit", "api.md"),
        ("Q3 revenue", "earnings.md"),
    ],
)
def test_right_document_ranks_first(question, expected):
    assert sources(run(question, reranker=CoverageReranker()))[0] == expected


def test_filter_excludes_other_categories():
    hits = run("enterprise refund window and encrypted data", metadata=META, where={"category": "security"})
    assert sources(hits) == ["security.md"]


def test_filter_with_no_match_returns_nothing():
    assert run("refund", metadata=META, where={"category": "legal"}) == []


def test_matches():
    assert matches({"category": "api"}, {"category": ["api", "billing"]})
    assert not matches({}, {"category": "api"})


def test_rewrite_bridges_vocabulary_gap():
    question = "how much money did the company make"
    assert run(question) == []
    hits = run(question, transform="multi_query", complete=scripted("1. total revenue Q3"))
    assert sources(hits)[0] == "earnings.md"


def test_hyde_bridges_vocabulary_gap():
    hits = run("how much money was made", transform="hyde", complete=scripted("Total revenue was 10 million."))
    assert sources(hits)[0] == "earnings.md"


def test_variants_are_cleaned_and_capped():
    reply = "- one\n2) two\n\n* two\nthree\nfour"
    got = asyncio.run(transform_query("q", "multi_query", scripted(reply)))
    assert got == ["q", "one", "two", "three"]


@pytest.mark.parametrize("mode", ["multi_query", "step_back", "hyde"])
def test_model_failure_keeps_original_query(mode):
    assert asyncio.run(transform_query("q", mode, scripted(RuntimeError("down")))) == ["q"]


def test_unknown_transform_is_refused():
    with pytest.raises(ValueError):
        AdvancedRetriever(RAG(), transform="magic")


def test_parent_child_returns_parent_once():
    docs = {"p.md": "Refunds take five days. Refunds need a ticket. Refunds go to the original card."}
    kwargs = {"chunker": lambda text, src: chunk_parent_child(text, src, 200, 30)}
    hits = run("refunds", docs=docs, rag_kwargs=kwargs)
    assert len(hits) == 1
    assert "original card" in hits[0].chunk.shown


def test_grounded_answer_passes():
    answer = "Enterprise customers receive a 60-day refund window [1]. Refunds are processed within 5-7 business days."
    assert check_claims(answer, [DOCS["refund.md"]]) == (1.0, [])


def test_wrong_number_is_caught():
    score, bad = check_claims("Enterprise customers receive a 90-day refund window.", [DOCS["refund.md"]])
    assert score == 0.0 and len(bad) == 1


def test_invented_claim_is_caught():
    assert check_claims("Support offers free onboarding webinars.", [DOCS["refund.md"]])[0] == 0.0
