"""Stage 34 tests. Offline and deterministic: the hash embedder needs no model or network."""

import asyncio

import pytest

from app.config import settings
from app.rag.hybrid_fusion import CORPUS, QUERIES, Doc, HashEmbedder, HybridIndex, sweep_rrf_k, weighted_text
from app.rag.retrieval import BM25, reciprocal_rank_fusion


def search(query, docs=CORPUS, **kwargs):
    search_args = {k: kwargs.pop(k) for k in ("k_each", "k_out", "dedupe") if k in kwargs}
    index = HybridIndex(docs, **kwargs)
    return asyncio.run(index.search(query, **search_args))


def ids(found):
    return [f.doc.doc_id for f in found]


@pytest.mark.parametrize("query, relevant", QUERIES)
def test_demo_queries_find_their_document_first(query, relevant):
    assert ids(search(query)["fused"])[0] in relevant


def test_title_weight_makes_a_title_match_outrank_a_body_match():
    docs = [Doc("body", "Notes", "zebra aa bb cc"), Doc("title", "Zebra", "aa bb cc dd")]  # equal length, one match each
    assert ids(search("zebra", docs, title_weight=1)["bm25"])[0] == "body"
    assert ids(search("zebra", docs, title_weight=5)["bm25"])[0] == "title"


def test_weighted_text_repeats_the_title():
    assert weighted_text(Doc("x", "T", "body"), 3) == "T T T body"
    with pytest.raises(ValueError):
        weighted_text(Doc("x", "T", "body"), -1)


def test_rrf_scores_match_the_published_formula():
    fused = reciprocal_rank_fusion([[(0.0, 7)], [(0.0, 9), (0.0, 7)]], k=60)
    assert dict((i, s) for s, i in fused)[7] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_k_trades_a_lone_top_rank_against_agreement_deep_in_both_lists():
    # doc 1: rank 1 in one list only. doc 2: rank 10 in both lists.
    a = [(0.0, 1)] + [(0.0, 100 + n) for n in range(8)] + [(0.0, 2)]
    b = [(0.0, 200 + n) for n in range(9)] + [(0.0, 2)]
    top = lambda k: reciprocal_rank_fusion([a, b], k=k)[0][1]
    assert top(1) == 1  # small k: the top rank dominates
    assert top(60) == 2  # the published k: agreement across lists wins


def test_zero_dense_weight_reproduces_the_bm25_order():
    got = search("retry budget upload", dense_weight=0.0, dedupe=False)
    voted = [f for f in got["fused"] if f.bm25_rank is not None]  # dense-only hits keep a score of 0
    assert ids(voted) == ids(got["bm25"])[: len(voted)]
    assert all(f.score == 0 for f in got["fused"] if f.bm25_rank is None)


def test_negative_weight_and_empty_corpus_are_refused():
    with pytest.raises(ValueError):
        HybridIndex(CORPUS, bm25_weight=-1)
    with pytest.raises(ValueError):
        HybridIndex([])


def test_fused_hits_say_which_retriever_voted():
    fused = search("AbortMultipartOnFail")["fused"]
    assert fused[0].bm25_rank == 1 and fused[0].dense_rank is not None
    only_dense = [f for f in fused if f.bm25_rank is None]
    assert all(f.dense_rank is not None for f in only_dense)


def test_a_query_bm25_cannot_match_still_gets_dense_results():
    got = search("uploaded")  # no document contains the token 'uploaded'
    assert got["bm25"] == []
    assert got["fused"] and ids(got["fused"]) == ids(got["dense"])[: len(got["fused"])]


def test_chunks_of_one_document_collapse_to_one_hit():
    chunks = [Doc("a", "Refunds", "refund window sixty days"), Doc("a", "Refunds", "refund processing five days"), Doc("b", "API", "rate limits")]
    assert ids(search("refund days", chunks, k_out=5)["fused"]) == ["a"]
    assert ids(search("refund days", chunks, k_out=5, dedupe=False)["fused"]).count("a") == 2


def test_hash_embedder_is_deterministic_and_unit_length():
    e = HashEmbedder()
    a, b = asyncio.run(e.embed_query("retry budget")), asyncio.run(e.embed_query("retry budget"))
    assert (a == b).all() and abs(float((a * a).sum()) - 1.0) < 1e-5


def test_sweep_reports_every_k_and_restores_the_index():
    index = HybridIndex(CORPUS, rrf_k=42)
    got = asyncio.run(sweep_rrf_k(index, QUERIES, ks=(10, 60, 200)))
    assert set(got) == {10, 60, 200} and all(0.0 <= v <= 1.0 for v in got.values())
    assert index.rrf_k == 42


def test_bm25_default_k1_matches_the_lesson_and_settings():
    assert settings.BM25_K1 == BM25(["a"]).k1 == 1.5
