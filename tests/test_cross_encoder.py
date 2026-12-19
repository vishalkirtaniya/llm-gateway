"""Stage 35 tests. Offline and deterministic (numpy only)."""

import asyncio

import numpy as np
import pytest

from app.rag.cross_encoder import (
    CASES, CORPUS, EPOCHS, PAD_ID, SEP_ID, TRAIN, Candidate, CrossEncoder, CrossEncoderReranker, Triple,
    full_grid, make_retriever, sweep_n, tokenize_pair, two_stage,
)
from app.rag.retrieval import HybridSearcher


@pytest.fixture(scope="module")
def trained():
    model = CrossEncoder()
    losses = model.fit(full_grid(TRAIN, CORPUS), epochs=EPOCHS)
    return model, losses


def test_packing_marks_the_boundary_and_puts_the_query_first():
    ids, types = tokenize_pair("abort upload", "retry budget", max_len=12)
    assert len(ids) == len(types) == 12
    assert ids[0] == 2 and ids.count(SEP_ID) == 2  # CLS, then exactly two SEP
    assert types[: 4] == [0, 0, 0, 0] and types[4:7] == [1, 1, 1]  # [CLS] abort upload [SEP] | retry budget [SEP]
    assert ids != tokenize_pair("retry budget", "abort upload", max_len=12)[0]  # not symmetric


def test_truncation_keeps_the_closing_separator():
    ids, types = tokenize_pair("q " * 5, "word " * 50, max_len=16)
    assert len(ids) == 16 and ids[-1] == SEP_ID and PAD_ID not in ids
    assert tokenize_pair("q " * 100, "d", max_len=16)[0][-1] != 0


def test_backward_pass_matches_finite_differences():
    model = CrossEncoder(d_model=8, n_heads=2, ff_hidden=16, max_len=12, seed=3)
    triples = [Triple("abort upload", "retry budget fails", 1.0), Triple("cancel job", "queue slot", 0.0), Triple("a", "b c d e f g h i", 0.5)]
    ids, types = model.encode([(t.query, t.document) for t in triples])
    y = np.array([t.label for t in triples])
    _, grads = model.loss_and_grads(ids, types, y)
    rng = np.random.default_rng(0)
    for name, param in model.p.items():
        flat_grad = np.asarray(grads[name]).reshape(-1)
        if name in ("tok", "pos", "typ"):  # only rows that are actually used carry gradient
            candidates = np.flatnonzero(np.abs(flat_grad) > 1e-12)
        else:
            candidates = np.arange(param.size)
        for idx in rng.choice(candidates, size=min(4, len(candidates)), replace=False):
            holder = param.reshape(-1) if param.ndim else param.reshape(1)
            old, eps = holder[idx], 1e-6
            holder[idx] = old + eps
            up = model.loss_and_grads(ids, types, y)[0]
            holder[idx] = old - eps
            down = model.loss_and_grads(ids, types, y)[0]
            holder[idx] = old
            numeric = (up - down) / (2 * eps)
            assert flat_grad[idx] == pytest.approx(numeric, rel=1e-4, abs=1e-7), name


def test_padding_is_ignored():
    model = CrossEncoder(d_model=8, n_heads=2, ff_hidden=16, max_len=32, seed=1)
    ids, types = model.encode([("abort upload", "retry budget")])
    real = int((ids[0] != PAD_ID).sum())
    assert model.forward(ids, types)[0] == pytest.approx(model.forward(ids[:, :real], types[:, :real])[0])


def test_training_is_deterministic_and_seed_dependent():
    a, b, c = CrossEncoder(seed=1), CrossEncoder(seed=1), CrossEncoder(seed=2)
    assert a.predict("q", ["some document"]) == b.predict("q", ["some document"])
    assert a.predict("q", ["some document"]) != c.predict("q", ["some document"])


def test_training_learns_the_labels(trained):
    model, losses = trained
    assert losses[-1] < 0.1 * losses[0]
    for query, relevant in CASES:
        scores = dict(zip([c.doc_id for c in CORPUS], model.predict(query, [c.text for c in CORPUS])))
        best = max(scores, key=scores.get)
        assert best in relevant, (query, scores)


def test_candidates_are_scored_in_one_batch(trained):
    model, _ = trained
    before = model.forward_calls
    model.predict("how do we cancel a job", [c.text for c in CORPUS])
    assert model.forward_calls == before + 1
    assert model.predict("anything", []) == []


def test_reranker_caches_scores(trained):
    model, _ = trained
    reranker = CrossEncoderReranker(model)
    docs = [c.text for c in CORPUS[:3]]
    first = asyncio.run(reranker.score("how do we cancel a job", docs))
    calls = model.forward_calls
    assert asyncio.run(reranker.score("how do we cancel a job", docs)) == first
    assert model.forward_calls == calls
    asyncio.run(reranker.score("how do we cancel a job", docs + [CORPUS[5].text]))
    assert model.forward_calls == calls + 1  # only the new document was scored


def test_two_stage_rerank_fixes_a_stage_one_miss(trained):
    model, _ = trained
    retrieve, reranker = make_retriever(CORPUS), CrossEncoderReranker(model)
    query = "how do we cancel a job"
    result = asyncio.run(two_stage(query, retrieve, reranker, top_n=8, top_k=3))
    assert result.candidates[0].doc_id != "d8" and result.reranked[0][0].doc_id == "d8"
    assert len(result.reranked) == 3 and result.retrieve_ms >= 0 and result.rerank_ms >= 0


def test_pool_size_rules(trained):
    model, _ = trained
    retrieve, reranker = make_retriever(CORPUS), CrossEncoderReranker(model)
    with pytest.raises(ValueError):
        asyncio.run(two_stage("q", retrieve, reranker, top_n=2, top_k=3))
    same = asyncio.run(two_stage("how do we cancel a job", retrieve, reranker, top_n=3, top_k=3))
    assert {c.doc_id for c in same.candidates} == {c.doc_id for c, _ in same.reranked}  # N == K can only reorder


def test_low_top_score_is_flagged(trained):
    model, _ = trained
    retrieve, reranker = make_retriever(CORPUS), CrossEncoderReranker(model)
    sure = asyncio.run(two_stage("how do we cancel a job", retrieve, reranker, top_n=4, top_k=1, min_score=0.5))
    unsure = asyncio.run(two_stage("how do we cancel a job", retrieve, reranker, top_n=4, top_k=1, min_score=99.0))
    assert sure.confident and not unsure.confident
    empty = asyncio.run(two_stage("!!!", retrieve, reranker, top_n=4, top_k=1))
    assert empty.reranked == [] and not empty.confident


def test_sweep_shows_a_larger_pool_helps(trained):
    model, _ = trained
    got = asyncio.run(sweep_n(CASES, make_retriever(CORPUS), CrossEncoderReranker(model), ns=(1, 8)))
    assert got[8] == 1.0 and got[1] < got[8]


def test_plugs_into_the_stage_32_searcher(trained):
    model, _ = trained
    searcher = HybridSearcher([c.text for c in CORPUS], reranker=CrossEncoderReranker(model))
    results = asyncio.run(searcher.search("how do we cancel a job", k=3, mode="hybrid+rerank"))
    assert all(r.rerank_score is not None for r in results) and searcher.rerank_failures == 0
    scores = [r.rerank_score for r in results]
    assert scores == sorted(scores, reverse=True)  # ordered by the cross-encoder, whatever stage 1 produced


def test_bad_architecture_is_refused():
    with pytest.raises(ValueError):
        CrossEncoder(d_model=10, n_heads=4)
