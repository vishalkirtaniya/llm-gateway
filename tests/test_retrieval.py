"""Stage 32 checks - run: python tests/test_retrieval.py"""

import asyncio
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app.config import settings
from app.rag.embedding_models import SparseIndex
from app.rag.rag_pipeline import (
    OFF_TOPIC,
    RAG,
    SAMPLE_CASES,
    SAMPLE_DOCS,
    evaluate_retrieval,
)
from app.rag.retrieval import (
    BM25,
    CORPUS,
    QUERIES,
    ConceptEmbedder,
    CoverageReranker,
    DenseIndex,
    HybridRetriever,
    HybridSearcher,
    LLMReranker,
    Need,
    diagnose,
    diagnose_queries,
    evaluate_modes,
    hyde_text,
    pick_stack,
    reciprocal_rank_fusion,
    retrieval_fingerprint,
    tokenize,
)

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"ok {passed}: {name}")


def run(c):
    return asyncio.run(c)


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError:
        return True
    return False


# --- BM25
def reference_score(docs, query, i, k1=1.5, b=0.75):
    """The lesson's formula, written independently of the class."""
    toks = [tokenize(d) for d in docs]
    avg = sum(map(len, toks)) / len(toks)
    freq, dl, total = Counter(toks[i]), len(toks[i]), 0.0
    for t in tokenize(query):
        f = freq.get(t, 0)
        if not f:
            continue
        n = sum(t in set(d) for d in toks)
        idf = math.log(1 + (len(toks) - n + 0.5) / (n + 0.5))
        total += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avg))
    return total


bm = BM25(CORPUS)
q = "what happens if someone lies to get money"
check(
    "BM25 matches the lesson's formula on every document",
    all(
        abs(bm.score(q, i) - reference_score(CORPUS, q, i)) < 1e-9
        for i in range(len(CORPUS))
    ),
)
check(
    "rank() agrees with score() (the inverted index changes speed, not results)",
    all(abs(s - bm.score(q, i)) < 1e-9 for s, i in bm.rank(q, 20)),
)
check(
    "documents with no matching term are not returned",
    all(bm.score(q, i) > 0 for _, i in bm.rank(q, 20))
    and BM25(["alpha beta"]).rank("zzz") == [],
)
check(
    "ties break by document index (reproducible)",
    [i for _, i in BM25(["same words", "same words", "same words"]).rank("same")]
    == [0, 1, 2],
)
check(
    "empty corpus and bad k1/b are rejected",
    raises(BM25, []) and raises(BM25, ["a"], b=1.5) and raises(BM25, ["a"], k1=-1),
)
check(
    "a rare term outweighs a common one (IDF)", bm.idf("macworld") > bm.idf("the") > 0
)
long_doc, short_doc = "refund " * 3 + "filler " * 200, "refund policy details"
two = BM25([long_doc, short_doc, "unrelated text here"])
check(
    "length normalisation: the short focused doc beats a long one that mentions the term a few times",
    two.rank("refund")[0][1] == 1,
)
check(
    "term-frequency saturates: 30 repeats do not score 30x one",
    BM25(["refund " * 30, "refund", "x"], b=0).score("refund", 0)
    < 3 * BM25(["refund " * 30, "refund", "x"], b=0).score("refund", 1),
)
counts = SparseIndex([long_doc, short_doc, "unrelated text here"])
check(
    "a plain word-count index is fooled by repetition, BM25 is not",
    counts.search("refund", 1)[0][1] == 0 and two.rank("refund")[0][1] == 1,
)
ex = bm.explain(q, 6)
check(
    "explain() shows which query words earned the score",
    ex["money"] > 0
    and ex["lies"] == 0
    and abs(sum(ex.values()) - bm.score(q, 6)) < 1e-3,
)
check(
    "stop-word dropping: a query of only filler words matches nothing",
    BM25(CORPUS, drop_stop=True).rank("what is the") == []
    and len(bm.rank("what is the")) > 0,
)

# --- dense + fusion
dense = run(DenseIndex(ConceptEmbedder()).build(CORPUS))
check(
    "dense finds a paraphrase that shares no words",
    {i for _, i in run(dense.rank(q, 3))} >= {5, 6}
    and not (set(tokenize(q)) & set(tokenize(CORPUS[5])) - {"to"}),
)
check(
    "a query the encoder knows nothing about returns nothing, not noise",
    run(
        DenseIndex(ConceptEmbedder(hash_dim=8, lexical_weight=0.0)).build(CORPUS)
    ).matrix.shape[0]
    == len(CORPUS)
    and run(run(DenseIndex(ConceptEmbedder(8, 0.0)).build(CORPUS)).rank("zzz qqq"))
    == [],
)


class Wide:
    async def fit(self, t): ...
    async def embed_docs(self, t):
        return np.ones((len(t), 5), dtype=np.float32)

    async def embed_query(self, t):
        return np.ones(3, dtype=np.float32)


check(
    "a dimension mismatch is an error, not a silent wrong answer",
    (
        lambda: (lambda d: raises(lambda: run(d.rank("x"))))(
            run(DenseIndex(Wide()).build(["a", "b"]))
        )
    )(),
)

a = [(9.0, 1), (5.0, 2), (1.0, 3)]
b = [(0.9, 4), (0.8, 2), (0.1, 5)]
f = reciprocal_rank_fusion([a, b])
check(
    "RRF uses ranks only: scores on different scales are fine, and a doc in both lists beats one that tops only one",
    f[0][1] == 2,
)
check(
    "RRF value is the sum of 1/(k+rank)",
    abs(dict((i, s) for s, i in f)[2] - 2 / 62) < 1e-12,
)
check(
    "weighted RRF can trust one list more",
    reciprocal_rank_fusion([a, b], weights=[1, 0])[0][1] == 1
    and reciprocal_rank_fusion([a, b], weights=[0, 1])[0][1] == 4
    and raises(reciprocal_rank_fusion, [a, b], 60, [1.0]),
)
check(
    "fusing with an empty list returns the other list's order",
    [i for _, i in reciprocal_rank_fusion([a, []])] == [1, 2, 3],
)

# --- the pipeline: each retriever has a blind spot, fusion covers both
rows = {r["mode"]: r for r in run(evaluate_modes(k=1))}
check(
    "every mode is reported, metrics are probabilities",
    set(rows) == {"bm25", "dense", "hybrid", "hybrid+rerank"}
    and all(
        0 <= r[m] <= 1 for r in rows.values() for m in ("recall@k", "mrr", "ndcg@k")
    ),
)
check(
    "BM25 misses paraphrases",
    "can I be reimbursed for an order" in rows["bm25"]["misses"],
)
check(
    "dense misses exact codes that BM25 gets",
    "XK-9000 power rating" in rows["dense"]["misses"]
    and "XK-9000 power rating" not in rows["bm25"]["misses"],
)
check(
    "hybrid is at least as good as either alone, on every metric",
    all(
        rows["hybrid"][m] >= max(rows["bm25"][m], rows["dense"][m])
        for m in ("recall@k", "mrr", "ndcg@k")
    ),
)
check(
    "the reranker does not make a perfect hybrid worse",
    rows["hybrid+rerank"]["mrr"] >= rows["hybrid"]["mrr"],
)

hs = run(HybridSearcher(CORPUS, reranker=CoverageReranker()).build())
res = run(hs.search("XK-9000 power rating", 3, "hybrid"))
check(
    "each result records its rank in both lists",
    res[0].idx == 9 and res[0].sparse_rank == 1 and res[0].dense_rank is not None,
)
check("unknown mode is rejected", raises(lambda: run(hs.search("x", 3, "magic"))))
check(
    "BM25 can say 'no match'; a dense index always returns neighbours (only a score threshold says 'irrelevant')",
    run(hs.search("zzz qqq www", 3, "bm25")) == []
    and len(run(hs.search("zzz qqq www", 3, "dense"))) > 0,
)
hs.rerank_calls = 0
run(hs.search("I forgot my password", 3, "hybrid+rerank"))
check(
    "the slow model sees at most the pool, never the whole corpus",
    0 < hs.rerank_calls <= hs.pool_size,
)
check(
    "pool_size caps the reranker input",
    (
        lambda s: (
            (run(s.build()), run(s.search("money crime", 2)), s.rerank_calls)[2] <= 4
        )
    )(HybridSearcher(CORPUS, reranker=CoverageReranker(), pool_size=4)),
)


class Reorder:
    async def score(self, query, docs):
        return [float(i) for i in range(len(docs))]  # prefers the LAST candidate


hs2 = run(HybridSearcher(CORPUS, reranker=Reorder()).build())
base = [r.idx for r in run(hs2.search("what does ERR_4021 mean", 3, "hybrid"))]
reordered = run(hs2.search("what does ERR_4021 mean", 3, "hybrid+rerank"))
check(
    "the reranker's order replaces the fused order, and its scores are kept",
    reordered[0].idx != base[0] and reordered[0].rerank_score is not None,
)


class Broken:
    async def score(self, query, docs):
        return None


hs3 = run(HybridSearcher(CORPUS, reranker=Broken()).build())
check(
    "a failed reranker keeps the fused order and is counted (degrade, don't fail)",
    [r.idx for r in run(hs3.search("what does ERR_4021 mean", 3, "hybrid+rerank"))]
    == base
    and hs3.rerank_failures == 1,
)

# --- LLM reranker and HyDE (fake model; the live call is not exercised)
seen = {}


async def good(system, user, n):
    seen["user"] = user
    return 'sure: {"scores": [1, 9, 3]}'


check(
    "LLM rerank parses scores and wraps passages as data",
    run(LLMReranker(good).score("q", ["a", "b", "c"])) == [1.0, 9.0, 3.0]
    and "<passage>b</passage>" in seen["user"]
    and "DATA" in LLMReranker.SYSTEM,
)


async def wrong_len(system, user, n):
    return '{"scores": [1]}'


async def junk(system, user, n):
    return "no idea"


async def down(system, user, n):
    raise ConnectionError


check(
    "LLM rerank: wrong length, junk and outages all return None",
    all(
        run(LLMReranker(f).score("q", ["a", "b"])) is None
        for f in (wrong_len, junk, down)
    ),
)


async def hypo(system, user, n):
    return "Refunds are issued within 30 days."


check(
    "HyDE embeds the question plus a hypothetical answer",
    "Refunds are issued" in run(hyde_text("money back?", hypo))
    and run(hyde_text("money back?", hypo)).startswith("money back?"),
)
check(
    "HyDE falls back to the plain query when the model fails or is absent",
    run(hyde_text("q", down)) == "q" and run(hyde_text("q", None)) == "q",
)
hh = run(HybridSearcher(CORPUS, complete=hypo).build())
check(
    "HyDE only changes the dense side: BM25 still sees the original query",
    [r.idx for r in run(hh.search("ERR_5033", 2, "bm25"))]
    == [r.idx for r in run(hs.search("ERR_5033", 2, "bm25"))],
)

# --- diagnosis
check(
    "diagnose: both / sparse-only / dense-only / neither",
    [
        diagnose(s, d, {1}, 1)["kind"]
        for s, d in (([1], [1]), ([1], [2]), ([2], [1]), ([2], [3]))
    ]
    == ["both", "sparse_only", "dense_only", "neither"],
)
dq = {d["query"]: d["kind"] for d in run(diagnose_queries())}
check(
    "diagnosis names the failing retriever on the fixture",
    dq["I forgot my password"] == "dense_only" and all(d for d in dq.values()),
)
check(
    "every diagnosis carries an actionable hint",
    all(d["hint"] for d in run(diagnose_queries())),
)

# --- plugging into the Stage 28 RAG
rag = RAG(chunk_size=50, overlap=10, top_k=3)
run(rag.index(SAMPLE_DOCS))
dense_only = run(evaluate_retrieval(rag, SAMPLE_CASES, 3))
rag.retriever = HybridRetriever(rag)
hy = run(evaluate_retrieval(rag, SAMPLE_CASES, 3))
check(
    "hybrid inside the RAG keeps recall on the Stage 28 questions",
    hy["recall@k"] >= dense_only["recall@k"] and hy["recall@k"] == 1.0,
)
check(
    "off-topic questions still abstain with hybrid retrieval",
    all(run(rag.ask(qs)).abstained for qs in OFF_TOPIC),
)
ans = run(rag.ask("How is customer data encrypted?"))
check(
    "answers still cite a real source",
    ans.sources and ans.sources[0]["source"] == "security.md" and not ans.abstained,
)

code_rag = RAG(chunk_size=30, overlap=5, top_k=2)
run(
    code_rag.index(
        {
            "errors.md": "Error ERR_4021 means the upload token expired. Request a new token and retry the upload.",
            "billing.md": "Invoices are issued monthly. Refunds are processed within thirty days of the request.",
        }
    )
)
code_rag.retriever = HybridRetriever(code_rag)
check(
    "an exact error code retrieves its document through the RAG",
    run(code_rag.retrieve("ERR_4021"))[0].chunk.source == "errors.md",
)

fresh = RAG(chunk_size=30, overlap=5, top_k=2)
run(fresh.index({"a.md": "The gateway listens on port 8080 by default."}))
fresh.retriever = HybridRetriever(fresh)
before = run(fresh.retrieve("which port"))
run(fresh.update("a.md", "The gateway listens on port 9090 by default."))
after = run(fresh.retrieve("which port"))
check(
    "BM25 is rebuilt when the RAG re-indexes (no stale hits)",
    "8080" in before[0].chunk.text and "9090" in after[0].chunk.text,
)
check(
    "an empty corpus returns nothing instead of crashing",
    run(HybridRetriever(RAG())("anything", 3)) == [],
)
check(
    "the plain Stage 28 path is unchanged when no retriever is set",
    RAG().retriever is None
    and len(
        run(
            (lambda r: (run(r.index(SAMPLE_DOCS)), r.retrieve("refund policy"))[1])(
                RAG(chunk_size=50, overlap=10, top_k=3)
            )
        )
    )
    > 0,
)

# --- choosing a stack
check(
    "small corpus: in-memory hybrid, no database",
    "in-memory" in pick_stack(Need(docs=5_000)).infra
    and pick_stack(Need(docs=5_000)).layers[:3] == ["bm25", "dense", "rrf"],
)
check(
    "mid-size corpus: FAISS/pgvector plus Elasticsearch; huge: a hybrid-native engine",
    "pgvector" in pick_stack(Need(docs=2_000_000)).infra
    and "Qdrant" in pick_stack(Need(docs=50_000_000)).infra,
)
dense_only_refused = pick_stack(
    Need(docs=1000, exact_tokens=True, wants_dense_only=True)
)
check(
    "dense-only is refused when the corpus has exact tokens and no evidence",
    dense_only_refused.refusals and "bm25" in dense_only_refused.layers,
)
check(
    "dense-only is allowed once the encoder is measured on exact tokens",
    pick_stack(
        Need(
            docs=1000,
            exact_tokens=True,
            wants_dense_only=True,
            dense_exact_evidence=True,
        )
    ).layers
    == ["dense"],
)
check(
    "high-stakes retrieval always gets a reranker",
    "rerank" in pick_stack(Need(docs=500, high_stakes=True)).layers
    and pick_stack(Need(docs=500)).reranker is None,
)
check(
    "multilingual corpora get a multilingual encoder; SPLADE infra gives three-way",
    "multilingual" in pick_stack(Need(docs=10, multilingual=True)).encoder
    and any(
        "SPLADE" in l for l in pick_stack(Need(docs=10, has_splade_infra=True)).layers
    ),
)

# --- versioning and settings
fp = retrieval_fingerprint(embedder="m1", k1=1.5, b=0.75, rrf_k=60)
check(
    "the fingerprint is stable, order-independent, and changes with any setting",
    fp == retrieval_fingerprint(rrf_k=60, b=0.75, k1=1.5, embedder="m1")
    and fp != retrieval_fingerprint(embedder="m2", k1=1.5, b=0.75, rrf_k=60),
)
check(
    "defaults come from settings (pool 30, keep 3, RRF k 60)",
    (settings.RETRIEVAL_POOL, settings.RERANK_K, settings.RRF_K) == (30, 3, 60)
    and HybridSearcher(["a b"]).pool_size == 30,
)

print(f"\nall {passed} checks passed")
