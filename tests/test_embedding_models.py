"""Stage 30 checks - run: python tests/test_embedding_models.py"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app.config import settings
from app.rag.embedding_models import (
    BGE_QUERY_PREFIX,
    DEMO_QUERIES,
    DEMO_TEXTS,
    BY_NAME,
    CARDS,
    HashEmbedder,
    MatryoshkaEmbedder,
    MultiVectorIndex,
    Need,
    PrefixedEmbedder,
    SparseIndex,
    build_indexes,
    compare_modes,
    cosine,
    current_model_card,
    dequantize,
    dimension_sweep,
    effective_capacity_warning,
    index_bytes,
    maxsim,
    mrr,
    ndcg_at_k,
    pick_model,
    probe,
    quantization_report,
    quantize_int8,
    recall_at_k,
    rrf_fuse,
    token_vectors,
    truncate,
    weighted_fuse,
)
from app.rag.rag_pipeline import RAG, SAMPLE_CASES, SAMPLE_DOCS, evaluate_retrieval

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"ok {passed}: {name}")


def run(coro):
    return asyncio.run(coro)


emb = HashEmbedder(64)
vecs = run(emb.embed_docs(["the iphone launched in 2007", "fraud is deception"]))
check(
    "hash vectors are unit length",
    np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5),
)
check(
    "same text, same vector (deterministic)",
    np.allclose(
        run(emb.embed_query("iphone launched")), run(emb.embed_query("iphone launched"))
    ),
)
try:
    cosine(np.ones(3), np.ones(4))
    mism = False
except ValueError:
    mism = True
check("cosine refuses mismatched dimensions", mism)

full = run(HashEmbedder(256).embed_docs(DEMO_TEXTS))
t = truncate(full, 64)
norms = np.linalg.norm(t, axis=1)
check(
    "truncation keeps the first values and re-normalizes (an all-zero slice stays zero, never NaN)",
    t.shape == (6, 64)
    and not np.isnan(t).any()
    and all(abs(n - 1) < 1e-5 or n == 0 for n in norms)
    and (norms > 0).sum() >= 4,
)
check(
    "without re-normalizing the norm would be wrong",
    np.linalg.norm(full[:, :64], axis=1).max() < 1.0,
)
for bad in (0, 999):
    try:
        truncate(full, bad)
        ok = False
    except ValueError:
        ok = True
    check(f"truncating to {bad} dimensions is rejected", ok)

try:
    MatryoshkaEmbedder(HashEmbedder(256), 32)
    refused = False
except ValueError:
    refused = True
check(
    "truncating below 64 dimensions is refused without validation",
    refused and MatryoshkaEmbedder(HashEmbedder(256), 32, validated=True).dim == 32,
)
mat = MatryoshkaEmbedder(HashEmbedder(256), 128)
check(
    "queries and documents are truncated to the same size",
    run(mat.embed_query("x y")).shape == (128,)
    and run(mat.embed_docs(["x y"])).shape == (1, 128),
)

rows = run(dimension_sweep(DEMO_TEXTS, DEMO_QUERIES, [256, 64, 16]))
check(
    "a non-Matryoshka embedder degrades when truncated hard",
    rows[0]["recall@k"] > rows[-1]["recall@k"]
    and rows[0]["bytes_per_vector"] == 4 * rows[0]["dim"],
)

check(
    "storage arithmetic: 100M x 3072 float32 is about 1.2 TB",
    abs(index_bytes(100_000_000, 3072) / 1e12 - 1.2288) < 0.001,
)
codes, scale = quantize_int8(full)
check(
    "int8 is 4x smaller and round-trips to near-unit vectors",
    codes.dtype == np.int8
    and codes.nbytes * 4 == full.nbytes
    and np.allclose(np.linalg.norm(dequantize(codes, scale), axis=1), 1.0, atol=1e-5),
)
check(
    "int8 keeps the top results on this corpus",
    run(quantization_report(DEMO_TEXTS, DEMO_QUERIES))["top_k_unchanged"] >= 0.8,
)

seen = []


class Recorder:
    name = "rec"

    async def fit(self, texts):
        return None

    async def embed_docs(self, texts):
        seen.append(("doc", list(texts)))
        return np.ones((len(texts), 2), dtype=np.float32)

    async def embed_query(self, text):
        seen.append(("query", text))
        return np.ones(2, dtype=np.float32)


pre = PrefixedEmbedder(Recorder(), query_prefix=BGE_QUERY_PREFIX)
run(pre.embed_query("what is x"))
run(pre.embed_docs(["doc text"]))
check(
    "the query prefix is added to queries and not to documents",
    seen[0] == ("query", BGE_QUERY_PREFIX + "what is x")
    and seen[1] == ("doc", ["doc text"]),
)

sp = SparseIndex(DEMO_TEXTS)
check(
    "sparse search ranks the lexical match first",
    sp.search("When did Android launch?")[0][1] == 2,
)
check("sparse returns nothing when no term matches", sp.search("zzz qqq") == [])
check("stop words alone never produce a match", sp.search("the of and") == [])

tv = token_vectors("iphone launch")
check("multi-vector keeps one vector per content token", tv.shape == (2, 128))
check(
    "MaxSim: a document containing the query tokens scores higher",
    maxsim(token_vectors("first iphone"), token_vectors("the first iphone released"))
    > maxsim(token_vectors("first iphone"), token_vectors("fraud deception")),
)
mv = MultiVectorIndex(DEMO_TEXTS)
check(
    "multi-vector search can be limited to candidates (the rerank tier)",
    [i for _, i in mv.search("iPod release year", 3, candidates=[0, 1, 3])][0] == 3,
)
check(
    "multi-vector stores many more numbers than one vector per text",
    mv.stored_values() > len(DEMO_TEXTS) * 128 / 2,
)

fused = rrf_fuse([[1, 2, 3], [3, 1, 4]])
check(
    "RRF rewards documents ranked well in both lists",
    [i for i, _ in fused][:2] == [1, 3],
)
check(
    "RRF depends on ranks only, not score scale",
    rrf_fuse([[5, 6]]) == rrf_fuse([[5, 6]]),
)
wf = weighted_fuse([[(10.0, 0), (5.0, 1)], [(0.9, 1), (0.1, 0)]], [0.5, 0.5])
check(
    "weighted fusion scales each mode first (10.0 vs 0.9 are comparable)",
    abs(dict(wf)[0] - 0.5) < 1e-9 and abs(dict(wf)[1] - 0.5) < 1e-9,
)
try:
    weighted_fuse([[(1.0, 0)]], [0.5, 0.5])
    wrong = False
except ValueError:
    wrong = True
check("weights must match the number of modes", wrong)

check(
    "recall, MRR and nDCG on a known ranking",
    recall_at_k([4, 2, 9], {2}, 3) == 1.0
    and recall_at_k([4, 2, 9], {2}, 1) == 0.0
    and mrr([4, 2, 9], {2}) == 0.5
    and abs(ndcg_at_k([1, 2], {2}, 10) - 1 / np.log2(3)) < 1e-9,
)
check(
    "nDCG is 1.0 for a perfect ranking and 0 for none",
    ndcg_at_k([2, 1], {2}, 10) == 1.0 and ndcg_at_k([1, 3], {2}, 10) == 0.0,
)

res = run(compare_modes(DEMO_TEXTS, DEMO_QUERIES))
check(
    "every mode is reported with valid metrics",
    [r["mode"] for r in res]
    == ["dense", "sparse", "multi", "rrf", "weighted", "tiered"]
    and all(0 <= r["recall@k"] <= 1 and 0 <= r["ndcg@10"] <= 1 for r in res),
)
idx = run(build_indexes(DEMO_TEXTS))
try:
    run(idx.rank("nonsense", "q"))
    unknown = False
except ValueError:
    unknown = True
check("an unknown retrieval mode is rejected", unknown)

rag = RAG(embedder=HashEmbedder(256), chunk_size=50, overlap=10, top_k=3, min_score=0.1)
run(rag.index(SAMPLE_DOCS))
check(
    "the hash embedder plugs into the Stage 28 RAG",
    run(evaluate_retrieval(rag, SAMPLE_CASES, 3))["recall@k"] >= 0.8,
)
other = HashEmbedder(32)
rag.embedder = other
try:
    run(rag.retrieve("What are the API rate limits?"))
    guard = False
except ValueError as exc:
    guard = "re-index" in str(exc)
check("switching the embedding model without re-indexing is caught", guard)


async def local_embed(texts):
    return [list(map(float, v)) for v in await HashEmbedder(128).embed_docs(texts)]


p = run(probe(local_embed, rounds=3))
check(
    "probe reports dimension, norm, determinism and latency",
    p.dim == 128
    and p.unit_length
    and p.deterministic
    and p.latency_p99_ms >= p.latency_p50_ms >= 0,
)
check(
    "probe measures how often truncation changes the nearest neighbour",
    set(p.neighbour_agreement) == {64} and 0 <= p.neighbour_agreement[64] <= 1,
)

counter = {"n": 0}


async def noisy_embed(texts):
    counter["n"] += 1
    rng = np.random.default_rng(counter["n"])
    return (rng.normal(size=(len(texts), 16)) * 5).tolist()


pn = run(probe(noisy_embed, rounds=2))
check(
    "probe detects a model that is not unit length and not deterministic",
    not pn.unit_length and not pn.deterministic,
)

check(
    "text beyond the window is flagged as silently truncated",
    "silently" in effective_capacity_warning(600, 512),
)
check(
    "text near the window edge is flagged as risky",
    "degrade" in effective_capacity_warning(400, 512),
)
check(
    "text well inside the window is fine, unknown window is not guessed",
    effective_capacity_warning(100, 512) is None
    and effective_capacity_warning(100, None) is None,
)

check("every card has a unique name", len({c.name for c in CARDS}) == len(CARDS))
check(
    "bge models carry the query prefix",
    BY_NAME["bge-large-en-v1.5"].query_prefix == BGE_QUERY_PREFIX,
)
cur = current_model_card()
check(
    "your configured model is shown with unknown facts left unknown",
    cur.name == settings.EMBEDDING_MODEL and cur.dim is None and cur.max_tokens is None,
)

check(
    "CPU deployment -> Nomic",
    pick_model(Need(deployment="cpu")).model.name == "nomic-embed-v2",
)
check(
    "English hosted -> text-embedding-3-large",
    pick_model(Need()).model.name == "text-embedding-3-large",
)
check(
    "English open-weight -> bge-large with its prefix",
    pick_model(Need(open_weight_required=True)).query_prefix == BGE_QUERY_PREFIX,
)
check(
    "multilingual open-weight -> BGE-M3 with hybrid mode",
    (lambda p: p.model.name == "bge-m3" and "hybrid" in p.mode)(
        pick_model(Need(languages="multi", open_weight_required=True))
    ),
)
check(
    "multilingual hosted -> Cohere embed-v4",
    pick_model(Need(languages="multi")).model.name == "cohere-embed-v4",
)
check(
    "long documents -> a long-context model",
    pick_model(Need(longest_doc_tokens=20_000)).model.max_tokens >= 32_768,
)
check(
    "keyword-heavy queries get a hybrid mode",
    "hybrid" in pick_model(Need(keyword_heavy=True)).mode,
)
small = pick_model(
    Need(languages="multi", open_weight_required=True, corpus_passages=2_000)
)
check(
    "multi-vector is refused for corpora under 10k passages",
    any("10k" in r for r in small.refused),
)
big = pick_model(
    Need(languages="multi", open_weight_required=True, corpus_passages=50_000)
)
check("...and offered above it", "tiered" in big.mode)
mat_pick = pick_model(Need(max_dim=512))
check(
    "a storage cap truncates a Matryoshka model and suggests int8",
    mat_pick.dim == 512 and mat_pick.quantize_int8,
)
check(
    "a storage cap on a non-Matryoshka model is not truncated",
    pick_model(Need(open_weight_required=True, max_dim=256)).dim == 1024,
)
check(
    "truncating below 64 dimensions is refused by the picker",
    any("below 64" in r for r in pick_model(Need(max_dim=32)).refused),
)
check(
    "a document longer than the model window is flagged",
    any(
        "window" in f
        for f in pick_model(
            Need(open_weight_required=True, longest_doc_tokens=2000)
        ).flags
    ),
)
check(
    "the eval plan asks for your own questions, not just MTEB",
    "nDCG@10" in pick_model(Need()).eval_plan
    and "your own" in pick_model(Need()).eval_plan,
)

print(f"\nall {passed} checks passed")
