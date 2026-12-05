"""Stage 30 - Embedding models: dense, sparse, multi-vector, Matryoshka, and how to choose.

What the lesson says to pick between, built so you can SEE each trade-off offline:

    HashEmbedder        dense baseline (the lesson's hashing trick); same interface as Stage 28
    MatryoshkaEmbedder  truncate + re-normalize, refusing the dimensions the lesson says to refuse
    quantize_int8       4x smaller vectors, with the ranking damage measured
    SparseIndex         weighted bag of words (lexical matching)
    MultiVectorIndex    one vector per token, MaxSim scoring (ColBERT-style)
    rrf_fuse / weighted_fuse / tiered_search   the three-tier pattern
    PrefixedEmbedder    query/document prefixes (a 3-5 point recall gap if forgotten)
    probe               measure YOUR embedding model: dimension, norm, latency tail, Matryoshka behaviour
    ModelCard / pick_model   the lesson's decision table, with its refusals
    compare_modes       recall@k, MRR and nDCG@10 per mode on your own questions

Run:  python -m app.rag.embedding_models
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np

from ..config import settings
from ..foundation.embeddings import normalize
from .rag_pipeline import STOP, tokens

# 1. Dense baseline: the hashing trick (signed, so unrelated words tend to cancel)


def hash_token(token: str, dim: int, seed: int = 0) -> int:
    return (
        int.from_bytes(hashlib.md5(f"{seed}:{token}".encode()).digest()[:4], "big")
        % dim
    )


class HashEmbedder:
    """Noisy and not competitive with a transformer, but it has the right shape:
    tokenize -> vector -> normalize -> dot product. Drops into `RAG(embedder=...)`."""

    name = "hash"

    def __init__(self, dim: int = 256, drop_stop: bool = True):
        self.dim, self.drop_stop = dim, drop_stop

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens(text):
            if self.drop_stop and tok in STOP:
                continue
            v[hash_token(tok, self.dim)] += (
                1.0 if hash_token(tok, 2, seed=1) == 1 else -1.0
            )
        return v

    async def fit(self, texts: Sequence[str]) -> None:
        return None

    async def embed_docs(self, texts: Sequence[str]) -> np.ndarray:
        return (
            normalize(np.vstack([self._vec(t) for t in texts]))
            if texts
            else np.zeros((0, self.dim), dtype=np.float32)
        )

    async def embed_query(self, text: str) -> np.ndarray:
        return normalize(self._vec(text))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"cosine: dimension mismatch {a.shape[0]} vs {b.shape[0]}")
    return float(a @ b)


# 2. Matryoshka truncation and quantization (the storage levers)

MIN_SAFE_DIM = 64


def truncate(vectors: np.ndarray, dim: int) -> np.ndarray:
    """Keep the first `dim` values and RE-NORMALIZE (forgetting this silently breaks cosine)."""
    if dim <= 0 or dim > vectors.shape[-1]:
        raise ValueError(f"cannot truncate {vectors.shape[-1]} dimensions to {dim}")
    return normalize(vectors[..., :dim])


class MatryoshkaEmbedder:
    """Wrap any embedder and truncate BOTH documents and queries to the same dimension.
    Only helps for models trained for it (OpenAI text-3, Cohere v4, Voyage-4, Nomic v1.5+...)."""

    def __init__(self, inner: Any, dim: int, validated: bool = False):
        if dim < MIN_SAFE_DIM and not validated:
            raise ValueError(
                f"refusing to truncate below {MIN_SAFE_DIM} dimensions without validation on your own eval set (validated=True)"
            )
        self.inner, self.dim, self.name = (
            inner,
            dim,
            f"{getattr(inner, 'name', 'model')}@{dim}",
        )

    async def fit(self, texts: Sequence[str]) -> None:
        await self.inner.fit(texts)

    async def embed_docs(self, texts: Sequence[str]) -> np.ndarray:
        return truncate(await self.inner.embed_docs(texts), self.dim)

    async def embed_query(self, text: str) -> np.ndarray:
        return truncate(await self.inner.embed_query(text), self.dim)


def index_bytes(n_vectors: int, dim: int, bytes_per_value: int = 4) -> int:
    return n_vectors * dim * bytes_per_value


def quantize_int8(vectors: np.ndarray) -> Tuple[np.ndarray, float]:
    """Symmetric int8: 4x smaller than float32. Returns (codes, scale)."""
    scale = float(np.abs(vectors).max()) or 1.0
    return np.round(vectors / scale * 127).astype(np.int8), scale


def dequantize(codes: np.ndarray, scale: float) -> np.ndarray:
    return normalize(codes.astype(np.float32) / 127 * scale)


class PrefixedEmbedder:
    """Some models need a different prefix for queries than for documents. Forgetting the
    query prefix costs 3-5 points of recall (bge-* wants the 'Represent this sentence...' line)."""

    def __init__(self, inner: Any, query_prefix: str = "", doc_prefix: str = ""):
        self.inner, self.query_prefix, self.doc_prefix = inner, query_prefix, doc_prefix
        self.name = getattr(inner, "name", "model")

    async def fit(self, texts: Sequence[str]) -> None:
        await self.inner.fit(texts)

    async def embed_docs(self, texts: Sequence[str]) -> np.ndarray:
        return await self.inner.embed_docs([self.doc_prefix + t for t in texts])

    async def embed_query(self, text: str) -> np.ndarray:
        return await self.inner.embed_query(self.query_prefix + text)


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# 3. Sparse, multi-vector, fusion

Ranking = List[Tuple[float, int]]  # (score, doc index), best first


class SparseIndex:
    """Lexical matching with term weights. (A learned SPLADE model produces the weights with a
    transformer; counting words is the offline stand-in. Stage 32 adds BM25.)"""

    def __init__(self, texts: Sequence[str], drop_stop: bool = True):
        self.drop_stop = drop_stop
        self.docs = [self._bag(t) for t in texts]

    def _bag(self, text: str) -> Counter:
        return Counter(t for t in tokens(text) if not (self.drop_stop and t in STOP))

    def search(self, query: str, k: int = 5) -> Ranking:
        q = self._bag(query)
        scored = [
            (float(sum(w * d.get(t, 0) for t, w in q.items())), i)
            for i, d in enumerate(self.docs)
        ]
        return sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))[:k]


def token_vectors(text: str, dim: int = 128) -> np.ndarray:
    toks = [t for t in tokens(text) if t not in STOP] or ["_"]
    out = np.zeros((len(toks), dim), dtype=np.float32)
    for r, t in enumerate(toks):
        out[r, hash_token(t, dim)] = 1.0 if hash_token(t, 2, seed=1) == 1 else -1.0
    return out


def maxsim(q: np.ndarray, d: np.ndarray) -> float:
    """Late interaction: each query token finds its best document token; sum the best matches."""
    return float((q @ d.T).max(axis=1).sum())


class MultiVectorIndex:
    """One vector per token. Bigger index and slower scoring than dense; better on long or specialised queries."""

    def __init__(self, texts: Sequence[str], dim: int = 128):
        self.dim = dim
        self.docs = [token_vectors(t, dim) for t in texts]

    def search(
        self, query: str, k: int = 5, candidates: Optional[Sequence[int]] = None
    ) -> Ranking:
        q = token_vectors(query, self.dim)
        ids = range(len(self.docs)) if candidates is None else candidates
        scored = [(maxsim(q, self.docs[i]), i) for i in ids]
        return sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))[:k]

    def stored_values(self) -> int:
        return sum(d.size for d in self.docs)


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> List[Tuple[int, float]]:
    """Reciprocal rank fusion: only ranks matter, so scores from different systems never need calibrating."""
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def weighted_fuse(
    score_lists: Sequence[Ranking], weights: Sequence[float]
) -> List[Tuple[int, float]]:
    """BGE-M3 style weighted sum. Each mode is min-max scaled first, because raw scores live on different scales."""
    if len(score_lists) != len(weights):
        raise ValueError("one weight per mode")
    total: Dict[int, float] = {}
    for ranking, w in zip(score_lists, weights):
        if not ranking:
            continue
        lo, hi = min(s for s, _ in ranking), max(s for s, _ in ranking)
        for s, i in ranking:
            total[i] = total.get(i, 0.0) + w * (
                (s - lo) / (hi - lo) if hi > lo else 1.0
            )
    return sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class Indexes:
    texts: List[str]
    embedder: Any
    matrix: np.ndarray
    sparse: SparseIndex
    multi: MultiVectorIndex

    async def dense(self, query: str, k: int = 5) -> Ranking:
        q = await self.embedder.embed_query(query)
        scores = self.matrix @ q
        return [
            (float(scores[i]), int(i))
            for i in np.argsort(scores)[::-1][:k]
            if scores[i] > 0
        ]

    async def rank(
        self, mode: str, query: str, k: int = 3, first_pass: int = 50
    ) -> List[int]:
        if mode == "dense":
            return [i for _, i in await self.dense(query, k)]
        if mode == "sparse":
            return [i for _, i in self.sparse.search(query, k)]
        if mode == "multi":
            return [i for _, i in self.multi.search(query, k)]
        dense, sparse = (
            await self.dense(query, first_pass),
            self.sparse.search(query, first_pass),
        )
        if mode == "rrf":
            return [
                i
                for i, _ in rrf_fuse([[i for _, i in dense], [i for _, i in sparse]])[
                    :k
                ]
            ]
        if mode == "weighted":
            return [
                i
                for i, _ in weighted_fuse(
                    [dense, sparse, self.multi.search(query, first_pass)],
                    [0.4, 0.2, 0.4],
                )[:k]
            ]
        if mode == "tiered":  # fast first pass, recall boost, precision rerank
            pool = [
                i
                for i, _ in rrf_fuse([[i for _, i in dense], [i for _, i in sparse]])[
                    :first_pass
                ]
            ]
            return [i for _, i in self.multi.search(query, k, candidates=pool)]
        raise ValueError(f"unknown mode {mode!r}")


async def build_indexes(texts: Sequence[str], embedder: Any = None) -> Indexes:
    embedder = embedder or HashEmbedder()
    await embedder.fit(list(texts))
    return Indexes(
        list(texts),
        embedder,
        await embedder.embed_docs(list(texts)),
        SparseIndex(texts),
        MultiVectorIndex(texts),
    )


# 4. Metrics


def recall_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    return 1.0 if relevant & set(ranked[:k]) else 0.0


def mrr(ranked: Sequence[int], relevant: Set[int]) -> float:
    for r, i in enumerate(ranked, 1):
        if i in relevant:
            return 1.0 / r
    return 0.0


def ndcg_at_k(ranked: Sequence[int], relevant: Set[int], k: int = 10) -> float:
    dcg = sum(
        1.0 / math.log2(r + 1) for r, i in enumerate(ranked[:k], 1) if i in relevant
    )
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


async def compare_modes(
    texts: Sequence[str],
    queries: Sequence[Tuple[str, Set[int]]],
    k: int = 3,
    embedder: Any = None,
    modes: Sequence[str] = ("dense", "sparse", "multi", "rrf", "weighted", "tiered"),
) -> List[Dict[str, Any]]:
    idx = await build_indexes(texts, embedder)
    rows = []
    for mode in modes:
        rec, rr, nd = [], [], []
        for q, gold in queries:
            ranked = await idx.rank(mode, q, max(k, 10))
            rec.append(recall_at_k(ranked, gold, k))
            rr.append(mrr(ranked, gold))
            nd.append(ndcg_at_k(ranked, gold, 10))
        n = len(queries) or 1
        rows.append(
            {
                "mode": mode,
                "recall@k": round(sum(rec) / n, 4),
                "mrr": round(sum(rr) / n, 4),
                "ndcg@10": round(sum(nd) / n, 4),
            }
        )
    return rows


async def dimension_sweep(
    texts: Sequence[str],
    queries: Sequence[Tuple[str, Set[int]]],
    dims: Sequence[int],
    full_dim: int = 256,
    k: int = 3,
) -> List[Dict[str, Any]]:
    """Truncate the same embedder to smaller sizes. A non-Matryoshka model degrades fast: that is the lesson's warning."""
    rows = []
    for d in dims:
        emb = MatryoshkaEmbedder(HashEmbedder(full_dim), d, validated=True)
        r = (await compare_modes(texts, queries, k, emb, modes=("dense",)))[0]
        rows.append(
            {
                "dim": d,
                "bytes_per_vector": d * 4,
                "recall@k": r["recall@k"],
                "mrr": r["mrr"],
            }
        )
    return rows


async def quantization_report(
    texts: Sequence[str], queries: Sequence[Tuple[str, Set[int]]], k: int = 3
) -> Dict[str, Any]:
    emb = HashEmbedder()
    idx = await build_indexes(texts, emb)
    codes, scale = quantize_int8(idx.matrix)
    qmat = dequantize(codes, scale)
    agree = 0
    for q, _ in queries:
        v = await emb.embed_query(q)
        agree += list(np.argsort(idx.matrix @ v)[::-1][:k]) == list(
            np.argsort(qmat @ v)[::-1][:k]
        )
    return {
        "float32_bytes": idx.matrix.nbytes,
        "int8_bytes": codes.nbytes,
        "top_k_unchanged": round(agree / (len(queries) or 1), 4),
    }


# 5. Probe YOUR model (the OpenRouter one) instead of trusting a leaderboard

EmbedFn = Callable[[list], Awaitable[list]]

PROBE_TEXTS = [
    "Apple released the first iPhone in 2007.",
    "The iPhone was announced at Macworld by Steve Jobs.",
    "Android is a mobile operating system from Google.",
    "The first iPod arrived in 2001.",
    "Fraud is wrongful deception for financial gain.",
    "Section 420 of the Indian Penal Code covers cheating.",
    "Rate limits return HTTP 429 with a Retry-After header.",
    "Backups are performed every six hours and kept for thirty days.",
]


@dataclass
class Probe:
    dim: int
    mean_norm: float
    unit_length: bool
    deterministic: bool
    latency_p50_ms: float
    latency_p99_ms: float
    neighbour_agreement: Dict[int, float] = field(
        default_factory=dict
    )  # truncated dim -> share of top-1 neighbours unchanged


def _percentile(values: List[float], p: float) -> float:
    ordered = sorted(values)
    return (
        ordered[min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1)]
        if ordered
        else 0.0
    )


def _nearest(matrix: np.ndarray) -> List[int]:
    sims = matrix @ matrix.T
    np.fill_diagonal(sims, -np.inf)
    return [int(i) for i in sims.argmax(axis=1)]


async def probe(
    embed_fn: EmbedFn,
    texts: Sequence[str] = PROBE_TEXTS,
    rounds: int = 5,
    truncate_to: Sequence[int] = (256, 128, 64),
) -> Probe:
    timings, first, second = [], None, None
    for r in range(rounds):
        t0 = time.perf_counter()
        vecs = np.array(await embed_fn(list(texts)), dtype=np.float32)
        timings.append((time.perf_counter() - t0) * 1000)
        if r == 0:
            first = vecs
        elif r == 1:
            second = vecs
    norms = np.linalg.norm(first, axis=1)
    full_nn = _nearest(normalize(first))
    agreement = {
        d: round(
            sum(a == b for a, b in zip(full_nn, _nearest(truncate(first, d))))
            / len(full_nn),
            4,
        )
        for d in truncate_to
        if d < first.shape[1]
    }
    return Probe(
        dim=int(first.shape[1]),
        mean_norm=round(float(norms.mean()), 4),
        unit_length=bool(np.allclose(norms, 1.0, atol=1e-3)),
        deterministic=bool(
            second is not None and np.allclose(first, second, atol=1e-4)
        ),
        latency_p50_ms=round(_percentile(timings, 0.5), 2),
        latency_p99_ms=round(_percentile(timings, 0.99), 2),
        neighbour_agreement=agreement,
    )


def effective_capacity_warning(
    n_tokens: int, max_tokens: Optional[int], safe_share: float = 0.65
) -> Optional[str]:
    """Real capacity is often 60-70% of the advertised maximum, and most models truncate silently."""
    if max_tokens is None:
        return None
    if n_tokens > max_tokens:
        return f"{n_tokens} tokens exceed the {max_tokens}-token window: the tail is silently cut off"
    if n_tokens > max_tokens * safe_share:
        return f"{n_tokens} tokens is over {safe_share:.0%} of the {max_tokens}-token window: quality may degrade"
    return None


# 6. Model cards and the picker (figures from the course material: verify on each model card)


@dataclass(frozen=True)
class ModelCard:
    name: str
    provider: str
    dim: Optional[int]
    matryoshka: bool
    max_tokens: Optional[int]
    modes: FrozenSet[str]
    open_weight: bool
    multilingual: bool
    query_prefix: str = ""
    notes: str = ""


D, S, M = "dense", "sparse", "multi"
CARDS: List[ModelCard] = [
    ModelCard(
        "text-embedding-3-small",
        "OpenAI",
        1536,
        True,
        None,
        frozenset({D}),
        False,
        False,
        notes="best price/performance for most uses",
    ),
    ModelCard(
        "text-embedding-3-large",
        "OpenAI",
        3072,
        True,
        None,
        frozenset({D}),
        False,
        False,
        notes="truncatable to 256/512/1024",
    ),
    ModelCard(
        "gemini-embedding-2",
        "Google",
        3072,
        True,
        8192,
        frozenset({D}),
        False,
        True,
        notes="topped MTEB retrieval in early 2026",
    ),
    ModelCard(
        "voyage-4",
        "Voyage AI",
        2048,
        True,
        None,
        frozenset({D}),
        False,
        False,
        notes="domain variants; asymmetric query/document paths",
    ),
    ModelCard(
        "cohere-embed-v4",
        "Cohere",
        1024,
        True,
        128_000,
        frozenset({D}),
        False,
        True,
        notes="strong multilingual, very long context",
    ),
    ModelCard(
        "bge-m3",
        "BAAI",
        1024,
        False,
        8192,
        frozenset({D, S, M}),
        True,
        True,
        notes="dense + sparse + multi-vector from one model",
    ),
    ModelCard(
        "qwen3-embedding-8b",
        "Alibaba",
        4096,
        True,
        32_768,
        frozenset({D}),
        True,
        True,
        notes="top open-weight retrieval score, long context",
    ),
    ModelCard(
        "bge-large-en-v1.5",
        "BAAI",
        1024,
        False,
        512,
        frozenset({D}),
        True,
        False,
        query_prefix=BGE_QUERY_PREFIX,
        notes="needs the query prefix",
    ),
    ModelCard(
        "bge-small-en-v1.5",
        "BAAI",
        384,
        False,
        512,
        frozenset({D}),
        True,
        False,
        query_prefix=BGE_QUERY_PREFIX,
        notes="small baseline",
    ),
    ModelCard(
        "nomic-embed-v2",
        "Nomic",
        None,
        True,
        None,
        frozenset({D}),
        True,
        True,
        notes="137M-parameter MoE: runs on CPU",
    ),
    ModelCard(
        "all-MiniLM-L6-v2",
        "Sentence Transformers",
        384,
        False,
        None,
        frozenset({D}),
        True,
        False,
        notes="prototyping baseline",
    ),
]
BY_NAME = {c.name: c for c in CARDS}


def current_model_card() -> ModelCard:
    """Your configured model. Unknown facts stay None: run `probe` to measure them, read the model card for the rest."""
    return ModelCard(
        settings.EMBEDDING_MODEL or "(unset)",
        "OpenRouter",
        None,
        False,
        None,
        frozenset({D}),
        False,
        False,
        query_prefix=settings.EMBED_QUERY_PREFIX,
        notes="dimension, window and prefix not known here: probe() and read the model card",
    )


@dataclass(frozen=True)
class Need:
    languages: str = "en"  # "en" | "multi"
    deployment: str = "cloud"  # "cloud" | "on_prem" | "cpu"
    open_weight_required: bool = False
    corpus_passages: int = 0
    longest_doc_tokens: int = 0
    max_dim: Optional[int] = None  # storage budget expressed as a dimension cap
    keyword_heavy: bool = False


@dataclass
class Pick:
    model: ModelCard
    dim: Optional[int]
    mode: str
    query_prefix: str
    eval_plan: str
    quantize_int8: bool = False
    flags: List[str] = field(default_factory=list)
    refused: List[str] = field(default_factory=list)


def pick_model(need: Need) -> Pick:
    flags: List[str] = []
    refused: List[str] = []
    long_docs = need.longest_doc_tokens > 8000
    if need.deployment == "cpu":
        card = BY_NAME["nomic-embed-v2"]
    elif long_docs:
        pool = (
            [BY_NAME["qwen3-embedding-8b"]]
            if need.open_weight_required
            else [BY_NAME["cohere-embed-v4"], BY_NAME["qwen3-embedding-8b"]]
        )
        card = pool[0]
    elif need.languages == "multi":
        card = (
            BY_NAME["bge-m3"]
            if (need.open_weight_required or need.deployment == "on_prem")
            else BY_NAME["cohere-embed-v4"]
        )
    elif need.open_weight_required or need.deployment == "on_prem":
        card = BY_NAME["bge-large-en-v1.5"]
    else:
        card = BY_NAME["text-embedding-3-large"]
    if card.max_tokens and need.longest_doc_tokens > card.max_tokens:
        flags.append(
            f"longest document ({need.longest_doc_tokens} tokens) exceeds {card.name}'s {card.max_tokens}-token window: chunk first (Stage 29)"
        )
    dim = card.dim
    int8 = False
    if need.max_dim is not None and dim and need.max_dim < dim:
        if not card.matryoshka:
            flags.append(
                f"{card.name} is not trained for Matryoshka truncation: cutting {dim} to {need.max_dim} degrades sharply; quantize to int8 instead"
            )
            int8 = True
        elif need.max_dim < MIN_SAFE_DIM:
            refused.append(
                f"refusing to truncate below {MIN_SAFE_DIM} dimensions without validation on your own eval set"
            )
        else:
            dim = need.max_dim
            int8 = True
            flags.append(
                f"truncated {card.dim} -> {dim}; validate recall on your eval set"
            )
    mode = "dense"
    if need.keyword_heavy or S in card.modes:
        mode = "hybrid (dense + sparse, RRF)"
    if M in card.modes and need.corpus_passages >= 10_000:
        mode = "tiered (dense + sparse, multi-vector rerank)"
    elif need.corpus_passages and need.corpus_passages < 10_000:
        refused.append(
            "multi-vector / ColBERT skipped: the overhead is not justified under 10k passages"
        )
    plan = "MTEB tasks close to your domain, then a held-out question set from your own documents scored with nDCG@10 (and recall@5)"
    return Pick(card, dim, mode, card.query_prefix, plan, int8, flags, refused)


# 7. Demo

DEMO_TEXTS = [
    "Apple released the first iPhone on June 29, 2007.",
    "Macworld 2007 featured the iPhone announcement by Steve Jobs.",
    "Android launched in 2008 as Google's mobile operating system.",
    "The first iPod was released by Apple in 2001.",
    "Fraud refers to wrongful or criminal deception for financial gain.",
    "Section 420 of the Indian Penal Code covers cheating.",
]
DEMO_QUERIES: List[Tuple[str, Set[int]]] = [
    ("When was the first iPhone released?", {0}),
    ("Who announced the iPhone at Macworld?", {1}),
    ("When did Android launch?", {2}),
    ("iPod release year", {3}),
    ("What is fraud?", {4}),
    ("Which law covers cheating?", {5}),
]


async def _demo() -> None:
    print(
        "modes on six passages and six questions (offline hash embedder; a real model changes the numbers, not the code):"
    )
    for r in await compare_modes(DEMO_TEXTS, DEMO_QUERIES):
        print(
            f"  {r['mode']:<9} recall@3={r['recall@k']:<6} mrr={r['mrr']:<7} ndcg@10={r['ndcg@10']}"
        )
    print(
        "\nMatryoshka-style truncation of a NON-Matryoshka embedder (watch it degrade):"
    )
    for r in await dimension_sweep(DEMO_TEXTS, DEMO_QUERIES, [256, 128, 64, 32, 16]):
        print(
            f"  dim={r['dim']:<4} {r['bytes_per_vector']:>5} bytes/vector  recall@3={r['recall@k']}  mrr={r['mrr']}"
        )
    print("\nint8 quantization:", await quantization_report(DEMO_TEXTS, DEMO_QUERIES))
    print(
        f"\nstorage: 100M vectors at 3072 dims float32 = {index_bytes(100_000_000, 3072) / 1e12:.2f} TB; truncated to 768 and int8 = {index_bytes(100_000_000, 768, 1) / 1e12:.2f} TB"
    )

    async def local_embed(texts: list) -> list:
        return [list(map(float, v)) for v in await HashEmbedder().embed_docs(texts)]

    p = await probe(local_embed)
    print(
        f"\nprobe of a stand-in model: dim={p.dim} unit_length={p.unit_length} deterministic={p.deterministic} p50={p.latency_p50_ms}ms p99={p.latency_p99_ms}ms neighbours kept after truncation={p.neighbour_agreement}"
    )
    print(
        f"\nyour configured model: {current_model_card().name} (run probe(chat.embed) with your key to measure it)"
    )
    pick = pick_model(
        Need(
            languages="multi", deployment="on_prem", corpus_passages=2_000, max_dim=512
        )
    )
    print(
        f"\npicker for multilingual, on-prem, 2k passages, 512-dim budget: {pick.model.name}, dim={pick.dim}, mode={pick.mode}"
    )
    for line in pick.flags + pick.refused:
        print("  -", line)


def main(argv: Optional[List[str]] = None) -> int:
    asyncio.run(_demo())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
