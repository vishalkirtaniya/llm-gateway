"""Stage 34 - Hybrid retrieval: BM25 + dense + reciprocal rank fusion (Phase 19, Lesson 65).

BM25, DenseIndex and weighted RRF already exist from Stage 32 (retrieval.py); this stage adds what the lesson
asks for on top of them: field-weighted documents (a title match counts more than a body match), per-modality
weights, provenance on every fused hit (which retriever voted for it, at what rank), de-duplication by document
rather than by chunk, an offline hash embedder, and the RRF-k sweep.

Run the demo: python -m app.rag.hybrid_fusion
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import settings
from .retrieval import BM25, DenseIndex, Ranking, reciprocal_rank_fusion, tokenize


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    body: str


@dataclass(frozen=True)
class Found:
    doc: Doc
    score: float
    bm25_rank: Optional[int] = None  # 1-based rank in each list; None = that retriever did not return it
    dense_rank: Optional[int] = None


def weighted_text(doc: Doc, title_weight: int = 3) -> str:
    """Field weighting by repetition at index time (the lesson's trick): the scoring math stays plain BM25."""
    if title_weight < 0:
        raise ValueError("title_weight must be >= 0")
    return " ".join([doc.title] * title_weight + [doc.body])


class HashEmbedder:
    """The lesson's deterministic mock embedding as a Stage 28 embedder: same text -> same vector, no network.
    It hashes tokens (and character pairs) into `dim` buckets, so it only 'understands' shared spelling."""

    def __init__(self, dim: int = 96):
        self.dim = dim

    async def fit(self, texts: Sequence[str]) -> None:
        return None

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            h = 0
            for ch in tok:
                h = ((h * 1315423911) ^ ord(ch)) & 0xFFFFFFFF
            vec[h % self.dim] += 1.0
            vec[(h >> 7) % self.dim] += 0.5
            for a, b in zip(tok, tok[1:]):
                vec[((ord(a) * 31 + ord(b)) & 0xFFFFFFFF) % self.dim] += 0.25
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    async def embed_docs(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    async def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class HybridIndex:
    def __init__(
        self,
        docs: Sequence[Doc],
        embedder: Any = None,
        k1: Optional[float] = None,
        b: Optional[float] = None,
        title_weight: int = 3,
        rrf_k: Optional[int] = None,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ):
        if not docs:
            raise ValueError("HybridIndex needs at least one document")
        if bm25_weight < 0 or dense_weight < 0:
            raise ValueError("modality weights must be >= 0")
        self.docs = list(docs)
        self.bm25 = BM25(
            [weighted_text(d, title_weight) for d in self.docs],
            settings.BM25_K1 if k1 is None else k1,
            settings.BM25_B if b is None else b,
        )
        self.dense = DenseIndex(embedder or HashEmbedder())
        self.rrf_k = rrf_k or settings.RRF_K
        self.weights = (bm25_weight, dense_weight)
        self._built = False

    async def build(self) -> "HybridIndex":
        await self.dense.build([f"{d.title}\n{d.body}" for d in self.docs])
        self._built = True
        return self

    def _found(self, ranking: Ranking, bm25: Dict[int, int], dense: Dict[int, int]) -> List[Found]:
        return [Found(self.docs[i], s, bm25.get(i), dense.get(i)) for s, i in ranking]

    async def search(
        self, query: str, k_each: int = 10, k_out: int = 5, dedupe: bool = True
    ) -> Dict[str, List[Found]]:
        """{'bm25': ..., 'dense': ..., 'fused': ...}. Fused hits carry both ranks, so a reranker can see who voted.
        dedupe=True keeps one hit per doc_id (the best chunk), which matters when several chunks share a document."""
        if not self._built:
            await self.build()
        sparse = self.bm25.rank(query, k_each)
        dense = await self.dense.rank(query, k_each)
        s_rank = {i: r for r, (_, i) in enumerate(sparse, 1)}
        d_rank = {i: r for r, (_, i) in enumerate(dense, 1)}
        fused = reciprocal_rank_fusion([sparse, dense], self.rrf_k, self.weights)
        out = self._found(fused, s_rank, d_rank)
        if dedupe:
            seen: Set[str] = set()
            out = [f for f in out if not (f.doc.doc_id in seen or seen.add(f.doc.doc_id))]
        return {
            "bm25": self._found(sparse, s_rank, {}),
            "dense": self._found(dense, {}, d_rank),
            "fused": out[:k_out],
        }


async def sweep_rrf_k(
    index: HybridIndex,
    cases: Sequence[Tuple[str, Set[str]]],
    ks: Sequence[int] = (10, 30, 60, 100, 200),
    top: int = 3,
) -> Dict[int, float]:
    """Hit rate at `top` (share of queries with a relevant doc in the top `top`) for each RRF k.
    cases = [(query, {relevant doc_ids})]. On a corpus this small several k values tie: that is a finding, not a bug."""
    original = index.rrf_k
    try:
        result: Dict[int, float] = {}
        for k in ks:
            index.rrf_k = k
            hits = 0.0
            for query, relevant in cases:
                fused = (await index.search(query, k_out=top))["fused"]
                hits += any(f.doc.doc_id in relevant for f in fused[:top])
            result[k] = round(hits / len(cases), 4) if cases else 0.0
        return result
    finally:
        index.rrf_k = original


CORPUS = [
    Doc("d1", "AbortMultipartOnFail", "Aborts an in-flight S3 multipart upload and decrements the per-bucket retry budget when the upload fails. Wired into the central retry budget configuration."),
    Doc("d2", "Uploading large files", "When you upload a large file the storage service splits it into parts. The client must track each part. If the network drops the partial upload can be resumed or cancelled depending on the resume window. Cancelled uploads do not block subsequent attempts."),
    Doc("d3", "Per-bucket budgets", "Each storage bucket carries a retry budget that limits how often a failed operation can be retried within a window. Budget exhaustion triggers a cooldown period."),
    Doc("d4", "check_permission", "Authorization is centralized in the check_permission function which evaluates a policy against the principal, the resource, and the action. Both human users and service accounts pass through the same function."),
    Doc("d5", "Policy engine", "The policy engine wraps an Open Policy Agent runtime and exposes evaluate. Cached for a configured TTL to amortize repeated lookups."),
    Doc("d6", "Search ranking", "Production search engines combine lexical and semantic retrieval through a rank fusion step. The fusion is rank-based, not score-based, so the two modalities can be combined without per-corpus calibration."),
    Doc("d7", "Index sizing", "The vector index sits in memory. Plan for 1 KB per vector at 256 dimensions in float32 and add a small overhead for the graph structure."),
]
QUERIES = [
    ("AbortMultipartOnFail", {"d1"}),
    ("how do we handle cancelled uploads", {"d2"}),
    ("centralized authorization for service accounts", {"d4"}),
]


def _rank_of(found: List[Found], doc_id: str) -> str:
    return next((str(r) for r, f in enumerate(found, 1) if f.doc.doc_id == doc_id), "-")


async def _demo() -> None:
    index = await HybridIndex(CORPUS).build()
    for query, relevant in QUERIES:
        got = await index.search(query, k_each=7)
        target = next(iter(relevant))
        print(f"{query!r}: {target} is bm25 #{_rank_of(got['bm25'], target)}, dense #{_rank_of(got['dense'], target)}, fused #{_rank_of(got['fused'], target)}")
    print("hit rate@3 by RRF k:", await sweep_rrf_k(index, QUERIES))


if __name__ == "__main__":
    asyncio.run(_demo())
