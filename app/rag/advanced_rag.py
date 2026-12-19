"""Stage 33 - Advanced RAG (Phase 11, Lesson 07).

BM25, rank fusion, reranking and HyDE come from Stage 32; parent-child chunking from Stage 29.
This stage adds what was missing:
  - metadata filtering BEFORE ranking
  - query transformation: multi-query, step-back, HyDE, fused by rank
  - a claim-level faithfulness check that also verifies numbers

Run the demo: python -m app.rag.advanced_rag
"""

from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..config import settings
from .chunking_strategies import split_sentences
from .rag_pipeline import RAG, SAMPLE_DOCS, STOP, Hit, VectorStore, tokens
from .retrieval import CoverageReranker, HybridRetriever, hyde_text

Complete = Callable[[str, str, int], Awaitable[str]]  # (system, user, max_tokens) -> text
Metadata = Mapping[str, Mapping[str, Any]]  # source -> {"category": ..., ...}

TRANSFORMS = ("none", "multi_query", "step_back", "hyde")

_PROMPTS = {
    "multi_query": "Rewrite the question as {n} different search queries, one per line. No numbering, no preamble.",
    "step_back": "Write one broader, more general version of the question. Reply with the question only.",
}
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


async def transform_query(query: str, mode: str, complete: Optional[Complete]) -> List[str]:
    """Queries to search with. The original is always first, so a bad rewrite cannot lose it,
    and any model failure falls back to the original alone."""
    if mode not in TRANSFORMS:
        raise ValueError(f"unknown transform {mode!r}; choose from {TRANSFORMS}")
    if mode == "none" or complete is None:
        return [query]
    if mode == "hyde":
        hypo = await hyde_text(query, complete)
        return [query] if hypo == query else [query, hypo]
    limit = settings.QUERY_VARIANTS if mode == "multi_query" else 1
    try:
        raw = await complete(_PROMPTS[mode].format(n=limit), query, 200)
    except Exception:
        return [query]
    extra: List[str] = []
    for line in raw.splitlines():
        line = _BULLET.sub("", line).strip()
        if line and line.lower() != query.lower() and line not in extra:
            extra.append(line)
    return [query, *extra[:limit]]


def matches(meta: Mapping[str, Any], where: Mapping[str, Any]) -> bool:
    """Every condition must hold. A list/set/tuple value means 'any of these'."""
    for key, want in where.items():
        if key not in meta:
            return False
        allowed = want if isinstance(want, (list, set, tuple)) else (want,)
        if meta[key] not in allowed:
            return False
    return True


class AdvancedRetriever:
    """`rag.retriever = AdvancedRetriever(rag, ...)`: filter -> transform -> hybrid search -> fuse -> rerank.

    Filtering happens before ranking, so excluded chunks never take a place in the candidate pool.
    Note: with a transform on, a rewrite can match something the original would not, which weakens abstention."""

    def __init__(
        self,
        rag: RAG,
        metadata: Optional[Metadata] = None,
        where: Optional[Mapping[str, Any]] = None,
        transform: str = "none",
        complete: Optional[Complete] = None,
        reranker: Any = None,
        min_sparse: Optional[float] = None,
    ):
        if transform not in TRANSFORMS:
            raise ValueError(f"unknown transform {transform!r}; choose from {TRANSFORMS}")
        self.rag, self.metadata, self.where = rag, metadata or {}, where
        self.transform, self.complete, self.reranker = transform, complete, reranker
        self.min_sparse = min_sparse

    def _view(self) -> Any:
        """The RAG as HybridRetriever sees it, narrowed to the chunks that pass the filter."""
        if not self.where:
            return self.rag
        store = self.rag.store
        keep = [
            i for i, c in enumerate(store.chunks)
            if matches(self.metadata.get(c.source, {}), self.where)
        ]
        narrowed = VectorStore()
        if keep:
            narrowed.set([store.chunks[i] for i in keep], store.matrix[keep])
        return SimpleNamespace(store=narrowed, embedder=self.rag.embedder, min_score=self.rag.min_score)

    async def __call__(self, question: str, k: int) -> List[Hit]:
        search = HybridRetriever(self._view(), min_sparse=self.min_sparse)
        pool = max(settings.RETRIEVAL_POOL, k)
        queries = await transform_query(question, self.transform, self.complete)
        scores: Dict[Any, float] = {}
        found: Dict[Any, Hit] = {}
        for query in queries:
            for rank, hit in enumerate(await search(query, pool)):
                scores[hit.chunk] = scores.get(hit.chunk, 0.0) + 1.0 / (settings.RRF_K + rank + 1)
                found.setdefault(hit.chunk, hit)
        ordered = sorted(scores, key=lambda c: -scores[c])[:pool]
        if self.reranker is not None and ordered:
            # Always rerank against what the user actually asked, never a rewrite.
            rs = await self.reranker.score(question, [c.text for c in ordered])
            if rs is not None and len(rs) == len(ordered):
                scores = dict(zip(ordered, rs))
                ordered = sorted(ordered, key=lambda c: -scores[c])
        return [Hit(c, round(float(scores[c]), 4)) for c in ordered[:k]]


_CITATION = re.compile(r"\[\d+\]")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text: str) -> set:
    return set(_NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text)))


def check_claims(answer: str, context: Sequence[str]) -> Tuple[float, List[str]]:
    """(share of grounded sentences, ungrounded sentences). A sentence is grounded when enough of its
    content words AND every number in it appear in the context. This is a word-level proxy: it does not
    catch negation or a real number attached to the wrong thing; that needs an LLM judge."""
    joined = " ".join(context)
    words, numbers = set(tokens(joined)), _numbers(joined)
    sentences = [s for s in split_sentences(_CITATION.sub("", answer)) if s.strip()]
    if not sentences:
        return 0.0, []
    bad = []
    for sentence in sentences:
        content = [w for w in tokens(sentence) if w not in STOP]
        overlap = sum(w in words for w in content) / len(content) if content else 1.0
        if overlap < settings.FAITHFUL_MIN_OVERLAP or not _numbers(sentence) <= numbers:
            bad.append(sentence)
    return round((len(sentences) - len(bad)) / len(sentences), 4), bad


async def _demo() -> None:
    rag = RAG()
    await rag.index(SAMPLE_DOCS)
    rag.retriever = AdvancedRetriever(rag, reranker=CoverageReranker())
    for source, text in SAMPLE_DOCS.items():
        question = split_sentences(text)[0]
        hits = await rag.retrieve(question)
        print(f"{source}: top hit = {hits[0].chunk.source if hits else None}")


if __name__ == "__main__":
    asyncio.run(_demo())
