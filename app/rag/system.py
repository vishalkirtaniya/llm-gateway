"""Stage 38 - End-to-end RAG system (Phase 19, Lesson 69).

One configurable pipeline over the parts built in Stages 29-36:

  ingest -> chunk -> embed -> [metadata filter] -> query rewrite -> hybrid search (BM25 + dense, per query)
         -> rank fusion -> optional rerank -> context under a token budget -> generate -> source attribution

Every optional stage (rewrite, rerank, generate) runs under a timeout and falls back instead of failing the request;
every request returns a trace (what each stage produced, what fell back, how long it took) so the whole pipeline can
be debugged and benchmarked. Irrelevant questions abstain without calling the model.

Run the self-terminating demo (exit code 0 = every threshold met): python -m app.rag.system
"""

from __future__ import annotations

import asyncio
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import settings
from ..foundation.context import count_tokens
from .advanced_rag import Complete, check_claims, matches
from .query_rewriting import CallBudget, RewriteResult, make_rewriter
from .rag_pipeline import (
    ABSTAIN, RAG, STOP, Hit, VectorStore, build_rag_prompt, contextualize, extractive_generator, select_context, tokens,
)
from .cross_encoder import CrossEncoder, CrossEncoderReranker, Triple
from .retrieval import HybridRetriever, reciprocal_rank_fusion

_CITE = re.compile(r"\[(\d+)\]")
_IDENTIFIER = re.compile(r"[a-z]+_[a-z_]+|[A-Z][a-z]+[A-Z]\w*|\b[A-Z]{2,}\d*\b|\b\w+\(\)")
_JARGON = {"api", "function", "endpoint", "config", "configuration", "threshold", "schema"}
REASONS = ("no_index", "no_candidates", "no_context", "low_rerank_confidence", "model_abstained", "generation_failed")


def pick_strategy(question: str, has_model: bool = True) -> str:
    """Heuristic strategy per question (lesson 67): a conjunction means several topics -> decompose; identifiers or
    jargon mean the user's words differ from the docs' -> HyDE; anything else -> multi-query. No model -> none."""
    if not has_model:
        return "none"
    if re.search(r"\band\b|;|\?.+\?", question, re.IGNORECASE):
        return "decompose"
    if _IDENTIFIER.search(question) or _JARGON & set(tokens(question)):
        return "hyde"
    return "multi_query"


@dataclass(frozen=True)
class SystemConfig:
    top_k: int = settings.TOP_K  # chunks kept after reranking
    retrieval_pool: int = settings.RETRIEVAL_POOL  # candidates per search and after fusion
    rerank_limit: int = 20  # at most this many candidates go to the reranker
    context_tokens: int = settings.MAX_CONTEXT_TOKENS  # token budget for the prompt context
    min_sparse: float = settings.MIN_SPARSE  # BM25 score gate (the dense gate is rag.min_score)
    rewriter: str = "none"  # none | hyde | multi_query | decompose | all | auto
    min_rerank_score: Optional[float] = None  # abstain when the best reranker score is below this (scale is the reranker's)
    reorder: bool = False
    rewrite_timeout: float = 5.0
    rerank_timeout: float = 5.0
    generate_timeout: float = 30.0

    def __post_init__(self) -> None:
        if min(self.top_k, self.retrieval_pool, self.rerank_limit, self.context_tokens) < 1:
            raise ValueError("top_k, retrieval_pool, rerank_limit and context_tokens must be >= 1")
        if self.retrieval_pool < self.top_k:
            raise ValueError("retrieval_pool must be >= top_k")
        if min(self.rewrite_timeout, self.rerank_timeout, self.generate_timeout) <= 0:
            raise ValueError("timeouts must be > 0")


@dataclass
class Trace:
    """Everything the pipeline did for one question."""

    strategy: str = "none"
    queries: List[str] = field(default_factory=list)
    hypothetical: Optional[str] = None
    candidates: List[Dict[str, Any]] = field(default_factory=list)  # fused pool, before reranking
    reranked: List[Dict[str, Any]] = field(default_factory=list)  # reranker order (empty if it did not run)
    retrieved: List[Dict[str, Any]] = field(default_factory=list)  # the final top_k
    top_rerank_score: Optional[float] = None
    fallbacks: List[str] = field(default_factory=list)  # stages that failed or timed out and were replaced
    errors: Dict[str, str] = field(default_factory=dict)
    latency_ms: Dict[str, float] = field(default_factory=dict)


@dataclass
class SystemAnswer:
    question: str
    answer: str
    abstained: bool
    abstain_reason: Optional[str]
    sources: List[Dict[str, Any]]  # only the chunks the answer cites, correctly numbered
    context: List[Dict[str, Any]]  # every chunk the model was shown
    prompt: str
    faithfulness: Optional[float]  # share of answer sentences grounded in the context (None when abstained)
    ungrounded: List[str]
    warnings: List[str]
    trace: Trace
    context_tokens: int = 0


def _row(hit: Hit, n: Optional[int] = None) -> Dict[str, Any]:
    row = {"anchor": f"{hit.chunk.source}:{hit.chunk.position}", "source": hit.chunk.source,
           "position": hit.chunk.position, "score": round(float(hit.score), 4)}
    if n is not None:
        row = {"n": n, **row, "snippet": hit.chunk.shown[:160]}
    return row


async def ranked_extractive_generator(question: str, ctx: List[Hit], prompt: str, max_chunks: int = 2) -> str:
    """Offline stand-in for the LLM that trusts the ranking: the best-matching sentence from each of the first
    `max_chunks` chunks that match the question at all, in rank order, each with its [n] citation. (The Stage 28
    extractive generator picks the best sentence from ANY chunk, so a distractor can outvote the reranker.)"""
    want = set(tokens(question)) - STOP
    parts: List[str] = []
    for n, hit in enumerate(ctx, 1):
        best, top = "", 0
        for sentence in re.split(r"(?<=[.!?])\s+", hit.chunk.shown):
            sentence = sentence.strip()
            overlap = len(want & set(tokens(sentence))) if len(sentence) >= 10 else 0
            if overlap > top:
                best, top = sentence, overlap
        if best:
            parts.append(f"{best} [{n}]")
        if len(parts) >= max_chunks:
            break
    return " ".join(parts) or ABSTAIN


class BlendedReranker:
    """base score + weight x (share of the question's content words found in the document). A tiny cross-encoder is
    noisy on questions it was not trained on; mixing in lexical coverage keeps it robust (the lesson's overlap blend)."""

    def __init__(self, base: Any, weight: float = 0.3):
        self.base, self.weight = base, weight

    async def score(self, query: str, docs: Sequence[str]) -> List[float]:
        scores = await self.base.score(query, docs)
        want = set(tokens(query)) - STOP
        if not want:
            return list(scores)
        return [s + self.weight * len(want & set(tokens(d))) / len(want) for s, d in zip(scores, docs)]


class RagSystem:
    def __init__(
        self,
        rag: Optional[RAG] = None,
        config: Optional[SystemConfig] = None,
        complete: Optional[Complete] = None,
        reranker: Any = None,
        generator: Any = None,
    ):
        self.rag = rag or RAG(generator=generator or ranked_extractive_generator)
        self.cfg = config or SystemConfig()
        self.complete, self.reranker = complete, reranker
        self.generator = generator or self.rag.generator
        self.metadata: Dict[str, Mapping[str, Any]] = {}  # source -> attributes, for filtering
        self._stacks: Dict[str, Tuple[Any, HybridRetriever]] = {}
        self._stacks_for: Any = None

    # ----- ingestion
    async def ingest(self, docs: Mapping[str, str], metadata: Optional[Mapping[str, Mapping[str, Any]]] = None) -> int:
        self.metadata = {s: dict(m) for s, m in (metadata or {}).items()}
        return await self.rag.index(dict(docs))

    async def update(self, source: str, text: str, metadata: Optional[Mapping[str, Any]] = None) -> int:
        if metadata is not None:
            self.metadata[source] = dict(metadata)
        return await self.rag.update(source, text)

    async def remove(self, source: str) -> int:
        self.metadata.pop(source, None)
        return await self.rag.remove(source)

    # ----- retrieval pieces
    def _stack(self, where: Optional[Mapping[str, Any]]) -> Tuple[Any, HybridRetriever]:
        """(index view, its BM25 searcher), narrowed to chunks whose source metadata matches `where`. Cached per filter;
        the cache drops itself when the RAG re-indexes. Filtering happens before ranking, so excluded chunks never
        take a place in the candidate pool."""
        store = self.rag.store
        if self._stacks_for is not store.chunks:
            self._stacks, self._stacks_for = {}, store.chunks
        key = repr(sorted((k, sorted(map(str, v)) if isinstance(v, (list, set, tuple)) else v) for k, v in (where or {}).items()))
        if key not in self._stacks:
            view: Any = self.rag
            if where:
                keep = [i for i, c in enumerate(store.chunks) if matches(self.metadata.get(c.source, {}), where)]
                narrowed = VectorStore()
                if keep:
                    narrowed.set([store.chunks[i] for i in keep], store.matrix[keep])
                view = SimpleNamespace(store=narrowed, embedder=self.rag.embedder, min_score=self.rag.min_score)
            self._stacks[key] = (view, HybridRetriever(view, min_sparse=self.cfg.min_sparse))
        return self._stacks[key]

    async def _search(self, stack: Tuple[Any, HybridRetriever], bm25_text: str, dense_text: str) -> List[Tuple[float, int]]:
        """One hybrid search. BM25 and the dense side can use different text, which is what HyDE needs: the fake answer
        is embedded, while BM25 keeps the user's real words (invented identifiers would poison it)."""
        view, hybrid = stack
        bm25, pool = hybrid._index(), self.cfg.retrieval_pool
        if bm25 is None:
            return []
        sparse = [(s, i) for s, i in bm25.rank(bm25_text, pool) if s >= self.cfg.min_sparse]
        q = await self.rag.embedder.embed_query(dense_text)
        dense: List[Tuple[float, int]] = []
        matrix = view.store.matrix
        if q.any() and matrix.shape[1]:
            if q.shape[0] != matrix.shape[1]:
                raise ValueError("query/index dimension mismatch: re-index after changing the embedding model")
            scores = matrix @ q
            dense = [(float(scores[i]), int(i)) for i in np.argsort(-scores, kind="stable")[:pool] if scores[i] >= self.rag.min_score]
        return reciprocal_rank_fusion([sparse, dense], settings.RRF_K)[:pool]

    async def _guard(self, stage: str, coro: Any, timeout: float, trace: Trace) -> Tuple[bool, Any]:
        """Run an optional stage under a timeout. On failure record it and let the caller fall back."""
        try:
            return True, await asyncio.wait_for(coro, timeout)
        except asyncio.TimeoutError:
            trace.errors[stage] = f"timeout after {timeout}s"
        except Exception as e:
            trace.errors[stage] = f"{type(e).__name__}: {e}"
        trace.fallbacks.append(stage)
        return False, None

    @staticmethod
    def _lap(trace: Trace, stage: str, since: float) -> float:
        now = time.perf_counter()
        trace.latency_ms[stage] = round((now - since) * 1000, 3)
        return now

    # ----- the pipeline
    async def ask(self, question: str, history: Optional[Any] = None, where: Optional[Mapping[str, Any]] = None) -> SystemAnswer:
        cfg, trace = self.cfg, Trace()
        if not self.rag.store.chunks:
            return self._abstain(question, "no_index", trace)
        text = contextualize(question, history)
        t = time.perf_counter()

        # 1. query rewriting (optional; any failure means: search with the original question)
        name = pick_strategy(text, self.complete is not None) if cfg.rewriter == "auto" else cfg.rewriter
        rewrite = RewriteResult(name, (text,))
        if name != "none":
            ok, got = await self._guard("rewrite", make_rewriter(name, self.complete).rewrite(text, CallBudget()), cfg.rewrite_timeout, trace)
            if ok:
                rewrite = got
                if rewrite.fell_back:
                    trace.fallbacks.append("rewrite")
            else:
                rewrite = RewriteResult(name, (text,), None, 0, True)
        trace.strategy, trace.queries, trace.hypothetical = rewrite.strategy, list(rewrite.queries), rewrite.hypothetical
        t = self._lap(trace, "rewrite", t)

        # 2. hybrid search for every query, fused by rank
        stack = self._stack(where)
        jobs = [self._search(stack, q, q) for q in rewrite.queries]
        if rewrite.hypothetical:
            jobs.append(self._search(stack, text, rewrite.hypothetical))
        rankings = await asyncio.gather(*jobs)
        fused = reciprocal_rank_fusion(list(rankings), settings.RRF_K)[: cfg.retrieval_pool]
        chunks = stack[0].store.chunks
        pool = [Hit(chunks[i], round(float(s), 4)) for s, i in fused]
        if self.rag._has_parents:  # several children of one parent would waste context: keep the best
            seen: Set[Tuple[str, str]] = set()
            pool = [h for h in pool if not ((h.chunk.source, h.chunk.parent or h.chunk.text) in seen or seen.add((h.chunk.source, h.chunk.parent or h.chunk.text)))]
        trace.candidates = [_row(h) for h in pool]
        t = self._lap(trace, "retrieve", t)
        if not pool:
            return self._abstain(question, "no_candidates", trace)

        # 3. rerank the head of the pool (optional; failure keeps the fused order)
        final = pool
        if self.reranker is not None:
            head, tail = pool[: cfg.rerank_limit], pool[cfg.rerank_limit :]
            ok, scores = await self._guard("rerank", self.reranker.score(text, [h.chunk.shown for h in head]), cfg.rerank_timeout, trace)
            if ok and scores is not None and len(scores) == len(head):
                order = sorted(range(len(head)), key=lambda i: -scores[i])
                trace.top_rerank_score = round(float(scores[order[0]]), 4)
                final = [head[i] for i in order] + tail
                trace.reranked = [{**_row(head[i]), "rerank_score": round(float(scores[i]), 4)} for i in order]
            elif ok:  # the reranker answered, but not with one score per candidate
                trace.errors["rerank"] = "wrong number of scores"
                trace.fallbacks.append("rerank")
        final = final[: cfg.top_k]
        trace.retrieved = [_row(h) for h in final]
        t = self._lap(trace, "rerank", t)
        if cfg.min_rerank_score is not None and trace.top_rerank_score is not None and trace.top_rerank_score < cfg.min_rerank_score:
            return self._abstain(question, "low_rerank_confidence", trace)

        # 4. context under the token budget
        ctx = select_context(final, cfg.context_tokens, cfg.reorder)
        if not ctx:
            return self._abstain(question, "no_context", trace)
        prompt = build_rag_prompt(question, ctx, history)
        t = self._lap(trace, "context", t)

        # 5. generate (failure or timeout falls back to the offline extractive generator)
        ok, answer = await self._guard("generate", self.generator(question, ctx, prompt), cfg.generate_timeout, trace)
        if not ok:
            try:
                answer = await extractive_generator(question, ctx, prompt)
            except Exception as e:
                trace.errors["generate_fallback"] = f"{type(e).__name__}: {e}"
                self._lap(trace, "generate", t)
                return self._abstain(question, "generation_failed", trace, prompt)
        answer = str(answer).strip()
        self._lap(trace, "generate", t)
        if answer.startswith(ABSTAIN[:20]):
            return self._abstain(question, "model_abstained", trace, prompt, ctx)

        # 6. attribution and a groundedness check
        cited = sorted({int(n) for n in _CITE.findall(answer)})
        valid = [n for n in cited if 1 <= n <= len(ctx)]
        warnings = []
        if not valid:
            warnings.append("no_valid_citation")
        if len(valid) != len(cited):
            warnings.append("invalid_citation_numbers")
        sources = [_row(ctx[n - 1], n) for n in valid]
        score, ungrounded = check_claims(answer, [h.chunk.shown for h in ctx])
        if ungrounded:
            warnings.append("ungrounded_sentences")
        return SystemAnswer(
            question, answer, False, None, sources, [_row(h, i) for i, h in enumerate(ctx, 1)], prompt, score, ungrounded,
            warnings, trace, sum(count_tokens(h.chunk.shown) for h in ctx),
        )

    def _abstain(self, question: str, reason: str, trace: Trace, prompt: str = "", ctx: Sequence[Hit] = ()) -> SystemAnswer:
        return SystemAnswer(question, ABSTAIN, True, reason, [], [_row(h, i) for i, h in enumerate(ctx, 1)], prompt, None, [], [], trace)

    # ----- evaluation
    async def evaluate(self, cases: Sequence["SystemCase"], off_topic: Sequence[str] = (), where: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Source-level metrics over a fixed question set plus the abstention rate on out-of-scope questions."""
        sums: Dict[str, float] = defaultdict(float)
        failures: List[Dict[str, Any]] = []
        answered = 0
        for case in cases:
            res = await self.ask(case.question, where=where)
            ranked: List[str] = []
            for row in res.trace.retrieved:  # distinct sources, best first
                if row["source"] not in ranked:
                    ranked.append(row["source"])
            hits = [s in case.gold_sources for s in ranked]
            sums["recall@k"] += len(set(ranked) & case.gold_sources) / len(case.gold_sources)
            sums["precision@1"] += 1.0 if hits[:1] == [True] else 0.0
            sums["mrr"] += 1.0 / (hits.index(True) + 1) if True in hits else 0.0
            correct = case.answer_contains.casefold() in res.answer.casefold()
            sums["answer_correct"] += correct
            sums["false_abstention"] += res.abstained
            if not res.abstained:
                answered += 1
                sums["faithfulness"] += res.faithfulness or 0.0
                sums["citation_valid"] += "no_valid_citation" not in res.warnings
            if not correct or not hits[:1] == [True]:
                failures.append({"qid": case.qid, "question": case.question, "answer": res.answer, "retrieved": ranked, "reason": res.abstain_reason})
        n = len(cases) or 1
        metrics: Dict[str, Any] = {k: round(v / n, 4) for k, v in sums.items() if k not in ("faithfulness", "citation_valid")}
        for k in ("faithfulness", "citation_valid"):
            metrics[k] = round(sums[k] / answered, 4) if answered else 0.0
        refused = [(await self.ask(q, where=where)).abstained for q in off_topic]
        metrics["abstention_rate"] = round(sum(refused) / len(refused), 4) if refused else 1.0
        metrics["failures"] = failures
        return metrics


@dataclass(frozen=True)
class SystemCase:
    qid: str
    question: str
    gold_sources: Set[str]
    answer_contains: str  # text a correct answer must contain


def check_thresholds(metrics: Mapping[str, Any], thresholds: Mapping[str, float]) -> List[str]:
    """Names of the metrics below their threshold (false_abstention is a ceiling, not a floor)."""
    bad = []
    for name, limit in thresholds.items():
        value = metrics[name]
        if (value > limit) if name == "false_abstention" else (value < limit):
            bad.append(f"{name}={value} (limit {limit})")
    return bad


# ---------------------------------------------------------------------------- fixture + demo
FIXTURE_DOCS = {
    "d1": "AbortMultipartOnFail aborts an in-flight S3 multipart upload and decrements the per-bucket retry budget.",
    "d2": "Large files are split into parts. Cancelled uploads release the reserved keys after three failed parts.",
    "d3": "The abort threshold is configured per bucket at three failed parts. Past that threshold the upload is aborted.",
    "d4": "Authorization is centralized in check_permission which evaluates a policy against principal, resource, and action.",
    "d5": "The policy engine wraps an OPA runtime and exposes evaluate; cached for a configured TTL.",
    "d6": "Production search combines lexical and semantic retrieval through reciprocal rank fusion at k = 60.",
    "d7": "Long-running jobs accept a cancellation signal that stops the worker and releases the queue slot.",
    "d8": "Plan for one kilobyte per vector at 256 dimensions in float32 inside the in-memory ANN index.",
    "d9": "Stale records are dropped from the in-memory cache after a TTL. This is unrelated to the upload abort threshold.",
    "d10": "The worker pool is sized by p95 demand. Long-running workers are recycled when the pool is overprovisioned.",
    "d11": "A central permission gate inherits roles from the parent group. This document does not describe the authorization implementation; see d4.",
    "d12": "Multiple query results can be combined by simple union or by intersection. Production engines prefer rank fusion; see d6.",
}
FIXTURE_META = {s: {"category": c} for s, c in {"d1": "storage", "d2": "storage", "d3": "storage", "d4": "auth", "d5": "auth", "d6": "search", "d7": "jobs", "d8": "search", "d9": "storage", "d10": "jobs", "d11": "auth", "d12": "search"}.items()}
FIXTURE_CASES = [
    SystemCase("e1", "what is the threshold before a multipart upload is dropped", {"d3", "d1"}, "three failed parts"),
    SystemCase("e2", "where is the central permission gate", {"d4"}, "check_permission"),
    SystemCase("e3", "how do production search engines fuse two retrievers", {"d6"}, "reciprocal rank fusion"),
    SystemCase("e4", "how do you stop a long-running worker", {"d7"}, "cancellation signal"),
]
OFF_TOPIC = ["what is the capital of France", "who won the world cup", "recipe for chocolate cake"]
THRESHOLDS = {"recall@k": 0.75, "precision@1": 0.5, "mrr": 0.6, "faithfulness": 0.75, "answer_correct": 0.75, "citation_valid": 1.0, "abstention_rate": 1.0, "false_abstention": 0.0}


_D = FIXTURE_DOCS
# The lesson's rerank training set: hard negatives teach the model to avoid the distractors lexical search picks up.
# Its queries are deliberately different from FIXTURE_CASES (no leakage into the evaluation).
TRAIN = [Triple(q, _D[d], y) for q, d, y in [
    ("function for centralized auth check", "d4", 1.0), ("function for centralized auth check", "d11", 0.1), ("function for centralized auth check", "d8", 0.0),
    ("which document implements authorization", "d4", 1.0), ("which document implements authorization", "d11", 0.0),
    ("what controls the upload abort policy", "d1", 1.0), ("what controls the upload abort policy", "d3", 0.95), ("what controls the upload abort policy", "d9", 0.1), ("what controls the upload abort policy", "d7", 0.0),
    ("at what point is a multipart upload aborted", "d3", 1.0), ("at what point is a multipart upload aborted", "d9", 0.0),
    ("how is rank fusion performed", "d6", 1.0), ("how is rank fusion performed", "d12", 0.1), ("how is rank fusion performed", "d8", 0.0),
    ("how is a worker cancelled", "d7", 1.0), ("how is a worker cancelled", "d10", 0.1), ("how is a worker cancelled", "d4", 0.0),
]]


async def build_demo_system(with_reranker: bool = True) -> RagSystem:
    reranker = None
    if with_reranker:
        model = CrossEncoder(d_model=48, ff_hidden=96)
        model.fit(TRAIN, epochs=80)
        reranker = BlendedReranker(CrossEncoderReranker(model), 0.3)
    system = RagSystem(config=SystemConfig(top_k=3, retrieval_pool=10), reranker=reranker)
    await system.ingest(FIXTURE_DOCS, FIXTURE_META)
    return system


async def run_demo() -> int:
    baseline = await (await build_demo_system(False)).evaluate(FIXTURE_CASES, OFF_TOPIC)
    system = await build_demo_system(True)
    print(f"== ingest: {len(FIXTURE_DOCS)} documents -> {len(system.rag.store.chunks)} chunks")
    res = await system.ask(FIXTURE_CASES[0].question)
    print(f"== trace for: {res.question}\n  candidates: {[r['anchor'] for r in res.trace.candidates[:4]]}\n  reranked:   {[r['anchor'] for r in res.trace.reranked[:4]]}")
    print(f"  answer: {res.answer}\n  sources: {[s['anchor'] for s in res.sources]}  latency_ms: {res.trace.latency_ms}")
    metrics = await system.evaluate(FIXTURE_CASES, OFF_TOPIC)
    bad = check_thresholds(metrics, THRESHOLDS)
    print("== eval (no reranker -> with reranker)")
    for name in THRESHOLDS:
        flag = "FAIL" if any(b.startswith(name + "=") for b in bad) else "PASS"
        print(f"  {flag}  {name:<16} {baseline[name]:>6} -> {metrics[name]:<6} (limit {THRESHOLDS[name]})")
    for f in metrics["failures"]:
        print(f"  miss {f['qid']}: retrieved {f['retrieved']} -> {f['answer'][:80]!r}")
    print("== demo FAILED: " + ", ".join(bad) if bad else "== demo PASSED")
    return 1 if bad else 0


def main() -> int:
    return asyncio.run(run_demo())


if __name__ == "__main__":
    sys.exit(main())
