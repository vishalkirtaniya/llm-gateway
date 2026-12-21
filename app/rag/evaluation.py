"""Stage 37 - RAG evaluation (Phase 19, Lesson 68).

A repeatable harness: a fixed dataset (corpus + qrels in data/evaluation/), retrieval metrics (precision@k, recall@k,
hit@k, MRR, nDCG@k), answer metrics (faithfulness, answer relevance, context relevance, answer correctness,
abstention), per-query results you can inspect, JSON reports that are byte-identical between runs, and a regression
check against a saved baseline.

Retrieval is scored at DOCUMENT level: if several chunks of one document are retrieved, only its first (best) position
counts, so chunking changes do not distort the numbers. An answer judge that cannot decide (error, odd reply) leaves a
claim UNJUDGED; it is counted separately and never silently scored as zero.

Run: python -m app.rag.evaluation [--save DIR] [--baseline DIR] [--tolerance 0.02]   (exit 1 on a regression)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "evaluation"
DEFAULT_KS = (1, 3, 5, 10)
LOWER_IS_BETTER = {"false_abstention_rate"}  # every other metric: higher is better
ABSTAIN_MARK = "don't have enough information"


# ---------------------------------------------------------------------------------------------------- dataset
@dataclass(frozen=True)
class Qrel:
    qid: str
    query: str
    gold_doc_ids: Tuple[str, ...]
    gold_answer_substring: str = ""
    graded_relevance: Mapping[str, int] = field(default_factory=dict)  # doc id -> gain (3 best); falls back to binary gold
    slice: str = "all"  # query class, for per-slice reports: a 90% average can hide a class that always misses
    answerable: bool = True  # False: the right behaviour is to abstain

    def gains(self) -> Dict[str, int]:
        return dict(self.graded_relevance) or {d: 1 for d in self.gold_doc_ids}


@dataclass(frozen=True)
class Dataset:
    corpus: Mapping[str, str]  # doc id -> text indexed by the system under test
    qrels: Tuple[Qrel, ...]

    def digest(self) -> str:
        blob = json.dumps({"corpus": dict(self.corpus), "qrels": [asdict(q) for q in self.qrels]}, sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_dataset(directory: Path = DATA_DIR) -> Dataset:
    raw_corpus = json.loads((Path(directory) / "corpus.json").read_text(encoding="utf-8"))
    raw_qrels = json.loads((Path(directory) / "qrels.json").read_text(encoding="utf-8"))
    corpus = {d: f"{v['title']}\n{v['body']}" for d, v in raw_corpus.items()}
    qrels, seen = [], set()
    for r in raw_qrels:
        q = Qrel(r["qid"], r["query"], tuple(r["gold_doc_ids"]), r.get("gold_answer_substring", ""),
                 dict(r.get("graded_relevance", {})), r.get("slice", "all"), r.get("answerable", True))
        if q.qid in seen:
            raise ValueError(f"duplicate qid {q.qid!r}")
        seen.add(q.qid)
        unknown = (set(q.gold_doc_ids) | set(q.graded_relevance)) - set(corpus)
        if unknown:
            raise ValueError(f"{q.qid}: gold documents not in the corpus: {sorted(unknown)}")
        if q.answerable and not q.gold_doc_ids:
            raise ValueError(f"{q.qid}: an answerable question needs gold documents")
        if not q.answerable and q.gold_doc_ids:
            raise ValueError(f"{q.qid}: an unanswerable question must have no gold documents")
        qrels.append(q)
    return Dataset(corpus, tuple(qrels))


# ---------------------------------------------------------------------------------------------------- retrieval metrics
def dedupe(retrieved: Sequence[str]) -> List[str]:
    """First occurrence of each document, order kept (several chunks of one document count once)."""
    return list(dict.fromkeys(retrieved))


def _check(k: int, gold: Any) -> None:
    if k < 1:
        raise ValueError("k must be >= 1")
    if not gold:
        raise ValueError("this metric is undefined without gold documents")


def precision_at_k(retrieved: Sequence[str], gold: Set[str], k: int) -> float:
    """Gold documents in the top k, divided by k (a short list is penalised: it filled fewer than k slots)."""
    _check(k, gold)
    return sum(d in gold for d in retrieved[:k]) / k


def recall_at_k(retrieved: Sequence[str], gold: Set[str], k: int) -> float:
    _check(k, gold)
    return len(set(retrieved[:k]) & set(gold)) / len(gold)


def hit_rate_at_k(retrieved: Sequence[str], gold: Set[str], k: int) -> float:
    """1 if ANY gold document is in the top k. Differs from recall when gold has several documents."""
    _check(k, gold)
    return 1.0 if set(retrieved[:k]) & set(gold) else 0.0


def reciprocal_rank(retrieved: Sequence[str], gold: Set[str]) -> float:
    _check(1, gold)
    for i, d in enumerate(retrieved, 1):
        if d in gold:
            return 1.0 / i
    return 0.0


def mean_reciprocal_rank(retrieved_per_query: Sequence[Sequence[str]], gold_per_query: Sequence[Set[str]]) -> float:
    if len(retrieved_per_query) != len(gold_per_query):
        raise ValueError(f"need one gold set per query ({len(retrieved_per_query)} vs {len(gold_per_query)})")
    if not retrieved_per_query:
        raise ValueError("no queries")
    return sum(reciprocal_rank(r, set(g)) for r, g in zip(retrieved_per_query, gold_per_query)) / len(retrieved_per_query)


def dcg_at_k(retrieved: Sequence[str], gains: Mapping[str, int], k: int) -> float:
    """sum of (2^gain - 1) / log2(position + 1); position is 1-based."""
    return sum((2 ** gains.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(retrieved[:k]) if gains.get(d, 0) > 0)


def ndcg_at_k(retrieved: Sequence[str], gains: Mapping[str, int], k: int) -> float:
    _check(k, gains)
    ideal = dcg_at_k(sorted(gains, key=lambda d: -gains[d]), gains, k)
    return dcg_at_k(retrieved, gains, k) / ideal if ideal else 0.0


# ---------------------------------------------------------------------------------------------------- answer metrics
_CITE = re.compile(r"\s*\[\d+\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_STOP = frozenset("the a an is are was were be been being of to in on at for with and or as by that this these those it its from we our you your i do does did have has had will would can could should may might what when where which who why how".split())


def strip_citations(text: str) -> str:
    return _CITE.sub("", text).strip()


def extract_claims(answer: str) -> List[str]:
    return [s.strip() for s in _SENTENCE.split(strip_citations(answer)) if s.strip()]


def _content(text: str) -> Set[str]:
    return {t for t in _WORD.findall(text.lower()) if t not in _STOP and len(t) > 1}


def is_abstention(answer: str) -> bool:
    return ABSTAIN_MARK in answer.lower().replace("\u2019", "'")


@dataclass
class MockJudge:
    """Deterministic stand-in for an LLM judge. A claim is supported when enough of its content words appear in the
    context AND every number in it does (a pure word-overlap judge accepts '90-day' against a '60-day' context)."""

    overlap_threshold: float = 0.4
    require_numbers: bool = True

    def supported(self, claim: str, context: str) -> bool:
        words, ctx = _content(claim), _content(context)
        if not words or not ctx or len(words & ctx) / len(words) < self.overlap_threshold:
            return False
        return not self.require_numbers or set(_NUMBER.findall(claim)) <= set(_NUMBER.findall(context))

    def relevant(self, question: str, text: str) -> bool:
        q = _content(question)
        return bool(q) and len(q & _content(text)) / len(q) >= self.overlap_threshold


class LLMJudge:
    """Asks a model for yes/no. Anything else (error, timeout, rambling) returns None: unjudged, not 'no'.
    Use a different model family than the generator, or the judge is biased towards its own output."""

    def __init__(self, complete: Callable[[str, str, int], Awaitable[str]]):
        self.complete = complete

    async def _ask(self, system: str, user: str) -> Optional[bool]:
        try:
            first = (await self.complete(system, user, 5)).strip().lower().split()[0].strip(".,!")
        except Exception:
            return None
        return True if first == "yes" else False if first == "no" else None

    async def supported(self, claim: str, context: str) -> Optional[bool]:
        return await self._ask("Answer yes or no: is the claim fully supported by the context?", f"Context:\n{context}\n\nClaim: {claim}")

    async def relevant(self, question: str, text: str) -> Optional[bool]:
        return await self._ask("Answer yes or no: does the text address the question?", f"Question: {question}\n\nText: {text}")


async def _verdict(fn: Callable[..., Any], *args: str) -> Optional[bool]:
    try:
        out = fn(*args)
        return await out if inspect.isawaitable(out) else out
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------- pipeline contract
@dataclass
class RunOutput:
    retrieved: List[str]  # document ids, best first (chunks of one document may repeat; they are de-duplicated)
    context: List[str]  # the text the generator actually saw
    answer: str
    abstained: bool = False


Pipeline = Callable[[str], Awaitable[RunOutput]]


@dataclass
class QueryResult:
    qid: str
    query: str
    slice: str
    answerable: bool
    retrieved: List[str]
    answer: str
    abstained: bool
    metrics: Dict[str, Optional[float]]
    unjudged: int
    failures: List[str]

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass
class EvalReport:
    config: str
    dataset: str
    ks: List[int]
    queries: List[QueryResult]
    aggregates: Dict[str, Optional[float]]
    slices: Dict[str, Dict[str, Optional[float]]]
    unjudged: int

    def failures(self) -> List[QueryResult]:
        return [q for q in self.queries if not q.passed]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "EvalReport":
        d = json.loads(text)
        d["queries"] = [QueryResult(**q) for q in d["queries"]]
        return cls(**d)


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    kept = [v for v in values if v is not None]
    return round(sum(kept) / len(kept), 6) if kept else None


def _aggregate(results: Sequence[QueryResult], ks: Sequence[int]) -> Dict[str, Optional[float]]:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    names = [f"{m}@{k}" for m in ("precision", "recall", "hit", "ndcg") for k in ks] + [
        "mrr", "faithfulness", "answer_relevance", "context_relevance", "answer_correct"]
    out = {n: _mean([r.metrics.get(n) for r in answerable]) for n in names}
    out["false_abstention_rate"] = _mean([float(r.abstained) for r in answerable])
    out["abstention_accuracy"] = _mean([float(r.abstained) for r in unanswerable])
    return out


async def evaluate_pipeline(pipeline: Pipeline, dataset: Dataset, config: str = "pipeline", ks: Sequence[int] = DEFAULT_KS, judge: Any = None) -> EvalReport:
    judge = judge or MockJudge()
    results: List[QueryResult] = []
    for q in dataset.qrels:
        out = await pipeline(q.query)
        ranked = dedupe(out.retrieved)
        abstained = out.abstained or is_abstention(out.answer)
        m: Dict[str, Optional[float]] = {}
        unjudged, failures = 0, []
        if q.answerable:
            gold, gains = set(q.gold_doc_ids), q.gains()
            for k in ks:
                m[f"precision@{k}"], m[f"recall@{k}"] = precision_at_k(ranked, gold, k), recall_at_k(ranked, gold, k)
                m[f"hit@{k}"], m[f"ndcg@{k}"] = hit_rate_at_k(ranked, gold, k), ndcg_at_k(ranked, gains, k)
            m["mrr"] = reciprocal_rank(ranked, gold)
            if not abstained:
                m["answer_correct"] = float(q.gold_answer_substring.casefold() in out.answer.casefold()) if q.gold_answer_substring else None
                body, blob = strip_citations(out.answer), "\n".join(out.context)
                verdicts = [await _verdict(judge.supported, c, blob) for c in extract_claims(out.answer)]
                m["faithfulness"] = _mean([float(v) for v in verdicts if v is not None])
                rel = await _verdict(judge.relevant, q.query, body)
                m["answer_relevance"] = None if rel is None else float(rel)
                ctx = [await _verdict(judge.relevant, q.query, c) for c in out.context]
                m["context_relevance"] = _mean([float(v) for v in ctx if v is not None])
                unjudged = sum(v is None for v in verdicts + ctx) + (rel is None)
            if not set(ranked[: max(ks)]) & gold:
                failures.append("gold_not_retrieved")
            elif ranked[0] not in gold:
                failures.append("gold_not_first")
            if abstained:
                failures.append("false_abstention")
            else:
                if m.get("answer_correct") == 0.0:
                    failures.append("answer_incorrect")
                if m.get("faithfulness") is not None and m["faithfulness"] < 0.5:
                    failures.append("unfaithful")
        elif not abstained:
            failures.append("should_have_abstained")
        results.append(QueryResult(q.qid, q.query, q.slice, q.answerable, ranked, out.answer, abstained,
                                   {k: (None if v is None else round(v, 6)) for k, v in m.items()}, unjudged, failures))
    slices = {s: _aggregate([r for r in results if r.slice == s], ks) for s in sorted({r.slice for r in results})}
    return EvalReport(config, dataset.digest(), list(ks), results, _aggregate(results, ks), slices, sum(r.unjudged for r in results))


# ---------------------------------------------------------------------------------------------------- reading reports
def find_regressions(baseline: EvalReport, current: EvalReport, tolerance: float = 0.02) -> List[Dict[str, Any]]:
    """Metrics that got worse by more than `tolerance`. Refuses to compare reports from different datasets."""
    if baseline.dataset != current.dataset:
        raise ValueError(f"datasets differ ({baseline.dataset} vs {current.dataset}): numbers are not comparable")
    bad = []
    for name, old in baseline.aggregates.items():
        new = current.aggregates.get(name)
        if old is None or new is None:
            continue
        worse = (new - old) if name in LOWER_IS_BETTER else (old - new)
        if worse > tolerance:
            bad.append({"metric": name, "baseline": old, "current": new, "delta": round(new - old, 6)})
    return bad


def newly_failing(baseline: EvalReport, current: EvalReport) -> List[str]:
    """qids that passed in the baseline and fail now: where to look first."""
    was = {q.qid for q in baseline.queries if q.passed}
    return [q.qid for q in current.queries if not q.passed and q.qid in was]


def diagnose(agg: Mapping[str, Optional[float]], k: int = 5) -> List[str]:
    """The lesson's symptom -> cause table, applied to aggregate numbers."""
    recall, mrr = agg.get(f"recall@{k}"), agg.get("mrr")
    faith, rel = agg.get("faithfulness"), agg.get("answer_relevance")
    hints = []
    if recall is not None and recall < 0.8:
        hints.append(f"recall@{k} {recall:.2f} is low: the answer is not being retrieved (chunk boundaries or retriever).")
    elif mrr is not None and mrr < 0.7:
        hints.append(f"recall is fine but MRR {mrr:.2f} is low: the right document is retrieved but not first (reranker).")
    if mrr is not None and mrr >= 0.7 and faith is not None and faith < 0.8:
        hints.append(f"retrieval is good but faithfulness {faith:.2f} is low: the generator strays from the context.")
    if faith is not None and faith >= 0.8 and rel is not None and rel < 0.8:
        hints.append(f"answers are grounded but answer relevance {rel:.2f} is low: they are off-topic (query rewriting or prompt).")
    return hints or ["no weak spot above the thresholds; expand the qrels with real user queries."]


COLUMNS = ["recall@5", "precision@1", "ndcg@10", "mrr", "faithfulness", "answer_relevance", "context_relevance", "answer_correct", "abstention_accuracy", "false_abstention_rate"]


def format_comparison(reports: Sequence[EvalReport], metrics: Sequence[str] = COLUMNS) -> str:
    width = max(len(r.config) for r in reports)
    head = f"{'config':<{width}} | " + " | ".join(f"{m[:14]:>14}" for m in metrics)
    rows = [head, "-" * len(head)]
    for r in reports:
        cells = " | ".join(f"{'n/a' if r.aggregates.get(m) is None else format(r.aggregates[m], '.3f'):>14}" for m in metrics)
        rows.append(f"{r.config:<{width}} | {cells}")
    return "\n".join(rows)


def report_filename(config: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=+-]", "_", config) + ".json"


def save_reports(reports: Sequence[EvalReport], directory: Path) -> List[Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in reports:
        path = directory / report_filename(r.config)
        path.write_text(r.to_json(), encoding="utf-8")
        paths.append(path)
    return paths


def load_report(path: Path) -> EvalReport:
    return EvalReport.from_json(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------- adapters + configs
def _lookup(chunks: Sequence[Any]) -> Dict[Tuple[str, int], str]:
    return {(c.chunk.source if hasattr(c, "chunk") else c.source, (c.chunk if hasattr(c, "chunk") else c).position): (c.chunk if hasattr(c, "chunk") else c).shown for c in chunks}


def rag_pipeline(rag: Any) -> Pipeline:
    """Adapter for a plain RAG (Stage 28: dense search only). The RAG's own top_k decides how deep retrieval goes."""

    async def run(question: str) -> RunOutput:
        hits = await rag.retrieve(question)
        res = await rag.ask(question)
        text = _lookup(rag.store.chunks)
        return RunOutput([h.chunk.source for h in hits], [text[(s["source"], s["position"])] for s in res.sources], res.answer, res.abstained)

    return run


def system_pipeline(system: Any) -> Pipeline:
    """Adapter for a RagSystem (Stage 38: filter, rewrite, hybrid search, rerank, generate)."""

    async def run(question: str) -> RunOutput:
        res = await system.ask(question)
        text = _lookup(system.rag.store.chunks)
        anchor = {f"{s}:{p}": t for (s, p), t in text.items()}
        return RunOutput([r["source"] for r in res.trace.retrieved], [anchor[c["anchor"]] for c in res.context], res.answer, res.abstained)

    return run


async def build_configs(dataset: Dataset) -> Dict[str, Pipeline]:
    """The configurations the demo compares: embedding, hybrid retrieval, reranking, query rewriting, chunking."""
    from .cross_encoder import CrossEncoder, CrossEncoderReranker, Triple
    from .hybrid_fusion import HashEmbedder
    from .query_rewriting import MockLLM
    from .rag_pipeline import RAG
    from .system import FIXTURE_DOCS, TRAIN, BlendedReranker, RagSystem, SystemConfig, ranked_extractive_generator

    docs = dict(dataset.corpus)
    wide = SystemConfig(top_k=10, retrieval_pool=20)  # deep enough for nDCG@10

    async def dense(**kw: Any) -> Pipeline:
        rag = RAG(top_k=10, **kw)
        await rag.index(docs)
        return rag_pipeline(rag)

    async def hybrid(rag_kw: Optional[Dict[str, Any]] = None, **kw: Any) -> Pipeline:
        system = RagSystem(rag=RAG(generator=ranked_extractive_generator, **(rag_kw or {})), config=kw.pop("config", wide), **kw)
        await system.ingest(docs)
        return system_pipeline(system)

    by_text = {t: d for d, t in FIXTURE_DOCS.items()}  # the rerank training set is written against these document ids
    model = CrossEncoder(d_model=48, ff_hidden=96)
    model.fit([Triple(t.query, docs[by_text[t.document]], t.label) for t in TRAIN], epochs=80)
    return {
        "dense-tfidf": await dense(),
        "dense-hash": await dense(embedder=HashEmbedder()),
        "hybrid": await hybrid(),
        "hybrid+rerank": await hybrid(reranker=BlendedReranker(CrossEncoderReranker(model), 0.3)),
        "hybrid+multi_query": await hybrid(config=SystemConfig(top_k=10, retrieval_pool=20, rewriter="multi_query"), complete=MockLLM()),
        "hybrid+chunk=12w": await hybrid({"chunk_size": 12, "overlap": 2}),
    }


async def run_all(dataset: Optional[Dataset] = None) -> Tuple[Dataset, List[EvalReport]]:
    dataset = dataset or load_dataset()
    configs = await build_configs(dataset)
    return dataset, [await evaluate_pipeline(p, dataset, name) for name, p in configs.items()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compare RAG configurations on the fixed evaluation dataset.")
    ap.add_argument("--save", type=Path, help="write one JSON report per configuration to this directory")
    ap.add_argument("--baseline", type=Path, help="compare against reports saved earlier; exit 1 on a regression")
    ap.add_argument("--tolerance", type=float, default=0.02)
    args = ap.parse_args(argv)
    dataset, reports = asyncio.run(run_all())
    print(f"dataset {dataset.digest()}: {len(dataset.corpus)} documents, {len(dataset.qrels)} queries\n")
    print(format_comparison(reports))
    best = max(reports, key=lambda r: r.aggregates.get("mrr") or 0)
    print(f"\nfailures for {best.config}:")
    for q in best.failures() or []:
        print(f"  {q.qid} [{q.slice}] {q.failures}  retrieved={q.retrieved[:3]}")
    print("diagnosis:", *diagnose(best.aggregates), sep="\n  ")
    if args.save:
        print(f"\nsaved {len(save_reports(reports, args.save))} reports to {args.save}")
    if args.baseline:
        bad = 0
        for r in reports:
            old = args.baseline / report_filename(r.config)
            if not old.exists():
                print(f"  (no baseline for {r.config})")
                continue
            base = load_report(old)
            for reg in find_regressions(base, r, args.tolerance):
                bad += 1
                print(f"REGRESSION {r.config}: {reg['metric']} {reg['baseline']} -> {reg['current']}  newly failing: {newly_failing(base, r)}")
        print("regressions:", bad)
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
