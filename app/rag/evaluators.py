"""Stage 39 - LLM evaluation: RAGAS, DeepEval, G-Eval (Phase 5, Lesson 27).

Three evaluation METHODS behind one interface, run on the same RAG outputs and reported in one format:

  RagasEvaluator     reference-free RAG metrics: faithfulness (claims checked against the whole context), answer
                     relevancy (questions generated from the answer vs the real question), context precision
                     (rank-aware), context recall (reference claims found in the context)
  DeepEvalEvaluator  test-driven: the same four metrics computed the DeepEval way (answer relevancy by judging each
                     answer statement, claims checked chunk by chunk) with thresholds, so it works as a CI gate
  GEvalEvaluator     rubric judging: criteria -> evaluation steps -> a 0-10 score, normalised to 0-1

These are re-implementations of each framework's published method, not wrappers: the `ragas` and `deepeval` packages
need an API key and heavy models. Every method talks to a `Backend` (the judge). `LexicalBackend` is deterministic and
offline (tests, CI); `LLMBackend` calls a real model. A judge that fails, times out or answers unparseably leaves the
metric UNJUDGED (score None). It is never recorded as zero.

Run: python -m app.rag.evaluators [--save FILE] [--gate]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .evaluation import DATA_DIR, Dataset, MockJudge, Pipeline, extract_claims, is_abstention, strip_citations
from .rag_pipeline import STOP, tokens

CANONICAL = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "correctness")
MIN_CALIBRATION_CASES = 50  # below this a correlation with human labels proves little
CALIBRATION_RHO = 0.7
Complete = Callable[[str, str, int], Awaitable[str]]


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    answer: str
    contexts: Tuple[str, ...]  # retrieved chunks, best first (order matters for context precision)
    reference: Optional[str] = None  # gold answer, when one exists


@dataclass
class MetricResult:
    """One evaluator x one metric x one case, in a format shared by every evaluator."""

    case_id: str
    evaluator: str
    metric: str
    score: Optional[float]  # 0-1, or None when unjudged / skipped
    status: str  # scored | partial (some judge calls failed) | unjudged (no usable verdict) | skipped (not applicable)
    reason: str
    error: Optional[str]
    judge: str  # judge model and version
    prompts: List[Dict[str, Any]]  # every judge call: kind, prompt, response / error
    elapsed_ms: float
    threshold: Optional[float] = None
    passed: Optional[bool] = None
    unjudged_items: int = 0


# ---------------------------------------------------------------------------------------------------- judge backends
class Backend:
    """The judge. Every method returns None / [] when it could not judge, never a made-up verdict."""

    id = "backend"

    def __init__(self) -> None:
        self._trace: List[Dict[str, Any]] = []

    def _log(self, kind: str, prompt: str, response: Optional[str] = None, error: Optional[str] = None) -> None:
        self._trace.append({"kind": kind, "prompt": prompt, "response": response, "error": error})

    def drain(self) -> List[Dict[str, Any]]:
        trace, self._trace = self._trace, []
        return trace

    async def claims(self, text: str) -> List[str]: raise NotImplementedError
    async def supported(self, claim: str, context: str) -> Optional[bool]: raise NotImplementedError
    async def relevant(self, question: str, text: str, reference: Optional[str] = None) -> Optional[bool]: raise NotImplementedError
    async def questions(self, answer: str, n: int) -> List[str]: raise NotImplementedError
    async def similarity(self, a: str, b: str) -> Optional[float]: raise NotImplementedError
    async def steps(self, criteria: str) -> List[str]: raise NotImplementedError
    async def rubric(self, name: str, criteria: str, steps: Sequence[str], fields: Mapping[str, str]) -> Optional[Tuple[float, str]]: raise NotImplementedError


_NUMBER_WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_NUMBER_WORDS.update({w: str(10 * i) for i, w in enumerate("thirty forty fifty sixty seventy eighty ninety".split(), 3)})
_DIGITS = re.compile(r"\d+(?:\.\d+)?")


def numbers_in(text: str) -> set:
    """Digits and spelled-out numbers, normalised, so 'five' and '5' are the same number and 'five' differs from 'three'."""
    return set(_DIGITS.findall(text)) | {_NUMBER_WORDS[t] for t in tokens(text) if t in _NUMBER_WORDS}


class NumberAwareJudge(MockJudge):
    """MockJudge plus spelled-out numbers: 'five failed parts' is not supported by a context saying 'three failed parts'.
    (A pronoun 'one' counts as the number 1, a small false-negative risk accepted for an offline judge.)"""

    def supported(self, claim: str, context: str) -> bool:
        words_ok = MockJudge(self.overlap_threshold, require_numbers=False).supported(claim, context)  # the parent's digit-only check would reject '3' vs 'three'
        return words_ok and (not self.require_numbers or numbers_in(claim) <= numbers_in(context))


DEFAULT_STEPS = ["Read the criteria.", "Read the input, the actual output and any reference.", "Check the actual output against the criteria, point by point.", "Give a score from 0 (fails the criteria) to 10 (fully meets them)."]


class LexicalBackend(Backend):
    """Deterministic, offline stand-in built on word overlap. Fast and free, so it runs in CI, but it is not a judge of
    meaning: it can be fooled by a distractor that reuses the question's words. It can only grade the `correctness`
    rubric; every other rubric comes back unjudged."""

    id = "lexical-v1"

    def __init__(self, judge: Optional[MockJudge] = None):
        super().__init__()
        self.judge = judge or NumberAwareJudge()

    async def claims(self, text: str) -> List[str]:
        out = extract_claims(text)
        self._log("claims", f"split into sentences: {text}", json.dumps(out))
        return out

    async def supported(self, claim: str, context: str) -> Optional[bool]:
        verdict = self.judge.supported(claim, context)
        self._log("supported", f"claim: {claim} | context: {context}", str(verdict))
        return verdict

    async def relevant(self, question: str, text: str, reference: Optional[str] = None) -> Optional[bool]:
        want = set(tokens(reference or "")) - STOP
        verdict = bool(want) and len(want & set(tokens(text))) / len(want) >= 0.5 or self.judge.relevant(question, text)
        self._log("relevant", f"question: {question} | reference: {reference} | text: {text}", str(verdict))
        return verdict

    async def questions(self, answer: str, n: int) -> List[str]:
        out = extract_claims(answer)[:n]  # a real judge writes questions; here each statement stands for one
        self._log("questions", f"statements of: {answer}", json.dumps(out))
        return out

    async def similarity(self, a: str, b: str) -> Optional[float]:
        x, y = set(tokens(a)) - STOP, set(tokens(b)) - STOP
        score = len(x & y) / math.sqrt(len(x) * len(y)) if x and y else 0.0
        self._log("similarity", f"{a} | {b}", f"{score:.4f}")
        return score

    async def steps(self, criteria: str) -> List[str]:
        return list(DEFAULT_STEPS)

    async def rubric(self, name: str, criteria: str, steps: Sequence[str], fields: Mapping[str, str]) -> Optional[Tuple[float, str]]:
        if name != "correctness" or not fields.get("reference"):
            self._log("rubric", f"{name}: {criteria}", None, "lexical backend cannot grade this rubric")
            return None
        claims = extract_claims(fields["actual_output"])
        if not claims:
            return None
        hits = [self.judge.supported(c, fields["reference"]) for c in claims]
        score = sum(hits) / len(hits)
        self._log("rubric", f"{name}: claims vs reference", f"{score:.4f}")
        return score, f"{sum(hits)} of {len(hits)} claims supported by the reference"


_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    match = _JSON.search(text or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


class LLMBackend(Backend):
    """A real model as the judge. Pin `judge_model` including its version: changing it changes every number. Using the
    model that wrote the answers as its judge inflates scores, so that is refused."""

    def __init__(self, complete: Complete, judge_model: str, generator_model: Optional[str] = None, embedder: Any = None):
        super().__init__()
        if generator_model and generator_model == judge_model:
            raise ValueError("the judge must not be the model that generated the answers (self-evaluation inflates scores)")
        self.complete, self.embedder, self.id = complete, embedder, f"llm:{judge_model}"

    async def _call(self, kind: str, system: str, user: str, tokens_: int = 200) -> Optional[str]:
        try:
            reply = await self.complete(system, user, tokens_)
        except Exception as e:
            self._log(kind, f"{system}\n{user}", None, f"{type(e).__name__}: {e}")
            return None
        self._log(kind, f"{system}\n{user}", reply)
        return reply

    async def _yes_no(self, kind: str, system: str, user: str) -> Optional[bool]:
        reply = await self._call(kind, system, user, 5)
        first = (reply or "").strip().lower().split()[:1]
        word = first[0].strip(".,!") if first else ""
        return True if word == "yes" else False if word == "no" else None

    async def claims(self, text: str) -> List[str]:
        reply = await self._call("claims", "Break the answer into simple factual claims, one per line. No numbering.", text)
        lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip() for ln in (reply or "").splitlines()]
        return [ln for ln in lines if ln] or extract_claims(text)  # a failed split falls back to sentences

    async def supported(self, claim: str, context: str) -> Optional[bool]:
        return await self._yes_no("supported", "Answer yes or no: is the claim fully supported by the context?", f"Context:\n{context}\n\nClaim: {claim}")

    async def relevant(self, question: str, text: str, reference: Optional[str] = None) -> Optional[bool]:
        ref = f"\nReference answer: {reference}" if reference else ""
        return await self._yes_no("relevant", "Answer yes or no: is the text useful for answering the question?", f"Question: {question}{ref}\n\nText: {text}")

    async def questions(self, answer: str, n: int) -> List[str]:
        reply = await self._call("questions", f"Write {n} questions this answer could be the answer to, one per line. No numbering.", answer)
        return [ln.strip() for ln in (reply or "").splitlines() if ln.strip()][:n]

    async def similarity(self, a: str, b: str) -> Optional[float]:
        if self.embedder is None:
            return await LexicalBackend().similarity(a, b)
        try:
            va, vb = await self.embedder.embed_query(a), await self.embedder.embed_query(b)
            denom = float((va @ va) ** 0.5 * (vb @ vb) ** 0.5)
            return float(va @ vb) / denom if denom else 0.0
        except Exception:
            return None

    async def steps(self, criteria: str) -> List[str]:
        reply = await self._call("steps", "Write 3 to 5 numbered evaluation steps for judging the criteria. One per line.", criteria)
        steps = [re.sub(r"^\s*\d+[.)]\s*", "", ln).strip() for ln in (reply or "").splitlines() if ln.strip()]
        return steps[:6] or list(DEFAULT_STEPS)

    async def rubric(self, name: str, criteria: str, steps: Sequence[str], fields: Mapping[str, str]) -> Optional[Tuple[float, str]]:
        body = "\n".join(f"{k}: {v}" for k, v in fields.items() if v)
        listed = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        reply = await self._call("rubric", 'You are an evaluation judge. Follow the steps. Reply with JSON only: {"score": <integer 0-10>, "reason": "<one sentence>"}.',
                                 f"Criteria: {criteria}\nEvaluation steps:\n{listed}\n\n{body}", 120)
        data = parse_json_object(reply or "")
        try:
            score = float(data["score"]) if data else None
        except (KeyError, TypeError, ValueError):
            score = None
        if score is None or not 0 <= score <= 10:
            return None
        return score / 10.0, str(data.get("reason", "")) if data else ""


# ---------------------------------------------------------------------------------------------------- metric building blocks
@dataclass
class Measure:
    score: Optional[float]
    reason: str = ""
    unjudged: int = 0
    skipped: bool = False


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


async def faithfulness(backend: Backend, case: EvalCase, per_chunk: bool = False) -> Measure:
    """Share of the answer's claims the context supports. RAGAS checks each claim against the whole context; DeepEval
    style (per_chunk) needs a single chunk to support it."""
    claims = await backend.claims(strip_citations(case.answer))
    if not claims:
        return Measure(None, "no claims could be extracted from the answer")
    blob, verdicts = "\n".join(case.contexts), []
    for claim in claims:
        if per_chunk:
            each = [await backend.supported(claim, c) for c in case.contexts]
            verdicts.append(True if any(v is True for v in each) else None if any(v is None for v in each) else False)
        else:
            verdicts.append(await backend.supported(claim, blob))
    judged = [v for v in verdicts if v is not None]
    if not judged:
        return Measure(None, "the judge returned no usable verdicts", len(verdicts))
    return Measure(sum(judged) / len(judged), f"{sum(judged)} of {len(judged)} claims supported", len(verdicts) - len(judged))


async def answer_relevancy_from_questions(backend: Backend, case: EvalCase, n: int = 3) -> Measure:
    """RAGAS: questions the answer could answer, compared with the real question."""
    generated = await backend.questions(strip_citations(case.answer), n)
    if not generated:
        return Measure(None, "no questions could be generated from the answer")
    sims = [await backend.similarity(case.question, g) for g in generated]
    kept = [s for s in sims if s is not None]
    if not kept:
        return Measure(None, "similarity could not be computed", len(sims))
    return Measure(max(0.0, min(1.0, sum(kept) / len(kept))), f"mean similarity over {len(kept)} generated questions", len(sims) - len(kept))


async def answer_relevancy_from_statements(backend: Backend, case: EvalCase) -> Measure:
    """DeepEval: the share of the answer's statements that are relevant to the question."""
    statements = await backend.claims(strip_citations(case.answer))
    if not statements:
        return Measure(None, "no statements could be extracted from the answer")
    verdicts = [await backend.relevant(case.question, s) for s in statements]
    judged = [v for v in verdicts if v is not None]
    if not judged:
        return Measure(None, "the judge returned no usable verdicts", len(verdicts))
    return Measure(sum(judged) / len(judged), f"{sum(judged)} of {len(judged)} statements relevant", len(verdicts) - len(judged))


async def context_precision(backend: Backend, case: EvalCase) -> Measure:
    """Rank-aware precision: the mean of precision@k over the positions that hold a relevant chunk, so a relevant chunk
    ranked first scores higher than the same chunk ranked second."""
    if not case.contexts:
        return Measure(None, "no retrieved context", skipped=True)
    verdicts = [await backend.relevant(case.question, c, case.reference or case.answer) for c in case.contexts]
    judged = [v for v in verdicts if v is not None]
    if not judged:
        return Measure(None, "the judge returned no usable verdicts", len(verdicts))
    hits = [sum(judged[: k + 1]) / (k + 1) for k, v in enumerate(judged) if v]
    return Measure(sum(hits) / len(hits) if hits else 0.0, f"relevant chunks at ranks {[i + 1 for i, v in enumerate(judged) if v]}", len(verdicts) - len(judged))


async def context_recall(backend: Backend, case: EvalCase, per_chunk: bool = False) -> Measure:
    """Share of the reference answer's claims that the retrieved context contains."""
    if not case.reference:
        return Measure(None, "no reference answer", skipped=True)
    claims = await backend.claims(case.reference)
    if not claims:
        return Measure(None, "no claims could be extracted from the reference")
    blob, verdicts = "\n".join(case.contexts), []
    for claim in claims:
        if per_chunk:
            each = [await backend.supported(claim, c) for c in case.contexts]
            verdicts.append(True if any(v is True for v in each) else None if any(v is None for v in each) else False)
        else:
            verdicts.append(await backend.supported(claim, blob))
    judged = [v for v in verdicts if v is not None]
    if not judged:
        return Measure(None, "the judge returned no usable verdicts", len(verdicts))
    return Measure(sum(judged) / len(judged), f"{sum(judged)} of {len(judged)} reference claims found in the context", len(verdicts) - len(judged))


# ---------------------------------------------------------------------------------------------------- evaluators
class Evaluator:
    name = "evaluator"
    metrics: Tuple[str, ...] = ()
    thresholds: Mapping[str, float] = {}

    def __init__(self, backend: Backend, timeout: float = 30.0, thresholds: Optional[Mapping[str, float]] = None):
        self.backend, self.timeout = backend, timeout
        if thresholds is not None:
            self.thresholds = dict(thresholds)

    async def _compute(self, case: EvalCase, metric: str) -> Measure:
        raise NotImplementedError

    async def evaluate(self, case: EvalCase) -> List[MetricResult]:
        return [await self._measure(case, m) for m in self.metrics]

    async def _measure(self, case: EvalCase, metric: str) -> MetricResult:
        self.backend.drain()
        start, error = time.perf_counter(), None
        try:
            if is_abstention(case.answer) and metric != "context_precision":
                m = Measure(None, "the answer is an abstention", skipped=True)
            else:
                m = await asyncio.wait_for(self._compute(case, metric), self.timeout)
        except asyncio.TimeoutError:
            m, error = Measure(None, "evaluation timed out"), f"timeout after {self.timeout}s"
        except Exception as e:  # a broken metric must not take the whole run down, and must not look like a zero
            m, error = Measure(None, "evaluation raised an error"), f"{type(e).__name__}: {e}"
        status = "skipped" if m.skipped else "unjudged" if m.score is None else "partial" if m.unjudged else "scored"
        limit = self.thresholds.get(metric)
        passed = None if (m.score is None or limit is None) else m.score >= limit
        score = None if m.score is None else round(float(m.score), 6)
        return MetricResult(case.id, self.name, metric, score, status, m.reason, error, self.backend.id, self.backend.drain(),
                            round((time.perf_counter() - start) * 1000, 3), limit, passed, m.unjudged)


class RagasEvaluator(Evaluator):
    name, metrics = "ragas", ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

    async def _compute(self, case: EvalCase, metric: str) -> Measure:
        b = self.backend
        return await {"faithfulness": lambda: faithfulness(b, case), "answer_relevancy": lambda: answer_relevancy_from_questions(b, case),
                "context_precision": lambda: context_precision(b, case), "context_recall": lambda: context_recall(b, case)}[metric]()


class DeepEvalEvaluator(Evaluator):
    """Test-driven: every metric has a threshold and a pass/fail, so a run can gate a merge."""

    name, metrics = "deepeval", ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
    thresholds = {"faithfulness": 0.85, "answer_relevancy": 0.7, "context_precision": 0.7, "context_recall": 0.7}

    async def _compute(self, case: EvalCase, metric: str) -> Measure:
        b = self.backend
        return await {"faithfulness": lambda: faithfulness(b, case, per_chunk=True), "answer_relevancy": lambda: answer_relevancy_from_statements(b, case),
                "context_precision": lambda: context_precision(b, case), "context_recall": lambda: context_recall(b, case, per_chunk=True)}[metric]()


@dataclass(frozen=True)
class Rubric:
    name: str  # the canonical metric name this rubric reports as, or a custom one
    criteria: str
    steps: Optional[Tuple[str, ...]] = None  # None: the judge writes them (G-Eval's chain of thought)
    needs_reference: bool = False
    threshold: float = 0.5


CORRECTNESS = Rubric("correctness", "The answer is factually accurate and agrees with the expected output.",
                     ("Read the expected output.", "Read the actual output.", "List the factual claims in the actual output.", "Mark each claim supported or unsupported by the expected output.", "Score the fraction supported, from 0 to 10."), True)
SOURCE_CITATION = Rubric("source_citation", "The answer cites a source for its claims, and the cited source supports them.")


class GEvalEvaluator(Evaluator):
    name = "geval"

    def __init__(self, backend: Backend, rubrics: Sequence[Rubric] = (CORRECTNESS, SOURCE_CITATION), **kw: Any):
        super().__init__(backend, **kw)
        self.rubrics = {r.name: r for r in rubrics}
        self.metrics = tuple(self.rubrics)
        self.thresholds = {r.name: r.threshold for r in rubrics}

    async def _compute(self, case: EvalCase, metric: str) -> Measure:
        rubric = self.rubrics[metric]
        if rubric.needs_reference and not case.reference:
            return Measure(None, "no reference answer", skipped=True)
        steps = list(rubric.steps) if rubric.steps else await self.backend.steps(rubric.criteria)
        fields = {"input": case.question, "actual_output": case.answer, "reference": case.reference or "", "context": "\n".join(case.contexts)}
        graded = await self.backend.rubric(rubric.name, rubric.criteria, steps, fields)
        if graded is None:
            return Measure(None, "the judge gave no usable score", 1)
        return Measure(graded[0], graded[1])


# ---------------------------------------------------------------------------------------------------- runs, reports, comparison
@dataclass
class ComparisonReport:
    judges: Dict[str, str]  # evaluator -> judge id
    cases: List[str]
    results: List[MetricResult]

    def to_json(self, include_timing: bool = False) -> str:
        data = asdict(self)
        if not include_timing:  # timing varies run to run; without it the file is reproducible byte for byte
            for r in data["results"]:
                del r["elapsed_ms"]
        return json.dumps(data, indent=2, sort_keys=True) + "\n"

    def select(self, evaluator: str, metric: str) -> List[MetricResult]:
        return [r for r in self.results if r.evaluator == evaluator and r.metric == metric]

    def summary(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in self.results:
            cell = out.setdefault(r.evaluator, {}).setdefault(r.metric, {"scores": [], "unjudged": 0, "skipped": 0, "partial": 0, "failed": 0})
            if r.score is not None:
                cell["scores"].append(r.score)
            cell["unjudged"] += r.status == "unjudged"
            cell["skipped"] += r.status == "skipped"
            cell["partial"] += r.status == "partial"
            cell["failed"] += r.passed is False
        return {e: {m: {"mean": None if not c["scores"] else round(sum(c["scores"]) / len(c["scores"]), 4), "n": len(c["scores"]), **{k: c[k] for k in ("unjudged", "skipped", "partial", "failed")}}
                    for m, c in ms.items()} for e, ms in out.items()}


async def run_evaluation(cases: Sequence[EvalCase], evaluators: Sequence[Evaluator]) -> ComparisonReport:
    """Every evaluator on every case, in order (one backend traces one metric at a time)."""
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("case ids must be unique")
    results = [r for case in cases for ev in evaluators for r in await ev.evaluate(case)]
    return ComparisonReport({ev.name: ev.backend.id for ev in evaluators}, [c.id for c in cases], results)


def bottom_cases(report: ComparisonReport, evaluator: str, metric: str, fraction: float = 0.1) -> List[MetricResult]:
    """The worst-scoring cases (at least one). A good mean can hide a few catastrophic failures."""
    scored = sorted((r for r in report.select(evaluator, metric) if r.score is not None), key=lambda r: (r.score, r.case_id))
    return scored[: max(1, math.ceil(len(scored) * fraction))] if scored else []


def gate(report: ComparisonReport) -> List[MetricResult]:
    """Results that failed their threshold (evaluators with thresholds only): the CI check."""
    return [r for r in report.results if r.passed is False]


def _ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1  # ties share the average rank
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Rank correlation; None when it is undefined (fewer than 2 points, or one side never varies)."""
    if len(xs) != len(ys):
        raise ValueError("need paired values")
    if len(xs) < 2:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sx, sy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sx * sy)


def compare_with_manual(report: ComparisonReport, manual: Mapping[str, Mapping[str, float]], tolerance: float = 0.25) -> List[Dict[str, Any]]:
    """How far each automated judge is from the human labels, per evaluator and metric. Unjudged cases are left out of the
    comparison and counted. `calibrated` needs both a rank correlation of at least 0.7 AND at least 50 labelled cases."""
    rows = []
    for ev in report.judges:
        for metric in sorted({r.metric for r in report.results if r.evaluator == ev}):
            pairs, left_out = [], 0
            for r in report.select(ev, metric):
                human = manual.get(r.case_id, {}).get(metric)
                if human is None:
                    continue
                if r.score is None:
                    left_out += 1
                else:
                    pairs.append((r.score, human))
            auto, human = [p[0] for p in pairs], [p[1] for p in pairs]
            rho = spearman(auto, human) if pairs else None
            rows.append({
                "evaluator": ev, "metric": metric, "n": len(pairs), "left_out": left_out,
                "spearman": None if rho is None else round(rho, 4),
                "mae": round(sum(abs(a - h) for a, h in pairs) / len(pairs), 4) if pairs else None,
                "within_tolerance": round(sum(abs(a - h) <= tolerance for a, h in pairs) / len(pairs), 4) if pairs else None,
                "pass_agreement": round(sum((a >= 0.5) == (h >= 0.5) for a, h in pairs) / len(pairs), 4) if pairs else None,
                "calibrated": bool(rho is not None and rho >= CALIBRATION_RHO and len(pairs) >= MIN_CALIBRATION_CASES),
            })
    return rows


def load_review_cases(path: Optional[Path] = None) -> Tuple[List[EvalCase], Dict[str, Dict[str, float]]]:
    raw = json.loads((path or DATA_DIR / "review_cases.json").read_text(encoding="utf-8"))["cases"]
    cases, manual, seen = [], {}, set()
    for c in raw:
        if c["id"] in seen:
            raise ValueError(f"duplicate case id {c['id']!r}")
        seen.add(c["id"])
        bad = {m: v for m, v in c.get("human", {}).items() if m not in CANONICAL or not 0 <= v <= 1}
        if bad:
            raise ValueError(f"{c['id']}: invalid human labels {bad}")
        cases.append(EvalCase(c["id"], c["question"], c["answer"], tuple(c["contexts"]), c.get("reference")))
        manual[c["id"]] = dict(c.get("human", {}))
    return cases, manual


async def cases_from_pipeline(pipeline: Pipeline, dataset: Dataset) -> List[EvalCase]:
    """Run a Stage 37 pipeline over the answerable qrels and turn its outputs into cases for these evaluators."""
    cases = []
    for q in dataset.qrels:
        if q.answerable:
            out = await pipeline(q.query)
            cases.append(EvalCase(q.qid, q.query, out.answer, tuple(out.context), q.gold_answer_substring or None))
    return cases


def default_evaluators(backend: Optional[Backend] = None, **kw: Any) -> List[Evaluator]:
    backend = backend or LexicalBackend()
    return [RagasEvaluator(backend, **kw), DeepEvalEvaluator(backend, **kw), GEvalEvaluator(backend, **kw)]


def format_summary(report: ComparisonReport) -> str:
    rows = [f"{'evaluator':<9} {'metric':<18} {'mean':>6} {'n':>3} {'unjudged':>8} {'skipped':>7} {'failed gate':>11}"]
    for ev, metrics in report.summary().items():
        for m, c in metrics.items():
            mean = "n/a" if c["mean"] is None else f"{c['mean']:.3f}"
            rows.append(f"{ev:<9} {m:<18} {mean:>6} {c['n']:>3} {c['unjudged']:>8} {c['skipped']:>7} {c['failed']:>11}")
    return "\n".join(rows)


def format_manual(rows: Sequence[Mapping[str, Any]]) -> str:
    fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
    out = [f"{'evaluator':<9} {'metric':<18} {'n':>3} {'rho':>6} {'mae':>5} {'within':>6} {'pass=':>6}  calibrated"]
    for r in rows:
        out.append(f"{r['evaluator']:<9} {r['metric']:<18} {r['n']:>3} {fmt(r['spearman']):>6} {fmt(r['mae']):>5} {fmt(r['within_tolerance']):>6} {fmt(r['pass_agreement']):>6}  {'yes' if r['calibrated'] else 'no'}")
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run RAGAS-, DeepEval- and G-Eval-style evaluators on the same cases.")
    ap.add_argument("--save", type=Path, help="write the full report (with every judge prompt) to this file")
    ap.add_argument("--gate", action="store_true", help="exit 1 if any DeepEval-style threshold fails")
    args = ap.parse_args(argv)
    cases, manual = load_review_cases()
    report = asyncio.run(run_evaluation(cases, default_evaluators()))
    print(f"{len(cases)} cases, judges: {report.judges}\n\n{format_summary(report)}\n\nagainst manual review:\n{format_manual(compare_with_manual(report, manual))}")
    worst = bottom_cases(report, "ragas", "faithfulness", 0.2)
    print("\nlowest ragas faithfulness:", ", ".join(f"{r.case_id}={r.score:.2f}" for r in worst))
    failed = gate(report)
    print(f"gate: {len(failed)} threshold failures")
    if args.save:
        args.save.write_text(report.to_json(), encoding="utf-8")
    return 1 if args.gate and failed else 0


if __name__ == "__main__":
    sys.exit(main())
