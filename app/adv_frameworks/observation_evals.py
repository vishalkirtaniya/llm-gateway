"""Stage 27 (part 2) - From traces to judgement: sessions, judges, dashboard, drift.

Tracing without evaluation is just expensive logging. This is the layer the
three platforms sell on top of spans, built on the Stage 27 tracer:

    TraceStore       ingest traces, group them by session
    RuleJudge        deterministic rubric (the lesson's scripted judge, on real spans)
    LLMJudge         rubric judge that is GROUNDED in the tool evidence, and returns
                     UNJUDGED (never a fake 0) when it cannot produce a valid score
    dashboard        failure rate, top failure reasons, score distribution, latency
    compare_versions prompt version vs score: bisect a regression to the prompt
    drift            new behaviour signatures vs a baseline (Phoenix-style clustering)
    retrieval        RAG relevancy recorded on retriever spans
    pick_platform    Langfuse / Phoenix / Opik by need

Run:  python -m app.adv_frameworks.observation_evals
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence

from ..config import settings
from .observability import Span

# 1. Store: spans -> traces -> sessions


def root_of(spans: List[Span]) -> Span:
    return next(s for s in spans if s.parent_id is None)


class TraceStore:
    def __init__(self) -> None:
        self.traces: Dict[str, List[Span]] = {}

    def ingest(self, spans: List[Span]) -> None:
        if spans:
            self.traces[spans[0].trace_id] = spans

    def ingest_many(self, traces: Iterable[List[Span]]) -> None:
        for t in traces:
            self.ingest(t)

    @classmethod
    def from_jsonl(cls, path: Path) -> "TraceStore":
        store, grouped = cls(), {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            u = d.get("usage", {})
            span = Span(
                d["trace_id"],
                d["span_id"],
                d["parent_id"],
                d["name"],
                d["kind"],
                d["start"],
                d["end"],
                d["attributes"],
                d["status"],
                d["error"],
                [
                    (e["name"], {k: v for k, v in e.items() if k != "name"})
                    for e in d["events"]
                ],
                u.get("input", 0),
                u.get("output", 0),
                u.get("cost"),
                d.get("scores", {}),
            )
            grouped.setdefault(d["trace_id"], []).append(span)
        store.ingest_many(grouped.values())
        return store

    def sessions(self) -> Dict[str, List[List[Span]]]:
        out: Dict[str, List[List[Span]]] = {}
        for spans in self.traces.values():
            root = root_of(spans)
            out.setdefault(str(root.attrs.get("session.id", root.trace_id)), []).append(
                spans
            )
        return out


def flatten(traces: List[List[Span]]) -> List[Span]:
    return [s for t in traces for s in t]


# 2. Judges


@dataclass
class Judgment:
    score: Optional[float]  # None = UNJUDGED
    verdict: str  # PASS | WARN | FAIL | UNJUDGED
    reasons: List[str] = field(default_factory=list)


def verdict_for(score: Optional[float]) -> str:
    if score is None:
        return "UNJUDGED"
    if score >= settings.OBS_PASS_SCORE:
        return "PASS"
    if score >= settings.OBS_WARN_SCORE:
        return "WARN"
    return "FAIL"


class RuleJudge:
    """Deterministic rubric. Cheap, repeatable, and the baseline any LLM judge is compared to."""

    def __init__(self, expects_tools: bool = True):
        self.expects_tools = expects_tools

    async def judge(self, spans: List[Span]) -> Judgment:
        score, why = 1.0, []
        roots = [s for s in spans if s.parent_id is None]
        if any(s.status == "error" for s in spans):
            score -= 0.4
            why.append("error span present")
        if not any(r.attrs.get("output") for r in roots):
            score -= 0.3
            why.append("no final answer")
        if self.expects_tools and not any(s.kind == "tool" for s in spans):
            score -= 0.1
            why.append("no tool used")
        if sum(s.tokens_in + s.tokens_out for s in spans) > settings.OBS_TOKEN_BUDGET:
            score -= 0.1
            why.append("over token budget")
        if any(s.attrs.get("guardrail.tripped") for s in spans):
            score -= 0.1
            why.append("PII/secret reached the logs (guardrail tripped)")
        score = max(0.0, round(score, 4))
        return Judgment(score, verdict_for(score), why)


Complete = Callable[
    [str, str, int], Awaitable[str]
]  # (system, user, max_tokens) -> text


@dataclass(frozen=True)
class Criterion:
    name: str
    description: str
    weight: float = 1.0


DEFAULT_RUBRIC = (
    Criterion(
        "correctness",
        "Every factual claim in the answer is supported by the EVIDENCE below.",
        2.0,
    ),
    Criterion(
        "scope", "The answer addresses the question asked and nothing outside it."
    ),
    Criterion("tone", "The answer is clear and appropriately polite."),
)


class LLMJudge:
    """A judge with no evidence just grades prose. This one is shown what the tools returned."""

    def __init__(
        self, complete: Complete, rubric: Sequence[Criterion] = DEFAULT_RUBRIC
    ):
        self.complete, self.rubric = complete, tuple(rubric)

    def prompt(self, spans: List[Span]) -> str:
        root = root_of(spans)
        evidence = [
            f"- {s.name}: {str(s.attrs.get('output'))[:300]}"
            for s in spans
            if s.kind == "tool"
        ]
        rubric = "\n".join(f"- {c.name}: {c.description}" for c in self.rubric)
        return (
            f"QUESTION: {root.attrs.get('input')}\nANSWER: {root.attrs.get('output')}\n"
            f"EVIDENCE (tool results):\n{chr(10).join(evidence) or '(none)'}\nRUBRIC:\n{rubric}\n"
            'Reply with JSON only: {"scores": {"<criterion>": <0..1>}, "reason": "<one sentence>"}'
        )

    async def judge(self, spans: List[Span]) -> Judgment:
        try:
            raw = await self.complete(
                "You are a strict evaluator.", self.prompt(spans), 300
            )
            data = json.loads(raw)
            scores = data["scores"]
            total = sum(c.weight for c in self.rubric)
            value = (
                sum(
                    max(0.0, min(1.0, float(scores[c.name]))) * c.weight
                    for c in self.rubric
                )
                / total
            )
        except (
            Exception
        ) as exc:  # a judge that cannot judge says so; it does not score 0
            return Judgment(None, "UNJUDGED", [f"judge failed: {type(exc).__name__}"])
        value = round(value, 4)
        return Judgment(value, verdict_for(value), [str(data.get("reason", ""))])


async def evaluate_async(store: TraceStore, judge) -> Dict[str, Judgment]:
    sessions = store.sessions()
    results = await asyncio.gather(
        *(judge.judge(flatten(t)) for t in sessions.values())
    )
    return dict(zip(sessions.keys(), results))


def evaluate(store: TraceStore, judge) -> Dict[str, Judgment]:
    return asyncio.run(evaluate_async(store, judge))


# 3. Dashboard


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1)]


def failure_reasons(spans: List[Span]) -> Counter:
    return Counter(
        str(s.attrs.get("error.reason", "unknown"))
        for s in spans
        if s.status == "error"
    )


def dashboard(store: TraceStore, judgments: Dict[str, Judgment]) -> Dict[str, Any]:
    sessions = store.sessions()
    rows = []
    for sid, traces in sessions.items():
        spans = flatten(traces)
        j = judgments.get(sid, Judgment(None, "UNJUDGED"))
        costs = [s.cost for s in spans if s.cost is not None]
        rows.append(
            {
                "session": sid,
                "traces": len(traces),
                "spans": len(spans),
                "errors": sum(1 for s in spans if s.status == "error"),
                "score": j.score,
                "verdict": j.verdict,
                "why": j.reasons,
                "cost": round(sum(costs), 6) if costs else None,
                "reasons": dict(failure_reasons(spans)),
            }
        )
    judged = [r["score"] for r in rows if r["score"] is not None]
    walls = [root_of(t).duration for t in store.traces.values()]
    top = Counter()
    for r in rows:
        top.update(r["reasons"])
    buckets = {"<0.5": 0, "0.5-0.8": 0, ">=0.8": 0}
    for v in judged:
        buckets[
            "<0.5"
            if v < settings.OBS_WARN_SCORE
            else "0.5-0.8"
            if v < settings.OBS_PASS_SCORE
            else ">=0.8"
        ] += 1
    return {
        "sessions": len(rows),
        "failure_rate": round(sum(1 for r in rows if r["errors"]) / len(rows), 4)
        if rows
        else 0.0,
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "mean_score": round(sum(judged) / len(judged), 4)
        if judged
        else None,  # UNJUDGED excluded, not counted as 0
        "score_distribution": buckets,
        "top_failures": top.most_common(),
        "latency_p50": round(percentile(walls, 0.5), 4),
        "latency_p95": round(percentile(walls, 0.95), 4),
        "worst": sorted(
            (r for r in rows if r["score"] is not None), key=lambda r: r["score"]
        )[:3],
        "rows": rows,
    }


# 4. Prompt versions and regressions


def compare_versions(
    store: TraceStore, judgments: Dict[str, Judgment], order: Optional[List[str]] = None
) -> Dict[str, Any]:
    by_version: Dict[str, List[float]] = {}
    for sid, traces in store.sessions().items():
        j = judgments.get(sid)
        if j is None or j.score is None:
            continue
        version = str(root_of(traces[0]).attrs.get("prompt.version", "unversioned"))
        by_version.setdefault(version, []).append(j.score)
    means = {v: round(sum(x) / len(x), 4) for v, x in by_version.items()}
    names = [v for v in (order or sorted(means)) if v in means]
    regressions = []
    for prev, cur in zip(names, names[1:]):
        if means[prev] - means[cur] >= settings.OBS_REGRESSION_DROP:
            regressions.append(
                {"from": prev, "to": cur, "drop": round(means[prev] - means[cur], 4)}
            )
    return {
        "mean_by_version": means,
        "regressions": regressions,
        "unversioned": "unversioned" in means,
    }


# 5. Behavioural drift: cluster traces by their shape


def signature(spans: List[Span]) -> str:
    names, last, run = [], None, 0
    for s in spans:
        if s.parent_id is None:
            continue
        if s.name == last:
            run += 1
            continue
        if run:
            names[-1] += f"*{run + 1}"
        names.append(s.name)
        last, run = s.name, 0
    if run:
        names[-1] += f"*{run + 1}"
    return ">".join(names) or "(empty)"


def drift(
    baseline: TraceStore, current: TraceStore, min_share: float = 0.1
) -> List[Dict[str, Any]]:
    known = {signature(t) for t in baseline.traces.values()}
    counts = Counter(signature(t) for t in current.traces.values())
    total = sum(counts.values()) or 1
    return [
        {"signature": sig, "share": round(n / total, 4)}
        for sig, n in counts.most_common()
        if sig not in known and n / total >= min_share
    ]


# 6. Retrieval relevancy (RAG), recorded on a retriever span

_WORD = re.compile(r"[a-z0-9]{4,}")


def retrieval_relevancy(query: str, docs: Sequence[str]) -> float:
    q = set(_WORD.findall(query.lower()))
    if not q or not docs:
        return 0.0
    return round(
        sum(len(q & set(_WORD.findall(d.lower()))) / len(q) for d in docs) / len(docs),
        4,
    )


def record_retrieval(span: Span, query: str, docs: Sequence[str]) -> float:
    score = retrieval_relevancy(query, docs)
    span.set("retrieval.query", query)
    span.set("retrieval.docs", len(docs))
    span.set(
        "retrieval.relevancy", score
    )  # a number survives export; a list of documents may not
    return score


# 7. Choosing a platform

PLATFORMS = {
    "langfuse": {
        "license": "MIT",
        "osi": True,
        "strong": {"prompt_management", "sessions", "all_in_one", "evals"},
    },
    "phoenix": {
        "license": "Elastic License 2.0 (not OSI open source)",
        "osi": False,
        "strong": {"rag_eval", "drift", "auto_instrumentation", "clustering"},
    },
    "opik": {
        "license": "Apache 2.0",
        "osi": True,
        "strong": {"optimization", "guardrails", "experiments"},
    },
}


def pick_platform(needs: Iterable[str], require_osi: bool = False) -> str:
    wanted = set(needs)
    best, best_score = "langfuse", -1
    for name, info in PLATFORMS.items():  # dict order = tie-break (Langfuse first)
        if require_osi and not info["osi"]:
            continue
        score = len(wanted & info["strong"])
        if score > best_score:
            best, best_score = name, score
    return best


# 8. Demo


def demo() -> None:
    from .observability import MemoryExporter, Tracer

    mem = MemoryExporter()
    tracer = Tracer([mem])

    def one(
        session: str,
        version: str,
        tools: int = 1,
        fail: Optional[str] = None,
        answer: str = "done",
        tokens: int = 300,
    ):
        try:
            with tracer.span(
                "agent.run",
                "agent",
                input="q",
                **{"session.id": session, "prompt.version": version},
            ) as root:
                with tracer.span("llm.decide", "llm") as llm:
                    llm.set_usage(tokens, 10, "demo-large")
                for _ in range(tools):
                    with tracer.span("tool.search", "tool", input="q") as t:
                        t.set("output", "3 results")
                if fail:
                    err = RuntimeError(fail)
                    err.reason = fail
                    raise err
                root.set("output", answer)
        except RuntimeError:
            pass

    one("s001", "v1")
    one("s002", "v1", fail="rate_limited")
    one("s003", "v2", answer="", tokens=2500)
    one("s004", "v2", answer="contact me at bob@example.com")
    store = TraceStore()
    store.ingest_many(mem.traces)
    judgments = evaluate(store, RuleJudge())
    d = dashboard(store, judgments)
    print(f"{'session':<8}{'verdict':<9}{'score':>6}  why")
    for r in d["rows"]:
        print(
            f"{r['session']:<8}{r['verdict']:<9}{r['score']:>6}  {'; '.join(r['why']) or '-'}"
        )
    print(
        f"\nfailure_rate={d['failure_rate']}  mean_score={d['mean_score']}  top_failures={d['top_failures']}"
    )
    print("by prompt version:", compare_versions(store, judgments))
    print(
        "platform for RAG drift + OSI license only:",
        pick_platform({"rag_eval", "drift"}, require_osi=True),
    )


def main(argv: Optional[List[str]] = None) -> int:
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
