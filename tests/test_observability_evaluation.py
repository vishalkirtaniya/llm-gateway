"""Stage 27 (part 2) checks - run: python tests/test_obs_eval.py"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.adv_frameworks.observation_evals import (
    Criterion,
    LLMJudge,
    RuleJudge,
    TraceStore,
    compare_versions,
    dashboard,
    drift,
    evaluate,
    pick_platform,
    record_retrieval,
    retrieval_relevancy,
    signature,
)
from app.adv_frameworks.observability import JsonlExporter, MemoryExporter, Tracer

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"ok {passed}: {name}")


def make(runs):
    """runs: list of dicts -> (store, tracer-exporter). Each dict describes one trace."""
    mem = MemoryExporter()
    t = Tracer([mem])
    for r in runs:
        try:
            with t.span(
                "agent.run",
                "agent",
                input=r.get("q", "q"),
                **{
                    "session.id": r["session"],
                    "prompt.version": r.get("version", "v1"),
                },
            ) as root:
                with t.span("llm.decide", "llm") as llm:
                    llm.set_usage(r.get("tokens", 100), 10, "demo-large")
                for _ in range(r.get("tools", 1)):
                    with t.span("tool.search", "tool", input="q") as tool:
                        tool.set("output", r.get("evidence", "3 results"))
                if r.get("fail"):
                    exc = RuntimeError(r["fail"])
                    if r.get("reason"):
                        exc.reason = r["reason"]
                    raise exc
                root.set("output", r.get("answer", "done"))
        except RuntimeError:
            pass
    store = TraceStore()
    store.ingest_many(mem.traces)
    return store, mem


store, mem = make(
    [
        {"session": "a"},
        {"session": "a"},
        {"session": "b", "fail": "x", "reason": "rate_limited"},
    ]
)
check(
    "traces group into sessions",
    {k: len(v) for k, v in store.sessions().items()} == {"a": 2, "b": 1},
)

j = evaluate(store, RuleJudge())
check("a clean session passes", j["a"].verdict == "PASS" and j["a"].score == 1.0)
check("an errored session without an answer fails", j["b"].verdict == "FAIL")

s2, _ = make([{"session": "c", "tokens": 5000}, {"session": "d", "tools": 0}])
j2 = evaluate(s2, RuleJudge())
check(
    "token overuse costs points",
    j2["c"].score == 0.9 and "over token budget" in j2["c"].reasons,
)
check("not using a tool costs points", j2["d"].score == 0.9)

d = dashboard(store, j)
check(
    "failure reasons come from error.reason", d["top_failures"] == [("rate_limited", 1)]
)
check("failure rate counts sessions with errors", d["failure_rate"] == 0.5)
check("the worst session is listed first", d["worst"][0]["session"] == "b")
check("score distribution buckets add up", sum(d["score_distribution"].values()) == 2)

s3, _ = make([{"session": "e", "fail": "boom"}])
check(
    "a bare exception falls back to its type as the reason",
    dashboard(s3, evaluate(s3, RuleJudge()))["top_failures"][0][0] == "RuntimeError",
)

s4, _ = make([{"session": "p", "answer": "mail bob@example.com"}])
check(
    "PII is redacted and the guardrail trip is recorded",
    any(s.attrs.get("guardrail.tripped") for t in s4.traces.values() for s in t),
)
check(
    "the rule judge penalises a guardrail trip",
    evaluate(s4, RuleJudge())["p"].score == 0.9,
)

s5, _ = make(
    [
        {"session": "v1a", "version": "v1"},
        {"session": "v1b", "version": "v1"},
        {"session": "v2a", "version": "v2", "answer": "", "fail": "x"},
    ]
)
cv = compare_versions(s5, evaluate(s5, RuleJudge()))
check(
    "a regression is bisected to the prompt version",
    cv["regressions"] and cv["regressions"][0]["to"] == "v2",
)
s6, _ = make([{"session": "x1", "version": "v1"}, {"session": "x2", "version": "v2"}])
check(
    "stable versions raise no regression",
    compare_versions(s6, evaluate(s6, RuleJudge()))["regressions"] == [],
)

seen = {}


async def fake_complete(system, user, max_tokens):
    seen["user"] = user
    return json.dumps(
        {"scores": {"correctness": 1.0, "scope": 0.5, "tone": 0.5}, "reason": "ok"}
    )


s7, _ = make(
    [{"session": "g", "q": "what is X?", "evidence": "X is 42", "answer": "42"}]
)
jg = evaluate(s7, LLMJudge(fake_complete))["g"]
check(
    "the LLM judge sees the question, answer and TOOL EVIDENCE",
    "X is 42" in seen["user"]
    and "what is X?" in seen["user"]
    and "EVIDENCE" in seen["user"],
)
check(
    "rubric weights are applied",
    jg.score == round((2 * 1.0 + 0.5 + 0.5) / 4, 4) == 0.75,
)


async def bad_complete(system, user, max_tokens):
    return "I think it is good"


ju = evaluate(s7, LLMJudge(bad_complete))["g"]
check(
    "an unparseable judge reply is UNJUDGED, not a zero",
    ju.score is None and ju.verdict == "UNJUDGED",
)


async def down(system, user, max_tokens):
    raise ConnectionError("judge down")


check(
    "a judge outage is UNJUDGED",
    evaluate(s7, LLMJudge(down))["g"].verdict == "UNJUDGED",
)
mixed = dashboard(s7, {"g": ju})
check(
    "UNJUDGED sessions are excluded from the mean",
    mixed["mean_score"] is None and mixed["verdicts"] == {"UNJUDGED": 1},
)

base, _ = make([{"session": "b1"}, {"session": "b2"}])
same, _ = make([{"session": "n1"}])
check("the same behaviour shape is not drift", drift(base, same) == [])
odd, _ = make(
    [{"session": "o1", "tools": 4}, {"session": "o2", "tools": 4}, {"session": "o3"}]
)
dr = drift(base, odd)
check(
    "a new behaviour shape is flagged with its share",
    len(dr) == 1 and "tool.search*4" in dr[0]["signature"] and dr[0]["share"] > 0.6,
)
check(
    "repeated spans collapse in the signature",
    signature(next(iter(odd.traces.values()))).count(">") <= 3,
)

check(
    "a relevant retrieval scores higher than an irrelevant one",
    retrieval_relevancy("refund policy for orders", ["our refund policy covers orders"])
    > retrieval_relevancy("refund policy for orders", ["weather in lisbon today"]),
)

mem2 = MemoryExporter()
t = Tracer([mem2])
with t.span("agent.run", "agent") as root:
    with t.span("retrieve", "retriever") as rs:
        record_retrieval(rs, "refund policy", ["refund policy text"])
check(
    "relevancy is stored as a number on the retriever span",
    mem2.traces[0][1].attrs["retrieval.relevancy"] > 0,
)

check("RAG + drift needs -> Phoenix", pick_platform({"rag_eval", "drift"}) == "phoenix")
check(
    "prompt management -> Langfuse", pick_platform({"prompt_management"}) == "langfuse"
)
check(
    "optimization + guardrails -> Opik",
    pick_platform({"optimization", "guardrails"}) == "opik",
)
check(
    "requiring an OSI license excludes Phoenix",
    pick_platform({"rag_eval", "drift"}, require_osi=True) != "phoenix",
)

with tempfile.TemporaryDirectory() as dirname:
    path = Path(dirname) / "t.jsonl"
    tr = Tracer([JsonlExporter(path)])
    with tr.span("agent.run", "agent", input="q", **{"session.id": "j1"}) as root:
        with tr.span("tool.search", "tool", input="q") as tool:
            tool.set("output", "ok")
        root.set("output", "done")
    loaded = TraceStore.from_jsonl(path)
    check(
        "traces survive a jsonl round trip and still judge",
        evaluate(loaded, RuleJudge())["j1"].verdict == "PASS",
    )

print(f"\nall {passed} checks passed")
