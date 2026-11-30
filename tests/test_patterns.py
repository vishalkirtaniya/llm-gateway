"""Stage 17 check: runs offline. It ends with 'All checks passed' when everything behaves."""

import asyncio  # runs the async patterns from a plain script
import contextlib  # captures what the command line prints
import io  # an in-memory text buffer
import sys  # lets us fix the import path
from pathlib import Path  # file paths

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)  # lets "python tests/test_patterns.py" find the app package
from app.frameworks.patterns import (
    ALL_LABELS,
    CHAINING,
    EVALUATOR,
    GATEWAY_PATTERNS,
    ORCHESTRATOR,
    PARALLEL,
    ROUTING,
    ScriptedLLM,
    Worker,
    WorkFlowError,
    evaluator_optimizer,
    main,
    orchestrator_workers,
    parallel_vote,
    prompt_chain,
    route,
    run_demo,
)

ROOT = Path(__file__).resolve().parent.parent  # the repo root


def run(coro):  # run one coroutine to completion
    return asyncio.run(coro)


def refuses(coro) -> bool:  # True when the awaited call raises ValueError
    try:  # try the call
        run(coro)
    except ValueError:  # bad input is refused
        return True
    return False  # it did not refuse


# 1. prompt chaining: each step reads the previous output
llm = ScriptedLLM({"a: start": "one", "b: one": "two"})  # scripted replies
res = run(prompt_chain("start", llm, [("first", "a: {text}"), ("second", "b: {text}")]))
assert res.final == "two" and res.stopped is None  # the chain finished
assert [label for label, _ in res.trace] == [
    "first",
    "second",
]  # both steps ran in order
assert llm.calls == ["a: start", "b: one"]  # step 2 received step 1's output
print("1. chain feeds each output into the next step: PASS")

# 2. a gate stops the chain before a bad output reaches the next step
llm = ScriptedLLM({"a: start": "BAD", "b: BAD": "never"})  # step 2 must not run
res = run(
    prompt_chain(
        "start",
        llm,
        [("first", "a: {text}"), ("second", "b: {text}")],
        gate=lambda label, out: "rejected" if out == "BAD" else None,
    )
)
assert res.stopped == "first: rejected" and res.final == "BAD"  # stopped and explained
assert llm.calls == ["a: start"]  # the second step never ran
print("2. a gate stops the chain early: PASS")

# 3. chain input is validated, and braces in the text are safe
assert refuses(prompt_chain("x", ScriptedLLM({}), []))  # no steps
assert refuses(
    prompt_chain("x", ScriptedLLM({}), [("s", "no placeholder")])
)  # no {text}
llm = ScriptedLLM({"echo: {not a field}": "ok"})  # text that looks like a format field
assert run(prompt_chain("{not a field}", llm, [("s", "echo: {text}")])).final == "ok"
print("3. chain refuses bad steps and survives braces: PASS")

# 4. routing: label cleanup, default fallback, and no handler
handlers = {
    "refund": lambda t: "refund filed",
    "default": lambda t: "human",
}  # two handlers
r = run(route("money back", lambda t: " Refund\n", handlers))  # messy classifier output
assert r.label == "refund" and r.output == "refund filed" and not r.used_default
r = run(route("???", lambda t: "weather", handlers))  # a class with no handler
assert r.output == "human" and r.used_default and r.handled  # the default ran
r = run(
    route("???", lambda t: "weather", {"refund": lambda t: "x"})
)  # no default either
assert r.output is None and not r.handled  # reported, not invented
print("4. routing cleans labels, falls back, and reports no handler: PASS")

# 5. voting: counts, confidence, and normalization
llm = ScriptedLLM({"q": ["yes", "yes", "no", "yes", "no"]})  # three yes, two no
v = run(parallel_vote("q", llm, n=5))
assert v.winner == "yes" and v.counts == {"yes": 3, "no": 2}  # majority wins
assert abs(v.confidence - 0.6) < 1e-9 and v.failed == 0  # 3 of 5
llm = ScriptedLLM({"q": ["YES ", "yes", " Yes"]})  # same answer, different spelling
assert run(parallel_vote("q", llm, n=3)).counts == {"yes": 3}  # one answer, not three
llm = ScriptedLLM(
    {"q": ["train by 60 min", "train arrives first by 60", "bus"]}
)  # wording split
v = run(
    parallel_vote("q", llm, n=3, normalize=lambda t: "train" if "train" in t else "bus")
)
assert (
    v.winner == "train" and v.counts["train"] == 2
)  # a custom normalizer merges wordings
print("5. voting counts, scores confidence, normalizes wording: PASS")

# 6. voting: failures, limits, and concurrency
calls = {"n": 0}  # how many times the model was called


def flaky(prompt: str) -> str:  # fails on the second call only
    calls["n"] += 1  # count the call
    if calls["n"] == 2:  # the second voter breaks
        raise RuntimeError("boom")
    return "yes"  # the others agree


v = run(parallel_vote("q", flaky, n=3))
assert (
    v.failed == 1 and v.winner == "yes" and v.confidence == 1.0
)  # the survivors decide


def always_fails(prompt: str) -> str:  # every voter breaks
    raise RuntimeError("down")


try:  # nobody answered
    run(parallel_vote("q", always_fails, n=3))
    raise AssertionError("expected WorkflowError")  # should not be reached
except WorkFlowError:  # the right error
    pass
assert refuses(parallel_vote("q", flaky, n=0))  # zero voters refused
active = {"now": 0, "max": 0}  # how many calls are in flight


async def slow(prompt: str) -> str:  # an async model that takes a moment
    active["now"] += 1  # one more in flight
    active["max"] = max(active["max"], active["now"])  # record the peak
    await asyncio.sleep(0.01)  # let the others start
    active["now"] -= 1  # this one is done
    return "yes"


run(parallel_vote("q", slow, n=6, max_concurrency=2))
assert active["max"] <= 2  # the semaphore held the line
print("6. voting tolerates failures and respects the concurrency limit: PASS")

# 7. orchestrator-workers: rules, failures, selection
workers = [  # three specialists
    Worker("py", lambda t: "python" in t, lambda t: "py ok"),
    Worker("sec", lambda t: True, lambda t: "sec ok"),
    Worker("style", lambda t: "style" in t, lambda t: "style ok"),
]
synth = lambda outs: "|".join(f"{o.name}={o.text}" for o in outs)  # join the outputs
r = run(orchestrator_workers("python change", workers, synth))  # rule-based choice
assert r.final == "py=py ok|sec=sec ok" and r.skipped == ["style"]  # style was skipped


def broken(task: str) -> str:  # a worker that fails
    raise RuntimeError("worker down")


bad = [
    Worker("a", lambda t: True, broken),
    Worker("b", lambda t: True, lambda t: "b ok"),
]
r = run(orchestrator_workers("t", bad, synth))  # one fails, one works
assert [o.ok for o in r.outputs] == [False, True]  # the failure is recorded
assert (
    "error: worker down" in r.final and "b=b ok" in r.final
)  # the synthesizer saw both
r = run(orchestrator_workers("t", workers, synth, select=lambda t, names: ["style"]))
assert r.final == "style=style ok" and r.skipped == [
    "py",
    "sec",
]  # the orchestrator chose
print("7. orchestrator picks workers and survives a failing one: PASS")

# 8. orchestrator-workers: bad input is refused
assert refuses(orchestrator_workers("t", [], synth))  # no workers
assert refuses(
    orchestrator_workers("t", workers + [workers[0]], synth)
)  # duplicate names
assert refuses(orchestrator_workers("t", workers, synth, select=lambda t, n: ["ghost"]))
print("8. orchestrator refuses no workers, duplicates, unknown picks: PASS")

# 9. evaluator-optimizer: feedback reaches the next proposal
llm = ScriptedLLM(  # the second proposal exists only if the feedback arrives
    {
        "propose: t": "draft one",
        "evaluate: draft one": "FAIL: too short",
        "propose: t (fix: FAIL: too short)": "draft two",
        "evaluate: draft two": "PASS",
    }
)


def proposer(task, feedback):  # same shape as the real thing
    return llm(f"propose: {task}" + (f" (fix: {feedback})" if feedback else ""))


def evaluator(task, candidate):  # accept anything the model says PASS to
    verdict = llm(f"evaluate: {candidate}")
    return verdict.startswith("PASS"), verdict


r = run(evaluator_optimizer("t", proposer, evaluator))
assert (
    r.passed and r.final == "draft two" and len(r.iterations) == 2
)  # passed in round 2
assert len(llm.calls) == 4  # two proposals and two evaluations, nothing else
print("9. evaluator-optimizer passes after feedback: PASS")

# 10. evaluator-optimizer: the circuit breaker
r = run(
    evaluator_optimizer(
        "t", lambda t, f: "same", lambda t, c: (False, "no"), max_iter=3
    )
)
assert not r.passed and len(r.iterations) == 3 and r.final == "same"  # gave up politely
assert refuses(
    evaluator_optimizer("t", lambda t, f: "x", lambda t, c: (True, ""), max_iter=0)
)
print("10. evaluator-optimizer stops at max_iter and refuses 0: PASS")

# 11. every gateway strategy carries a real label
assert {
    "direct",
    "cot",
    "auto",
    "self_consistency",
    "structured_retry",
    "rewoo",
    "agent_loop",
} <= set(GATEWAY_PATTERNS)  # the strategies the README names are all labelled
for name, label in GATEWAY_PATTERNS.items():  # check each label against the repo
    assert label.pattern in ALL_LABELS, name  # it uses a known label
    source = ROOT / label.where  # the file it points at
    assert source.exists(), f"{name}: {label.where} is missing"  # the file exists
    assert label.symbol in source.read_text(encoding="utf-8"), (
        f"{name}: no {label.symbol}"
    )
used = {label.pattern for label in GATEWAY_PATTERNS.values()}  # labels in use
assert {CHAINING, ROUTING, PARALLEL, ORCHESTRATOR, EVALUATOR} <= used  # all five appear
print("11. every strategy is labelled and every label points at real code: PASS")

# 12. the demo and the command line
out = io.StringIO()  # capture the printed text
with contextlib.redirect_stdout(out):  # silence the demo
    calls_made = run(run_demo())  # run all five patterns
assert "[unhandled" not in out.getvalue()  # the script covered every prompt
assert (
    calls_made == 20
)  # 2 chain + 6 routing + 5 votes + 3 workers + 4 evaluator-optimizer
for argv in ([], ["--gateway"]):  # both command-line modes
    buf = io.StringIO()  # capture this run
    with contextlib.redirect_stdout(buf):  # silence it
        assert main(argv) == 0  # exit code 0
assert "self_consistency" in buf.getvalue()  # the report lists the strategies
print("12. demo and --gateway run cleanly: PASS")

print("\nAll checks passed")  # the Done-when line
