"""Stage 20 check: Stage 13 plan-and-execute as a LangGraph graph. Runs offline; ends with 'All checks passed'."""

import asyncio  # the graph and the scratch version are async
import contextlib  # captures what the command line prints
import io  # an in-memory text buffer
import json  # state must be plain JSON data
import sys  # fixes the import path
from pathlib import Path  # file paths

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)  # lets "python tests/test_graph_rewoo.py" find app
from app.agents.planner import (
    Plan,
    PlanError,
    PlanStep,
    StepOutcome,
    plan_to_dict,
    run_rewoo,
)  # Stage 13
from app.agents.tools import lint_registry  # Stage 18: the tool linter
from app.frameworks.graph_rewoo import (  # the code under test
    SCENARIOS,
    Counted,
    Scenario,
    build_rewoo_graph,
    compare,
    count_statements,
    crash_comparison,
    demo_registry,
    essence,
    initial_state,
    main,
    outcome_from_dict,
    outcome_to_dict,
    plan_chain,
    plan_failing,
    plan_parallel,
    replan_fix,
    result_from_state,
    run_graph_rewoo,
    run_one,
    solve_join,
    step,
)

QUESTION = "capital of France and its population?"  # the question every scenario uses


def run(coro):  # run one coroutine to completion
    return asyncio.run(coro)  # a fresh event loop each time


def new_graph(
    planner, replanner=None, **options
):  # a counted graph; returns (compiled graph, counts)
    counts = {"llm": 0, "tool": 0}  # model calls and tool executions
    rep = Counted(replanner, counts) if replanner else None  # count the replanner too
    app = build_rewoo_graph(
        demo_registry(counts),
        Counted(planner, counts),
        Counted(solve_join, counts),
        rep,
        **options,
    )  # build the graph
    return app, counts  # ready to run


async def collect(async_iterator):  # an async iterator as a list
    return [item async for item in async_iterator]  # gather every item


async def stream_nodes(app, thread):  # the node names in the order they ran
    config = {"configurable": {"thread_id": thread}}  # the run's checkpoint thread
    names = []  # collected node names
    async for event in app.astream(
        initial_state(QUESTION), config, stream_mode="updates"
    ):  # one event per node
        names.extend(event.keys())  # each event is {node name: update}
    return names  # in order


# 1. outcomes survive a trip through plain data (the checkpointer can only store plain data)
ok = StepOutcome(
    PlanStep("E1", "search", {"query": "x"}),
    True,
    {"answer": "Paris"},
    None,
    False,
    {"query": "x"},
    1.5,
)  # a successful outcome
bad = StepOutcome(
    PlanStep("E2", "round_million", {"text": "#E1.answer"}),
    False,
    None,
    "skipped: dependency E1 did not succeed",
    True,
)  # a skipped failure
for outcome in (ok, bad):  # a success and a skipped failure
    assert outcome_from_dict(outcome_to_dict(outcome)) == outcome  # nothing is lost
    json.dumps(outcome_to_dict(outcome))  # and it is real JSON
print("1. outcomes round-trip through plain data: PASS")  # report

# 2. DONE WHEN: both versions give the same result on every scenario
rows = run(compare())  # every scenario through both versions
assert [r["name"] for r in rows] == [s.name for s in SCENARIOS] and len(
    rows
) == 5  # all five ran
for row in rows:  # compare answer, plan, outcomes, replans, waves and size statistics
    assert row["same"], (
        f"{row['name']}: the two versions differ\n{row['scratch']['outcome']}\n{row['graph']['outcome']}"
    )  # show both outcomes if they differ
by_name = {r["name"]: r for r in rows}  # look scenarios up by name
assert (
    by_name["parallel steps"]["graph"]["outcome"]["levels"] == 1
)  # two independent steps run together
chain = by_name["dependent chain"]["graph"]["outcome"]  # the chain scenario
assert (
    chain["levels"] == 3 and "11 million" in chain["answer"]
)  # three waves, and the references were filled in
assert (
    by_name["failure, replan"]["graph"]["outcome"]["replans"] == 1
)  # the replanner ran once
assert (
    "skipped: dependency E1"
    in by_name["failure, no replanner"]["graph"]["outcome"]["answer"]
)  # the failure is visible
assert (
    "teleport" in by_name["invalid plan"]["graph"]["outcome"]["PlanError"]
)  # both versions refuse the plan the same way
print(
    "2. same results on all 5 scenarios (answer, plan, outcomes, replans, waves, stats): PASS"
)  # report

# 3. the graph runs its nodes in the expected order
app, _ = new_graph(plan_parallel)  # no failures: planner, workers, solver
assert run(stream_nodes(app, "a")) == [
    "planner",
    "workers",
    "solver",
]  # the order without a failure
app, _ = new_graph(
    plan_failing, replan_fix
)  # a failure: one trip through the replanner
assert run(stream_nodes(app, "b")) == [
    "planner",
    "workers",
    "replanner",
    "workers",
    "solver",
]  # the order with one replan
state = run(
    app.aget_state({"configurable": {"thread_id": "b"}})
).values  # the final state
assert state["trace"] == [
    "planner",
    "workers",
    "replanner",
    "workers",
    "solver",
]  # the operator.add reducer appended each name
print("3. nodes run in order and the trace reducer accumulates: PASS")  # report


# 4. the conditional edge: replan budget
def always_failing(
    question, plan, outcomes, tools
):  # a replanner that never fixes anything
    return Plan(
        [step("E9", "search", query="boom")]
    )  # (a new id each time would be needed for more replans)


for budget in (0, 1, 2):  # the budget limits how often the replanner runs
    results = []  # scratch and graph results for this budget
    for label in ("scratch", "graph"):  # both versions
        counts = {"llm": 0, "tool": 0}  # fresh counters
        runner = run_rewoo if label == "scratch" else run_graph_rewoo  # which version
        result = run(
            runner(
                QUESTION,
                demo_registry(counts),
                Counted(plan_failing, counts),
                Counted(solve_join, counts),
                Counted(always_failing, counts),
                None,
                budget,
            )
        )  # the budget is the last argument
        results.append((essence(result), counts))  # keep the comparable parts
    assert results[0] == results[1], (
        f"budget {budget}: the versions differ"
    )  # same behaviour, same costs
    assert results[1][0]["replans"] == min(
        budget, 2
    )  # the replanner stopped at the budget
print("4. the replan budget is respected, same as the loop: PASS")  # report


# 5. finished work is not repeated when replanning (the 'reuse' argument)
def keep_e1(
    question, plan, outcomes, tools
):  # keep E1 (it worked), replace the failed E2 with a NEW id
    return Plan(
        [
            step("E1", "search", query="capital of france"),
            step("E3", "search", query="population of paris"),
        ]
    )  # keep E1, replace the failed step


def plan_half_bad(question, tools):  # E1 works, E2 fails
    return Plan(
        [
            step("E1", "search", query="capital of france"),
            step("E2", "search", query="boom"),
        ]
    )  # E1 works and E2 fails


half = Scenario("half bad", plan_half_bad, keep_e1)  # a scenario defined here
scratch = run(run_one(run_rewoo, half))  # the loop
graph = run(run_one(run_graph_rewoo, half))  # the graph
assert scratch["outcome"] == graph["outcome"]  # same result
assert (
    scratch["counts"]["tool"] == graph["counts"]["tool"] == 3
)  # E1 once, E2 once (failed), E3 once: E1 was NOT re-run
print(
    "5. a replan reuses finished steps (E1 ran once) in both versions: PASS"
)  # report

# 6. the checkpointer: every node is saved, and the state is plain data
app, _ = new_graph(plan_chain)  # a three-wave plan
config = {"configurable": {"thread_id": "cp"}}  # the checkpoint thread
final = run(app.ainvoke(initial_state(QUESTION), config))  # run to the end
snapshot = run(app.aget_state(config))  # the latest checkpoint
assert (
    snapshot.next == () and snapshot.values["answer"] == final["answer"]
)  # nothing left to run
assert isinstance(snapshot.values["plan"], dict) and isinstance(
    snapshot.values["outcomes"]["E1"], dict
)  # plain data only
history = run(
    collect(app.aget_state_history(config))
)  # every checkpoint of the run, newest first
assert (
    len(history) >= 4 and history[0].next == () and history[-1].next == ("__start__",)
)  # from the empty start to the end
assert [s.values.get("trace", []) for s in history][:4] == [
    ["planner", "workers", "solver"],
    ["planner", "workers"],
    ["planner"],
    [],
]  # one checkpoint per node
print("6. checkpoints hold plain data and the run is complete: PASS")  # report

# 7. recovery: the solver fails once; the graph resumes, the scratch version starts over
cost = run(crash_comparison())  # the comparison from the module
assert cost["scratch"] == {
    "llm": 4,
    "tool": 4,
}  # planner, workers and solver all ran twice (the solver failed once)
assert cost["graph"] == {
    "llm": 3,
    "tool": 2,
}  # planner and workers ran ONCE; only the solver ran twice
assert (
    cost["answer"] == run(run_one(run_rewoo, SCENARIOS[0]))["outcome"]["answer"]
)  # and the answer is the same
print(
    "7. after a solver crash the graph resumes: 3 LLM calls and 2 tool calls instead of 4 and 4: PASS"
)  # report

# 8. human review of the plan: pause before the workers, edit the plan, resume
app, counts = new_graph(
    plan_parallel, interrupt_before=["workers"]
)  # a gate before any tool runs
config = {"configurable": {"thread_id": "review"}}  # the checkpoint thread
paused = run(
    app.ainvoke(initial_state(QUESTION), config)
)  # runs the planner, then pauses
assert (
    counts["tool"] == 0 and "answer" not in paused and len(paused["plan"]["steps"]) == 2
)  # nothing ran yet
try:  # an unfinished run has no result
    result_from_state(paused)  # it should refuse
    raise AssertionError("expected ValueError")  # it should not get here
except ValueError:  # the expected error
    pass  # the expected error
edited = Plan(
    [step("E1", "search", query="capital of france")]
)  # the human keeps only the first step
run(app.aupdate_state(config, {"plan": plan_to_dict(edited)}))  # edit the saved state
done = run(app.ainvoke(None, config))  # resume
assert (
    counts["tool"] == 1 and result_from_state(done).plan.steps == edited.steps
)  # only the edited plan ran
assert (
    result_from_state(done).answer == 'E1={"answer": "Paris"}'
)  # and the answer reflects the edit
print("8. pause before the workers, edit the plan, resume: PASS")  # report

# 9. the graph is a drop-in for run_rewoo (same arguments, same result type)
counts = {"llm": 0, "tool": 0}  # counters
drop_in = run(
    run_graph_rewoo(QUESTION, demo_registry(counts), plan_chain, solve_join)
)  # called like run_rewoo
assert (
    type(drop_in).__name__ == "ReWOOResult"
    and drop_in.levels == 3
    and drop_in.stats["total_chars"] > 0
)  # the same type and a real plan
print("9. run_graph_rewoo returns the same ReWOOResult as run_rewoo: PASS")  # report

# 10. the demo tools pass the Stage 18 linter, and the evidence-log numbers exist
assert (
    lint_registry(demo_registry({"tool": 0}).describe()) == []
)  # no findings, not even nits
assert count_statements(run_rewoo) > 0 and count_statements(
    build_rewoo_graph
) > count_statements(run_rewoo)  # the graph is MORE code
out = io.StringIO()  # capture the table
with contextlib.redirect_stdout(out):  # silence it
    assert main([]) == 0  # exit 0 only when every scenario matches
text = out.getvalue()  # what the command printed
assert (
    "failure, replan" in text
    and "statements: run_rewoo" in text
    and "graph resumes" in text
)  # the evidence-log lines
print(
    "10. demo tools are lint-clean and the command line prints the comparison: PASS"
)  # report

print("\nAll checks passed")  # the Done-when line
