"""Stage 19 check: runs offline. It ends with 'All checks passed' when everything behaves."""

import asyncio  # the graph is async
import contextlib  # captures what the demo prints
import io  # an in-memory text buffer
import json  # reads tool results inside the scripted models
import sys  # fixes the import path
import tempfile  # throwaway folders
from pathlib import Path  # file paths

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)  # lets "python tests/test_state_machine.py" find app
from app.agents.agent import AgentLoop  # the Stage 10 loop: the reference behaviour
from app.agents.tools import (
    Tool,
    build_default_registry,
)  # Stage 9 tools (and a Tool type for a counting tool)
from app.frameworks.state_machine import (  # the code under test
    END,
    Channel,
    Command,
    JsonFileSaver,
    MemorySaver,
    NodeError,
    StateGraph,
    StateMachineError,
    append,
    append_channel,
    build_agent_graph,
    denial,
    main,
    overwrite,
    overwrite_channel,
    run_agent,
    run_demo,
    to_agent_result,
)


def run(coro):  # run one coroutine to completion
    return asyncio.run(coro)  # run it to completion


def raises(
    exc, fn
) -> bool:  # True when calling fn() raises exc (fn may return a coroutine)
    try:  # try the call
        result = fn()  # call it
        if asyncio.iscoroutine(result):  # an async call must be awaited to raise
            run(result)  # an async call must be awaited to raise
    except exc:  # the expected error
        return True  # the expected error was raised
    return False  # nothing was raised


def registry(
    counter=None,
):  # a fresh tool registry; with a counter it also has a "bump" tool that records side effects
    reg = build_default_registry(
        notes_path=Path(tempfile.mkdtemp()) / "notes.txt"
    )  # add, get_time, save_note ...
    if counter is not None:  # a tool whose side effect we can count

        def bump(args):  # the side effect
            counter["n"] += 1  # one more execution
            return {"n": counter["n"]}  # report the new count

        reg.register(  # add the tool to the registry
            Tool(
                name="bump",
                description='Use when a counter must go up by one. Do not use for reading it. Returns {"n": number}.',
                input_schema={"type": "object", "properties": {}, "required": []},
                executor=bump,
            )
        )
    return reg  # the registry, ready to use


# Scripted "models". Each is a pure function of the history: it keeps no counters of its own, because anything that
# lives outside the state is lost on resume. (This is the lesson's point: state is the single source of truth.)
def call(name, cid=None, **arguments):  # one tool call in the shape the loop expects
    item = {"name": name, "arguments": arguments}  # the call without an id
    if cid:  # some tests let the loop make up the id
        item["id"] = cid  # some tests give the call an id
    return item  # one tool call


def d_sum(history, tools):  # add 17 and 25, then answer; understands a denied tool call
    last = history[-1]  # the newest message
    if last["role"] == "user":  # nothing answered yet: ask for the sum
        return {
            "thought": "sum",
            "tool_calls": [call("add", "c1", a=17, b=25)],
        }  # call add with 17 and 25
    payload = json.loads(last["content"])  # the tool result is in the history
    return {
        "content": f"denied: {payload['error']}"
        if "error" in payload
        else f"17 + 25 = {payload['sum']}"
    }  # report the sum, or the denial


def d_finish(history, tools):  # add, then end with the finish tool
    last = history[-1]  # the newest message
    if last["role"] == "user":  # nothing done yet: call add
        return {"tool_calls": [call("add", "c1", a=1, b=2)]}  # call add with 1 and 2
    return {
        "tool_calls": [
            call("finish", "f1", answer=f"sum is {json.loads(last['content'])['sum']}")
        ]
    }  # end with the finish tool


def d_endless(history, tools):  # never stops by itself
    return {"tool_calls": [call("add", a=1, b=1)]}  # no id: the loop makes one up


def d_remind(
    history, tools
):  # plain text first, then (after the reminder) the finish tool
    if any(
        "Reminder" in (m.get("content") or "") for m in history
    ):  # the reminder is in the history: finish now
        return {
            "tool_calls": [call("finish", "f1", answer="done")]
        }  # call the finish tool
    return {"content": "maybe 42"}  # plain text first


def d_cap(history, tools):  # three calls in one turn, then a plain answer
    if history[-1]["role"] == "user":  # nothing done yet: three calls in one turn
        return {
            "tool_calls": [
                call("add", a=1, b=1),
                call("add", a=2, b=2),
                call("add", a=3, b=3),
            ]
        }  # three add calls
    return {"content": "done"}  # then a plain answer


def d_bad(history, tools):  # asks for a tool that does not exist, then gives up
    if (
        history[-1]["role"] == "user"
    ):  # nothing done yet: ask for a tool that does not exist
        return {"tool_calls": [call("nope", "n1")]}  # the unknown tool call
    return {"content": "gave up"}  # then give up


def d_bump(history, tools):  # bump twice, then report how many times
    done = sum(
        1 for m in history if m["role"] == "tool"
    )  # how many tool results are in the history
    return (
        {"tool_calls": [call("bump", f"b{done}")]}
        if done < 2
        else {"content": f"bumped {done} times"}
    )  # bump until there are two, then report


def d_bump_once(history, tools):  # bump once; report the outcome
    if history[-1]["role"] == "user":  # nothing done yet: bump
        return {"tool_calls": [call("bump", "b0")]}  # call bump
    return {
        "content": "denied" if "error" in history[-1]["content"] else "bumped"
    }  # report what happened


def essence(
    result,
):  # an AgentResult without the timings, so two runs can be compared exactly
    return {  # the comparable parts of a result
        "answer": result.answer,
        "stop_reason": result.stop_reason,
        "turns": result.turns,
        "history": result.history,
        "steps": [
            {k: v for k, v in vars(s).items() if k != "ms"} for s in result.steps
        ],
    }


# 1. reducers: the lesson's "most common bug"
lossy = StateGraph(
    {"msgs": Channel(overwrite, list)}
)  # a list field WITHOUT an append reducer
lossy.add_node("a", lambda s: {"msgs": ["a"]}).add_node(
    "b", lambda s: {"msgs": ["b"]}
)  # two nodes, each writes the list
lossy.set_entry_point("a").add_edge("a", "b").add_edge(
    "b", END
)  # a then b then the end
assert run(lossy.compile().invoke({}, "t")).state["msgs"] == [
    "b"
]  # the second update silently replaced the first
fixed = StateGraph({"msgs": append_channel()})  # the same graph with the append reducer
fixed.add_node("a", lambda s: {"msgs": ["a"]}).add_node(
    "b", lambda s: {"msgs": ["b"]}
)  # the same two nodes
fixed.set_entry_point("a").add_edge("a", "b").add_edge(
    "b", END
)  # a then b then the end
assert run(fixed.compile().invoke({}, "t")).state["msgs"] == [
    "a",
    "b",
]  # now both survive
assert (
    overwrite(1, 2) == 2
    and append([1], [2]) == [1, 2]
    and raises(ValueError, lambda: append([1], 2))
)  # the reducers themselves
print("1. a list field needs the append reducer or updates are lost: PASS")  # report

# 2. the graph refuses bad wiring and bad updates
ok_schema = {"n": overwrite_channel(0)}  # a one-field schema
assert raises(ValueError, lambda: StateGraph({}))  # no state
assert raises(
    ValueError, lambda: StateGraph({"bad name": overwrite_channel()})
)  # a field name must be simple
g = StateGraph(ok_schema).add_node("a", lambda s: {})  # a graph with one node
assert raises(ValueError, lambda: g.add_node("a", lambda s: {}))  # duplicate node
assert raises(ValueError, lambda: g.add_node(END, lambda s: {}))  # END is reserved
assert raises(ValueError, lambda: g.compile())  # no entry point
g.set_entry_point("a")  # now it has an entry point
assert raises(ValueError, lambda: g.compile())  # node a has no way out
g.add_edge("a", "ghost")  # an edge to a node that does not exist
assert raises(ValueError, lambda: g.compile())  # the edge targets an unknown node
assert raises(ValueError, lambda: g.add_edge("a", END))  # a node has one way out only
g2 = (
    StateGraph(ok_schema)
    .add_node("a", lambda s: {})
    .set_entry_point("a")
    .add_edge("a", END)
)  # a valid one-node graph
assert raises(
    ValueError, lambda: g2.compile(interrupt_before=["ghost"])
)  # interrupts must name real nodes
assert raises(
    ValueError, lambda: g2.compile(max_steps=0)
)  # a zero limit never runs anything
assert raises(
    ValueError, lambda: run(g2.compile().invoke({"typo": 1}, "t"))
)  # unknown field in the input
bad_update = (
    StateGraph(ok_schema)
    .add_node("a", lambda s: {"oops": 1})
    .set_entry_point("a")
    .add_edge("a", END)
)  # a node that writes an unknown field
assert raises(
    NodeError, lambda: run(bad_update.compile().invoke({}, "t"))
)  # unknown field in a node's update
not_dict = (
    StateGraph(ok_schema)
    .add_node("a", lambda s: 5)
    .set_entry_point("a")
    .add_edge("a", END)
)  # a node that returns something that is not a dict
assert raises(
    NodeError, lambda: run(not_dict.compile().invoke({}, "t"))
)  # a node must return a dict or None
bad_router = (
    StateGraph(ok_schema).add_node("a", lambda s: {}).set_entry_point("a")
)  # a router that names a missing node
bad_router.add_conditional_edges("a", lambda s: "ghost")  # attach the router
assert raises(
    StateMachineError, lambda: run(bad_router.compile().invoke({}, "t"))
)  # a router naming a missing node
print("2. bad wiring, unknown fields and bad routers are refused: PASS")  # report

# 3. a checkpoint after every node, events in order, nodes cannot corrupt saved state
counter_schema = {
    "n": overwrite_channel(0),
    "log": append_channel(),
}  # a counter and a log


def counter_graph(limit):  # one node that counts up to `limit`
    def inc(state):  # +1 and log it
        state["log"].append(
            "tamper"
        )  # mutating the copy we were given must not change the checkpoint
        return {
            "n": state["n"] + 1,
            "log": [f"inc{state['n'] + 1}"],
        }  # count up and log it

    graph = (
        StateGraph(counter_schema).add_node("inc", inc).set_entry_point("inc")
    )  # one node
    graph.add_conditional_edges(
        "inc", lambda s: "inc" if s["n"] < limit else END
    )  # repeat until the limit
    return graph  # the builder, ready to compile


saver = MemorySaver()  # an in-memory saver we can look into
cg = counter_graph(3).compile(saver)  # count to 3
result = run(cg.invoke({}, "t"))  # run it
assert [e.kind for e in result.events] == [
    "update",
    "update",
    "update",
    "done",
]  # streamed in order
assert result.state["n"] == 3 and result.state["log"] == [
    "inc1",
    "inc2",
    "inc3",
]  # no "tamper": copies are isolated
assert [c.id for c in saver.history("t")] == [
    3,
    2,
    1,
    0,
]  # one checkpoint per node, plus the input
assert [c.source for c in saver.history("t")] == [
    "inc",
    "inc",
    "inc",
    "input",
]  # the source of each checkpoint
assert [c.parent for c in saver.history("t")] == [2, 1, 0, None]  # a chain of parents
stored = saver.get("t")  # mutating what get() returns must not change the store
stored.state["log"].append("tamper")  # change the copy
assert saver.get("t").state["log"] == [
    "inc1",
    "inc2",
    "inc3",
]  # the store did not change
second = run(cg.invoke({}, "t"))  # a new input on a FINISHED thread continues its state
assert (
    second.state["n"] == 4 and len(second.state["log"]) == 4
)  # (the counter only stops at >= 3, so it ran once more)
print("3. a checkpoint after every node, isolated from the nodes: PASS")  # report

# 4. the circuit breaker leaves the thread resumable
cg = counter_graph(5).compile(max_steps=2)  # at most 2 nodes per call
r1 = run(cg.invoke({}, "t"))  # first call: 2 nodes
assert r1.status == "max_steps" and r1.state["n"] == 2  # stopped, not crashed
r2 = run(cg.invoke(None, "t"))  # second call: 2 more
assert r2.status == "max_steps" and r2.state["n"] == 4  # the next call continues
r3 = run(cg.invoke(None, "t"))  # third call: the last one
assert r3.status == "done" and r3.state["n"] == 5  # and finishes
print("4. max_steps stops a runaway loop and the run can continue: PASS")  # report

# 5. a failing node: the checkpoint before it is safe and only that node re-runs
runs = {
    "a": 0,
    "b": 0,
    "broken": True,
}  # how many times each node ran, and whether b should fail


def node_a(state):  # always works
    runs["a"] += 1  # count the run
    return {"n": state["n"] + 1}  # add one


def node_b(state):  # fails the first time
    runs["b"] += 1  # count the run
    if runs["broken"]:  # fail while the flag is set
        raise RuntimeError("boom")  # the failure
    return {"n": state["n"] + 10}  # add ten


two = (
    StateGraph(ok_schema)
    .add_node("a", node_a)
    .add_node("b", node_b)
    .set_entry_point("a")
)  # two nodes in a row
two.add_edge("a", "b").add_edge("b", END)  # a then b then the end
cg = two.compile()  # compile it
try:  # the run fails inside node b
    run(cg.invoke({}, "t"))  # run it: node b fails
    raise AssertionError("expected NodeError")  # it should not get here
except NodeError as exc:  # the expected failure
    assert exc.node == "b" and isinstance(
        exc.original, RuntimeError
    )  # the error names the node
saved = cg.get_state("t")  # what was saved
assert (
    saved.next == "b" and saved.state["n"] == 1
)  # the checkpoint after node a is intact
runs["broken"] = False  # "fix the bug"
assert run(cg.invoke(None, "t")).state["n"] == 11  # resume finishes the run
assert (
    runs["a"] == 1 and runs["b"] == 2
)  # node a did NOT run again; only node b was retried
print(
    "5. a failed node is retried from its checkpoint, finished nodes are not repeated: PASS"
)  # report

# 6. the agent graph behaves exactly like the Stage 10 loop
SCENARIOS = {  # name -> (scripted model, AgentLoop options)
    "answer": (d_sum, {}),
    "finish": (d_finish, {}),
    "max_turns": (d_endless, {"max_turns": 3}),
    "token_budget": (d_endless, {"max_tokens": 120}),
    "reminder": (d_remind, {"require_finish": True}),
    "per_turn_cap": (d_cap, {"max_calls_per_turn": 2}),
    "unknown_tool": (d_bad, {}),
    "parallel": (d_cap, {"parallel": True}),
}


async def both(decide, options):  # run the loop and the graph on the same question
    reg = registry()  # a fresh registry
    expected = await AgentLoop(reg, decide, **options).run(
        "what is 17 + 25?"
    )  # the reference: the Stage 10 loop
    graph = build_agent_graph(reg, decide, **options)  # the same agent as a graph
    got = await run_agent(graph, "what is 17 + 25?", "t")  # run the graph
    return essence(expected), essence(
        to_agent_result(got.state)
    )  # both results, comparable


for (
    name,
    (decide, options),
) in (
    SCENARIOS.items()
):  # every scenario must match in answer, reason, turns, history, steps
    expected, got = run(both(decide, options))  # run both
    assert got == expected, (
        f"{name}: graph and loop differ\n{got}\n{expected}"
    )  # they must be identical
reasons = {
    name: run(both(*SCENARIOS[name]))[0]["stop_reason"] for name in SCENARIOS
}  # the stop reason of every scenario
assert set(reasons.values()) == {
    "answer",
    "finish",
    "max_turns",
    "token_budget",
}  # the scenarios cover every way to stop
print("6. the agent graph matches the Stage 10 loop in all 8 scenarios: PASS")  # report

# 7. DONE WHEN: interrupted after step N, resumed in a "new process", same answer, side effects exactly once
counter = {"n": 0}  # the outside world: it survives the "crash"
baseline_graph = build_agent_graph(registry(counter), d_bump)  # one uninterrupted run
baseline = run(run_agent(baseline_graph, "bump twice", "base"))  # run it
base_essence = essence(to_agent_result(baseline.state))  # keep the comparable parts
assert (
    counter["n"] == 2 and base_essence["answer"] == "bumped 2 times"
)  # two bumps, the right answer
total_nodes = (
    len(baseline_graph.get_state_history("base")) - 1
)  # checkpoints minus the input one
for n in range(1, total_nodes + 1):  # interrupt after every possible node
    counter["n"] = 0  # reset the outside world
    folder = Path(tempfile.mkdtemp())  # one checkpoint folder per run
    first = build_agent_graph(
        registry(counter), d_bump, checkpointer=JsonFileSaver(folder)
    )  # "process 1"
    part = run(
        run_agent(first, "bump twice", "job", stop_after=n)
    )  # dies after n nodes
    assert part.status == ("stopped" if n < total_nodes else "done"), (
        n,
        part.status,
    )  # really interrupted, except at the very end
    second = build_agent_graph(
        registry(counter), d_bump, checkpointer=JsonFileSaver(folder)
    )  # "process 2": empty memory
    final = run(second.invoke(None, "job"))  # resume from the saved checkpoint
    assert final.status == "done", n  # the resumed run finished
    assert essence(to_agent_result(final.state)) == base_essence, (
        f"interrupted after {n}: different result"
    )  # the same result as the uninterrupted run
    assert counter["n"] == 2, (
        f"interrupted after {n}: a tool ran {counter['n']} times"
    )  # never repeated, never skipped
print(
    f"7. interrupted after each of {total_nodes} steps, resumed from the file: same answer, tools ran once: PASS"
)  # report

# 8. human approval: interrupt before the tools node, approve, edit, deny
counter = {"n": 0}  # reset the outside world
gate = build_agent_graph(
    registry(counter), d_bump_once, interrupt_before=["tools"]
)  # a graph that pauses before the tools node
paused = run(run_agent(gate, "bump once", "approve"))  # run: it pauses
assert (
    paused.status == "interrupt" and paused.next == "tools" and counter["n"] == 0
)  # nothing ran yet
assert [c["name"] for c in paused.state["pending"]] == [
    "bump"
]  # the proposed call can be inspected
again = run(gate.invoke(None, "approve"))  # resuming WITHOUT approval pauses again
assert again.status == "interrupt" and counter["n"] == 0  # nothing ran
kept = run(
    gate.invoke(Command(resume=False, update={"thought": "edited"}), "approve")
)  # edit but do not approve
assert (
    kept.status == "interrupt"
    and kept.state["thought"] == "edited"
    and counter["n"] == 0
)  # the edit was applied, nothing ran
approved = run(gate.invoke(Command(resume=True), "approve"))  # approve
assert (
    approved.status == "done"
    and approved.state["answer"] == "bumped"
    and counter["n"] == 1
)  # approved: the tool ran once
counter = {"n": 0}  # now the same run, but a human says no
gate = build_agent_graph(
    registry(counter), d_bump_once, interrupt_before=["tools"]
)  # the same graph again
run(run_agent(gate, "bump once", "deny"))  # run: it pauses
denied = run(
    gate.invoke(denial(gate, "deny", "not allowed"), "deny")
)  # skip the tools node, tell the model
assert (
    denied.status == "done" and denied.state["answer"] == "denied" and counter["n"] == 0
)  # the side effect never happened
assert (
    denied.state["steps"][0]["ok"] is False
    and "not allowed" in denied.state["steps"][0]["observation"]
)  # the step shows the denial
assert raises(
    ValueError, lambda: run(gate.invoke(Command(goto="ghost"), "deny"))
)  # goto must name a real node
counter = {
    "n": 0
}  # an approval covers ONE node run: a second tool round must ask again
twice = build_agent_graph(
    registry(counter), d_bump, interrupt_before=["tools"]
)  # the model bumps twice
assert (
    run(run_agent(twice, "bump twice", "two")).status == "interrupt"
    and counter["n"] == 0
)  # first round waits
step = run(twice.invoke(Command(resume=True), "two"))  # approve the first round only
assert (
    step.status == "interrupt" and counter["n"] == 1
)  # it ran once, then paused AGAIN before the second round
assert (
    run(twice.invoke(Command(resume=True), "two")).status == "done"
    and counter["n"] == 2
)  # approve the second
print(
    "8. interrupt, approve (one node at a time), edit-without-approving and deny: PASS"
)  # report

# 9. thread rules
paused_graph = build_agent_graph(
    registry(), d_sum, interrupt_before=["tools"]
)  # a graph that pauses before the tools node
run(run_agent(paused_graph, "q", "half"))  # paused: not finished
assert raises(
    StateMachineError,
    lambda: run(
        paused_graph.invoke({"history": [{"role": "user", "content": "x"}]}, "half")
    ),
)  # new input on an unfinished thread is refused
assert raises(
    StateMachineError, lambda: run_agent(paused_graph, "q", "half")
)  # a used thread cannot start a new agent run
done_graph = build_agent_graph(registry(), d_sum)  # a graph that runs to the end
run(run_agent(done_graph, "q", "finished"))  # a FINISHED thread
assert raises(
    StateMachineError, lambda: run_agent(done_graph, "again", "finished")
)  # is refused too (it would stop at once)
assert raises(
    StateMachineError, lambda: paused_graph.get_state("never-used")
)  # unknown thread
assert raises(
    StateMachineError, lambda: run(paused_graph.invoke(None, "never-used"))
)  # continuing an unknown thread is refused
for bad in (
    "../x",
    "",
    ".hidden",
    "a/b",
    "x" * 65,
):  # ids that are unsafe as file names
    assert raises(ValueError, lambda: paused_graph.get_state(bad)), (
        bad
    )  # every unsafe id is refused
assert raises(
    StateMachineError, lambda: to_agent_result(paused_graph.get_state("half").state)
)  # not finished: no result yet
print("9. unfinished, used, unknown and unsafe thread ids are refused: PASS")  # report

# 10. time-travel: lineage, fork by replay, fork by editing state
tt = build_agent_graph(registry(), d_sum)  # a graph that runs to the end
run(run_agent(tt, "what is 17 + 25?", "tt"))  # run it
assert [c.id for c in tt.get_state_history("tt")] == [3, 2, 1, 0]  # four checkpoints
replay = run(
    tt.invoke(None, "tt", checkpoint_id=1)
)  # rewind to after the first agent node and run again
assert (
    replay.state["answer"] == "17 + 25 = 42" and replay.checkpoint_id == 5
)  # same answer, new checkpoints 4 and 5
assert [c.id for c in tt.get_state_history("tt")] == [
    5,
    4,
    1,
    0,
]  # the new branch hangs off checkpoint 1
assert tt.get_state("tt", 3).next is None  # the old branch is still there
edited = tt.update_state(
    "tt", {"history": [{"role": "user", "content": "do it again"}]}, checkpoint_id=2
)  # edit the state of checkpoint 2
assert (
    tt.get_state("tt", edited).parent == 2
    and tt.get_state("tt", edited).source == "update"
)  # an edit is a checkpoint
forked = run(tt.invoke(None, "tt", checkpoint_id=edited))  # run from the edited state
assert (
    len(forked.state["steps"]) == 2 and forked.state["answer"] == "17 + 25 = 42"
)  # the model added again: a different path
print("10. history lineage, replay fork and edit fork: PASS")  # report

# 11. the JSON saver: atomic files, restart-safe, damaged files and unsafe ids
folder = Path(tempfile.mkdtemp())  # a throwaway folder
js = build_agent_graph(
    registry(), d_sum, checkpointer=JsonFileSaver(folder)
)  # a graph that saves to JSON files
final = run(run_agent(js, "what is 17 + 25?", "j1"))  # run it
assert sorted(p.name for p in folder.iterdir()) == [
    "j1.json"
]  # one file per thread, no temp file left behind
reloaded = JsonFileSaver(folder).get("j1")  # a brand-new saver reads the same data
assert (
    reloaded.state == final.state and reloaded.id == final.checkpoint_id
)  # the same data comes back
(folder / "bad.json").write_text("{not json", encoding="utf-8")  # a damaged file
assert raises(
    StateMachineError, lambda: JsonFileSaver(folder).get("bad")
)  # a damaged file is reported
(folder / "odd.json").write_text(
    json.dumps({"checkpoints": [{"nope": 1}]}), encoding="utf-8"
)  # the wrong shape
assert raises(
    StateMachineError, lambda: JsonFileSaver(folder).get("odd")
)  # a file of the wrong shape is reported
assert raises(
    ValueError, lambda: JsonFileSaver(folder).get("../escape")
)  # cannot leave the folder
print(
    "11. JSON checkpoints survive a restart, damaged files are reported: PASS"
)  # report

# 12. the offline demo and the command line
out = io.StringIO()  # capture the output
with contextlib.redirect_stdout(out):  # silence the demo
    answer = run(run_demo())  # run it
assert (
    answer == "17 + 25 = 42" and "status=interrupt, pending=['add']" in out.getvalue()
)  # the demo really paused before the tool
assert (
    "process 2 finished: answer=17 + 25 = 42" in out.getvalue()
)  # the crash-resume part ran
with contextlib.redirect_stdout(io.StringIO()):  # silence the command line
    assert main([]) == 0  # it exits with 0
print("12. the demo and command line run cleanly: PASS")  # report

print("\nAll checks passed")  # the Done-when line
