"""Stage 20 part 2 check: the support-desk graph on the scratch engine and (when installed) on LangGraph.

Runs offline; ends with 'All checks passed'. The LangGraph checks are skipped, loudly, when langgraph is missing.
"""

import asyncio  # the raw engine call in check 7
import sys  # fixes the import path
import tempfile  # throwaway folders for file checkpoints
from pathlib import Path  # file paths

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)  # lets "python tests/test_graph_support.py" find app
from app.adv_frameworks.graph_support import (  # the code under test
    PREFIX,
    SCENARIOS,
    LangGraphDesk,
    ScratchDesk,
    bench,
    classify_text,
    essence,
    merge_dicts,
    normalize_decision,
    normalize_route,
    open_langgraph_checkpointer,
    route_after_classify,
    route_after_gate,
    run_script,
)
from app.frameworks.state_machine import (
    Command,
    JsonFileSaver,
    MemorySaver,
)  # the Stage 19 engine


def expect_error(fn, kind=Exception):  # the call must raise
    try:
        fn()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


# 1. The classifier: confidence is the share of keyword hits that went to the winning route
assert classify_text("please refund me, I want my money back") == ("refund", 1.0)
assert classify_text("the app crashes with an error")[0] == "bug"
assert classify_text("hello there") == (
    "sales",
    0.0,
)  # no keyword: default route, zero confidence
route, confidence = classify_text("my refund after the crash")
assert confidence == 0.5  # a tie between two routes is doubtful on purpose
print("1. classify_text: ok")

# 2. Reducer: merging parallel results does not depend on which branch finishes first
a, b = {"logs": "x"}, {"similar": "y"}
assert (
    merge_dicts(merge_dicts({}, a), b)
    == merge_dicts(merge_dicts({}, b), a)
    == {"logs": "x", "similar": "y"}
)
old = {"logs": "x"}
merge_dicts(old, {"similar": "y"})
assert old == {"logs": "x"}  # the old value is not changed in place
print("2. merge_dicts: ok")

# 3. Human input is validated and fails closed
assert (
    normalize_route({"route": "bug"}) == "bug" and normalize_route("sales") == "sales"
)
expect_error(lambda: normalize_route("billing"), ValueError)
assert normalize_decision({"decision": "approved", "note": "ok"}) == ("approved", "ok")
assert normalize_decision("APPROVED") == ("approved", "")
assert normalize_decision({}) == ("rejected", "")  # no decision is a rejection
assert normalize_decision("yes please") == (
    "rejected",
    "",
)  # anything but "approved" is a rejection
assert normalize_decision(None) == ("rejected", "")
print("3. normalize_route / normalize_decision: ok")

# 4. Routers
assert route_after_classify({"confidence": 0.4, "route": "bug"}, 0.6) == "triage"
assert (
    route_after_classify({"confidence": 0.6, "route": "bug"}, 0.6) == "bug"
)  # exactly at the threshold is enough
assert route_after_gate({"decision": "approved"}) == "send"
assert (
    route_after_gate({"decision": "rejected"}) == "reject"
    and route_after_gate({}) == "reject"
)
print("4. routers: ok")


def check_scenario(desk, sc, thread):  # the expectations every engine must meet
    status = run_script(desk, thread, sc.text, sc.replies)
    s = status.state
    assert status.done and status.waiting is None
    assert s["route"] == sc.route and s["decision"] == sc.decision, (sc.name, s)
    assert s["ticket"] == f"{PREFIX[sc.route]}-{sc.text[:12]}", (sc.name, s["ticket"])
    assert s["output"].startswith(
        "sent " if sc.decision == "approved" else "rejected "
    ), (sc.name, s["output"])
    if sc.route == "bug":  # the parallel branch produced BOTH findings
        assert set(s["evidence"]) == {"logs", "similar"}, s["evidence"]
    else:
        assert s["evidence"] == {}
    return status


# 5. Scratch engine: every scenario
scratch = {}
for i, sc in enumerate(SCENARIOS):
    scratch[sc.name] = check_scenario(ScratchDesk(), sc, f"s-{i}")
print(f"5. scratch engine, {len(SCENARIOS)} scenarios: ok")

# 6. The pauses are real: the run stops and says what it waits for
desk = ScratchDesk()
status = desk.start("p-1", "I want my money back, refund please")
assert (
    status.waiting == "approval" and not status.done and status.state["output"] is None
)  # nothing sent yet
status = desk.start("p-2", "hello there")
assert (
    status.waiting == "triage" and status.state["ticket"] is None
)  # nothing filed yet
print("6. pauses at triage and approval: ok")

# 7. Fail closed: resuming the gate with NO decision rejects instead of sending
desk = ScratchDesk()
desk.start("c-1", "I want my money back, refund please")
final = asyncio.run(
    desk.graph.invoke(Command(resume=True), "c-1")
)  # raw engine call: a human pressed "go" but decided nothing
assert final.state["output"].startswith("rejected") and final.state["decision"] is None
print("7. approval without a decision rejects: ok")

# 8. A bad triage answer is refused BEFORE anything is saved, and the thread stays paused
desk = ScratchDesk()
desk.start("t-1", "hello there")
before = len(desk.history("t-1"))
expect_error(lambda: desk.reply("t-1", {"route": "billing"}), ValueError)
assert (
    len(desk.history("t-1")) == before and desk.graph.get_state("t-1").next == "triage"
)
assert (
    desk.reply("t-1", {"route": "bug"}).waiting == "approval"
)  # and a good answer then works
print("8. invalid triage answer refused, thread still paused: ok")

# 9. Durable execution: crash after 2 nodes, a NEW process continues from the file, same answer as one straight run
sc = SCENARIOS[1]
straight = run_script(ScratchDesk(), "d-0", sc.text, sc.replies)
with tempfile.TemporaryDirectory() as folder:
    first = ScratchDesk(JsonFileSaver(Path(folder)))
    stopped = first.start(
        "d-1", sc.text, stop_after=2
    )  # "the process dies" after classify and bug
    assert (
        not stopped.done
        and stopped.waiting is None
        and stopped.state["ticket"] == f"BUG-{sc.text[:12]}"
    )
    second = ScratchDesk(
        JsonFileSaver(Path(folder))
    )  # nothing in memory, only the file
    status = second.resume("d-1")
    assert (
        status.waiting == "approval"
    )  # picked up at investigate, ran it, paused at the gate
    status = second.reply("d-1", sc.replies[0])
assert essence(status) == essence(straight)
print("9. crash-resume gives the same answer as an uninterrupted run: ok")

# 10. A human edits the state at the pause (the lesson's HITL: inspect, modify, resume)
desk = ScratchDesk()
desk.start("e-1", "I want my money back, refund please")
desk.edit("e-1", {"ticket": "REF-MANUAL-7"})
assert (
    desk.reply("e-1", {"decision": "approved"}).state["output"] == "sent REF-MANUAL-7"
)
print("10. edit state at a pause: ok")

# 11. Time travel: every node left a checkpoint, newest first
desk = ScratchDesk()
run_script(desk, "h-1", SCENARIOS[0].text, SCENARIOS[0].replies)
history = desk.history("h-1")
assert history[0]["next"] is None and history[-1]["source"] == "input"
assert [h["source"] for h in reversed(history)][:3] == ["input", "classify", "refund"]
print("11. history: ok")

# 12. The threshold is a setting, not a constant
desk = ScratchDesk(min_confidence=0.0)  # trust the classifier completely
assert desk.start("k-1", "hello there").waiting == "approval"  # no triage pause
print("12. threshold override: ok")

# 13. The benchmark runs and the file saver costs more than memory
numbers = bench(runs=20)
assert numbers["scratch-jsonfile"][0] > numbers["scratch-memory"][0] > 0
print("13. bench:", {k: f"{v[0]:.2f}ms" for k, v in numbers.items()})

# 14. LangGraph: the same scenarios must give the same answers (skipped when it is not installed)
try:
    import langgraph  # noqa: F401
except ImportError:
    print(
        "14. LangGraph checks: SKIPPED (langgraph not installed). Run `uv sync`, then this file again."
    )
else:
    for i, sc in enumerate(SCENARIOS):
        lg = check_scenario(LangGraphDesk(), sc, f"lg-{i}")
        assert essence(lg) == essence(scratch[sc.name]), (
            sc.name,
            essence(lg),
            essence(scratch[sc.name]),
        )
    desk = LangGraphDesk()
    status = run_script(desk, "lg-par", SCENARIOS[1].text, SCENARIOS[1].replies)
    assert {"search_logs", "find_similar"} <= set(
        status.state["trace"]
    )  # both branches really ran as nodes
    assert desk.history("lg-par")[0]["next"] == []  # newest first, finished
    events = [node for node, _ in LangGraphDesk().stream("lg-st", SCENARIOS[0].text)]
    assert (
        events[0] == "classify" and "__interrupt__" in events
    )  # streamed per node, and the pause is visible
    try:
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder) / "ckpt.db")
            with open_langgraph_checkpointer(db) as saver:
                LangGraphDesk(saver).start(
                    "db-1", SCENARIOS[0].text
                )  # pauses at the gate, state in the file
            with open_langgraph_checkpointer(
                db
            ) as saver:  # a new connection, as after a restart
                status = LangGraphDesk(saver).reply("db-1", {"decision": "approved"})
            assert status.done and status.state["output"].startswith("sent REF-")
        print(
            "14. LangGraph: scenarios match the scratch engine, parallel branch, streaming, SQLite restart: ok"
        )
    except ImportError:
        print(
            "14. LangGraph: scenarios, parallel branch, streaming ok; SQLite restart SKIPPED (langgraph-checkpoint-sqlite)"
        )

print("All checks passed")
