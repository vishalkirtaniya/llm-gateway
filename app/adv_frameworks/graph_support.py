"""Stage 20, part 2 (Phase 14, Lesson 13): durable execution, human-in-the-loop and parallel branches.

The lesson's support-desk graph:  classify -> (refund | bug | sales) -> human gate -> send.
Part 1 (graph_rewoo.py) rebuilt plan-and-execute in LangGraph. This part keeps the lesson's own example and goes
deeper on the four things a graph runtime is FOR:

    durable      a checkpoint after every node, so a crashed run continues from the last good node
    human        the run pauses for a person (triage a doubtful ticket, approve before sending) and resumes later
    parallel     on the bug route two nodes run at the same time and a reducer merges their results
    streaming    every node reports what it changed as it finishes

The same node functions run on TWO engines, so any difference between the two comes from the orchestration only:

    scratch    Stage 19's state_machine.py (stdlib). One successor per node, so "parallel" is one node that calls both.
    LangGraph  the real thing: interrupt(), Command(resume=...), two nodes in one superstep, SQLite checkpoints.

The scratch half needs nothing installed. LangGraph is imported only when you ask for it.

Run:
    python -m app.frameworks.graph_support                       # offline demo on the scratch engine
    python -m app.frameworks.graph_support --engine langgraph    # the same scenarios on LangGraph
    python -m app.frameworks.graph_support --bench               # checkpoint overhead: memory vs file (vs SQLite)
"""

import argparse  # command-line options
import asyncio  # the scratch engine is async; Desk hides that behind plain methods
import contextlib  # the checkpointer is opened and closed with `with`
import operator  # operator.add is the reducer for the trace list
import sys  # exit codes
import tempfile  # throwaway folders for the demo and the benchmark
import time  # the benchmark
from dataclasses import dataclass, field  # plain record types
from pathlib import Path  # file paths
from typing import (
    Annotated,
    Any,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    TypedDict,
)  # type hints

from ..config import settings  # Stage 1 settings: all our limits live there
from app.frameworks.state_machine import (  # the Stage 19 engine, used as the "from scratch" version
    END,
    Channel,
    Command,
    JsonFileSaver,
    MemorySaver,
    StateGraph as ScratchGraph,
    append_channel,
    overwrite_channel,
)

VALID_ROUTES = ("refund", "bug", "sales")  # the three queues a ticket can go to

# 1. State and reducers. A reducer says how an update MERGES into the old value, so parallel nodes cannot clobber
#    each other: evidence is a dict keyed by source, so the merge does not depend on which branch finishes first.


def merge_dicts(
    old: Optional[dict], new: Optional[dict]
) -> dict:  # commutative when the keys differ
    return {**(old or {}), **(new or {})}


class SupportState(
    TypedDict, total=False
):  # the LangGraph state: field -> type (+ reducer)
    input: str  # what the customer wrote
    route: str  # refund | bug | sales
    confidence: float  # how sure the classifier is, 0 to 1
    ticket: str  # the ticket id
    evidence: Annotated[
        Dict[str, str], merge_dicts
    ]  # findings from the parallel branch (bug route)
    decision: str  # approved | rejected, set by the human at the gate
    note: str  # the human's comment
    output: str  # the final message
    trace: Annotated[
        List[str], operator.add
    ]  # node names in order; operator.add appends


SUPPORT_SCHEMA: Dict[str, Channel] = {  # the same state for the scratch engine
    "input": overwrite_channel(""),
    "route": overwrite_channel(None),
    "confidence": overwrite_channel(0.0),
    "ticket": overwrite_channel(None),
    "evidence": Channel(merge_dicts, dict),
    "decision": overwrite_channel(None),
    "note": overwrite_channel(""),
    "output": overwrite_channel(None),
    "trace": append_channel(),
}

# 2. The node functions. Pure: state in, update out, no clock, no randomness, no hidden counters. That is what makes
#    resume safe: running a node again on the same state gives the same update.

KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "refund": ("refund", "money back", "chargeback"),
    "bug": ("crash", "bug", "error", "exception"),
    "sales": ("pricing", "quote", "demo", "buy"),
}


def classify_text(text: str) -> Tuple[str, float]:  # (route, confidence)
    lowered = text.lower()
    hits = {
        route: sum(word in lowered for word in words)
        for route, words in KEYWORDS.items()
    }
    total = sum(hits.values())
    if (
        total == 0
    ):  # nothing matched: the lesson defaulted to sales, we also say "I do not know"
        return "sales", 0.0
    best = max(
        hits, key=lambda r: hits[r]
    )  # ties go to the first route in KEYWORDS order
    return best, hits[best] / total  # a tie between two routes gives 0.5


def normalize_route(
    value: Any,
) -> str:  # whatever a human typed -> a valid route, or ValueError
    route = value.get("route") if isinstance(value, dict) else value
    if route not in VALID_ROUTES:
        raise ValueError(f"route must be one of {VALID_ROUTES}, got {route!r}")
    return route


def normalize_decision(
    value: Any,
) -> Tuple[str, str]:  # -> (approved | rejected, note). Fails CLOSED.
    if isinstance(value, dict):
        decision, note = (
            str(value.get("decision", "")).lower(),
            str(value.get("note", "")),
        )
    else:
        decision, note = str(value).lower(), ""
    return (
        "approved" if decision == "approved" else "rejected"
    ), note  # anything unclear is a rejection


def classify_node(state: dict) -> dict:
    route, confidence = classify_text(state["input"])
    return {"route": route, "confidence": confidence, "trace": ["classify"]}


def refund_node(state: dict) -> dict:
    return {"ticket": f"REF-{state['input'][:12]}", "trace": ["refund"]}


def bug_node(state: dict) -> dict:
    return {"ticket": f"BUG-{state['input'][:12]}", "trace": ["bug"]}


def sales_node(state: dict) -> dict:
    return {"ticket": f"SAL-{state['input'][:12]}", "trace": ["sales"]}


def logs_for(
    text: str,
) -> (
    str
):  # stand-in for a real log search tool (the Stage 9 registry would plug in here)
    lowered = text.lower()
    return (
        "stack trace found in the last 24h"
        if any(w in lowered for w in ("crash", "exception", "error"))
        else "no matching log lines"
    )


def similar_for(text: str) -> str:  # stand-in for a real duplicate-ticket search
    return (
        "BUG-1042 looks like a duplicate"
        if "ctrl-c" in text.lower()
        else "no duplicates found"
    )


def search_logs_node(state: dict) -> dict:
    return {"evidence": {"logs": logs_for(state["input"])}, "trace": ["search_logs"]}


def find_similar_node(state: dict) -> dict:
    return {
        "evidence": {"similar": similar_for(state["input"])},
        "trace": ["find_similar"],
    }


def investigate_node(
    state: dict,
) -> dict:  # scratch engine only: ONE node, because a node has ONE successor
    return {
        "evidence": {
            "logs": logs_for(state["input"]),
            "similar": similar_for(state["input"]),
        },
        "trace": ["investigate"],
    }


def send_node(state: dict) -> dict:
    return {"output": f"sent {state['ticket']}", "trace": ["send"]}


def reject_node(state: dict) -> dict:
    return {
        "output": f"rejected {state['ticket']}: {state.get('note') or 'no reason given'}",
        "trace": ["reject"],
    }


# 3. Routers: plain functions of state. Shared, so the two engines cannot disagree about where to go next.


def route_after_classify(state: dict, threshold: float) -> str:
    return (
        "triage" if state["confidence"] < threshold else state["route"]
    )  # doubtful tickets go to a human


def route_after_triage(state: dict) -> str:
    return state["route"]  # the human has chosen


def route_after_gate(state: dict) -> str:
    return (
        "send" if state.get("decision") == "approved" else "reject"
    )  # no clear "approved" means no send


# 4. Engine A: the scratch engine (Stage 19). A pause is `interrupt_before`; the human's answer is a Command.


def scratch_triage_node(
    state: dict,
) -> dict:  # the human's route is already in the state when this runs
    normalize_route(
        state["route"]
    )  # defence in depth: refuse a route that is not one of the three
    return {"trace": ["triage"]}


def scratch_gate_node(
    state: dict,
) -> dict:  # the human's decision is already in the state when this runs
    return {"trace": ["human_gate"]}


def build_scratch_graph(
    checkpointer: Optional[Any] = None, min_confidence: Optional[float] = None
):
    threshold = (
        settings.GRAPH_MIN_CONFIDENCE if min_confidence is None else min_confidence
    )
    graph = ScratchGraph(SUPPORT_SCHEMA)
    for name, fn in {
        "classify": classify_node,
        "triage": scratch_triage_node,
        "refund": refund_node,
        "bug": bug_node,
        "investigate": investigate_node,
        "sales": sales_node,
        "human_gate": scratch_gate_node,
        "send": send_node,
        "reject": reject_node,
    }.items():
        graph.add_node(name, fn)
    graph.set_entry_point("classify")
    graph.add_conditional_edges(
        "classify", lambda s: route_after_classify(s, threshold)
    )
    graph.add_conditional_edges("triage", route_after_triage)
    graph.add_edge("refund", "human_gate")
    graph.add_edge("sales", "human_gate")
    graph.add_edge("bug", "investigate")
    graph.add_edge("investigate", "human_gate")
    graph.add_conditional_edges("human_gate", route_after_gate)
    graph.add_edge("send", END)
    graph.add_edge("reject", END)
    return graph.compile(
        checkpointer=checkpointer, interrupt_before=["triage", "human_gate"]
    )


# 5. Engine B: LangGraph. A pause is interrupt() INSIDE the node; the human's answer is Command(resume=...).


def langgraph_triage_node(state: dict) -> dict:
    from langgraph.types import interrupt

    # IMPORTANT: on resume LangGraph runs this node again from its first line, and interrupt() then returns the
    # human's answer instead of pausing. So everything above interrupt() must be free of side effects.
    answer = interrupt(
        {
            "kind": "triage",
            "input": state["input"],
            "confidence": state["confidence"],
            "options": list(VALID_ROUTES),
        }
    )
    return {"route": normalize_route(answer), "confidence": 1.0, "trace": ["triage"]}


def langgraph_gate_node(state: dict) -> dict:
    from langgraph.types import interrupt

    answer = interrupt(
        {
            "kind": "approval",
            "ticket": state["ticket"],
            "route": state["route"],
            "evidence": state.get("evidence", {}),
        }
    )
    decision, note = normalize_decision(answer)
    return {"decision": decision, "note": note, "trace": ["human_gate"]}


def build_support_graph(
    checkpointer: Optional[Any] = None, min_confidence: Optional[float] = None
):
    """The same graph on real LangGraph. Needs `uv add langgraph`."""
    try:
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END as LG_END
        from langgraph.graph import START, StateGraph
    except ImportError as exc:
        raise ImportError(
            "This engine needs LangGraph: run `uv add langgraph`"
        ) from exc

    threshold = (
        settings.GRAPH_MIN_CONFIDENCE if min_confidence is None else min_confidence
    )
    graph = StateGraph(SupportState)
    for name, fn in {
        "classify": classify_node,
        "triage": langgraph_triage_node,
        "refund": refund_node,
        "bug": bug_node,
        "search_logs": search_logs_node,
        "find_similar": find_similar_node,
        "sales": sales_node,
        "human_gate": langgraph_gate_node,
        "send": send_node,
        "reject": reject_node,
    }.items():
        graph.add_node(name, fn)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        lambda s: route_after_classify(s, threshold),
        {"triage": "triage", "refund": "refund", "bug": "bug", "sales": "sales"},
    )
    graph.add_conditional_edges(
        "triage",
        route_after_triage,
        {"refund": "refund", "bug": "bug", "sales": "sales"},
    )
    graph.add_edge("refund", "human_gate")
    graph.add_edge("sales", "human_gate")
    graph.add_edge(
        "bug", "search_logs"
    )  # two edges out of one node: both targets run in the NEXT superstep, together
    graph.add_edge("bug", "find_similar")
    graph.add_edge(
        ["search_logs", "find_similar"], "human_gate"
    )  # a list means "wait for ALL of them" (a join)
    graph.add_conditional_edges(
        "human_gate", route_after_gate, {"send": "send", "reject": "reject"}
    )
    graph.add_edge("send", LG_END)
    graph.add_edge("reject", LG_END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


@contextlib.contextmanager
def open_langgraph_checkpointer(path: Optional[str] = None) -> Iterator[Any]:
    """In memory when path is None, otherwise a SQLite file that survives the process. `uv add langgraph-checkpoint-sqlite`."""
    if path is None:
        from langgraph.checkpoint.memory import InMemorySaver

        yield InMemorySaver()
        return
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as exc:
        raise ImportError(
            "A SQLite checkpointer needs: `uv add langgraph-checkpoint-sqlite`"
        ) from exc
    with SqliteSaver.from_conn_string(path) as saver:
        yield saver


# 6. One small API over both engines, so scenarios, tests and the benchmark are written once.


@dataclass
class Status:  # where a thread is right now
    waiting: Optional[
        str
    ]  # "triage" or "approval" when paused for a human, otherwise None
    state: Dict[str, Any]  # every field's current value
    done: bool  # the run reached its end


class ScratchDesk:  # sync wrapper over the async Stage 19 engine (each call runs its own event loop)
    def __init__(
        self, checkpointer: Optional[Any] = None, min_confidence: Optional[float] = None
    ) -> None:
        self.graph = build_scratch_graph(checkpointer, min_confidence)

    def _status(self, result) -> Status:
        waiting = (
            {"triage": "triage", "human_gate": "approval"}[result.next]
            if result.status == "interrupt"
            else None
        )
        return Status(waiting, result.state, result.status == "done")

    def start(
        self, thread_id: str, text: str, stop_after: Optional[int] = None
    ) -> Status:
        return self._status(
            asyncio.run(
                self.graph.invoke({"input": text}, thread_id, stop_after=stop_after)
            )
        )

    def reply(
        self, thread_id: str, answer: dict
    ) -> Status:  # the human answers whatever the thread is waiting for
        waiting = self.graph.get_state(thread_id).next
        if waiting == "triage":
            update = {
                "route": normalize_route(answer),
                "confidence": 1.0,
            }  # refused here if invalid: nothing is saved
        elif waiting == "human_gate":
            decision, note = normalize_decision(answer)
            update = {"decision": decision, "note": note}
        else:
            raise ValueError(
                f"thread {thread_id!r} is not waiting for a human (next={waiting!r})"
            )
        return self._status(
            asyncio.run(
                self.graph.invoke(Command(resume=True, update=update), thread_id)
            )
        )

    def resume(
        self, thread_id: str
    ) -> Status:  # continue after a crash: no new input, same state
        return self._status(asyncio.run(self.graph.invoke(None, thread_id)))

    def edit(
        self, thread_id: str, updates: dict
    ) -> None:  # a human corrects the state at a pause
        self.graph.update_state(thread_id, updates)

    def history(self, thread_id: str) -> List[dict]:  # newest first
        return [
            {"source": cp.source, "next": cp.next, "route": cp.state["route"]}
            for cp in self.graph.get_state_history(thread_id)
        ]


class LangGraphDesk:  # the same API on real LangGraph
    def __init__(
        self, checkpointer: Optional[Any] = None, min_confidence: Optional[float] = None
    ) -> None:
        self.app = build_support_graph(checkpointer, min_confidence)

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _status(self, thread_id: str) -> Status:
        snap = self.app.get_state(self._config(thread_id))
        waiting = None
        for task in (
            snap.tasks
        ):  # a paused thread has a task that carries the interrupt payload
            for pending in task.interrupts:
                waiting = pending.value["kind"]
        return Status(waiting, dict(snap.values), not snap.next)

    def start(
        self, thread_id: str, text: str, stop_after: Optional[int] = None
    ) -> Status:
        if stop_after is not None:
            raise NotImplementedError(
                "use a crash for this on LangGraph: see the SQLite resume test"
            )
        self.app.invoke(
            {"input": text, "trace": [], "evidence": {}}, self._config(thread_id)
        )
        return self._status(thread_id)

    def reply(self, thread_id: str, answer: dict) -> Status:
        from langgraph.types import Command as LGCommand

        self.app.invoke(LGCommand(resume=answer), self._config(thread_id))
        return self._status(thread_id)

    def resume(self, thread_id: str) -> Status:
        self.app.invoke(
            None, self._config(thread_id)
        )  # None means: continue from the last checkpoint
        return self._status(thread_id)

    def edit(self, thread_id: str, updates: dict) -> None:
        self.app.update_state(self._config(thread_id), updates)

    def history(self, thread_id: str) -> List[dict]:  # newest first
        return [
            {
                "source": snap.metadata.get("source"),
                "next": list(snap.next),
                "route": snap.values.get("route"),
            }
            for snap in self.app.get_state_history(self._config(thread_id))
        ]

    def stream(
        self, thread_id: str, text: str
    ) -> Iterator[Tuple[str, Any]]:  # (node, update) as each node finishes
        init = {"input": text, "trace": [], "evidence": {}}
        for chunk in self.app.stream(
            init, self._config(thread_id), stream_mode="updates"
        ):
            for node, update in chunk.items():
                yield node, update  # a pause shows up as the node name "__interrupt__"


# 7. Scenarios: the same five stories on either engine


@dataclass
class Scenario:
    name: str
    text: str
    replies: List[dict] = field(default_factory=list)  # what the human says, in order
    route: str = ""  # the route we expect at the end
    decision: str = ""  # approved | rejected


SCENARIOS = [
    Scenario(
        "refund, approved",
        "I want my money back, please refund order 42",
        [{"decision": "approved"}],
        "refund",
        "approved",
    ),
    Scenario(
        "bug, approved (parallel evidence)",
        "the CLI crashes on ctrl-c, please fix",
        [{"decision": "approved", "note": "ship it"}],
        "bug",
        "approved",
    ),
    Scenario(
        "sales, rejected",
        "can I get pricing for 50 seats",
        [{"decision": "rejected", "note": "out of region"}],
        "sales",
        "rejected",
    ),
    Scenario(
        "no keywords: human triages",
        "hello there, quick question",
        [{"route": "sales"}, {"decision": "approved"}],
        "sales",
        "approved",
    ),
    Scenario(
        "tie: human triages",
        "my refund after the crash",
        [{"route": "bug"}, {"decision": "approved"}],
        "bug",
        "approved",
    ),
]
PREFIX = {"refund": "REF", "bug": "BUG", "sales": "SAL"}


def run_script(desk: Any, thread_id: str, text: str, replies: List[dict]) -> Status:
    """Start a thread and answer every pause from the prepared replies, in order."""
    status = desk.start(thread_id, text)
    queue = list(replies)
    while status.waiting:
        if not queue:
            raise RuntimeError(
                f"thread {thread_id!r} is waiting for {status.waiting!r} but no reply is left"
            )
        status = desk.reply(thread_id, queue.pop(0))
    return status


def essence(
    status: Status,
) -> dict:  # the fields both engines must agree on (the trace differs on the bug route)
    s = status.state
    return {
        k: s.get(k)
        for k in ("route", "confidence", "ticket", "evidence", "decision", "output")
    }


# 8. Benchmark: what does a checkpoint cost? (exercise 2)


def bench(
    runs: int = 100,
) -> Dict[str, Tuple[float, int]]:  # label -> (ms per run, checkpoints per run)
    results: Dict[str, Tuple[float, int]] = {}
    script = ("the CLI crashes on ctrl-c, please fix", [{"decision": "approved"}])

    def timed(label: str, make_desk) -> None:
        desk = make_desk()
        start = time.perf_counter()
        for i in range(runs):
            run_script(desk, f"{label}-{i}", *script)
        elapsed = (time.perf_counter() - start) * 1000 / runs
        results[label] = (elapsed, len(desk.history(f"{label}-0")))

    timed("scratch-memory", lambda: ScratchDesk(MemorySaver()))
    with tempfile.TemporaryDirectory() as folder:
        timed("scratch-jsonfile", lambda: ScratchDesk(JsonFileSaver(Path(folder))))
    try:
        with open_langgraph_checkpointer() as memory:
            timed("langgraph-memory", lambda: LangGraphDesk(memory))
        with (
            tempfile.TemporaryDirectory() as folder,
            open_langgraph_checkpointer(str(Path(folder) / "ckpt.db")) as sqlite,
        ):
            timed("langgraph-sqlite", lambda: LangGraphDesk(sqlite))
    except ImportError:
        pass  # LangGraph (or its SQLite saver) is not installed: report only the scratch numbers
    return results


# 9. Command line


def demo(engine: str) -> int:
    print(f"engine: {engine}   (threshold {settings.GRAPH_MIN_CONFIDENCE})")
    with tempfile.TemporaryDirectory() as folder:
        desk = (
            ScratchDesk(JsonFileSaver(Path(folder)))
            if engine == "scratch"
            else LangGraphDesk()
        )
        for i, sc in enumerate(SCENARIOS):
            status = run_script(desk, f"demo-{i}", sc.text, sc.replies)
            print(f"  {sc.name:36s} -> {status.state['output']}")
        print(
            "  crash-resume: stop a run after 2 nodes, then continue it from its checkpoints"
        )
        if engine == "scratch":
            desk.start("crash-1", SCENARIOS[1].text, stop_after=2)
            fresh = ScratchDesk(
                JsonFileSaver(Path(folder))
            )  # a 'new process': nothing in memory, only the file
            status = fresh.resume("crash-1")
            print(f"    new process continued; now waiting for: {status.waiting}")
            status = fresh.reply("crash-1", {"decision": "approved"})
            print(f"    finished: {status.state['output']}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 20 part 2: durable support-desk graph"
    )
    parser.add_argument("--engine", choices=["scratch", "langgraph"], default="scratch")
    parser.add_argument(
        "--bench", action="store_true", help="measure checkpoint overhead and exit"
    )
    args = parser.parse_args(argv)
    if args.bench:
        for label, (ms, cps) in bench().items():
            print(
                f"  {label:18s} {ms:7.2f} ms/run   {cps} checkpoints/run   {ms / cps:6.3f} ms/checkpoint"
            )
        return 0
    return demo(args.engine)


if __name__ == "__main__":
    sys.exit(main())
