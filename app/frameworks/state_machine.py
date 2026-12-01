"""Stage 19 (Phase 11, Lesson 16): the agent loop as an explicit state machine.

A tiny stdlib version of the lesson's StateGraph. State is a dict where every field has a reducer, nodes are functions
that return a partial update, edges (static or conditional) say which node runs next, and a checkpoint is saved after
EVERY node. With that one rule a run can be paused for a human (interrupt), resumed after a crash, and rewound and
forked (time-travel). On top of the engine, build_agent_graph() rebuilds the Stage 10 AgentLoop as two nodes
(agent, tools); a test checks that both give the same answer, history and steps.

Run:
    python -m app.frameworks.state_machine     # offline demo: stream, interrupt, approve, crash-resume, time-travel
"""

import argparse  # command-line options
import asyncio  # the graph runs async nodes
import copy  # deep copies keep checkpoints isolated from the nodes
import json  # checkpoints are saved as JSON
import os  # os.replace makes the file write atomic
import re  # validates thread and node names
import sys  # exit codes
import tempfile  # a throwaway folder for the demo
from dataclasses import asdict, dataclass, field  # plain record types
from pathlib import Path  # file paths
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Union,
)  # type hints so the shapes of our data are visible

from ..agents.agent import (  # the Stage 10 loop we are re-expressing as a graph
    AgentLoop,
    AgentResult,
    AgentStep,
    history_tokens,
    maybe_await,
)
from ..agents.tools import (
    ToolCall,
    ToolRegistry,
    ToolResult,
    build_default_registry,
)  # Stage 9 and 18 tools
from ..config import settings  # Stage 1 settings object: all our limits live there

END = "__end__"  # the name of the "run is finished" target
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")  # a valid node or field name
_THREAD_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
)  # a valid thread id (safe to use as a file name)


class StateMachineError(
    Exception
):  # the run could not continue (bad input uses ValueError)
    pass  # the class name and the message say it all


class NodeError(
    StateMachineError
):  # a node raised an error; the checkpoint before it is still safe
    def __init__(
        self, node: str, original: Exception
    ) -> None:  # remember which node failed and what it raised
        super().__init__(
            f"node {node!r} failed: {original!r}"
        )  # the message names the node
        self.node = node  # which node failed
        self.original = original  # what it raised


# 1. State: every field has a reducer that says how an update merges into the old value

Reducer = Callable[[Any, Any], Any]  # (old value, update) -> merged value


def overwrite(
    old: Any, new: Any
) -> Any:  # the default reducer: the update replaces the old value
    return new  # the old value is dropped


def append(
    old: Any, new: Any
) -> Any:  # the list reducer: the update is added to the end
    if not isinstance(new, list):  # an append field only accepts a list of new items
        raise ValueError(
            "an append field needs a list update"
        )  # anything else is refused
    return list(old) + new  # a new list: old items first, then the new ones


@dataclass(frozen=True)  # frozen: a channel definition never changes
class Channel:  # one state field: how it starts and how updates merge in
    reducer: Reducer  # overwrite or append (or your own)
    default: Callable[
        [], Any
    ]  # makes the starting value (a function, so lists are never shared)


def overwrite_channel(
    default: Any = None,
) -> Channel:  # a field where the newest value wins
    return Channel(
        overwrite, lambda: copy.deepcopy(default)
    )  # a fresh copy of the default each time


def append_channel() -> Channel:  # a field that accumulates a list (like add_messages)
    return Channel(append, list)  # starts as an empty list


# 2. Checkpoints and the savers that store them


@dataclass(frozen=True)  # frozen: a checkpoint is a fact, it never changes
class Checkpoint:  # the full state after one step
    thread_id: str  # which conversation or run
    id: int  # 0, 1, 2 ... within the thread
    parent: Optional[int]  # the checkpoint this one was built from (None for the first)
    source: str  # "input", "update", or the name of the node that just ran
    state: Dict[str, Any]  # every field's value
    next: Optional[str]  # the node that runs next (None when the run is finished)


class MemorySaver:  # keeps checkpoints in memory: fine for tests, lost when the process ends
    def __init__(self) -> None:  # start with no threads
        self._threads: Dict[
            str, List[Checkpoint]
        ] = {}  # thread id -> its checkpoints, oldest first

    def _check(
        self, thread_id: str
    ) -> None:  # refuse ids that are unsafe to use as file names
        if not isinstance(thread_id, str) or not _THREAD_RE.match(
            thread_id
        ):  # only simple, safe names
            raise ValueError(
                f"invalid thread id {thread_id!r}: use letters, digits, . _ - (max 64)"
            )  # refuse the rest

    def _load(
        self, thread_id: str
    ) -> List[Checkpoint]:  # hook: a file saver reads its file here
        return []  # memory has nothing to load

    def _flush(self, thread_id: str) -> None:  # hook: a file saver writes its file here
        return None  # memory has nothing to write

    def _thread(
        self, thread_id: str
    ) -> List[Checkpoint]:  # the checkpoint list of a thread (loaded once)
        self._check(thread_id)  # the id must be safe
        if (
            thread_id not in self._threads
        ):  # first time we see this thread in this process
            self._threads[thread_id] = self._load(
                thread_id
            )  # a file saver restores it from disk
        return self._threads[thread_id]  # the list

    def exists(self, thread_id: str) -> bool:  # does this thread have any checkpoint?
        return bool(self._thread(thread_id))  # any checkpoint means the thread exists

    def next_id(
        self, thread_id: str
    ) -> int:  # the id the next checkpoint of this thread will get
        return len(self._thread(thread_id))  # ids are 0, 1, 2 ... with no gaps

    def put(self, cp: Checkpoint) -> None:  # save one checkpoint
        cps = self._thread(cp.thread_id)  # the thread's list
        if cp.id != len(cps):  # ids must be handed out in order
            raise StateMachineError(
                f"checkpoint id {cp.id} is out of order (expected {len(cps)})"
            )  # refuse a gap or a repeat
        cps.append(
            copy.deepcopy(cp)
        )  # keep our own copy, so the caller cannot change it later
        self._flush(cp.thread_id)  # a file saver writes to disk now

    def get(
        self, thread_id: str, checkpoint_id: Optional[int] = None
    ) -> Checkpoint:  # latest, or a specific one
        cps = self._thread(thread_id)  # the thread's list
        if not cps:  # nothing was ever saved
            raise StateMachineError(
                f"unknown thread {thread_id!r}"
            )  # nothing was ever saved for this id
        if checkpoint_id is None:  # the newest checkpoint
            return copy.deepcopy(cps[-1])  # a copy, never the stored object
        if not 0 <= checkpoint_id < len(cps):  # an id that does not exist
            raise StateMachineError(
                f"thread {thread_id!r} has no checkpoint {checkpoint_id}"
            )  # refuse an id that does not exist
        return copy.deepcopy(cps[checkpoint_id])  # a copy, never the stored object

    def history(
        self, thread_id: str, checkpoint_id: Optional[int] = None
    ) -> List[Checkpoint]:  # newest first
        cps = self._thread(thread_id)  # the thread's list
        current: Optional[Checkpoint] = self.get(
            thread_id, checkpoint_id
        )  # where to start walking back
        lineage: List[Checkpoint] = []  # the answer
        while current is not None:  # follow the parent links
            lineage.append(current)  # add this checkpoint to the answer
            current = (
                copy.deepcopy(cps[current.parent])
                if current.parent is not None
                else None
            )  # step back to the parent (the first checkpoint has none)
        return lineage  # branches that were abandoned by a fork are not included


class JsonFileSaver(
    MemorySaver
):  # keeps checkpoints in one JSON file per thread: survives a restart
    def __init__(
        self, directory: Union[str, Path]
    ) -> None:  # the folder the files live in
        super().__init__()  # the in-memory part
        self.directory = Path(directory)  # where the files live
        self.directory.mkdir(parents=True, exist_ok=True)  # create the folder if needed

    def _path(self, thread_id: str) -> Path:  # the file of one thread
        return (
            self.directory / f"{thread_id}.json"
        )  # the id was already checked, so this stays inside the folder

    def _load(self, thread_id: str) -> List[Checkpoint]:  # read a thread back from disk
        path = self._path(thread_id)  # its file
        if not path.exists():  # a brand-new thread
            return []  # a brand-new thread starts empty
        try:  # a damaged file must not crash with a confusing error
            data = json.loads(path.read_text(encoding="utf-8"))  # parse the file
            return [
                Checkpoint(**item) for item in data["checkpoints"]
            ]  # rebuild the records
        except (ValueError, KeyError, TypeError) as exc:  # not JSON, or the wrong shape
            raise StateMachineError(
                f"checkpoint file {path} is damaged: {exc}"
            ) from exc  # say which file is bad

    def _flush(self, thread_id: str) -> None:  # write a thread to disk
        data = {
            "thread_id": thread_id,
            "checkpoints": [asdict(cp) for cp in self._threads[thread_id]],
        }  # every checkpoint of the thread as plain data
        temp = self._path(thread_id).with_suffix(".tmp")  # write to a temp file first
        temp.write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )  # state must be JSON-serializable
        os.replace(
            temp, self._path(thread_id)
        )  # then swap it in: a crash never leaves a half-written file


# 3. The graph: nodes, edges, and the compiled runner


@dataclass  # a plain record type
class Command:  # what you send to continue a paused run
    resume: bool = True  # True: approve the node we paused before (False: only apply the edits below)
    update: Optional[Dict[str, Any]] = (
        None  # state edits to apply first (merged with the reducers)
    )
    goto: Optional[str] = None  # run this node next instead (or END to finish)


@dataclass  # a plain record type
class Event:  # one thing that happened during a run
    kind: str  # "update" | "interrupt" | "done" | "stopped" | "max_steps"
    node: Optional[
        str
    ]  # the node that ran (update) or would run next (interrupt, stopped, max_steps)
    update: Optional[Dict[str, Any]]  # what the node returned (update events only)
    checkpoint_id: int  # the newest checkpoint at this moment


@dataclass  # a plain record type
class RunResult:  # what invoke() returns
    status: str  # the kind of the last event: done, interrupt, stopped or max_steps
    state: Dict[str, Any]  # the state at that moment
    next: Optional[str]  # the node that would run next (None when finished)
    checkpoint_id: int  # the newest checkpoint
    events: List[Event] = field(
        default_factory=list
    )  # everything that happened, in order


class StateGraph:  # the builder: add nodes and edges, then compile
    def __init__(
        self, schema: Dict[str, Channel]
    ) -> None:  # schema: field name -> Channel
        if not schema:  # a graph with no state has nothing to pass between nodes
            raise ValueError("schema needs at least one field")  # refuse it
        for name in schema:  # field names become dict keys, keep them simple
            if not _NAME_RE.match(name):  # field names become dict keys
                raise ValueError(
                    f"invalid field name {name!r}"
                )  # refuse a name with spaces or symbols
        self.schema = dict(schema)  # field name -> Channel
        self.nodes: Dict[str, Callable] = {}  # node name -> function(state) -> update
        self.edges: Dict[str, str] = {}  # node -> the one node that always follows
        self.routers: Dict[
            str, Callable[[Dict[str, Any]], str]
        ] = {}  # node -> function(state) -> next node
        self.entry: Optional[str] = None  # the first node

    def add_node(self, name: str, fn: Callable) -> "StateGraph":  # a step of the run
        if not _NAME_RE.match(name) or name == END:  # END is reserved
            raise ValueError(f"invalid node name {name!r}")  # refuse it
        if name in self.nodes:  # two nodes with one name would be ambiguous
            raise ValueError(f"duplicate node {name!r}")  # refuse it
        self.nodes[name] = fn  # remember it
        return self  # lets calls be chained

    def _free(self, src: str) -> None:  # a node may have exactly one way out
        if src in self.edges or src in self.routers:  # the node already has a way out
            raise ValueError(
                f"node {src!r} already has an outgoing edge"
            )  # refuse a second one

    def add_edge(
        self, src: str, dst: str
    ) -> "StateGraph":  # src is always followed by dst
        self._free(src)  # one way out only
        self.edges[src] = dst  # remember it (names are checked at compile time)
        return self  # lets calls be chained

    def add_conditional_edges(
        self, src: str, router: Callable[[Dict[str, Any]], str]
    ) -> "StateGraph":  # like add_edge, but the next node is chosen from the state
        self._free(src)  # one way out only
        self.routers[src] = (
            router  # router(state) returns the name of the next node, or END
        )
        return self  # lets calls be chained

    def set_entry_point(
        self, name: str
    ) -> "StateGraph":  # where every new input starts
        self.entry = name  # remember the first node
        return self  # lets calls be chained

    def compile(
        self,
        checkpointer: Optional[MemorySaver] = None,
        interrupt_before: Sequence[str] = (),
        max_steps: Optional[int] = None,
    ) -> "CompiledGraph":  # check the wiring, then return the runnable graph
        if self.entry not in self.nodes:  # no entry, or an entry that does not exist
            raise ValueError(
                f"entry point {self.entry!r} is not a node"
            )  # the run could never start
        for (
            src,
            dst,
        ) in self.edges.items():  # every static edge must connect known names
            if src not in self.nodes or (
                dst not in self.nodes and dst != END
            ):  # both ends must be real
                raise ValueError(
                    f"edge {src!r} -> {dst!r} uses an unknown node"
                )  # refuse it
        for src in self.routers:  # every router must belong to a real node
            if src not in self.nodes:  # the router needs a node to belong to
                raise ValueError(
                    f"conditional edges start at unknown node {src!r}"
                )  # refuse it
        for name in self.nodes:  # a node with no way out would end the run by accident
            if (
                name not in self.edges and name not in self.routers
            ):  # a node without an exit would end the run by accident
                raise ValueError(f"node {name!r} has no outgoing edge")  # refuse it
        for name in interrupt_before:  # interrupts must name real nodes
            if name not in self.nodes:  # only real nodes can be interrupts
                raise ValueError(
                    f"interrupt_before names unknown node {name!r}"
                )  # refuse it
        limit = (
            settings.STATE_MACHINE_MAX_STEPS if max_steps is None else max_steps
        )  # the circuit breaker
        if limit < 1:  # a limit of zero would never run anything
            raise ValueError("max_steps must be at least 1")  # refuse it
        return CompiledGraph(
            self, checkpointer or MemorySaver(), tuple(interrupt_before), limit
        )  # hand back the runnable graph


class CompiledGraph:  # a graph plus a checkpointer: this is what runs
    def __init__(
        self,
        graph: StateGraph,
        saver: MemorySaver,
        interrupt_before: Sequence[str],
        max_steps: int,
    ) -> None:  # the graph, a saver, the nodes that need approval, and the step limit
        self.graph = graph  # the wiring
        self.saver = saver  # where checkpoints go
        self.interrupt_before = set(
            interrupt_before
        )  # nodes that need approval before they run
        self.max_steps = max_steps  # the most nodes one call may run

    # -- state helpers ------------------------------------------------------------------------------------------

    def _initial_state(
        self,
    ) -> Dict[str, Any]:  # a new thread starts from every field's default
        return {
            name: channel.default() for name, channel in self.graph.schema.items()
        }  # field -> a fresh default

    def _merge(
        self, state: Dict[str, Any], update: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:  # apply reducers
        if update is None:  # a node that returns nothing changes nothing
            return copy.deepcopy(state)  # nothing to merge: just a copy
        if not isinstance(update, dict):  # an update is always a dict of field -> value
            raise ValueError(
                f"an update must be a dict or None, got {type(update).__name__}"
            )  # refuse it
        merged = copy.deepcopy(state)  # never change the old state in place
        for key, value in update.items():  # one reducer call per field
            channel = self.graph.schema.get(key)  # the field's definition
            if channel is None:  # a typo would otherwise create a field nobody reads
                raise ValueError(f"unknown state field {key!r}")  # refuse it
            merged[key] = channel.reducer(
                merged[key], copy.deepcopy(value)
            )  # merge, never overwrite blindly
        return merged  # the new state

    def _route(
        self, node: str, state: Dict[str, Any]
    ) -> Optional[str]:  # which node follows `node`?
        target = (
            self.graph.edges[node]
            if node in self.graph.edges
            else self.graph.routers[node](state)
        )  # a fixed next node, or the router's choice
        if target == END:  # the run is finished
            return None  # no next node: the run is finished
        if (
            target not in self.graph.nodes
        ):  # a router that names a node that does not exist
            raise StateMachineError(
                f"after {node!r} the router returned unknown node {target!r}"
            )  # refuse it
        return target  # the next node

    # -- reading and editing saved state ---------------------------------------------------------------------

    def get_state(
        self, thread_id: str, checkpoint_id: Optional[int] = None
    ) -> Checkpoint:  # latest or a given one
        return self.saver.get(thread_id, checkpoint_id)  # read from the saver

    def get_state_history(
        self, thread_id: str
    ) -> List[Checkpoint]:  # the lineage of the latest, newest first
        return self.saver.history(thread_id)  # read from the saver

    def update_state(
        self,
        thread_id: str,
        update: Dict[str, Any],
        checkpoint_id: Optional[int] = None,
    ) -> int:  # edit saved state as a new checkpoint
        base = self.saver.get(
            thread_id, checkpoint_id
        )  # the checkpoint we edit (a fork when it is not the latest)
        state = self._merge(base.state, update)  # the edited state
        new = Checkpoint(
            thread_id,
            self.saver.next_id(thread_id),
            base.id,
            "update",
            state,
            base.next,
        )  # the edit becomes a new checkpoint
        self.saver.put(new)  # an edit is a new checkpoint; the old one stays
        return new.id  # the id of the new checkpoint

    # -- running -------------------------------------------------------------------------------------------------

    def _start(
        self, inputs: Any, thread_id: str, checkpoint_id: Optional[int]
    ) -> tuple:  # (checkpoint, approved)
        self.saver._check(thread_id)  # the id must be safe
        if isinstance(inputs, Command):  # continue a paused run
            base = self.saver.get(thread_id, checkpoint_id)  # the paused checkpoint
            goto = inputs.goto  # an optional jump
            if (
                goto is not None and goto != END and goto not in self.graph.nodes
            ):  # a jump must go somewhere real
                raise ValueError(f"goto names unknown node {goto!r}")  # refuse it
            if (
                inputs.update is None and goto is None
            ):  # nothing to edit: continue from the checkpoint itself
                return base, inputs.resume  # continue from the checkpoint as it is
            state = self._merge(base.state, inputs.update)  # apply the edits
            nxt = (
                base.next if goto is None else (None if goto == END else goto)
            )  # where to go
            cp = Checkpoint(
                thread_id, self.saver.next_id(thread_id), base.id, "update", state, nxt
            )  # save the edited state as a checkpoint
            self.saver.put(cp)  # the edit is itself a checkpoint
            return cp, inputs.resume  # continue from the edit
        if (
            inputs is None
        ):  # continue (or replay) from a saved checkpoint, with no new input
            return self.saver.get(
                thread_id, checkpoint_id
            ), False  # not approved: an interrupt will stop us again
        if not isinstance(inputs, dict):  # only a dict, a Command or None make sense
            raise ValueError("inputs must be a dict, a Command or None")  # refuse it
        parent: Optional[Checkpoint] = None  # the checkpoint this input builds on
        if (
            self.saver.exists(thread_id) or checkpoint_id is not None
        ):  # an existing thread
            parent = self.saver.get(
                thread_id, checkpoint_id
            )  # the checkpoint we build on
            if (
                checkpoint_id is None and parent.next is not None
            ):  # a half-finished run must be resumed, not mixed
                raise StateMachineError(  # refuse it and name the thread
                    f"thread {thread_id!r} is not finished (next={parent.next!r}): continue it with Command or None"
                )
        base_state = (
            parent.state if parent is not None else self._initial_state()
        )  # where the merge starts
        cp = Checkpoint(  # the first checkpoint of this run
            thread_id,
            self.saver.next_id(thread_id),
            parent.id if parent is not None else None,
            "input",
            self._merge(base_state, inputs),
            self.graph.entry,
        )
        self.saver.put(cp)  # the input is the first checkpoint of this run
        return cp, False  # not approved: an interrupt will stop us

    async def stream(
        self,
        inputs: Any,
        thread_id: str,
        checkpoint_id: Optional[int] = None,
        stop_after: Optional[int] = None,
    ) -> AsyncIterator[
        Event
    ]:  # run and yield one event per node; the last event says why we stopped
        if (
            stop_after is not None and stop_after < 1
        ):  # a run that may do nothing is not a run
            raise ValueError("stop_after must be at least 1")  # refuse it
        cp, approved = self._start(
            inputs, thread_id, checkpoint_id
        )  # where we continue from
        steps = 0  # nodes run during THIS call
        while True:  # one pass per node
            if cp.next is None:  # nothing left to do
                yield Event("done", None, None, cp.id)  # tell the caller
                return  # end the stream
            node = cp.next  # the node to run now
            if (
                node in self.interrupt_before and not approved
            ):  # a human must approve this node first
                yield Event("interrupt", node, None, cp.id)  # pause here
                return  # end the stream
            if (
                stop_after is not None and steps >= stop_after
            ):  # a debugging stop: pause on purpose
                yield Event("stopped", node, None, cp.id)  # stop on purpose
                return  # end the stream
            if steps >= self.max_steps:  # the circuit breaker: a loop that never ends
                yield Event("max_steps", node, None, cp.id)  # stop the runaway
                return  # end the stream
            approved = False  # an approval covers one node only
            try:  # a failing node must not lose the checkpoint before it
                update = await maybe_await(
                    self.graph.nodes[node](copy.deepcopy(cp.state))
                )  # the node sees a copy
                state = self._merge(
                    cp.state, update
                )  # apply its update with the reducers
                nxt = self._route(node, state)  # decide what runs next
            except StateMachineError:  # already has a clear message
                raise  # pass it on unchanged
            except Exception as exc:  # anything else: say which node it was
                raise NodeError(node, exc) from exc  # say which node failed
            cp = Checkpoint(
                thread_id, self.saver.next_id(thread_id), cp.id, node, state, nxt
            )  # the new state
            self.saver.put(
                cp
            )  # CHECKPOINT AFTER EVERY NODE: this one line gives resume, interrupt and time-travel
            steps += 1  # one more node done
            yield Event(
                "update", node, update or {}, cp.id
            )  # tell the caller what happened

    async def invoke(
        self,
        inputs: Any,
        thread_id: str,
        checkpoint_id: Optional[int] = None,
        stop_after: Optional[int] = None,
    ) -> RunResult:  # run to the next stopping point and return where we are
        events = [
            event
            async for event in self.stream(inputs, thread_id, checkpoint_id, stop_after)
        ]  # collect all
        last = events[-1]  # the event that stopped the run
        cp = self.saver.get(
            thread_id, last.checkpoint_id
        )  # the state at that exact checkpoint (right even after a fork)
        return RunResult(
            last.kind, cp.state, cp.next, cp.id, events
        )  # the final answer of the call


# 4. The Stage 10 agent loop, rebuilt as a graph

AGENT_SCHEMA: Dict[str, Channel] = {  # the state of an agent run
    "history": append_channel(),  # every message so far (the reducer matters: overwrite would lose messages)
    "steps": append_channel(),  # one record per tool call
    "pending": overwrite_channel(
        []
    ),  # the tool calls the model asked for and the tools node has not run yet
    "thought": overwrite_channel(""),  # the model's short reasoning for this turn
    "completed": overwrite_channel(0),  # turns that finished without ending the run
    "answer": overwrite_channel(None),  # the final answer (None until there is one)
    "stop_reason": overwrite_channel(
        None
    ),  # answer, finish, max_turns or token_budget (None while running)
    "turns": overwrite_channel(0),  # the turn count reported at the end
}


def build_agent_graph(
    registry: ToolRegistry,
    decide: Callable,
    confirm: Optional[Callable] = None,
    interrupt_before: Sequence[str] = (),
    checkpointer: Optional[MemorySaver] = None,
    max_turns: Optional[int] = None,
    max_tokens: Optional[int] = None,
    max_calls_per_turn: Optional[int] = None,
    require_finish: bool = False,
    parallel: bool = False,
) -> (
    CompiledGraph
):  # the same arguments as AgentLoop, plus a checkpointer and interrupts
    loop = AgentLoop(  # reuse the loop's settings and its tool-running rules, so the two cannot drift apart
        registry,
        decide,
        confirm,
        max_turns,
        max_tokens,
        max_calls_per_turn,
        require_finish,
        parallel,
    )

    async def agent_node(
        state: Dict[str, Any],
    ) -> Dict[str, Any]:  # the model thinks: answer, or ask for tools
        completed = state["completed"]  # turns finished so far
        if completed >= loop.max_turns:  # the turn budget is spent
            return {
                "stop_reason": "max_turns",
                "turns": completed,
            }  # stop: no turns left
        history = state["history"]  # the conversation so far
        if history_tokens(history) > loop.max_tokens:  # the token budget is spent
            return {
                "stop_reason": "token_budget",
                "turns": completed,
            }  # stop: no tokens left
        turn = completed + 1  # the turn we are about to run
        decision = await maybe_await(
            loop.decide(history, loop.registry.describe())
        )  # ask the model
        thought = decision.get("thought", "")  # its reasoning
        raw_calls = decision.get("tool_calls") or []  # the tools it wants (may be none)
        if not raw_calls:  # it answered in plain text
            text = decision.get("content", "")  # the answer
            message = {"role": "assistant", "content": text}  # record it
            if not loop.require_finish:  # plain text is allowed as a final answer
                return {
                    "history": [message],
                    "thought": thought,
                    "answer": text,
                    "stop_reason": "answer",
                    "turns": turn,
                    "pending": [],
                }  # a final plain answer
            reminder = {
                "role": "user",
                "content": "Reminder: deliver your final answer by calling the finish tool.",
            }  # ask for the finish tool instead
            return {
                "history": [message, reminder],
                "thought": thought,
                "completed": turn,
                "pending": [],
            }  # try again
        return {
            "history": [{"role": "assistant", "tool_calls": raw_calls}],
            "thought": thought,
            "pending": raw_calls,
        }  # remember the request for the tools node

    async def tools_node(
        state: Dict[str, Any],
    ) -> Dict[str, Any]:  # the side effects: run the requested tools
        turn = state["completed"] + 1  # the turn these calls belong to
        calls = [  # the same call ids the loop makes up when the model gives none
            ToolCall(
                raw.get("id", f"call_{turn}_{index}"),
                raw.get("name", ""),
                raw.get("arguments", {}),
            )
            for index, raw in enumerate(state["pending"])
        ]
        results = await loop._run_calls(
            calls
        )  # the loop's own rules: per-turn cap, finish handling, parallel mode
        messages: List[dict] = []  # the tool messages for the history
        steps: List[dict] = []  # the step records
        final: Optional[str] = None  # the answer, if the finish tool ran
        for call, result in zip(calls, results):  # pair each call with its result
            message = result.to_message()  # the history message
            messages.append(message)  # keep the message
            steps.append(  # keep the step record
                {
                    "turn": turn,
                    "thought": state["thought"],
                    "tool": call.name,
                    "arguments": call.arguments,
                    "ok": result.ok,
                    "observation": message["content"],
                    "ms": result.ms,
                }
            )
            if call.name == "finish" and result.ok:  # the model said it is done
                final = call.arguments["answer"]  # remember the answer
        if final is not None:  # finished: stop the run
            return {
                "history": messages,
                "steps": steps,
                "pending": [],
                "answer": final,
                "stop_reason": "finish",
                "turns": turn,
            }  # finished: the run ends
        return {
            "history": messages,
            "steps": steps,
            "pending": [],
            "completed": turn,
        }  # one more turn done

    def after_agent(state: Dict[str, Any]) -> str:  # where to go after the model spoke
        if state["stop_reason"]:  # the run is over
            return END  # the run is over
        return (
            "tools" if state["pending"] else "agent"
        )  # tools to run, or a reminder turn

    def after_tools(state: Dict[str, Any]) -> str:  # where to go after the tools ran
        return (
            END if state["stop_reason"] else "agent"
        )  # finished, or back to the model

    graph = StateGraph(AGENT_SCHEMA)  # the builder
    graph.add_node("agent", agent_node)  # node 1
    graph.add_node("tools", tools_node)  # node 2
    graph.set_entry_point("agent")  # every run starts with the model
    graph.add_conditional_edges("agent", after_agent)  # agent -> tools | agent | END
    graph.add_conditional_edges("tools", after_tools)  # tools -> agent | END
    return graph.compile(
        checkpointer, interrupt_before, 2 * loop.max_turns + 2
    )  # two nodes per turn, plus a margin


async def run_agent(
    graph: CompiledGraph,
    user_message: str,
    thread_id: str,
    stop_after: Optional[int] = None,
) -> RunResult:  # start a new agent run on a new thread
    if graph.saver.exists(
        thread_id
    ):  # one thread is one run: a second question would see the first run's answer and stop
        raise StateMachineError(
            f"thread {thread_id!r} already exists: use a new thread id, or continue it with graph.invoke"
        )  # refuse it
    return await graph.invoke(
        {"history": [{"role": "user", "content": user_message}]},
        thread_id,
        stop_after=stop_after,
    )  # the first input is the user message


def to_agent_result(
    state: Dict[str, Any],
) -> AgentResult:  # turn a finished graph state into the Stage 10 result type
    if not state["stop_reason"]:  # the run has not ended yet
        raise StateMachineError(
            "the run has not finished: there is no result yet"
        )  # refuse it
    steps = [
        AgentStep(**record) for record in state["steps"]
    ]  # dicts back into records
    return AgentResult(
        state["answer"],
        state["stop_reason"],
        state["turns"],
        state["history"],
        steps,
        history_tokens(state["history"]),
    )  # the Stage 10 result type


def denial(
    graph: CompiledGraph, thread_id: str, reason: str
) -> Command:  # a Command that says "no" to the pending tool calls
    state = graph.get_state(thread_id).state  # the paused state
    turn = state["completed"] + 1  # the turn the calls belong to
    messages: List[
        dict
    ] = []  # a tool message for every call (the history must stay well-formed)
    steps: List[dict] = []  # and a step record for every call
    for index, raw in enumerate(state["pending"]):  # one denial per pending call
        call = ToolCall(
            raw.get("id", f"call_{turn}_{index}"),
            raw.get("name", ""),
            raw.get("arguments", {}),
        )  # the call as the tools node would build it
        message = ToolResult(
            call.id, call.name, False, None, reason, 0.0
        ).to_message()  # an error result
        messages.append(message)  # keep the message
        steps.append(
            {
                "turn": turn,
                "thought": state["thought"],
                "tool": call.name,
                "arguments": call.arguments,
                "ok": False,
                "observation": message["content"],
                "ms": 0.0,
            }
        )  # keep the step record
    update = {
        "history": messages,
        "steps": steps,
        "pending": [],
        "completed": turn,
    }  # the turn counts as done
    return Command(
        update=update, goto="agent"
    )  # skip the tools node: the model reads the denial next


# 5. Offline demo


def demo_decide(
    history: List[dict], tools: List[dict]
) -> dict:  # a model that is a pure function of the history
    last = history[-1]  # the newest message
    if last["role"] == "user":  # nothing done yet: ask for the sum
        return {
            "thought": "I need the sum",
            "tool_calls": [
                {"id": "c1", "name": "add", "arguments": {"a": 17, "b": 25}}
            ],
        }  # ask for the sum
    return {
        "content": f"17 + 25 = {json.loads(last['content'])['sum']}"
    }  # the tool result is in the history


def show(event: Event) -> None:  # one printed line per event
    if event.kind == "update":  # a node ran
        print(
            f"   <<{event.node}>> checkpoint {event.checkpoint_id}: {sorted((event.update or {}).keys())}"
        )  # a node ran
    else:  # the run stopped
        print(
            f"   [{event.kind}] next={event.node} checkpoint {event.checkpoint_id}"
        )  # the run stopped


async def run_demo() -> str:  # run the whole story offline; return the final answer
    registry = build_default_registry(
        notes_path=Path(tempfile.mkdtemp()) / "notes.txt"
    )  # Stage 9's tools
    print(
        "1. STREAM: the agent as two nodes, a checkpoint after each"
    )  # section header
    graph = build_agent_graph(registry, demo_decide)  # no interrupts
    async for event in graph.stream(
        {"history": [{"role": "user", "content": "what is 17 + 25?"}]}, "demo-1"
    ):  # stream the first run
        show(event)  # print each event as it happens
    answer = graph.get_state("demo-1").state["answer"]  # the final answer
    print(f"   answer: {answer}")  # show it

    print(
        "2. INTERRUPT: pause before the tools node, inspect, then approve"
    )  # section header
    graph = build_agent_graph(
        registry, demo_decide, interrupt_before=["tools"]
    )  # approval gate
    result = await run_agent(
        graph, "what is 17 + 25?", "demo-2"
    )  # runs the agent node, then pauses
    print(
        f"   status={result.status}, pending={[c['name'] for c in result.state['pending']]}"
    )  # show the pause
    result = await graph.invoke(Command(resume=True), "demo-2")  # a human said yes
    print(
        f"   status={result.status}, answer={result.state['answer']}"
    )  # show the result

    print(
        "3. CRASH-RESUME: stop after 1 node, start a 'new process', continue from the file"
    )  # section header
    folder = Path(tempfile.mkdtemp())  # where the checkpoint file goes
    first = build_agent_graph(
        registry, demo_decide, checkpointer=JsonFileSaver(folder)
    )  # process 1
    result = await run_agent(
        first, "what is 17 + 25?", "demo-3", stop_after=1
    )  # dies after one node
    print(
        f"   process 1 stopped: status={result.status}, next={result.next}, file={sorted(p.name for p in folder.iterdir())}"
    )  # show what is on disk
    second = build_agent_graph(
        registry, demo_decide, checkpointer=JsonFileSaver(folder)
    )  # process 2: nothing in memory
    result = await second.invoke(None, "demo-3")  # continue from the last checkpoint
    print(f"   process 2 finished: answer={result.state['answer']}")  # show the result
    assert result.state["answer"] == answer  # the same answer as the uninterrupted run

    print(
        "4. TIME-TRAVEL: list the checkpoints, then fork from an earlier one"
    )  # section header
    for cp in second.get_state_history("demo-3"):  # newest first
        print(
            f"   checkpoint {cp.id} (from {cp.parent}) source={cp.source} next={cp.next}"
        )  # show one checkpoint
    fork_from = second.get_state_history("demo-3")[
        2
    ].id  # the checkpoint right after the first agent node
    forked = await second.invoke(
        None, "demo-3", checkpoint_id=fork_from
    )  # replay from there
    print(
        f"   forked from {fork_from}: new checkpoints up to {forked.checkpoint_id}, answer={forked.state['answer']}"
    )  # show the fork
    return answer  # the demo's answer


def main(
    argv: Optional[List[str]] = None,
) -> int:  # the command line; returns an exit code
    argparse.ArgumentParser(
        description="Stage 19: the agent loop as a state machine (offline demo)"
    ).parse_args(argv)  # the demo takes no options
    asyncio.run(run_demo())  # run the demo
    return 0  # success


if __name__ == "__main__":  # only when run as a script
    sys.exit(main())  # pass the exit code to the shell
