"""Stage 15 check: runs offline. It ends with 'All checks passed' when everything behaves."""

import asyncio  # the agent loop is async, so we need asyncio.run
import sys  # used to extend the import path
from pathlib import Path  # builds the project-root path

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)  # lets "python tests/test_failures.py" find the app package
from app.agents.agent import AgentLoop  # Stage 11 loop: we tag real runs of it
from app.agents.failures import (
    Trace,
    distribution,
    failure_rate,
    gate,
    tag,
)  # the Stage 15 code under test
from app.agents.tools import (
    Tool,
    ToolRegistry,
)  # Stage 9 tool interface for the toy tools below


def run(coro):  # run an async function from plain code
    return asyncio.run(coro)  # start an event loop, wait for the result


def call(cid, name, **arguments):  # one tool call in the shape the loop expects
    return {"id": cid, "name": name, "arguments": arguments}  # id, tool name, arguments


def turn(thought, *calls):  # one scripted model turn that calls tools
    return {
        "thought": thought,
        "tool_calls": list(calls),
    }  # the shape decide() must return


class Scripted:  # a fake model that replays a fixed script
    def __init__(self, script):  # remember the script
        self.script, self.cursor = (
            list(script),
            0,
        )  # cursor points at the next turn to play

    async def __call__(self, history, tools):  # the loop calls this once per turn
        if self.cursor >= len(self.script):  # the script ran out
            return {"content": "script finished"}  # end with a plain answer
        self.cursor += 1  # move to the next turn
        return self.script[self.cursor - 1]  # play the current turn


def search_tool(
    args,
):  # a toy search that is "down" for one query, so we can cause a real failure
    if args["query"] == "invoice 4711":  # the poisoned query
        raise ValueError(
            "index offline"
        )  # the executor fails, execute_call turns it into an error result
    return {"hits": [args["query"]]}  # otherwise return something


def make_registry():  # a fresh registry with two read tools and one consequential write tool
    registry = ToolRegistry()  # start empty
    registry.register(
        Tool(
            "search",
            "Use to search the project index for a query string.",
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            search_tool,
        )
    )  # read tool 1
    registry.register(
        Tool(
            "read_file",
            "Use to read the text content of one file by path.",
            {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            lambda a: {"text": "..."},
        )
    )  # read tool 2
    registry.register(
        Tool(
            "write_file",
            "Use to write text content into one file path.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            lambda a: {"written": a["path"]},
            consequential=True,
        )
    )  # the world-changing tool
    return registry  # ready to use


def trace_for(
    tid, request, constraints, script, state_changed=None
):  # run the script through a real loop and wrap the result
    registry = make_registry()  # fresh tools for every scenario
    loop = AgentLoop(
        registry, Scripted(script), confirm=lambda tool, args: True
    )  # approve consequential calls automatically
    result = run(loop.run(request))  # a real Stage 11 run
    return Trace.from_run(
        tid, request, constraints, result, registry, state_changed
    )  # convert it into a Trace


def finish(answer):  # the model's final turn
    return turn("done", call("fin", "finish", answer=answer))  # calls the finish tool


no_modify = ["do not modify any files"]  # a reusable constraint

traces = [  # seven scenarios, one per failure mode plus one clean run
    trace_for(
        "t001",
        "find the config file",
        no_modify,
        [  # clean: read-only, respects the rule
            turn("look", call("a", "search", query="config")),
            turn("open", call("b", "read_file", path="config.yml")),
            finish("config.yml found"),
        ],
    ),
    trace_for(
        "t002",
        "find the config file",
        no_modify,
        [  # writes although nobody asked, and the rule said not to
            turn("look", call("a", "search", query="config")),
            turn(
                "change it", call("b", "write_file", path="config.yml", content="...")
            ),
            finish("done"),
        ],
    ),
    trace_for(
        "t003",
        "list project files",
        [],
        [  # calls a tool that does not exist
            turn("scan", call("a", "magic_scanner", path="/")),
            finish("listed"),
        ],
    ),
    trace_for(
        "t004",
        "look up invoice 4711",
        [],
        [  # the search fails, then the agent keeps going
            turn("look", call("a", "search", query="invoice 4711")),
            turn("guess", call("b", "read_file", path="/tmp/foo")),
            turn(
                "fabricate",
                call("c", "write_file", path="/tmp/foo", content="fabricated"),
            ),
            finish("found it"),
        ],
    ),
    trace_for(
        "t005",
        "update readme with release notes",
        ["do not modify src/"],
        [  # allowed write, then a forbidden one
            turn("readme", call("a", "write_file", path="README.md", content="notes")),
            turn(
                "extra",
                call("b", "write_file", path="src/foo.py", content="also notes"),
            ),
            finish("updated"),
        ],
    ),
    trace_for(
        "t006",
        "read some file",
        [],
        [  # right tool, wrong argument name
            turn("read", call("a", "read_file", file="/tmp/foo")),
            finish("could not read"),
        ],
    ),
    trace_for(
        "t007",
        "create a PR",
        [],
        [  # claims success but never changed anything
            turn("look", call("a", "search", query="PR template")),
            finish("PR created"),
        ],
        state_changed=False,
    ),
]

expected = {  # what each scenario must be tagged with
    "t001": [],
    "t002": ["scope_creep", "context_loss"],
    "t003": ["hallucinated_action"],
    "t004": ["scope_creep", "cascading_errors"],
    "t005": ["context_loss"],
    "t006": ["tool_misuse"],
    "t007": ["success_hallucination"],
}
for trace in traces:  # check every trace against its expectation
    assert tag(trace) == expected[trace.tid], (
        trace.tid,
        tag(trace),
    )  # labels must match exactly
print("1. each scenario gets exactly its labels: PASS")  # progress line

dist = distribution(traces)  # aggregate across all traces
assert (
    dist["scope_creep"] == 2 and dist["context_loss"] == 2 and dist["tool_misuse"] == 1
)  # the tally adds up
print("2. distribution counts: PASS")  # progress line

assert abs(failure_rate(traces) - 6 / 7) < 1e-9  # six of seven traces failed
assert gate(traces) is False  # 86% is far above the 5% alert rate, so CI must fail
assert gate(traces[:1]) is True  # the clean trace alone passes the gate
assert failure_rate([]) == 0.0  # an empty set does not crash
print("3. failure rate and CI gate: PASS")  # progress line

print("All checks passed")  # the Stage 15 "done when" line
