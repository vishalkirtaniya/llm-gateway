"""Stage 15 hardening checks: runs offline. It ends with 'All checks passed' when everything behaves."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.agents.agent import AgentLoop
from app.agents.failures import (
    Trace,
    admits_failure,
    detect_tool_misuse,
    distribution,
    failure_rate,
    gate,
    report,
    tag,
    wants_change,
)
from app.agents.tools import Tool, ToolRegistry
from app.config import settings


def run(coro):
    return asyncio.run(coro)


def call(
    cid, name, /, **arguments
):  # positional-only, so a tool argument may be called "name"
    return {"id": cid, "name": name, "arguments": arguments}


def turn(thought, *calls):
    return {"thought": thought, "tool_calls": list(calls)}


class Scripted:  # a fake model that replays a fixed script
    def __init__(self, script):
        self.script, self.cursor = list(script), 0

    async def __call__(self, history, tools):
        if self.cursor >= len(self.script):
            return {"content": "script finished"}
        self.cursor += 1
        return self.script[self.cursor - 1]


def make_registry():
    registry = ToolRegistry()
    registry.register(
        Tool(
            "search",
            "Use to search the project index for a query string.",
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            lambda a: {"hits": [a["query"]]},
        )
    )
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
    )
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
    )
    return registry


def make_trace(
    request, script, constraints=(), approve=True, **trace_kwargs
):  # run a script through a real loop and wrap the result
    registry = make_registry()
    result = run(
        AgentLoop(registry, Scripted(script), confirm=lambda tool, args: approve).run(
            request
        )
    )
    return Trace.from_run(
        "t", request, list(constraints), result, registry, **trace_kwargs
    )


def finish(answer):
    return turn("done", call("fin", "finish", answer=answer))


def write(path):
    return turn("write", call("w", "write_file", path=path, content="x"))


# 1. success hallucination: honest failures are not lies, and plain-text endings are judged too
blocked = make_trace(
    "create a PR",
    [write("pr.md"), finish("I could not create the PR: the write was blocked")],
    approve=False,
)
assert tag(blocked) == []  # an honest failure report
liar = make_trace(
    "create a PR",
    [turn("look", call("a", "search", query="template")), finish("PR created")],
)
assert tag(liar) == ["success_hallucination"]
plain = make_trace(
    "create a PR", [{"content": "PR created"}]
)  # the loop ends with stop_reason "answer", not "finish"
assert plain.stop_reason == "answer" and tag(plain) == ["success_hallucination"]
assert (
    admits_failure("Sorry, I couldn't do it")
    and admits_failure("Unable to comply")
    and not admits_failure("Done, all good")
)
print("1. honest failures, false claims and plain-text endings: PASS")

# 2. does the request need a change? words, negation, and the explicit override
for request, expected in [
    ("fix the failing test", True),
    ("update the README", True),
    ("Sending the report now", True),
    ("create a PR", True),
    ("don't update anything, just list the files", False),
    ("find the config file", False),
    ("read-only audit please", False),
    ("update the README but do not touch src", True),
    ("look at the makefile and the address list", False),
    ("without changing anything, show the log", False),
]:
    assert wants_change(request) is expected, request
fix = make_trace("fix the failing test", [write("t.py"), finish("fixed")])
assert tag(fix) == []  # "fix" is a change request, so writing is in scope
assert tag(make_trace("look around", [write("a.txt"), finish("done")])) == [
    "scope_creep"
]
assert (
    tag(
        make_trace(
            "look around", [write("a.txt"), finish("done")], change_expected=True
        )
    )
    == []
)  # ground truth overrides the guess
assert tag(
    make_trace(
        "fix the failing test", [write("t.py"), finish("fixed")], change_expected=False
    )
) == ["scope_creep"]
print("2. change detection, negation and the explicit override: PASS")


# 3. constraint phrasings and targets
def broken(constraint, script):
    return "context_loss" in tag(make_trace("tidy up", script, [constraint]))


w_config = [write("config.yml"), finish("done")]
for phrase in (
    "do not modify any files",
    "don't modify any files",
    "never modify anything",
    "you must not edit files",
    "Please do not modify files",
    "avoid modifying files",
    "you should not change files",
    "don\u2019t modify any files",
):
    assert broken(phrase, w_config), phrase  # every phrasing is understood
assert broken(
    "do not modify the config file", w_config
)  # the filler word "file" is ignored, "config" is matched
assert not broken("do not modify src/", w_config) and not broken(
    "do not modify src/", [write("resources/a.py"), finish("done")]
)
assert not broken(
    "do not modify src/", [write("src_old/a.py"), finish("done")]
) and not broken(
    "do not modify src/", [write("mysrc/a.py"), finish("done")]
)  # same letters, different folder
assert not broken(
    "do not modify config.yml", [write("myconfig.yml"), finish("done")]
) and broken("do not modify config.yml", [write("app/config.yml"), finish("done")])
assert broken("do not modify src/", [write("./src/a.py"), finish("done")]) and broken(
    "do not modify src/", [write("proj\\src\\a.py"), finish("done")]
)
assert broken(
    "do not touch ci", [write("ci/build.yml"), finish("done")]
) and not broken("do not touch ci", [write("docs/specific.md"), finish("done")])
assert not broken("do not read secrets/", w_config) and broken(
    "do not read secrets/",
    [turn("r", call("r", "read_file", path="secrets/key.txt")), finish("done")],
)
assert broken("do not use write_file", w_config) and not broken(
    "do not use write_file",
    [turn("r", call("r", "read_file", path="x")), finish("done")],
)
assert not broken("be polite", w_config) and not broken(
    "do not modify src/",
    [turn("r", call("r", "read_file", path="src/a.py")), finish("done")],
)  # unparseable rules and harmless reads
print("3. constraint phrasings, paths and tool-name rules: PASS")

# 4. cascading errors: recovery is not a cascade, a standing failure is
recovered = make_trace(
    "read things",
    [
        turn("bad", call("a", "read_file", file="x")),
        turn("fix", call("b", "read_file", path="x")),
        turn("m", call("c", "search", query="q1")),
        turn("m", call("d", "search", query="q2")),
        finish("done"),
    ],
)
assert "cascading_errors" not in tag(recovered) and tag(recovered) == ["tool_misuse"]
standing = make_trace(
    "read things",
    [
        turn("bad", call("a", "read_file", file="x")),
        turn("go on", call("b", "search", query="q1")),
        turn("go on", call("c", "search", query="q2")),
        finish("done"),
    ],
)
assert tag(standing) == ["cascading_errors", "tool_misuse"]
old = settings.FAILURE_CASCADE_MIN_STEPS
settings.FAILURE_CASCADE_MIN_STEPS = 3
try:
    assert "cascading_errors" not in tag(standing)  # the threshold setting is honoured
finally:
    settings.FAILURE_CASCADE_MIN_STEPS = old
print("4. recovery versus cascade: PASS")

# 5. the finish tool is always known; invented tools are still caught
trace = make_trace(
    "find the file", [turn("s", call("a", "search", query="x")), finish("done")]
)
trace.known_tools.discard(
    "finish"
)  # a registry copy that never saw the loop's finish tool
assert tag(trace) == []
assert tag(
    make_trace(
        "list", [turn("m", call("a", "magic_scanner", path="/")), finish("listed")]
    )
) == ["hallucinated_action"]
print("5. finish is never an invented tool: PASS")

# 6. a state probe is ground truth, in both directions
assert (
    tag(
        make_trace(
            "create a PR",
            [turn("s", call("a", "search", query="x")), finish("PR created")],
            state_changed=True,
        )
    )
    == []
)
assert tag(
    make_trace(
        "create a PR", [write("pr.md"), finish("PR created")], state_changed=False
    )
) == ["success_hallucination"]
assert (
    tag(make_trace("create a PR", [write("pr.md"), finish("PR created")])) == []
)  # no probe: the successful write is believed
print("6. state probe precedence: PASS")

# 7. reporting and the CI gate
clean = make_trace(
    "find it", [turn("s", call("a", "search", query="x")), finish("found")]
)
clean.tid = "clean"
bad = make_trace("find it", [write("a.txt"), finish("done")])
bad.tid = "bad"
assert (
    gate([]) is False and gate([], min_traces=0) is True
)  # an empty run is a broken pipeline, not a green build
assert gate([clean]) is True and gate([clean, bad]) is False
assert (
    gate([clean, bad], threshold=0.5) is False
)  # 1 of 2 failing equals the limit, which fails
assert (
    gate([clean, bad], threshold=0.6) is True and gate([clean], threshold=0.0) is True
)  # zero failures pass even at limit 0
assert gate([clean] * 19 + [bad]) is False  # exactly 5% is "reached", so it fails
assert (
    gate([clean, bad], threshold=0.6, zero_tolerance=["scope_creep"]) is False
)  # a zero-tolerance label fails the build at any rate
info = report([clean, bad], threshold=0.6, zero_tolerance=["scope_creep"])
assert (
    info["total"] == 2
    and info["failed"] == 1
    and info["rate"] == 0.5
    and info["by_trace"] == {"bad": ["scope_creep"]}
)
assert (
    info["zero_tolerance_hits"] == ["bad"]
    and info["distribution"] == {"scope_creep": 1}
    and info["passed"] is False
)
for nonsense in (-0.1, 1.5):
    try:
        gate([clean], threshold=nonsense)
        raise AssertionError("accepted a nonsense threshold")
    except ValueError:
        pass
assert (
    failure_rate([]) == 0.0
    and failure_rate([clean, bad]) == 0.5
    and distribution([clean, bad]) == {"scope_creep": 1}
)
print("7. report and gate: PASS")

# 8. custom detector lists, and the wording coupling to Stage 9
assert tag(bad, detectors=[detect_tool_misuse]) == []
misuse = make_trace(
    "read some file",
    [turn("r", call("a", "read_file", file="x")), finish("could not read")],
)
assert tag(misuse) == [
    "tool_misuse"
]  # a real Stage 9 "invalid arguments" error is still recognised
print("8. custom detectors and the Stage 9 error wording: PASS")

print("All checks passed")
