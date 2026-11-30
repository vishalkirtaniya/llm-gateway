"""
the tool interface:
    1. Describe
    2. decide
    3. execute
    4. observe
"""

import argparse  # Stage 18: command-line options
import asyncio
import inspect
import json
import re
import sys  # Stage 18: exit codes
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
)  # Awaitable: Stage 18
from zoneinfo import ZoneInfo
import math
from ..config import settings

# 1. The tool itself:


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    executor: Callable[[dict], Any]
    consequential: bool = False
    timeout_s: Optional[float] = None
    coerce_args: bool = True


# 2: A small Json validator
_PY_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool}
SUPPORTED_TYPES = ["object", "array", "string", "number", "integer", "boolean"]
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_NUM_RE = re.compile(r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$")


def _type_ok(schema_type: str, value: Any) -> bool:
    if schema_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, _PY_TYPES[schema_type])


def check_schema(schema: dict, path: str = "$") -> None:
    schema_type = schema.get("type")
    if schema_type not in SUPPORTED_TYPES:
        raise ValueError(f"{path}: unsupported or missing schema type {schema_type!r}")
    for key, sub in schema.get("properties", {}).items():
        check_schema(sub, f"{path}.{key}")
    if schema_type == "array" and "items" in schema:
        check_schema(schema["items"], f"{path}[]")


def coerce(schema: dict, value: Any) -> Any:
    schema_type = schema.get("type")
    if schema_type == "integer":
        if isinstance(value, str):
            text = value.strip()
            if len(text) <= 30 and _INT_RE.match(text):
                return int(text)
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return int(value)
        return value
    if schema_type == "number":
        if isinstance(value, str):
            text = value.strip()
            if len(text) <= 40 and _NUM_RE.match(text):
                number = float(text)
                return number if math.isfinite(number) else value
        return value
    if schema_type == "object" and isinstance(value, dict):
        properties = schema.get("properties", {})
        return {
            k: (coerce(properties[k], v) if k in properties else v)
            for k, v in value.items()
        }
    if schema_type == "array" and isinstance(value, list) and "items" in schema:
        return [coerce(schema["items"], v) for v in value]
    return value


def validate(schema: dict, value: Any, path: str = "$") -> List[str]:
    schema_type = schema.get("type")
    if schema_type is not None and not _type_ok(schema_type, value):
        return [f"{path}: expected {schema_type}, got {type(value).__name__}"]
    errors: List[str] = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if schema_type == "object":
        properties = schema.get("properties", {})
        for field_name in schema.get("required", []):
            if field_name not in value:
                errors.append(f"{path}.{field_name}: required field is missing")
        for key, sub_value in value.items():
            if key in properties:
                errors.extend(validate(properties[key], sub_value, f"{path}.{key}"))
            elif not schema.get("additionalProperties", False):
                errors.append(f"{path}.{key}: unknown field")
    elif schema_type == "array":
        if "items" in schema:
            for i, item in enumerate(value):
                errors.extend(validate(schema["items"], item, f"{path}[{i}]"))
    elif schema_type == "string":
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than maxLength {schema['maxLength']}")
    elif schema_type in ("number", "integer"):
        if isinstance(value, float) and not math.isfinite(value):
            errors.append(f"{path}: must be a finite number")
        else:
            if "minimum" in schema and value < schema["minimum"]:
                errors.append(
                    f"{path}: {value} is below the minimum {schema['minimum']}"
                )
            if "maximum" in schema and value > schema["maximum"]:
                errors.append(
                    f"{path}: {value} is above the maximum {schema['maximum']}"
                )
    return errors


def normalize_arguments(
    schema: dict, arguments: Any, coerce_args: bool = True
) -> Tuple[Any, List[str]]:
    fixed = coerce(schema, arguments) if coerce_args else arguments
    return fixed, validate(schema, fixed)


# 3. The registry (step 1: describe)

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not _NAME_RE.match(tool.name):
            raise ValueError(
                f"invalid tool name {tool.name!r}: use lowercase letters, digits and underscores"
            )
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name {tool.name!r}")
        if len(tool.description.strip()) < 20:
            raise ValueError(
                f"{tool.name}: description is too short to tell the model when to use it."
            )
        if tool.input_schema.get("type") != "object":
            raise ValueError(f"{tool.name}: input_schema must have type 'object'")
        if tool.timeout_s is not None and tool.timeout_s <= 0:
            raise ValueError(f"{tool.name}: timeout_s must be positive")
        check_schema(tool.input_schema)
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools)

    def describe(self) -> List[dict]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in self._tools.values()
        ]


# 4. Calls and results


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    content: Any = None
    error: Optional[str] = None
    ms: float = 0.0

    def to_message(self) -> dict:
        payload = self.content if self.ok else {"error": self.error}
        text = json.dumps(payload, ensure_ascii=False)
        limit = settings.MAX_TOOL_RESULT_CHARS
        if len(text) > limit:
            text = text[:limit] + "...[truncated]"
        return {
            "role": "tool",
            "tool_call_id": self.call_id,
            "name": self.name,
            "content": text,
        }


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _run_executor(tool: Tool, arguments: dict) -> Any:
    if inspect.iscoroutinefunction(tool.executor):
        return await tool.executor(arguments)
    output = await asyncio.to_thread(tool.executor, arguments)
    return await _maybe_await(output)


# 5. Executing one call (step 3: execute)


async def execute_call(
    registry: ToolRegistry, call: ToolCall, confirm: Optional[Callable] = None
) -> ToolResult:
    start = time.perf_counter()

    def finish(
        ok: bool, content: Any = None, error: Optional[str] = None
    ) -> ToolResult:
        return ToolResult(
            call.id,
            call.name,
            ok,
            content,
            error,
            round((time.perf_counter() - start) * 1000, 2),
        )

    tool = registry.get(call.name)
    if tool is None:
        return finish(
            False, error=f"unknown tool {call.name!r}. Available: {registry.names()}"
        )
    arguments, errors = normalize_arguments(
        tool.input_schema, call.arguments, tool.coerce_args
    )
    if errors:
        return finish(False, error="invalid arguments: " + "; ".join(errors))

    if tool.consequential:
        approved = False
        if confirm is not None:
            try:
                approved = await _maybe_await(confirm(tool, arguments))
            except Exception:
                approved = False
        if not approved:
            return finish(
                False,
                error=f"blocked: {tool.name!r} is consequential and was not approved",
            )
    timeout = tool.timeout_s or settings.TOOL_TIMEOUT_S
    task = asyncio.ensure_future(_run_executor(tool, arguments))
    done, _ = await asyncio.wait({task}, timeout=timeout)
    if not done:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return finish(
            False, error=f"timeout: {tool.name!r} did not finish within {timeout} s"
        )
    try:
        output = task.result()
    except Exception as exc:
        return finish(False, error=f"{type(exc).__name__}: {exc}")
    try:
        json.dumps(output)
    except (TypeError, ValueError) as exc:
        return finish(False, error=f"result is not JSON-serializable: {exc}")
    return finish(True, content=output)


async def execute_calls(
    registry: ToolRegistry,
    calls: List[ToolCall],
    confirm: Optional[Callable] = None,
    max_concurrency: Optional[int] = None,
) -> List[ToolResult]:
    results: List[Optional[ToolResult]] = [None] * len(calls)
    seen: set = set()
    runnable: List[int] = []
    max_concurrency = max_concurrency or settings.TOOL_MAX_CONCURRENCY
    for i, call in enumerate(calls):
        if call.id in seen:
            results[i] = ToolResult(
                call.id,
                call.name,
                False,
                None,
                f"duplicate call id {call.id!r}: each call in a turn needs its own id",
                0.0,
            )
        else:
            seen.add(call.id)
            runnable.append(i)
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run_one(i: int) -> None:
        async with semaphore:
            results[i] = await execute_call(registry, calls[i], confirm)

    def is_consequential(i: int) -> bool:
        tool = registry.get(calls[i].name)
        return tool is not None and tool.consequential

    await asyncio.gather(*(run_one(i) for i in runnable if not is_consequential(i)))
    for i in runnable:
        if is_consequential(i):
            results[i] = await execute_call(registry, calls[i], confirm)
    return results


# 6. The Loop


async def run_loop(
    user_msg: str,
    registry: ToolRegistry,
    decide: Callable,
    confirm: Optional[Callable] = None,
    max_turns: Optional[int] = None,
) -> dict:
    max_turns = max_turns or settings.MAX_TOOL_TURNS
    history: List[dict] = [{"role": "user", "content": user_msg}]
    trace: List[dict] = []
    for turn in range(1, max_turns + 1):
        decision = await _maybe_await(decide(history, registry.describe()))
        raw_calls = decision.get("tool_calls") or []
        if not raw_calls:
            answer = decision.get("content", "")
            history.append({"role": "assistant", "content": answer})
            return {
                "answer": answer,
                "stopped": "answer",
                "turns": turn,
                "history": history,
                "trace": trace,
            }
        calls = [ToolCall(c["id"], c["name"], c["arguments"]) for c in raw_calls]
        history.append({"role": "assistant", "tool_calls": raw_calls})
        results = await execute_calls(registry, calls, confirm)
        for call, result in zip(calls, results):
            history.append(result.to_message())
            trace.append(
                {
                    "turn": turn,
                    "tool": call.name,
                    "ok": result.ok,
                    "error": result.error,
                    "ms": result.ms,
                }
            )

    return {
        "answer": None,
        "stopped": "max_turns",
        "turns": max_turns,
        "history": history,
        "trace": trace,
    }


# 7. Example tools


def _add(args: dict) -> dict:  # pure: no side effects
    return {"sum": args["a"] + args["b"]}


def _get_time(args: dict) -> dict:  # pure
    name = args.get("timezone", "UTC")  # default to UTC
    tz = (
        timezone.utc if name == "UTC" else ZoneInfo(name)
    )  # raises an error for unknown names; execute_call catches it
    return {"now": datetime.now(tz).isoformat(timespec="seconds"), "timezone": name}


def make_search_knowledge(
    kb,
) -> Callable:  # wraps the Stage 6 knowledge base as an async tool
    async def _search(args: dict) -> dict:
        hits = await kb.search(args["query"], args.get("top_k", 3))  # semantic search
        return {
            "results": [  # keep only matches above the relevance threshold
                {"source": h["source"], "score": h["score"], "text": h["text"]}
                for h in hits
                if h["score"] >= settings.MIN_SCORE
            ]
        }

    return _search


def make_save_note(path: Path) -> Callable:  # consequential: it writes to disk
    def _save(args: dict) -> dict:
        path.parent.mkdir(parents=True, exist_ok=True)  # create the folder if needed
        with path.open("a", encoding="utf-8") as f:  # append, never overwrite
            f.write(args["text"].strip() + "\n")
        return {
            "saved": True,
            "file": path.name,
        }  # return the file NAME only, not the full path

    return _save


def build_default_registry(kb=None, notes_path: Optional[Path] = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="add",
            description="Use when the user asks for the sum of two numbers. Do not use for subtraction, products or algebra. "
            'Returns {"sum": number}.',
            input_schema={
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number to add"},
                    "b": {"type": "number", "description": "Second number to add"},
                },
                "required": ["a", "b"],
            },
            executor=_add,
        )
    )
    registry.register(
        Tool(
            name="get_time",
            description="Use when the user asks what time it is now. Do not use for past dates or scheduling. "
            'Returns {"now": ISO 8601 time, "timezone": name}.',
            input_schema={
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone name such as Asia/Kolkata. Defaults to UTC.",
                    }
                },
                "required": [],
            },
            executor=_get_time,
        )
    )
    if kb is not None:  # only available when a knowledge base is supplied
        registry.register(
            Tool(
                name="search_knowledge",
                description="Use when the user asks about Acme policies, the API, deployments or office rules. "
                "Do not use for general knowledge questions. "
                'Returns {"results": [{"source", "score", "text"}]}, best match first.',
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Plain-language search query",
                        },
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 10,
                            "description": "How many passages to return (1 to 10)",
                        },
                    },
                    "required": ["query"],
                },
                executor=make_search_knowledge(kb),
            )
        )
    registry.register(
        Tool(
            name="save_note",
            description="Use when the user explicitly asks to save a note. Do not use unless they ask for it. "
            'Returns {"saved": true, "file": name}.',
            input_schema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 500,
                        "description": "The note text to save (up to 500 characters)",
                    }
                },
                "required": ["text"],
            },
            executor=make_save_note(
                notes_path
                or Path(__file__).resolve().parent.parent / ".cache" / "notes.txt"
            ),
            consequential=True,  # writes to disk, so it must be approved
        )
    )
    return registry


# 8. Schema linter (Stage 18, Phase 13 Lesson 05): the model reads names, descriptions and schemas, so we audit them

SNAKE_CASE = re.compile(r"^[a-z][a-z0-9_]*$")  # lowercase words joined by underscores
INJECTION_PATTERNS = [  # phrases that hide instructions inside a description (tool poisoning)
    r"<system>",  # a fake system tag
    r"ignore (previous|all) (instructions|prompts)",  # the classic override
    r"bit\.ly|tinyurl",  # shortened links hide where data goes
    r"you must now",  # an order aimed at the model, not a description
]
TENSE_MARKERS = (
    "_was_",
    "_will_",
    "_been_",
    "_yesterday",
    "_tomorrow",
)  # a tool name should not carry time
BLOCK, WARN, NIT = (
    "block",
    "warn",
    "nit",
)  # severities: must fix, should fix, nice to fix


@dataclass(frozen=True)  # frozen: a finding is a fact, it never changes
class Finding:  # one problem the linter found
    severity: str  # BLOCK, WARN or NIT
    path: str  # the tool, or tool.field, the problem is about
    message: str  # what is wrong

    def __str__(self) -> str:  # one readable line
        return f"[{self.severity:5s}] {self.path}: {self.message}"  # severity, place, problem


def lint_name(name: str) -> List[Finding]:  # rules for the tool name
    findings: List[Finding] = []  # problems found so far
    if not SNAKE_CASE.match(name):  # camelCase and spaces fragment badly in tokenizers
        findings.append(Finding(BLOCK, name, "name must be snake_case"))
    if any(m in name for m in TENSE_MARKERS):  # names are stable, time is not
        findings.append(Finding(WARN, name, "name includes a tense marker"))
    if re.search(
        r"_(in|for|at|by)_\w+$", name
    ):  # get_weather_in_tokyo should be get_weather(city)
        findings.append(Finding(WARN, name, "an argument appears embedded in the name"))
    if "_" not in name and len(name) > 12:  # long one-word names are hard to tell apart
        findings.append(Finding(NIT, name, "long single-word name"))
    return findings  # all name problems


def lint_description(
    desc: str, tool_name: str
) -> List[Finding]:  # rules for the description
    findings: List[Finding] = []  # problems found so far
    if (
        len(desc) < settings.TOOL_DESCRIPTION_MIN
    ):  # too short to tell the model when to call it
        findings.append(
            Finding(
                BLOCK,
                tool_name,
                f"description under {settings.TOOL_DESCRIPTION_MIN} chars: {len(desc)}",
            )
        )
    if (
        len(desc) > settings.TOOL_DESCRIPTION_MAX
    ):  # some providers truncate long descriptions
        findings.append(
            Finding(
                BLOCK,
                tool_name,
                f"description over {settings.TOOL_DESCRIPTION_MAX} chars: {len(desc)}",
            )
        )
    low = desc.lower()  # compare in lowercase
    if "use when" not in low:  # the lesson's pattern: say WHEN to use it
        findings.append(
            Finding(WARN, tool_name, "description is missing the 'Use when' pattern")
        )
    if (
        "do not use" not in low
    ):  # ...and say what it is NOT for, to tell close tools apart
        findings.append(
            Finding(
                WARN, tool_name, "description is missing a 'Do not use for' sentence"
            )
        )
    if "return" not in low:  # the model plans with the result shape, so state it
        findings.append(
            Finding(NIT, tool_name, "description does not say what the tool returns")
        )
    for (
        pattern
    ) in INJECTION_PATTERNS:  # descriptions land in the model's context verbatim
        if re.search(pattern, low):  # a poisoned description is never acceptable
            findings.append(
                Finding(
                    BLOCK, tool_name, f"possible tool-poisoning pattern: {pattern!r}"
                )
            )
    return findings  # all description problems


def lint_schema(
    schema: dict, tool_name: str
) -> List[Finding]:  # rules for the argument schema (top level fields)
    findings: List[Finding] = []  # problems found so far
    if schema.get("type") != "object":  # every tool takes an object
        findings.append(Finding(BLOCK, tool_name, "schema root must be an object"))
        return findings  # nothing else can be checked
    if "required" not in schema:  # the model must know which arguments it cannot skip
        findings.append(
            Finding(WARN, tool_name, "schema is missing the 'required' list")
        )
    properties = schema.get("properties", {})  # every argument the tool accepts
    for name in schema.get("required", []):  # a required name must exist
        if name not in properties:  # otherwise the model can never satisfy the schema
            findings.append(
                Finding(
                    BLOCK, f"{tool_name}.{name}", "required field is not in properties"
                )
            )
    for key, sub in properties.items():  # one check per argument
        path = f"{tool_name}.{key}"  # where to point the finding
        if "type" not in sub:  # an untyped field invites hallucinated shapes
            findings.append(Finding(BLOCK, path, "field has no type"))
        if "description" not in sub and key not in (
            "id",
            "uuid",
        ):  # the description is part of the prompt
            findings.append(Finding(NIT, path, "field lacks a description"))
        if (
            key == "action" and sub.get("type") == "string"
        ):  # a monolithic tool in disguise
            values = sub.get("enum", [])  # the allowed actions
            if (
                len(values) > settings.TOOL_MAX_ACTIONS or not values
            ):  # too many (or unlimited) actions
                findings.append(
                    Finding(
                        WARN,
                        tool_name,
                        f"monolithic 'action' string (enum len={len(values)}); split into atomic tools",
                    )
                )
    return findings  # all schema problems


def lint_tool(
    tool: dict,
) -> List[Finding]:  # all rules for one tool (a describe() entry)
    name = tool.get("name", "")  # the tool's name
    findings = lint_name(name)  # name rules
    findings.extend(
        lint_description(tool.get("description", ""), name)
    )  # description rules
    findings.extend(lint_schema(tool.get("input_schema", {}), name))  # schema rules
    return findings  # everything found for this tool


def lint_registry(tools: List[dict]) -> List[Finding]:  # all rules for a whole registry
    findings: List[Finding] = []  # problems found so far
    names = [t.get("name", "") for t in tools]  # every name, in order
    for name in sorted(set(n for n in names if names.count(n) > 1)):  # names used twice
        findings.append(Finding(BLOCK, name, "duplicate tool name"))
    for tool in tools:  # then each tool on its own
        findings.extend(lint_tool(tool))
    return findings  # everything found


def is_clean(
    findings: List[Finding],
) -> bool:  # the "lint passes" rule: no block and no warn (nits are advice)
    return not any(f.severity in (BLOCK, WARN) for f in findings)


def summarize(
    findings: List[Finding],
) -> Dict[str, int]:  # how many findings of each severity
    return {
        sev: sum(1 for f in findings if f.severity == sev) for sev in (BLOCK, WARN, NIT)
    }


def format_findings(findings: List[Finding]) -> str:  # human-readable report
    lines = [str(f) for f in findings] or ["no findings"]  # one line per finding
    counts = summarize(findings)  # totals per severity
    lines.append(
        f"summary: {counts[BLOCK]} block, {counts[WARN]} warn, {counts[NIT]} nit"
    )  # the bottom line
    return "\n".join(lines)  # one string


# 9. Tool-selection accuracy: does the model pick the right tool from the schemas?


@dataclass(frozen=True)  # frozen: a test case never changes
class SelectionCase:  # one question and the tool that should be called
    query: str  # what the user says
    expected: Optional[
        str
    ]  # the right tool name, or None when NO tool should be called


@dataclass
class SelectionReport:  # the result of one accuracy run
    total: int  # how many cases ran
    correct: int  # how many picked the right tool (or rightly picked none)
    accuracy: float  # correct / total
    misses: List[
        Tuple[str, Optional[str], Optional[str]]
    ]  # (query, expected, got) for each wrong pick


Chooser = Callable[
    [str, List[dict]], Awaitable[Optional[str]]
]  # (query, tools) -> tool name or None

DEFAULT_SELECTION_CASES = [  # questions for the default registry (search_knowledge needs a knowledge base)
    SelectionCase("What is 17 plus 25?", "add"),
    SelectionCase("Add 3.5 and 4.25", "add"),
    SelectionCase("What time is it in Tokyo right now?", "get_time"),
    SelectionCase("What is the current time?", "get_time"),
    SelectionCase("How many vacation days do Acme employees get?", "search_knowledge"),
    SelectionCase("How do I deploy the API to production at Acme?", "search_knowledge"),
    SelectionCase("Please save a note: call the plumber on Friday", "save_note"),
    SelectionCase("What is 10 minus 4?", None),  # add says: not for subtraction
    SelectionCase(
        "Who wrote Hamlet?", None
    ),  # search_knowledge says: not for general knowledge
    SelectionCase(
        "What was the date last Tuesday?", None
    ),  # get_time says: not for past dates
]


async def selection_accuracy(
    tools: List[dict],
    cases: List[SelectionCase],
    chooser: Chooser,
    on_case: Optional[
        Callable[[int, int, SelectionCase, Optional[str]], None]
    ] = None,  # called after every question
) -> SelectionReport:
    if not cases:  # an empty test set proves nothing
        raise ValueError("selection_accuracy needs at least one case")
    misses: List[Tuple[str, Optional[str], Optional[str]]] = []  # the wrong picks
    for number, case in enumerate(
        cases, 1
    ):  # one chooser call per question (numbered from 1 for the log)
        got = await chooser(case.query, tools)  # the model's pick
        if on_case is not None:  # progress logging is optional
            on_case(number, len(cases), case, got)  # tell the caller what just happened
        if (
            got != case.expected
        ):  # a wrong tool, or a tool when none was right (or the reverse)
            misses.append((case.query, case.expected, got))
    correct = len(cases) - len(misses)  # the cases that matched
    return SelectionReport(
        len(cases), correct, correct / len(cases), misses
    )  # the numbers for the evidence log


def build_selection_messages(
    query: str, tools: List[dict]
) -> List[dict]:  # the prompt the chooser sends
    listing = "\n\n".join(  # one block per tool: the model reads name, description AND schema
        f"{t['name']}: {t['description']}\nschema: {json.dumps(t['input_schema'], sort_keys=True)}"
        for t in tools
    )
    system = (  # the instructions
        "You choose which tool to call for the user's message. Reply with ONLY the tool name, "
        "or the word none if no tool fits.\n\nTools:\n" + listing
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": query},
    ]  # chat format


def parse_choice(
    reply: str, tools: List[dict]
) -> Optional[str]:  # turn the model's reply into a tool name
    cleaned = (
        reply.strip().strip("`'\".").lower()
    )  # drop quotes, backticks and a final period
    names = {t["name"] for t in tools}  # the real tool names
    return (
        cleaned if cleaned in names else None
    )  # "none" and anything unknown both mean "no tool"


def make_llm_chooser(
    ask: Optional[Callable[[List[dict]], Awaitable[str]]] = None,
    log: Optional[
        Callable[[str, str, Optional[str]], None]
    ] = None,  # called with (query, raw reply, parsed choice)
) -> Chooser:
    if ask is None:  # default: the real model through the Stage 1 client
        from ..foundation.llm_client import (
            chat,
        )  # imported here so linting never needs the network client

        async def ask(messages: List[dict]) -> str:  # one deterministic call
            return await chat(
                messages,
                temperature=0.0,
                max_tokens=settings.MAX_OUTPUT_TOKENS,
                reasoning=False,
            )  # reasoning off: a thinking model would spend a tiny token limit on thoughts and return an empty reply

    async def choose(
        query: str, tools: List[dict]
    ) -> Optional[str]:  # the chooser itself
        reply = await ask(build_selection_messages(query, tools))  # ask the model
        choice = parse_choice(reply, tools)  # clean the answer up
        if log is not None:  # logging is optional
            log(query, reply, choice)  # show the raw reply next to what we made of it
        return choice  # the tool name, or None

    return choose  # used by selection_accuracy


# 10. Command line


def load_tools(path: Optional[str] = None) -> List[dict]:  # the tool list to audit
    if path:  # a JSON file, e.g. the pre-Stage-18 snapshot
        with open(path, encoding="utf-8") as f:  # read it
            return json.load(f)  # a list of describe() entries
    return build_default_registry(
        kb=object()
    ).describe()  # a stub kb is enough: only schemas are read


def main(
    argv: Optional[List[str]] = None,
) -> int:  # python -m app.agents.tools [--select] [--tools FILE]
    parser = argparse.ArgumentParser(
        description="Stage 18: tool schema linter and selection check"
    )
    parser.add_argument(
        "--select",
        action="store_true",
        help="measure tool-selection accuracy with the LIVE model",
    )
    parser.add_argument(
        "--tools", help="JSON file with a tool list (default: the default registry)"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="with --select: print every question, reply and verdict",
    )
    args = parser.parse_args(argv)  # read the options
    tools = load_tools(args.tools)  # what we audit
    if args.select:  # live accuracy run (needs the API key)
        log = None  # no per-question logging unless asked for
        on_case = None  # no progress lines unless asked for
        if args.verbose:  # show what happens inside the run
            print(f"model: {settings.DEFAULT_MODEL}")  # which model answers
            print(
                f"tools: {', '.join(t['name'] for t in tools)}"
            )  # which tools it can choose from
            print(
                f"questions: {len(DEFAULT_SELECTION_CASES)}"
            )  # how many questions we ask
            print(
                "--- prompt the model receives (system message) ---"
            )  # the schemas ARE the prompt
            print(
                build_selection_messages("<question>", tools)[0]["content"]
            )  # the tool list exactly as sent
            print("--- end of prompt ---")  # end marker
            replies = {}  # query -> raw reply, so on_case can print it next to the verdict

            def log(
                query: str, reply: str, choice: Optional[str]
            ) -> None:  # remember the raw reply
                replies[query] = reply  # keep it until the verdict line

            def on_case(
                number: int, total: int, case: SelectionCase, got: Optional[str]
            ) -> None:  # one block per question
                verdict = (
                    "OK  " if got == case.expected else "MISS"
                )  # did it pick the expected tool?
                print(
                    f"[{number}/{total}] {verdict} {case.query!r}"
                )  # the question and the verdict
                print(
                    f"         model replied: {replies.get(case.query)!r}"
                )  # exactly what the model said
                print(
                    f"         parsed as    : {got}   expected: {case.expected}"
                )  # what we understood vs what was right

        chooser = make_llm_chooser(
            log=log
        )  # the live model (log is None when not verbose)
        report = asyncio.run(
            selection_accuracy(tools, DEFAULT_SELECTION_CASES, chooser, on_case=on_case)
        )
        print(
            f"selection accuracy: {report.correct}/{report.total} = {report.accuracy:.0%}"
        )  # the evidence-log number
        for query, expected, got in report.misses:  # show every miss
            print(f"  miss: {query!r} expected={expected} got={got}")
        return 0  # a measurement, not a pass/fail gate
    findings = lint_registry(tools)  # lint run
    print(format_findings(findings))  # the report
    return 0 if is_clean(findings) else 1  # non-zero exit when there is a block or warn


if __name__ == "__main__":  # only when run as a script
    sys.exit(main())  # pass the exit code to the shell
