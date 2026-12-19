"""Stage 27 - Agent observability, vendor-neutral.

Langfuse, Phoenix and Opik all ingest the same thing: a TREE of timed spans
(agent run -> llm call / tool call) carrying OpenTelemetry `gen_ai.*` attributes.
So this file builds the tree once and keeps the vendor behind one `export()`
method. Switching tool = changing OBS_BACKEND, not touching agent code.

    Tracer        nested spans via contextvars (works across asyncio tasks)
    Span          name, kind, timing, attributes, usage, cost, error, events
    safety        redaction + truncation before anything leaves the process;
                  export failures are swallowed (telemetry must not break the app)
    sampling      keep a share of healthy traces, ALWAYS keep errors
    summarize     latency, tokens, cost, critical path, loop suspects
    instrument    wraps a Stage 11 AgentLoop (llm + tool spans) without editing it
    exporters     memory, jsonl, console tree, and an OTLP adapter for the three tools

Run:  python -m app.adv_frameworks.observability
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import inspect
import json
import random
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from ..agents.agent import AgentLoop, AgentResult
from ..agents.tools import ToolRegistry
from ..config import settings

# 1. Spans


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: Optional[str]
    name: str
    kind: str  # agent | llm | tool | chain | guardrail
    start: float
    end: float = 0.0
    attrs: Dict[str, Any] = field(default_factory=dict)
    status: str = "ok"  # ok | error
    error: str = ""
    events: List[tuple] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost: Optional[float] = None
    scores: Dict[str, float] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def set(self, key: str, value: Any) -> None:
        self.attrs[key] = value

    def event(self, name: str, **attrs: Any) -> None:
        self.events.append((name, attrs))

    def set_usage(self, tokens_in: int, tokens_out: int, model: str = "") -> None:
        self.tokens_in, self.tokens_out = int(tokens_in), int(tokens_out)
        if model:
            self.attrs["gen_ai.request.model"] = model
        self.cost = cost_of(model, self.tokens_in, self.tokens_out)


# 2. Cost

PRICES_PER_1K = {  # model -> (input, output) USD per 1k tokens
    "nvidia/nemotron-3.5-super-vl:free": (0.0, 0.0),
    "demo-large": (0.003, 0.015),
    "demo-small": (0.0003, 0.0015),
}


def cost_of(model: str, tokens_in: int, tokens_out: int) -> Optional[float]:
    price = PRICES_PER_1K.get(model)
    if price is None:
        return None  # unknown model: say so, do not invent a number
    return round(tokens_in / 1000 * price[0] + tokens_out / 1000 * price[1], 6)


# 3. Safety: redact and truncate before export

_REDACT = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "[key]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{8,}"), "Bearer [key]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[number]"),
]


def clean(value: Any, limit: Optional[int] = None) -> Any:
    limit = limit or settings.OBS_MAX_ATTR_CHARS
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, default=str)
    if not isinstance(value, str):
        return value
    for pattern, repl in _REDACT:
        value = pattern.sub(repl, value)
    return (
        value
        if len(value) <= limit
        else value[:limit] + f"...[+{len(value) - limit} chars]"
    )


def redaction_kinds(value: Any) -> List[str]:
    """Which secret/PII kinds are present in a raw value (used for the log-time guardrail)."""
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, default=str)
    if not isinstance(value, str):
        return []
    return sorted({repl for pattern, repl in _REDACT if pattern.search(value)})


# 4. The tracer

_current: contextvars.ContextVar[Optional[Span]] = contextvars.ContextVar(
    "obs_current_span", default=None
)


class Tracer:
    def __init__(
        self,
        exporters: Sequence[Any] = (),
        sample_rate: Optional[float] = None,
        clock: Callable[[], float] = time.time,
        rng: Callable[[], float] = random.random,
    ):
        self.exporters = list(exporters)
        self.sample_rate = (
            settings.OBS_SAMPLE_RATE if sample_rate is None else sample_rate
        )
        self.clock, self.rng = clock, rng
        self._open: Dict[str, List[Span]] = {}
        self._scores: Dict[str, Dict[str, float]] = {}

    @contextlib.contextmanager
    def span(self, name: str, kind: str = "chain", **attrs: Any) -> Iterator[Span]:
        parent = _current.get()
        trace_id = parent.trace_id if parent else uuid.uuid4().hex
        sp = Span(
            trace_id,
            uuid.uuid4().hex[:16],
            parent.span_id if parent else None,
            name,
            kind,
            self.clock(),
            attrs=dict(attrs),
        )
        self._open.setdefault(trace_id, []).append(sp)
        token = _current.set(sp)
        try:
            yield sp
        except (
            BaseException
        ) as exc:  # recorded, then re-raised: tracing never swallows errors
            sp.status, sp.error = "error", f"{type(exc).__name__}: {exc}"
            sp.attrs.setdefault(
                "error.reason", getattr(exc, "reason", None) or type(exc).__name__
            )  # failure category for dashboards
            raise
        finally:
            sp.end = self.clock()
            _current.reset(token)
            if parent is None:
                self._finish(trace_id)

    def score(self, trace_id: str, name: str, value: float) -> None:
        """Attach an eval result (a Langfuse-style score) to a trace."""
        self._scores.setdefault(trace_id, {})[name] = value

    def _finish(self, trace_id: str) -> None:
        spans = self._open.pop(trace_id, [])
        scores = self._scores.pop(trace_id, {})
        if spans:
            spans[0].scores.update(scores)
        failed = any(s.status == "error" for s in spans)
        if not failed and self.rng() >= self.sample_rate:
            return  # sampled out; errors are never dropped
        safe = [self._sanitize(s) for s in spans]
        for exporter in self.exporters:
            try:
                exporter.export(safe)
            except Exception:
                pass  # a broken backend must not break the agent

    @staticmethod
    def _sanitize(s: Span) -> Span:
        kinds = sorted(
            {k for v in s.attrs.values() for k in redaction_kinds(v)}
        )  # scan RAW values, then redact
        attrs = {k: clean(v) for k, v in s.attrs.items()}
        events = [(n, {k: clean(v) for k, v in a.items()}) for n, a in s.events]
        if kinds:
            attrs["guardrail.tripped"] = True
            events.append(("guardrail.pii", {"kinds": kinds}))
        return dataclasses.replace(s, attrs=attrs, error=clean(s.error), events=events)


# 5. Summaries and loop detection


def summarize(spans: List[Span]) -> Dict[str, Any]:
    root = next(s for s in spans if s.parent_id is None)
    tools = [s for s in spans if s.kind == "tool"]
    costs = [s.cost for s in spans if s.cost is not None]
    seen: Dict[tuple, int] = {}
    for s in tools:
        key = (s.name, str(s.attrs.get("input")))
        seen[key] = seen.get(key, 0) + 1
    children: Dict[Optional[str], List[Span]] = {}
    for s in spans:
        children.setdefault(s.parent_id, []).append(s)

    def longest(span: Span) -> List[Span]:
        kids = children.get(span.span_id, [])
        return [span] + (
            max((longest(k) for k in kids), key=lambda p: sum(x.duration for x in p))
            if kids
            else []
        )

    return {
        "wall": round(root.duration, 4),
        "spans": len(spans),
        "llm_calls": sum(1 for s in spans if s.kind == "llm"),
        "tool_calls": len(tools),
        "tool_errors": sum(1 for s in tools if s.status == "error"),
        "tokens_in": sum(s.tokens_in for s in spans),
        "tokens_out": sum(s.tokens_out for s in spans),
        "cost": round(sum(costs), 6) if costs else None,
        "critical_path": [s.name for s in longest(root)],
        "loop_suspects": [
            f"{name}({inp}) x{n}"
            for (name, inp), n in seen.items()
            if n >= settings.OBS_LOOP_REPEAT
        ],
        "scores": dict(root.scores),
    }


# 6. Instrumenting an AgentLoop without editing it


def _wrap_executor(tracer: Tracer, name: str, fn: Callable) -> Callable:
    if inspect.iscoroutinefunction(fn):

        async def awrapped(args: dict):
            with tracer.span(
                f"tool.{name}", "tool", input=args, **{"gen_ai.tool.name": name}
            ) as sp:
                out = await fn(args)
                sp.set("output", out)
                return out

        return awrapped

    def wrapped(args: dict):
        with tracer.span(
            f"tool.{name}", "tool", input=args, **{"gen_ai.tool.name": name}
        ) as sp:
            out = fn(args)
            sp.set("output", out)
            return out

    return wrapped


def instrument(loop: AgentLoop, tracer: Tracer) -> AgentLoop:
    """Adds an llm span per decision and a tool span per call. The loop never knows."""
    original = loop.decide

    async def decide(history: List[dict], tools: List[dict]):
        with tracer.span(
            "llm.decide", "llm", **{"gen_ai.operation.name": "chat"}
        ) as sp:
            out = original(history, tools)
            out = await out if inspect.isawaitable(out) else out
            usage = out.get("usage") or {}
            sp.set_usage(
                usage.get("input", 0), usage.get("output", 0), out.get("model", "")
            )
            sp.set("output", out.get("content") or out.get("tool_calls"))
            return out

    wrapped_registry = ToolRegistry()
    for name in loop.registry.names():
        tool = loop.registry.get(name)
        wrapped_registry.register(
            dataclasses.replace(
                tool, executor=_wrap_executor(tracer, name, tool.executor)
            )
        )
    loop.decide, loop.registry = decide, wrapped_registry
    return loop


async def run_traced(
    loop: AgentLoop,
    message: str,
    tracer: Tracer,
    session_id: Optional[str] = None,
    prompt_version: Optional[str] = None,
) -> AgentResult:
    extra = {}
    if session_id:
        extra["session.id"] = session_id
    if prompt_version:
        extra["prompt.version"] = (
            prompt_version  # tie every trace to the prompt that produced it
        )
    with tracer.span("agent.run", "agent", input=message, **extra) as sp:
        result = await loop.run(message)
        sp.set("output", result.answer)
        sp.set("stop_reason", result.stop_reason)
        sp.set("turns", result.turns)
        if result.stop_reason not in ("finish", "answer"):
            sp.status, sp.error = "error", f"run ended with {result.stop_reason}"
            sp.set("error.reason", result.stop_reason)
        return result


# 7. Exporters


class MemoryExporter:
    def __init__(self):
        self.traces: List[List[Span]] = []

    def export(self, spans: List[Span]) -> None:
        self.traces.append(spans)


def span_to_dict(s: Span) -> dict:
    return {
        "trace_id": s.trace_id,
        "span_id": s.span_id,
        "parent_id": s.parent_id,
        "name": s.name,
        "kind": s.kind,
        "start": s.start,
        "end": s.end,
        "duration": round(s.duration, 6),
        "status": s.status,
        "error": s.error,
        "attributes": s.attrs,
        "events": [{"name": n, **a} for n, a in s.events],
        "usage": {"input": s.tokens_in, "output": s.tokens_out, "cost": s.cost},
        "scores": s.scores,
    }


class JsonlExporter:
    def __init__(self, path):
        self.path = path

    def export(self, spans: List[Span]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            for s in spans:
                fh.write(json.dumps(span_to_dict(s), default=str) + "\n")


class ConsoleExporter:
    def export(self, spans: List[Span]) -> None:
        by_parent: Dict[Optional[str], List[Span]] = {}
        for s in spans:
            by_parent.setdefault(s.parent_id, []).append(s)

        def show(s: Span, depth: int) -> None:
            mark = "x" if s.status == "error" else "-"
            extra = f" ${s.cost}" if s.cost else ""
            print(
                f"{'  ' * depth}{mark} {s.name} [{s.kind}] {s.duration * 1000:.1f}ms{extra}{' ERR ' + s.error if s.error else ''}"
            )
            for kid in by_parent.get(s.span_id, []):
                show(kid, depth + 1)

        for root in by_parent.get(None, []):
            show(root, 0)


class OtlpExporter:
    """Replays our spans into OpenTelemetry so Langfuse / Phoenix / Opik can ingest them.
    Endpoint and auth come from settings (copy them from the tool's docs).
    Needs: opentelemetry-sdk and opentelemetry-exporter-otlp-proto-http (not installed by default)."""

    def __init__(self, backend: str):
        try:
            from opentelemetry import trace as otel
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
        except ImportError as exc:
            raise RuntimeError(
                f"OBS_BACKEND={backend} needs opentelemetry-sdk and opentelemetry-exporter-otlp-proto-http installed"
            ) from exc
        if not settings.OBS_OTLP_ENDPOINT:
            raise RuntimeError(
                f"OBS_BACKEND={backend} needs OBS_OTLP_ENDPOINT (see the {backend} docs)"
            )
        headers = dict(
            p.split("=", 1) for p in settings.OBS_OTLP_HEADERS.split(",") if "=" in p
        )
        provider = TracerProvider(
            resource=Resource.create({"service.name": settings.APP_NAME})
        )
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(endpoint=settings.OBS_OTLP_ENDPOINT, headers=headers)
            )
        )
        self._otel, self._tracer, self.provider = (
            otel,
            provider.get_tracer("llm-gateway"),
            provider,
        )

    def export(self, spans: List[Span]) -> None:
        made: Dict[str, Any] = {}
        for s in spans:  # parents first: spans were opened in order
            ctx = (
                self._otel.set_span_in_context(made[s.parent_id])
                if s.parent_id in made
                else None
            )
            o = self._tracer.start_span(
                s.name, context=ctx, start_time=int(s.start * 1e9)
            )
            o.set_attribute(
                "gen_ai.operation.name", s.attrs.get("gen_ai.operation.name", s.kind)
            )
            o.set_attribute("gen_ai.usage.input_tokens", s.tokens_in)
            o.set_attribute("gen_ai.usage.output_tokens", s.tokens_out)
            for k, v in s.attrs.items():
                o.set_attribute(
                    k, v if isinstance(v, (str, int, float, bool)) else str(v)
                )
            made[s.span_id] = o
        for s in reversed(spans):
            made[s.span_id].end(end_time=int(s.end * 1e9))


def exporters_from_settings() -> List[Any]:
    backend = settings.OBS_BACKEND.lower()
    if backend in ("", "none"):
        return []
    if backend == "jsonl":
        return [JsonlExporter(settings.OBS_JSONL_PATH)]
    if backend == "console":
        return [ConsoleExporter()]
    if backend in ("langfuse", "phoenix", "opik"):
        return [OtlpExporter(backend)]
    raise ValueError(f"unknown OBS_BACKEND {backend!r}")


# 8. Demo


def _demo_registry() -> ToolRegistry:
    from ..agents.tools import Tool

    reg = ToolRegistry()
    reg.register(
        Tool(
            "add",
            "Add two numbers and return the sum of them.",
            {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
            lambda a: {"sum": a["a"] + a["b"]},
        )
    )
    return reg


def demo() -> None:
    memory = MemoryExporter()
    tracer = Tracer([ConsoleExporter(), memory])

    def decide(history, tools):
        done = sum(1 for m in history if m.get("role") == "tool")
        if done == 0:
            return {
                "tool_calls": [
                    {"id": "1", "name": "add", "arguments": {"a": 2, "b": 3}}
                ],
                "usage": {"input": 120, "output": 20},
                "model": "demo-large",
            }
        return {
            "tool_calls": [
                {
                    "id": "2",
                    "name": "finish",
                    "arguments": {"answer": "5, ask bob@example.com"},
                }
            ],
            "usage": {"input": 200, "output": 15},
            "model": "demo-large",
        }

    loop = instrument(AgentLoop(_demo_registry(), decide), tracer)
    print("--- a healthy run ---")
    asyncio.run(run_traced(loop, "what is 2+3?", tracer))
    print(json.dumps(summarize(memory.traces[-1]), indent=2))

    def stuck(history, tools):
        return {
            "tool_calls": [
                {"id": f"s{len(history)}", "name": "add", "arguments": {"a": 1, "b": 1}}
            ],
            "usage": {"input": 50, "output": 5},
            "model": "demo-small",
        }

    print("\n--- a looping agent ---")
    loop2 = instrument(AgentLoop(_demo_registry(), stuck, max_turns=5), tracer)
    asyncio.run(run_traced(loop2, "keep adding", tracer))
    print("loop suspects:", summarize(memory.traces[-1])["loop_suspects"])


def main(argv: Optional[List[str]] = None) -> int:
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
