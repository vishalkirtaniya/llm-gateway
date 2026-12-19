"""Stage 25 - Supervisor / orchestrator-worker, Anthropic-Research style.

The lead plans, fans out workers in parallel (each with a FRESH context and a
narrow scope), and synthesizes from their short answers only. Around that
core sit the production lessons from the lesson, each one a small, testable piece:

    scale_effort     match worker count to query difficulty (1 worker for easy questions)
    plan             sub-questions with explicit scope boundaries (stops over-exploring)
    run_one          per-worker retry, token cap, error capture
    orchestrate      parallel fan-out, hard timeout, straggler kill at 2x median
    synthesize       surfaces disagreements and missing workers, never silently picks

Workers are injected (`WorkerFn`), so the same lead drives scripted workers in
tests and real LLM workers through `llm_planner` / `llm_worker`.

Run:  python -m app.adv_frameworks.orchestrator
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional

from app.config import settings

# 1. Records


@dataclass(frozen=True)
class SubTask:
    id: int
    question: str
    scope: str  # what the worker must NOT drift into


@dataclass
class WorkerOutput:
    answer: str  # the short artifact the lead will read
    claims: Dict[str, str] = field(
        default_factory=dict
    )  # key -> value, used to detect disagreement
    tokens: int = 0
    transcript: str = ""  # the worker's raw working material: the lead never reads this


WorkerFn = Callable[[SubTask, int], Awaitable[WorkerOutput]]  # (subtask, token_budget)


@dataclass
class Report:
    task: SubTask
    status: str  # ok | error | timeout | killed | over_budget
    answer: str = ""
    claims: Dict[str, str] = field(default_factory=dict)
    tokens: int = 0
    wall: float = 0.0
    attempts: int = 0
    detail: str = ""
    transcript_words: int = 0


@dataclass
class Trace:
    t0: float = field(default_factory=time.perf_counter)
    entries: List[tuple] = field(default_factory=list)

    def log(self, who: str, event: str, detail: str = "") -> None:
        self.entries.append(
            (round(time.perf_counter() - self.t0, 3), who, event, detail)
        )

    def events(self) -> List[str]:
        return [e[2] for e in self.entries]


@dataclass
class Result:
    query: str
    answer: Optional[str]
    ok: bool
    effort: int
    reports: List[Report]
    conflicts: List[str]
    missing: List[int]
    wall: float
    sequential_estimate: (
        float  # what the same workers would have cost one after another
    )
    tokens: int
    lead_ctx_words: int  # what the lead had to read
    worker_ctx_words: int  # what the workers read between them
    synthesized: bool
    trace: Trace


# 2. Scale effort and plan

FACETS = [
    ("background and origins", "current state"),
    ("current state of the art", "background"),
    ("open problems and limits", "background"),
    ("costs and trade-offs", "open problems"),
    ("evidence and benchmarks", "costs"),
]
_BROAD = (
    " and ",
    "compare",
    "between",
    "changed",
    "trends",
    "versus",
    " vs ",
    "history",
    "differences",
)


def scale_effort(query: str) -> int:
    """The lead, not the caller, decides how many workers a query deserves."""
    words = len(query.split())
    low = query.lower()
    broad = sum(1 for k in _BROAD if k in low)
    if words <= 6 and broad == 0:
        return 1
    return max(2, min(settings.ORCH_MAX_WORKERS, 2 + broad + (1 if words > 15 else 0)))


def plan(query: str, effort: int) -> List[SubTask]:
    if effort <= 1:
        return [SubTask(0, query, "Answer the question directly and briefly.")]
    facets = FACETS[:effort]
    names = [f[0] for f in facets]
    tasks = []
    for i, name in enumerate(names):
        others = ", ".join(n for n in names if n != name)
        tasks.append(
            SubTask(
                i, f"{query} -- {name}", f"Cover only '{name}'. Do not cover: {others}."
            )
        )
    return tasks


# 3. One worker, with the guard rails


async def run_one(
    task: SubTask,
    worker: WorkerFn,
    cap: int,
    trace: Trace,
    retries: int,
    sem: asyncio.Semaphore,
) -> Report:
    async with sem:
        start = time.perf_counter()
        trace.log(f"W{task.id}", "start", task.question)
        attempts, detail = 0, ""
        for attempt in range(retries + 1):
            attempts += 1
            narrowed = (
                task
                if attempt == 0
                else SubTask(
                    task.id, task.question, task.scope + " Be narrower and shorter."
                )
            )
            try:
                out = await worker(narrowed, cap)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # a failed worker is data, not a crash
                detail = f"{type(exc).__name__}: {exc}"
                trace.log(f"W{task.id}", "error", detail)
                continue
            wall = time.perf_counter() - start
            words = len(out.transcript.split())
            if out.tokens > cap:
                trace.log(f"W{task.id}", "over_budget", str(out.tokens))
                return Report(
                    task,
                    "over_budget",
                    "",
                    {},
                    out.tokens,
                    wall,
                    attempts,
                    f"{out.tokens} > cap {cap}",
                    words,
                )
            trace.log(f"W{task.id}", "done")
            return Report(
                task,
                "ok",
                out.answer,
                dict(out.claims),
                out.tokens,
                wall,
                attempts,
                "",
                words,
            )
        return Report(
            task, "error", "", {}, 0, time.perf_counter() - start, attempts, detail
        )


# 4. Fan-out with timeout and straggler kill


async def orchestrate(
    query: str,
    worker: Optional[WorkerFn] = None,
    planner: Optional[Callable] = None,
    effort: Optional[int] = None,
    timeout_s: Optional[float] = None,
    straggler_factor: Optional[float] = None,
    token_cap: Optional[int] = None,
    max_workers: Optional[int] = None,
    retries: int = 1,
) -> Result:
    trace = Trace()
    t0 = time.perf_counter()
    worker = worker or scripted_worker
    effort = effort or scale_effort(query)
    timeout_s = timeout_s if timeout_s is not None else settings.ORCH_WORKER_TIMEOUT_S
    factor = (
        straggler_factor
        if straggler_factor is not None
        else settings.ORCH_STRAGGLER_FACTOR
    )
    cap = token_cap if token_cap is not None else settings.ORCH_WORKER_TOKEN_CAP
    sem = asyncio.Semaphore(max_workers or settings.ORCH_MAX_WORKERS)

    made = (planner or plan)(query, effort)
    subtasks: List[SubTask] = await made if inspect.isawaitable(made) else made
    trace.log("LEAD", "plan", f"{len(subtasks)} sub-question(s), effort={effort}")

    by_future = {
        asyncio.ensure_future(run_one(s, worker, cap, trace, retries, sem)): s
        for s in subtasks
    }
    pending = set(by_future)
    reports: List[Report] = []
    deadline = t0 + timeout_s
    while pending:
        wait_for = max(0.0, deadline - time.perf_counter())
        done, pending = await asyncio.wait(
            pending, timeout=wait_for, return_when=asyncio.FIRST_COMPLETED
        )
        if not done:
            break  # hard deadline hit
        for fut in done:
            reports.append(fut.result())
        good = [r.wall for r in reports if r.status == "ok"]
        if pending and good and len(reports) >= math.ceil(len(subtasks) / 2):
            # the lesson's rule: past 2x the median of the finished workers, a straggler is cut
            deadline = min(deadline, t0 + factor * statistics.median(good))
    killed_status = "killed" if time.perf_counter() < t0 + timeout_s else "timeout"
    for fut in pending:
        fut.cancel()
        trace.log(f"W{by_future[fut].id}", killed_status)
        reports.append(
            Report(
                by_future[fut],
                killed_status,
                detail="cut by the lead",
                wall=time.perf_counter() - t0,
            )
        )
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    reports.sort(key=lambda r: r.task.id)

    ok = [r for r in reports if r.status == "ok"]
    missing = [r.task.id for r in reports if r.status != "ok"]
    if not ok:
        trace.log("LEAD", "failed", "no worker returned")
        wall = time.perf_counter() - t0
        return Result(
            query,
            None,
            False,
            effort,
            reports,
            [],
            missing,
            wall,
            0.0,
            0,
            0,
            0,
            False,
            trace,
        )

    if len(subtasks) == 1:  # easy query: no synthesis round at all
        answer, conflicts, synthesized = ok[0].answer, [], False
    else:
        trace.log("LEAD", "synthesize")
        answer, conflicts = synthesize(query, reports)
        synthesized = True
    wall = time.perf_counter() - t0
    lead_ctx = len(query.split()) + sum(len(r.answer.split()) for r in ok)
    return Result(
        query,
        answer,
        True,
        effort,
        reports,
        conflicts,
        missing,
        wall,
        sum(r.wall for r in reports),
        sum(r.tokens for r in reports),
        lead_ctx,
        sum(r.transcript_words for r in reports),
        synthesized,
        trace,
    )


# 5. Synthesis: only short answers go in, disagreements come out


def find_conflicts(reports: List[Report]) -> List[str]:
    seen: Dict[str, Dict[str, List[int]]] = {}
    for r in reports:
        if r.status != "ok":
            continue
        for key, value in r.claims.items():
            seen.setdefault(key, {}).setdefault(value, []).append(r.task.id)
    out = []
    for key, values in seen.items():
        if len(values) > 1:
            parts = "; ".join(
                f"{v!r} (W{','.join(map(str, ids))})" for v, ids in values.items()
            )
            out.append(f"{key}: {parts}")
    return out


def synthesize(query: str, reports: List[Report]) -> tuple:
    ok = [r for r in reports if r.status == "ok"]
    lines = [f"Answer to '{query}':"] + [f"- {r.task.question}: {r.answer}" for r in ok]
    conflicts = find_conflicts(reports)
    if conflicts:
        lines.append("Workers disagree (not resolved, please check):")
        lines += [f"  * {c}" for c in conflicts]
    gone = [r for r in reports if r.status != "ok"]
    if gone:
        lines.append("Not covered:")
        lines += [
            f"  * {r.task.question} ({r.status}: {r.detail or 'no result'})"
            for r in gone
        ]
    return "\n".join(lines), conflicts


# 6. Workers: scripted for tests and demos, LLM-backed for real use


async def scripted_worker(task: SubTask, budget: int) -> WorkerOutput:
    q = task.question.lower()
    await asyncio.sleep(2.0 if "slow" in q else 0.05)
    if "boom" in q:
        raise RuntimeError("tool failed")
    claims = {"first_systems": "2023"} if "background" in q else {}
    return WorkerOutput(
        answer=f"3 key findings on '{task.question}'.",
        claims=claims,
        tokens=800,
        transcript="raw source text " * 300,  # 900 words the lead never has to read
    )


Complete = Callable[
    [str, str, int], Awaitable[str]
]  # (system, user, max_tokens) -> text


def llm_planner(complete: Complete) -> Callable:
    async def planner(query: str, effort: int) -> List[SubTask]:
        if effort <= 1:
            return plan(query, 1)
        system = "You decompose research questions. Reply with a JSON list of sub-question strings only."
        try:
            raw = await complete(
                system,
                f"Split into {effort} non-overlapping sub-questions: {query}",
                400,
            )
            items = json.loads(raw)
            if not (
                isinstance(items, list)
                and items
                and all(isinstance(i, str) and i.strip() for i in items)
            ):
                raise ValueError("not a list of strings")
            items = items[: settings.ORCH_MAX_WORKERS]
            return [
                SubTask(
                    i,
                    q,
                    "Answer only this sub-question. Do not cover: "
                    + "; ".join(x for x in items if x != q),
                )
                for i, q in enumerate(items)
            ]
        except Exception:  # a hallucinated plan falls back to the safe one
            return plan(query, effort)

    return planner


def llm_worker(complete: Complete) -> WorkerFn:
    async def worker(task: SubTask, budget: int) -> WorkerOutput:
        system = (
            "You are a focused research worker. "
            + task.scope
            + " Reply in under 120 words."
        )
        text = await complete(
            system, task.question, min(budget, settings.MAX_OUTPUT_TOKENS)
        )
        return WorkerOutput(
            answer=text.strip(),
            tokens=int(
                (len(system.split()) + len(task.question.split()) + len(text.split()))
                * 1.3
            ),
            transcript=text,
        )

    return worker


# 7. Demo


async def _sequential_baseline(query: str) -> float:
    start = time.perf_counter()
    for t in plan(query, scale_effort(query)):
        await scripted_worker(t, 8000)
    return time.perf_counter() - start


def demo() -> None:
    query = "What changed in multi-agent systems 2023 to 2026?"
    result = asyncio.run(orchestrate(query))
    print("trace:")
    for t, who, event, detail in result.trace.entries:
        print(f"  +{t:>5}s {who:>5} {event} {detail}")
    print("\n" + (result.answer or "no answer"))
    base = asyncio.run(_sequential_baseline(query))
    print(
        f"\neffort={result.effort} workers  wall={result.wall:.2f}s  sequential={base:.2f}s  tokens={result.tokens}"
    )
    print(
        f"lead read {result.lead_ctx_words} words; workers read {result.worker_ctx_words} between them"
    )
    easy = asyncio.run(orchestrate("capital of France?"))
    print(f"\neasy query -> effort={easy.effort}, synthesized={easy.synthesized}")


def main(argv: Optional[List[str]] = None) -> int:
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
