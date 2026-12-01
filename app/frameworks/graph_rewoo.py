"""Stage 20 (Phase 14, Lesson 13): the Stage 13 plan-and-execute pipeline as a LangGraph StateGraph.

run_rewoo() in app/agents/planner.py is a loop: plan, run the workers, replan while something failed, solve.
Here the same pipeline is a graph: typed state, four nodes (planner, workers, replanner, solver), one conditional edge
and a checkpointer. The worker code (execute_plan, validate_plan, references) is reused unchanged, so any difference
between the two versions comes from the orchestration only. The module also contains the offline scenarios and the
comparison (same answers, LLM calls, tool calls, statement counts) that the evidence log asks for.

Run:
    python -m app.frameworks.graph_rewoo     # offline comparison of the two versions
"""

import argparse  # command-line options
import ast  # counts statements, so the line-count comparison ignores formatting
import asyncio  # the graph and the scratch version are both async
import inspect  # gets the source code of a function
import json  # plans and stats are plain JSON data
import operator  # operator.add is the reducer for the trace list
import sys  # exit codes
import textwrap  # removes indentation before parsing a function's source
from dataclasses import dataclass  # plain record types
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    TypedDict,
)  # type hints

try:  # langgraph is a new dependency in Stage 20
    from langgraph.checkpoint.memory import (
        MemorySaver,
    )  # keeps checkpoints in memory (tests and demos)
    from langgraph.graph import (
        END,
        START,
        StateGraph,
    )  # the graph builder and its two sentinel nodes
except ImportError as exc:  # a missing package should say how to fix it
    raise ImportError(
        "Stage 20 needs langgraph: run `uv add langgraph`"
    ) from exc  # tell the user how to install it

from ..agents.planner import (  # the Stage 13 pieces we reuse as they are
    Plan,
    PlanError,
    PlanStep,
    ReWOOResult,
    StepOutcome,
    estimate_react_chars,
    execute_plan,
    execution_levels,
    maybe_await,
    outcome_text,
    plan_from_dict,
    plan_to_dict,
    run_rewoo,
    trajectory_from,
)
from ..agents.tools import Tool, ToolRegistry  # Stage 9 tool types
from ..config import settings  # Stage 1 settings object: all our limits live there


# 1. State: a typed dict that holds ONLY plain data, so every checkpoint can be saved and restored


class RewooState(TypedDict, total=False):  # every field a node may read or write
    question: str  # what the user asked
    plan: dict  # the current plan as plain data ({"steps": [...]})
    outcomes: dict  # step id -> outcome as plain data
    replans: int  # how many times the replanner ran
    answer: str  # the final answer (missing until the solver ran)
    stats: dict  # character counts, a rough stand-in for tokens
    trace: Annotated[
        List[str], operator.add
    ]  # node names in order; operator.add is the reducer: updates append


def outcome_to_dict(outcome: StepOutcome) -> dict:  # a StepOutcome as plain data
    return {
        "step": {
            "id": outcome.step.id,
            "tool": outcome.step.tool,
            "args": outcome.step.args,
        },  # the planned step
        "ok": outcome.ok,  # did it succeed
        "content": outcome.content,  # the tool's result
        "error": outcome.error,  # the error text, if any
        "skipped": outcome.skipped,  # never run (a dependency failed, or it was refused)
        "resolved_args": outcome.resolved_args,  # the arguments actually sent
        "ms": outcome.ms,  # how long it took
    }


def outcome_from_dict(data: dict) -> StepOutcome:  # plain data back into a StepOutcome
    return StepOutcome(  # same field order as the dataclass
        PlanStep(**data["step"]),  # the step
        data["ok"],  # success flag
        data["content"],  # result
        data["error"],  # error text
        data["skipped"],  # skipped flag
        data["resolved_args"],  # arguments sent
        data["ms"],  # duration
    )


def initial_state(question: str) -> RewooState:  # what every run starts with
    return {
        "question": question,
        "replans": 0,
        "outcomes": {},
        "trace": [],
    }  # the empty starting state


# 2. The graph


def build_rewoo_graph(
    registry: ToolRegistry,
    planner: Callable,
    solver: Callable,
    replanner: Optional[Callable] = None,
    confirm: Optional[Callable] = None,
    max_replans: Optional[int] = None,
    checkpointer: Optional[Any] = None,
    interrupt_before: Sequence[str] = (),
):  # the same arguments as run_rewoo, plus a checkpointer and interrupts; returns the compiled graph
    limit = (
        settings.REWOO_MAX_REPLANS if max_replans is None else max_replans
    )  # the replan budget

    async def planner_node(
        state: RewooState,
    ) -> dict:  # LLM call 1: the whole plan, before any observation
        plan = await maybe_await(
            planner(state["question"], registry.describe())
        )  # ask the planner
        return {
            "plan": plan_to_dict(plan),
            "trace": ["planner"],
        }  # store it as plain data

    async def workers_node(
        state: RewooState,
    ) -> dict:  # the tools run here: no LLM calls
        plan = plan_from_dict(state["plan"])  # plain data back into a Plan
        reuse = {
            sid: outcome_from_dict(d) for sid, d in state["outcomes"].items()
        }  # earlier results are kept
        outcomes = await execute_plan(
            plan, registry, confirm, reuse=reuse
        )  # the Stage 13 worker code, unchanged
        return {
            "outcomes": {sid: outcome_to_dict(o) for sid, o in outcomes.items()},
            "trace": ["workers"],
        }  # the outcomes as plain data

    def after_workers(
        state: RewooState,
    ) -> str:  # the one conditional edge: replan or solve?
        failed = any(
            not d["ok"] for d in state["outcomes"].values()
        )  # did any step fail?
        if (
            replanner is not None and state["replans"] < limit and failed
        ):  # same condition as the loop in run_rewoo
            return "replanner"  # look at what happened and write a new plan
        return "solver"  # nothing more to fix: compose the answer

    async def replanner_node(
        state: RewooState,
    ) -> dict:  # the replanner SEES the observations
        plan = plan_from_dict(state["plan"])  # the plan that just ran
        outcomes = {
            sid: outcome_from_dict(d) for sid, d in state["outcomes"].items()
        }  # and what happened to it
        new_plan = await maybe_await(
            replanner(state["question"], plan, outcomes, registry.describe())
        )  # ask
        return {
            "plan": plan_to_dict(new_plan),
            "replans": state["replans"] + 1,
            "trace": ["replanner"],
        }  # the new plan and one more replan

    async def solver_node(
        state: RewooState,
    ) -> dict:  # LLM call 2: compose the answer from the evidence
        plan = plan_from_dict(state["plan"])  # the final plan
        outcomes = {
            sid: outcome_from_dict(d) for sid, d in state["outcomes"].items()
        }  # and its evidence
        question = state["question"]  # the question again
        answer = await maybe_await(solver(question, plan, outcomes))  # ask the solver
        worker_chars = sum(
            len(a) + len(obs) for _, a, obs in trajectory_from(outcomes)
        )  # size of the evidence
        planner_chars = len(question) + len(
            json.dumps(plan_to_dict(plan))
        )  # size of the planner call
        solver_chars = (
            len(question) + worker_chars + len(answer)
        )  # size of the solver call
        stats = {  # the same numbers run_rewoo reports
            "planner_chars": planner_chars,
            "worker_chars": worker_chars,
            "solver_chars": solver_chars,
            "total_chars": planner_chars + worker_chars + solver_chars,
            "react_chars": estimate_react_chars(question, trajectory_from(outcomes)),
        }
        return {"answer": answer, "stats": stats, "trace": ["solver"]}  # done

    graph = StateGraph(RewooState)  # the builder, typed by the state above
    graph.add_node("planner", planner_node)  # node 1
    graph.add_node("workers", workers_node)  # node 2
    graph.add_node("replanner", replanner_node)  # node 3
    graph.add_node("solver", solver_node)  # node 4
    graph.add_edge(START, "planner")  # every run starts with the plan
    graph.add_edge("planner", "workers")  # then the tools run
    graph.add_conditional_edges(
        "workers", after_workers, {"replanner": "replanner", "solver": "solver"}
    )  # workers go to the replanner or the solver
    graph.add_edge("replanner", "workers")  # a new plan runs, reusing finished work
    graph.add_edge("solver", END)  # the run is over
    return graph.compile(
        checkpointer=checkpointer or MemorySaver(),
        interrupt_before=list(interrupt_before),
    )  # compile with a checkpointer and optional pauses


def result_from_state(
    state: RewooState,
) -> ReWOOResult:  # the final graph state as the Stage 13 result type
    if "answer" not in state:  # the run stopped early (an interrupt) or failed
        raise ValueError(
            "the run has not finished: there is no answer yet"
        )  # refuse it
    plan = plan_from_dict(state["plan"])  # the final plan
    outcomes = {
        sid: outcome_from_dict(d) for sid, d in state["outcomes"].items()
    }  # its outcomes
    return ReWOOResult(
        state["answer"],
        plan,
        outcomes,
        state["replans"],
        len(execution_levels(plan)),
        state["stats"],
    )  # the same result type as run_rewoo


async def run_graph_rewoo(
    question: str,
    registry: ToolRegistry,
    planner: Callable,
    solver: Callable,
    replanner: Optional[Callable] = None,
    confirm: Optional[Callable] = None,
    max_replans: Optional[int] = None,
    thread_id: str = "rewoo",
) -> ReWOOResult:  # a drop-in for run_rewoo (same arguments, same result type)
    app = build_rewoo_graph(
        registry, planner, solver, replanner, confirm, max_replans
    )  # a fresh graph and saver
    config = {
        "configurable": {"thread_id": thread_id}
    }  # the checkpoints of this run live under this id
    state = await app.ainvoke(initial_state(question), config)  # run to the end
    return result_from_state(state)  # same type as run_rewoo returns


# 3. Offline scenarios: the same questions through both versions


def demo_registry(
    counts: Dict[str, int],
) -> ToolRegistry:  # two tools that count how often they run
    registry = ToolRegistry()  # empty registry

    def search(args: dict) -> dict:  # a tiny fact base
        counts["tool"] += 1  # one more tool execution
        query = args["query"].lower()  # case does not matter
        if "boom" in query:  # a backend that is down
            raise RuntimeError("search backend is down")  # the backend is down
        if "capital of france" in query:  # a known fact
            return {"answer": "Paris"}  # the answer
        if "population of paris" in query:  # another known fact
            return {"answer": "11.2 million metro"}  # the answer
        return {"answer": f"no result for {args['query']!r}"}  # an unknown query

    def round_million(args: dict) -> dict:  # "11.2 million metro" -> "11 million"
        counts["tool"] += 1  # one more tool execution
        number = float(args["text"].split()[0])  # the leading number
        return {"rounded": f"{round(number)} million"}  # the rounded number

    text_schema = lambda name, doc: {  # an object schema with one required string field
        "type": "object",
        "properties": {name: {"type": "string", "description": doc}},
        "required": [name],
    }
    registry.register(
        Tool(  # register the search tool
            name="search",
            description='Use when a fact must be looked up. Do not use for arithmetic. Returns {"answer": text}.',
            input_schema=text_schema("query", "What to look up"),
            executor=search,
        )
    )
    registry.register(
        Tool(  # register the rounding tool
            name="round_million",
            description='Use when a number written in text must be rounded to millions. Do not use for lookups. Returns {"rounded": text}.',
            input_schema=text_schema("text", "Text that starts with a number"),
            executor=round_million,
        )
    )
    return registry  # ready to use


def step(sid: str, tool: str, **args: Any) -> PlanStep:  # a PlanStep in one short call
    return PlanStep(sid, tool, args)  # the step


def plan_parallel(
    question: str, tools: List[dict]
) -> Plan:  # two independent lookups (one wave)
    return Plan(
        [
            step("E1", "search", query="capital of france"),
            step("E2", "search", query="population of paris"),
        ]
    )  # two independent lookups


def plan_chain(
    question: str, tools: List[dict]
) -> Plan:  # each step uses the result of the one before
    return Plan(
        [  # three dependent steps
            step("E1", "search", query="capital of france"),
            step("E2", "search", query="population of #E1.answer"),
            step("E3", "round_million", text="#E2.answer"),
        ]
    )


def plan_failing(
    question: str, tools: List[dict]
) -> Plan:  # the first step fails, so the second is skipped
    return Plan(
        [
            step("E1", "search", query="boom"),
            step("E2", "round_million", text="#E1.answer"),
        ]
    )  # a failing step and its dependent


def plan_unknown_tool(
    question: str, tools: List[dict]
) -> Plan:  # a plan that cannot run
    return Plan([step("E1", "teleport", where="Paris")])  # a plan with an unknown tool


def replan_fix(
    question: str, plan: Plan, outcomes: Dict[str, StepOutcome], tools: List[dict]
) -> Plan:  # a fixed plan
    return Plan(
        [step("E3", "search", query="capital of france")]
    )  # a NEW id for the new step


def solve_join(
    question: str, plan: Plan, outcomes: Dict[str, StepOutcome]
) -> str:  # a solver that needs no LLM
    return "; ".join(
        f"{sid}={outcome_text(o)}" for sid, o in outcomes.items()
    )  # the evidence, in plan order


@dataclass(frozen=True)  # frozen: a scenario never changes
class Scenario:  # one question and the scripted planner, replanner and solver that answer it
    name: str  # a short label
    planner: Callable  # (question, tools) -> Plan
    replanner: Optional[Callable] = (
        None  # optional (question, plan, outcomes, tools) -> Plan
    )


SCENARIOS = [  # the same five stories for both versions
    Scenario("parallel steps", plan_parallel),
    Scenario("dependent chain", plan_chain),
    Scenario("failure, replan", plan_failing, replan_fix),
    Scenario("failure, no replanner", plan_failing),
    Scenario("invalid plan", plan_unknown_tool),
]


class Counted:  # wraps a planner, replanner or solver and counts its (LLM-like) calls
    def __init__(
        self, fn: Callable, counts: Dict[str, int]
    ) -> None:  # remember the function and the counters
        self.fn = fn  # the real function
        self.counts = counts  # where to count

    def __call__(self, *args: Any) -> Any:  # behaves exactly like the wrapped function
        self.counts["llm"] += 1  # one more model call
        return self.fn(*args)  # pass the call through


def essence(
    result: ReWOOResult,
) -> dict:  # a result without timings, so two runs can be compared exactly
    return {  # the comparable parts
        "answer": result.answer,
        "plan": plan_to_dict(result.plan),
        "outcomes": {
            sid: {k: v for k, v in outcome_to_dict(o).items() if k != "ms"}
            for sid, o in result.outcomes.items()
        },
        "replans": result.replans,
        "levels": result.levels,
        "stats": result.stats,
    }


async def run_one(
    runner: Callable, scenario: Scenario
) -> dict:  # one version, one scenario
    counts = {"llm": 0, "tool": 0}  # model calls and tool executions of this run
    registry = demo_registry(counts)  # fresh tools
    replanner = (
        Counted(scenario.replanner, counts) if scenario.replanner else None
    )  # count the replanner too
    try:  # an invalid plan raises, and both versions must raise the same way
        result = await runner(  # run one version
            "capital of France and its population?",
            registry,
            Counted(scenario.planner, counts),
            Counted(solve_join, counts),
            replanner,
        )
        outcome: Any = essence(result)  # the comparable result
    except PlanError as exc:  # the plan itself was wrong
        outcome = {"PlanError": str(exc)}  # compare the message
    return {"outcome": outcome, "counts": counts}  # what happened and what it cost


async def compare() -> List[dict]:  # every scenario through both versions
    rows = []  # one row per scenario
    for scenario in SCENARIOS:  # the five stories
        scratch = await run_one(run_rewoo, scenario)  # the Stage 13 loop
        graph = await run_one(run_graph_rewoo, scenario)  # the Stage 20 graph
        rows.append(
            {
                "name": scenario.name,
                "same": scratch["outcome"] == graph["outcome"],
                "scratch": scratch,
                "graph": graph,
            }
        )  # one table row
    return rows  # the evidence


def count_statements(
    *functions: Callable,
) -> int:  # statements inside functions: independent of formatting
    total = 0  # running total
    for fn in functions:  # each function (nested functions are included)
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))  # parse its source
        total += (
            sum(1 for node in ast.walk(tree) if isinstance(node, ast.stmt)) - 1
        )  # minus the def itself
    return total  # the size


async def crash_comparison() -> (
    dict
):  # the solver fails once: what does recovery cost in each version?
    flaky = {"left": 1}  # one failure to hand out

    def flaky_solver(
        question: str, plan: Plan, outcomes: Dict[str, StepOutcome]
    ) -> str:  # fails the first time
        if flaky["left"]:  # a transient LLM error
            flaky["left"] -= 1  # use up the failure
            raise RuntimeError("LLM timeout")  # fail like a timeout
        return solve_join(question, plan, outcomes)  # then works

    question = "capital of France and its population?"  # the same question as above
    counts = {"llm": 0, "tool": 0}  # scratch version: a failure means starting over
    registry = demo_registry(counts)  # fresh tools for the scratch run
    for _ in range(2):  # run, fail, run again from the start
        try:  # try the run
            await run_rewoo(
                question,
                registry,
                Counted(plan_parallel, counts),
                Counted(flaky_solver, counts),
            )  # the scratch loop starts from the very beginning each time
            break  # finished
        except RuntimeError:  # the failure: start over
            continue  # try again from scratch
    scratch = dict(counts)  # what the recovery cost
    flaky["left"] = 1  # one failure again
    counts = {"llm": 0, "tool": 0}  # graph version: resume from the checkpoint
    app = build_rewoo_graph(
        demo_registry(counts),
        Counted(plan_parallel, counts),
        Counted(flaky_solver, counts),
    )  # a fresh graph with its own tools
    config = {"configurable": {"thread_id": "crash"}}  # the run's checkpoint thread
    try:  # the solver node fails
        await app.ainvoke(initial_state(question), config)  # the solver node fails
    except RuntimeError:  # the failure surfaces, the checkpoint stays
        pass  # keep the checkpoint and carry on
    resumed = await app.ainvoke(
        None, config
    )  # continue from the last checkpoint: only the solver runs again
    return {
        "scratch": scratch,
        "graph": dict(counts),
        "answer": resumed["answer"],
    }  # the cost of recovery


# 4. Command line


def main(
    argv: Optional[List[str]] = None,
) -> int:  # python -m app.frameworks.graph_rewoo
    argparse.ArgumentParser(
        description="Stage 20: Stage 13 plan-and-execute as a LangGraph graph (offline)"
    ).parse_args(argv)  # no options, but --help works
    rows = asyncio.run(compare())  # run every scenario through both versions
    print(
        f"{'scenario':<24}{'same result':<13}{'LLM calls':<14}{'tool calls':<12}"
    )  # table header
    print(
        f"{'':<24}{'':<13}{'scratch/graph':<14}{'scratch/graph':<12}"
    )  # column meaning
    for row in rows:  # one line per scenario
        s, g = row["scratch"]["counts"], row["graph"]["counts"]  # the two cost records
        print(
            f"{row['name']:<24}{str(row['same']):<13}{s['llm']}/{g['llm']:<12}{s['tool']}/{g['tool']:<10}"
        )  # one table line
    crash = asyncio.run(crash_comparison())  # what a failed solver costs
    print(
        f"\nsolver fails once, then recovery: scratch re-runs everything {crash['scratch']}, graph resumes {crash['graph']}"
    )  # the cost of recovery
    print(
        f"statements: run_rewoo = {count_statements(run_rewoo)}; graph = {count_statements(build_rewoo_graph, result_from_state, run_graph_rewoo)}"  # the size comparison
        f" (+ {count_statements(outcome_to_dict, outcome_from_dict)} to turn outcomes into plain data)"
    )
    return (
        0 if all(row["same"] for row in rows) else 1
    )  # non-zero when the versions disagree


if __name__ == "__main__":  # only when run as a script
    sys.exit(main())  # pass the exit code to the shell
