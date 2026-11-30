"""
STAGE 17: Anthropics five workflow patterns
1. Prompt Chaining
2. Routing
3. Parallelization (voting)
4. Orchestrator-workers
5. Evaluator-Optimizer

"""

import argparse
from ast import Call
import asyncio
import inspect
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..config import settings

LLMFn = Callable[[str], Any]


class WorkFlowError(Exception):
    pass


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


# 1. a scripted model (offline)


class ScriptedLLM:
    def __init__(self, script: Dict[str, Any]) -> None:
        self.script = script
        self.index: Dict[str, int] = {}
        self.calls: List[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        value = self.script.get(prompt)
        if isinstance(value, list):
            i = self.index.get(prompt, 0)
            self.index[prompt] = min(i + 1, len(value) - 1)
            return value[i]

        if isinstance(value, str):
            return value
        return f"[Unhandled: {prompt}]"


# 2. Prompt chaining: the output of step N is the input of step N+1


@dataclass
class ChainResult:
    final: str
    trace: List[Tuple[str, str]]
    stopped: Optional[str] = None


async def prompt_chain(
    input_text: str,
    llm: LLMFn,
    steps: List[Tuple[str, str]],
    gate: Optional[Callable[[str, str], Optional[str]]] = None,
) -> ChainResult:
    if not steps:
        raise ValueError("prompt_chain needs at least one step")
    current = input_text
    trace: List[Tuple[str, str]] = []
    for label, template in steps:
        if "{text}" not in template:
            raise ValueError(f"step {label!r}: the template must contain {{text}}")
        prompt = template.replace("{text}", current)
        output = await _maybe_await(llm(prompt))
        trace.append((label, output))
        if gate is not None:
            problem = gate(label, output)
            if problem:
                return ChainResult(output, trace, f"{label}: {problem}")
        current = output
    return ChainResult(current, trace)


# 3. Routing: classify the input, then send it to the right handler


@dataclass
class RouteResult:
    label: str
    output: Optional[str]
    handled: bool
    used_default: bool


async def route(
    input_text: str, classifier: LLMFn, handlers: Dict[str, Callable[[str], Any]]
) -> RouteResult:
    raw = await _maybe_await(classifier(input_text))
    label = raw.strip().lower()
    handler = handlers.get(label)
    used_default = False
    if handler is None:
        handler = handlers.get("default")
        used_default = handler is not None
    if handler is None:
        return RouteResult(label, None, False, False)
    output = await _maybe_await(handler(input_text))
    return RouteResult(label, output, True, used_default)


# 4. Parallelization (voting) : teh same prompt N times, majority wins


@dataclass
class VoteResult:
    winner: str
    counts: Dict[str, int]
    confidence: float
    votes: List[str]
    failed: int


def _default_normalize(text: str) -> str:
    return " ".join(text.lower().split())


async def parallel_vote(
    prompt: str,
    llm: LLMFn,
    n: Optional[int] = None,
    normalize: Optional[Callable[[str], str]] = None,
    max_concurrency: Optional[int] = None,
) -> VoteResult:
    n = settings.WORKFLOW_VOTE_SAMPLES if n is None else n
    if n < 1:
        raise ValueError("n must be at least 1")
    normalize = normalize or _default_normalize
    limit = asyncio.Semaphore(max_concurrency or settings.MAX_CONCURRENT_CALLS)

    async def one_vote() -> str:
        async with limit:
            return await _maybe_await(llm(prompt))

    results = await asyncio.gather(
        *(one_vote() for _ in range(n)), return_exceptions=True
    )
    votes = [normalize(r) for r in results if isinstance(r, str)]
    failed = n - len(votes)
    if not votes:
        raise WorkFlowError("every voter failed")
    counts = Counter(votes)
    winner, top = counts.most_common(1)[0]
    return VoteResult(winner, dict(counts), top / len(votes), votes, failed)


# 5. Orchestrator-workers: pick specialists for the task, then combine their outputs


@dataclass
class Worker:
    name: str
    handles: Callable[[str], bool]
    fn: Callable[[str], Any]


@dataclass
class WorkerOutput:
    name: str
    ok: bool
    text: str


@dataclass
class OrchestratorResult:
    final: str
    outputs: List[WorkerOutput]
    skipped: List[str] = field(default_factory=list)


async def orchestrator_workers(
    task: str,
    workers: List[Worker],
    synth: Callable[[List[WorkerOutput]], Any],
    select: Optional[Callable[[str, List[str]], Any]] = None,
) -> OrchestratorResult:
    if not workers:
        raise ValueError("orcehstrator_workers needs at least one worker")
    names = [w.name for w in workers]
    if len(set(names)) != len(names):
        raise ValueError("worker names must be unique")
    if select is not None:
        chosen = set(await _maybe_await(select(task, names)))
        unknown = chosen - set(names)
        if unknown:
            raise ValueError(f"orchestrator picked unknown workers: {sorted(unknown)}")
        picked = [w for w in workers if w.name in chosen]
    else:
        picked = [w for w in workers if w.handles(task)]
    outputs: List[WorkerOutput] = []
    for worker in picked:
        try:
            text = await _maybe_await(worker.fn(task))
            outputs.append(WorkerOutput(worker.name, True, text))
        except Exception as exc:
            outputs.append(WorkerOutput(worker.name, False, f"error: {exc}"))
    picked_names = {w.name for w in picked}
    skipped = [n for n in names if n not in picked_names]
    final = await _maybe_await(synth(outputs))
    return OrchestratorResult(final, outputs, skipped)


# 6. Evaluator-optimizer: propose, judge, refine, until the judg passes


@dataclass
class Iteration:
    candidate: str
    passed: bool
    judge: str


@dataclass
class EvalResult:
    final: str
    passed: bool
    iterations: List[Iteration]


async def evaluator_optimizer(
    task: str,
    proposer: Callable[[str, Optional[str]], Any],
    evaluator: Callable[[str, str], Any],
    max_iter: Optional[int] = None,
) -> EvalResult:
    max_iter = settings.WORKFLOW_MAX_INTERATIONS if max_iter is None else max_iter
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    feedback: Optional[str] = None
    iterations: List[Iteration] = []
    for _ in range(max_iter):
        candidate = await _maybe_await(proposer(task, feedback))
        passed, judge = await _maybe_await(evaluator(task, candidate))
        iterations.append(Iteration(candidate, passed, judge))
        if passed:
            return EvalResult(candidate, True, iterations)
        feedback = judge
    return EvalResult(iterations[-1].candidate, False, iterations)


# 7. Which pattern does each gateway strategy use?

CHAINING, ROUTING, PARALLEL, ORCHESTRATOR, EVALUATOR = (
    "prompt chaining",
    "routing",
    "parallelization",
    "orchestrator-workers",
    "evaluator-optimizer",
)  # the five workflow patterns
AUGMENTED, AGENT = (
    "augmented LLM",
    "agent",
)  # the building block under every pattern, and the non-workflow alternative
WORKFLOW_PATTERNS = (
    CHAINING,
    ROUTING,
    PARALLEL,
    ORCHESTRATOR,
    EVALUATOR,
)  # the five patterns from the lesson
ALL_LABELS = WORKFLOW_PATTERNS + (AUGMENTED, AGENT)  # every label a component may carry


@dataclass(frozen=True)  # frozen: a label cannot be changed after it is written
class PatternLabel:  # one gateway component and the pattern it implements
    pattern: str  # one of ALL_LABELS
    where: str  # the file, relative to the repo root
    symbol: str  # the function or class inside that file
    note: str  # one sentence: why this label fits


GATEWAY_PATTERNS: Dict[str, PatternLabel] = {
    "direct": PatternLabel(
        AUGMENTED,
        "app/foundation/reasoning.py",
        "solve_direct",
        "One model call with a system prompt. This is the building block, not yet a pattern.",
    ),
    "cot": PatternLabel(
        AUGMENTED,
        "app/foundation/reasoning.py",
        "solve_cot",
        "Still one call: few-shot examples and 'think step by step' live inside the prompt.",
    ),
    "auto": PatternLabel(
        ROUTING,
        "app/foundation/reasoning.py",
        "choose_strategy",
        "Classifies the question (digits or reasoning words) and picks direct or cot; a rule, not an LLM.",
    ),
    "self_consistency": PatternLabel(
        PARALLEL,
        "app/foundation/reasoning.py",
        "solve_self_consistency",
        "Same prompt sampled N times at once, then a majority vote: the voting shape.",
    ),
    "tree_of_thought": PatternLabel(
        EVALUATOR,
        "app/foundation/reasoning.py",
        "solve_tot",
        "Extend paths, score them, keep the best beam: generate and judge in a loop.",
    ),
    "structured_chain": PatternLabel(
        CHAINING,
        "app/main.py",
        "extract_structured",
        "Reason first (run_strategy), format second (extract_structured): the output of one call feeds the next.",
    ),
    "structured_retry": PatternLabel(
        EVALUATOR,
        "app/foundation/structured.py",
        "extract_structured",
        "Pydantic is the evaluator; its error message is fed back so the model can fix its JSON.",
    ),
    "rewoo": PatternLabel(
        ORCHESTRATOR,
        "app/agents/planner.py",
        "run_rewoo",
        "A planner picks the steps, tools are the workers, a solver synthesizes. The plan is fixed up front.",
    ),
    "agent_loop": PatternLabel(
        AGENT,
        "app/agents/agent.py",
        "AgentLoop",
        "Not a workflow: the model decides every next step, so the model owns the graph.",
    ),
    "retrieval": PatternLabel(
        AUGMENTED,
        "app/foundation/embeddings.py",
        "KnowledgeBase",
        "The 'search' capability of the augmented LLM.",
    ),
    "memory": PatternLabel(
        AUGMENTED,
        "app/agents/memory.py",
        "MemorySystem",
        "The 'memory' capability of the augmented LLM (virtual context).",
    ),
    "framework_picker": PatternLabel(
        ROUTING,
        "app/frameworks/picker.py",
        "recommend",
        "Classifies a problem shape and routes it to a framework; a table, not an LLM.",
    ),
}  # every gateway component that has a place in the lesson


def gateway_report() -> List[Tuple[str, PatternLabel]]:  # one label per component
    return list(GATEWAY_PATTERNS.items())  # in the order they are written above


def format_report(
    report: Sequence[Tuple[str, PatternLabel]],
) -> str:  # human-readable text
    lines: List[str] = []  # the output, line by line
    for name, label in report:  # one block per component
        lines.append(f"{name}  ->  {label.pattern}")  # the component and its pattern
        lines.append(f"  {label.where}::{label.symbol}")  # where it lives
        lines.append(f"  {label.note}")  # why the label fits
    return "\n".join(lines)  # one string


# 8. Offline demo and command line


async def run_demo() -> (
    int
):  # run all five patterns against a scripted model; return the call count
    llm = ScriptedLLM(
        {
            "summarize: Agents are ReAct loops with tools, memory, and guardrails.": "Agents: ReAct + tools + memory + guardrails.",
            "give a 6-word title: Agents: ReAct + tools + memory + guardrails.": "Agents as ReAct with Guardrails Built In",
            "classify: I want my money back": "refund",
            "classify: the CLI crashes on ctrl-c": "bug",
            "classify: do you offer volume pricing": "sales",
            "handle refund: I want my money back": "refund filed",
            "handle bug: the CLI crashes on ctrl-c": "bug logged",
            "handle sales: do you offer volume pricing": "quote sent",
            "is this code safe to ship?": ["yes", "yes", "no", "yes", "no"],
            "review python: review this python change for style and security": "python ok",
            "review security: review this python change for style and security": "security ok",
            "review style: review this python change for style and security": "style ok",
            "propose: write a one-line summary of ReAct": "ReAct loops thoughts and tool calls.",
            "evaluate: ReAct loops thoughts and tool calls.": "FAIL: missing observations",
            "propose: write a one-line summary of ReAct (fix: FAIL: missing observations)": "ReAct interleaves thought, action, and observation until done.",
            "evaluate: ReAct interleaves thought, action, and observation until done.": "PASS",
        }
    )  # the script holds every prompt the demo will send, and the reply to each

    print("1. PROMPT CHAINING: summarize, then title")  # section header
    chain = await prompt_chain(
        "Agents are ReAct loops with tools, memory, and guardrails.",
        llm,
        [
            ("summarize", "summarize: {text}"),
            ("title", "give a 6-word title: {text}"),
        ],
    )  # two steps, the second reads the first
    for label, output in chain.trace:  # show each step
        print(f"  [{label}] {output}")

    print("2. ROUTING: classify, then dispatch")  # section header
    handlers = {
        "refund": lambda t: llm(f"handle refund: {t}"),
        "bug": lambda t: llm(f"handle bug: {t}"),
        "sales": lambda t: llm(f"handle sales: {t}"),
        "default": lambda t: "escalate to human",
    }  # one handler per class, plus a fallback
    for text in (
        "I want my money back",
        "the CLI crashes on ctrl-c",
        "do you offer volume pricing",
    ):  # three different kinds of input
        routed = await route(text, lambda t: llm(f"classify: {t}"), handlers)
        print(f"  [{routed.label}] {routed.output}")

    print("3. PARALLELIZATION: five voters on a yes/no question")  # section header
    vote = await parallel_vote("is this code safe to ship?", llm, n=5)  # five votes
    print(
        f"  winner: {vote.winner}  confidence: {vote.confidence}  counts: {vote.counts}"
    )

    print("4. ORCHESTRATOR-WORKERS: a pool of specialists")  # section header
    task = "review this python change for style and security"  # one task
    workers = [
        Worker(
            "python_reviewer",
            lambda t: "python" in t.lower(),
            lambda t: llm(f"review python: {t}"),
        ),
        Worker(
            "security_reviewer", lambda t: True, lambda t: llm(f"review security: {t}")
        ),
        Worker(
            "style_reviewer",
            lambda t: "style" in t.lower(),
            lambda t: llm(f"review style: {t}"),
        ),
    ]  # each worker has a rule for when it runs
    orchestrated = await orchestrator_workers(
        task,
        workers,
        lambda outs: " | ".join(f"{o.name}: {o.text}" for o in outs),
    )  # run the matching workers and join their output
    print(f"  synth: {orchestrated.final}")

    print("5. EVALUATOR-OPTIMIZER: propose, judge, refine")  # section header

    def proposer(
        task: str, feedback: Optional[str]
    ) -> str:  # writes or rewrites a candidate
        prompt = f"propose: {task}"  # the first prompt
        if feedback:  # later rounds include the judge's comment
            prompt += f" (fix: {feedback})"
        return llm(prompt)  # ask the model

    def evaluator(task: str, candidate: str) -> Tuple[bool, str]:  # judges a candidate
        verdict = llm(f"evaluate: {candidate}")  # ask the model to judge
        return verdict.startswith("PASS"), verdict  # (accepted?, comment)

    refined = await evaluator_optimizer(
        "write a one-line summary of ReAct", proposer, evaluator
    )  # loop until PASS
    for i, it in enumerate(refined.iterations, 1):  # show each round
        print(
            f"  round {i} [{'PASS' if it.passed else 'FAIL'}] {it.candidate}  // {it.judge}"
        )

    print(f"total llm calls across all five patterns: {len(llm.calls)}")  # the cost
    return len(llm.calls)  # tests use this number


def main(
    argv: Optional[List[str]] = None,
) -> int:  # the command line; returns an exit code
    parser = argparse.ArgumentParser(
        description="Stage 17: Anthropic's workflow patterns"
    )
    parser.add_argument(
        "--gateway",
        action="store_true",
        help="label each gateway strategy with its pattern",
    )  # the second mode
    args = parser.parse_args(argv)  # read the options
    if args.gateway:  # show the labels
        print(format_report(gateway_report()))
    else:  # default: the offline demo
        asyncio.run(run_demo())
    return 0  # success


if __name__ == "__main__":  # only when run as a script
    sys.exit(main())  # pass the exit code to the shell
