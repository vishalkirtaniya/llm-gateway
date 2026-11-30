"""Stage 16 (Phase 11, Lesson 17): which agent framework fits which problem shape.

A table-driven decision tree. Describe a task as a Problem, get back a Recommendation: the framework, a one-sentence
reason, how confident the tree is, which other frameworks also fit, and the cautions the lesson attaches to it.
The tradeoff claims are the lesson's snapshot of the frameworks; verify them against current docs before a real decision.

Run:
    python -m app.frameworks.picker --json '{"has_roles": true, "total_llm_calls": 4}'
    python -m app.frameworks.picker --ask        # answer the questions one by one
    python -m app.frameworks.picker --gateway    # classify this project's own components
"""

import argparse  # command-line options
import json  # JSON in and out
import sys  # exit codes
from dataclasses import (
    dataclass,
    fields,
)  # plain record types, and a way to list a record's field names
from typing import (
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)  # type hints so shapes are visible

PLAIN, LANGGRAPH, CREWAI, AUTOGEN, AGNO = (
    "plain python",
    "langgraph",
    "crewai",
    "autogen",
    "agno",
)  # the five possible answers
FRAMEWORKS = (
    PLAIN,
    LANGGRAPH,
    CREWAI,
    AUTOGEN,
    AGNO,
)  # every framework the tree may return
TINY_MAX_CALLS = 2  # at or below this many LLM calls (and no structure), a framework is pure overhead
MAX_LLM_CALLS = 10_000  # a sanity cap: more than this is almost certainly a typo
_FLAG_FIELDS = (  # the yes/no questions about a problem
    "has_typed_state",
    "has_roles",
    "has_dialogue",
    "has_parallel_fanout",
    "needs_resume",
    "needs_human_interrupt",
    "needs_session_memory",
)


# 1. The question and the answer


@dataclass(frozen=True)  # frozen: a Problem cannot be changed after it is described
class Problem:  # shape descriptor for an agentic task
    has_typed_state: bool = False  # an explicit state schema that steps read and write
    has_roles: bool = (
        False  # specialists with distinct goals (researcher, writer, editor)
    )
    has_dialogue: bool = (
        False  # agents talk to each other and the next speaker emerges from the chat
    )
    has_parallel_fanout: bool = False  # the same step runs over N items at once
    needs_resume: bool = False  # the run must continue after the process restarts
    needs_human_interrupt: bool = False  # a person approves or edits something mid-run
    total_llm_calls: int = 1  # roughly how many model calls one run makes
    needs_session_memory: bool = False  # durable per-user memory across sessions

    def __post_init__(
        self,
    ) -> (
        None
    ):  # runs after construction: reject nonsense instead of silently misclassifying it
        for name in _FLAG_FIELDS:  # every yes/no field must be a real boolean
            value = getattr(self, name)
            if not isinstance(
                value, bool
            ):  # "no" and 0 are truthy or falsy by accident, so refuse them
                raise ValueError(f"{name} must be true or false, got {value!r}")
        calls = self.total_llm_calls
        if (
            isinstance(calls, bool)
            or not isinstance(calls, int)
            or not 0 <= calls <= MAX_LLM_CALLS
        ):  # bool is an int in Python, so exclude it
            raise ValueError(
                f"total_llm_calls must be a whole number from 0 to {MAX_LLM_CALLS}, got {calls!r}"
            )

    @classmethod  # build a Problem from parsed JSON
    def from_dict(cls, data: object) -> "Problem":
        if not isinstance(data, dict):  # the top level must be an object
            raise ValueError(
                'a problem must be a JSON object such as {"has_roles": true}'
            )
        known = {f.name for f in fields(cls)}  # the valid field names
        unknown = sorted(
            set(data) - known
        )  # typos like "has_role" must not be silently ignored
        if unknown:
            raise ValueError(
                f"unknown field(s) {unknown}; valid fields: {sorted(known)}"
            )
        return cls(**data)  # __post_init__ validates the values


@dataclass(frozen=True)  # the tree's answer
class Recommendation:
    framework: str  # one of FRAMEWORKS
    reason: str  # one sentence explaining the choice
    confidence: str = "high"  # "high", "medium" (other frameworks also fit) or "low" (no strong signal)
    alternatives: Tuple[str, ...] = ()  # other frameworks that also fit this shape
    cautions: Tuple[str, ...] = ()  # known weak spots of the choice for THIS problem
    rule: str = ""  # which rule of the tree decided

    def to_dict(self) -> dict:  # plain data for JSON output
        return {
            "framework": self.framework,
            "reason": self.reason,
            "confidence": self.confidence,
            "alternatives": list(self.alternatives),
            "cautions": list(self.cautions),
            "rule": self.rule,
        }


# 2. The rules (checked in order; the first that applies decides)


@dataclass(frozen=True)  # one row of the decision table
class Rule:
    name: str  # short id, shown in explanations
    framework: str  # what the rule recommends
    applies: Callable[[Problem], bool]  # does this rule fit the problem?
    reason: str  # the one-sentence justification
    exclusive: bool = False  # True: this answer has no sensible alternatives
    is_fallback: bool = False  # True: nothing more specific matched
    primary_only: bool = False  # True: never listed as an alternative to another answer


def _tiny(p: Problem) -> bool:  # a short, structure-free task
    return p.total_llm_calls <= TINY_MAX_CALLS and not any(
        (
            p.has_roles,
            p.has_dialogue,
            p.needs_resume,
            p.has_parallel_fanout,
            p.needs_human_interrupt,
        )
    )


def _durable(p: Problem) -> bool:  # needs that only a checkpointed graph covers
    return p.needs_resume or p.needs_human_interrupt or p.has_parallel_fanout


def _dialogue(p: Problem) -> bool:  # a chat-shaped problem
    return p.has_dialogue and not p.has_typed_state


def _roles(p: Problem) -> bool:  # an org-chart-shaped problem
    return p.has_roles and not p.has_typed_state


def _session(p: Problem) -> bool:  # one agent with memory
    return p.needs_session_memory and not p.has_roles and not p.has_dialogue


def _typed(p: Problem) -> bool:  # state is the core of the problem
    return p.has_typed_state


def _always(p: Problem) -> bool:  # matches anything
    return True


RULES: Tuple[Rule, ...] = (  # the whole tree, in priority order
    Rule(
        "tiny",
        PLAIN,
        _tiny,
        "Two or fewer LLM calls and no roles, dialogue, fan-out, resume or approval needs: a framework is pure overhead, so write plain Python.",
        exclusive=True,
        primary_only=True,
    ),
    Rule(
        "durable",
        LANGGRAPH,
        _durable,
        "Typed state, a checkpointer, interrupts and Send fan-out are only first-class in LangGraph.",
        exclusive=True,
    ),
    Rule(
        "dialogue",
        AUTOGEN,
        _dialogue,
        "Proposer-critic or teacher-student dialogue is AutoGen's native shape; GroupChat selects speakers without hand-wiring.",
    ),
    Rule(
        "roles",
        CREWAI,
        _roles,
        "Specialist roles with a short sequential or hierarchical plan are cheapest to express in CrewAI.",
    ),
    Rule(
        "session",
        AGNO,
        _session,
        "Single agent with tools and persistent session memory; Agno's storage drivers are built in.",
    ),
    Rule(
        "typed_state",
        LANGGRAPH,
        _typed,
        "Typed state is LangGraph's core abstraction; map your TypedDict onto a StateGraph.",
    ),
    Rule(
        "fallback",
        LANGGRAPH,
        _always,
        "Default for multi-step agents with any uncertainty about future state or branching needs.",
        exclusive=True,
        is_fallback=True,
        primary_only=True,
    ),
)


def _cautions(
    p: Problem, framework: str
) -> Tuple[str, ...]:  # the lesson's "worst fit" notes, applied to this problem
    notes: List[str] = []
    if framework == PLAIN:
        if p.needs_session_memory:
            notes.append("Persist the session yourself; a SQLite table is enough.")
        if p.has_typed_state:
            notes.append(
                "Model the state with a dataclass or a Pydantic model; no framework is needed for this."
            )
        if p.total_llm_calls == 0:
            notes.append("There are no LLM calls at all: this is ordinary code.")
    elif framework == CREWAI:
        if p.needs_resume or p.needs_session_memory:
            notes.append(
                "CrewAI has no durable per-crew store out of the box; add your own if the crew must survive a restart or remember users."
            )
    elif framework == AUTOGEN:
        notes.append(
            "The default GroupChat speaker selection spends LLM tokens every turn; set an explicit speaker_selection_method when cost matters."
        )
        if p.needs_session_memory:
            notes.append(
                "AutoGen persists conversation transcripts, not arbitrary workflow state; anything else needs your own adapter."
            )
    elif framework == AGNO:
        if p.has_typed_state:
            notes.append(
                "Agno stores conversation sessions and memories, not typed workflow state; if you need per-field reducers or checkpoints, LangGraph fits better."
            )
    elif framework == LANGGRAPH:
        if p.has_roles or p.has_dialogue:
            notes.append(
                "LangGraph makes you name every transition up front; keep loose role- or chat-shaped parts inside single nodes or subgraphs."
            )
    return tuple(notes)


def recommend(p: Problem) -> Recommendation:  # walk the table and build the answer
    applicable = [
        rule for rule in RULES if rule.applies(p)
    ]  # the fallback always applies, so this is never empty
    primary = applicable[0]  # the first applicable rule decides
    alternatives: List[str] = []  # other frameworks that also fit
    if not primary.exclusive:  # some answers have no sensible alternative
        for rule in applicable[1:]:
            if (
                rule.primary_only
                or rule.framework == primary.framework
                or rule.framework in alternatives
            ):
                continue  # skip answers that are not alternatives, duplicates and the primary itself
            alternatives.append(rule.framework)
    confidence = (
        "low" if primary.is_fallback else ("medium" if alternatives else "high")
    )
    cautions = list(_cautions(p, primary.framework))
    if (
        primary.is_fallback
    ):  # the lesson's rule: do not reach for a framework before you can draw the shape
        cautions.insert(
            0,
            "No strong signal: sketch the graph, the org chart, the chat or the single agent first; if you cannot, plain Python may be enough.",
        )
    return Recommendation(
        primary.framework,
        primary.reason,
        confidence,
        tuple(alternatives),
        tuple(cautions),
        primary.name,
    )


def explain(
    p: Problem,
) -> List[
    Tuple[str, bool, bool]
]:  # (rule name, does it apply, is it the one that decided) for every rule
    chosen = recommend(p).rule
    return [(rule.name, rule.applies(p), rule.name == chosen) for rule in RULES]


# 3. Applying the lesson to this project


GATEWAY_COMPONENTS: Dict[
    str, Problem
] = {  # illustrative: how the tree classifies the pieces we built from scratch
    "Stages 1-8: question -> LLM -> optional JSON": Problem(
        total_llm_calls=2, needs_session_memory=True
    ),
    "Stage 9: approval gate for state-changing tools": Problem(
        needs_human_interrupt=True, total_llm_calls=6
    ),
    "Stage 11 + 14: agent loop with paged memory": Problem(
        needs_session_memory=True, total_llm_calls=8
    ),
    "Stage 13: plan, run parallel waves, solve": Problem(
        has_typed_state=True, has_parallel_fanout=True, total_llm_calls=3
    ),
    "Stage 15: failure-mode checks (rules, no LLM)": Problem(total_llm_calls=0),
}


def gateway_report() -> List[
    Tuple[str, Recommendation]
]:  # one recommendation per component
    return [(name, recommend(problem)) for name, problem in GATEWAY_COMPONENTS.items()]


# 4. Command line


def format_recommendation(r: Recommendation) -> str:  # a human-readable answer
    lines = [
        f"{r.framework}  (confidence: {r.confidence}, rule: {r.rule})",
        f"  why: {r.reason}",
    ]
    if r.alternatives:
        lines.append(f"  also fits: {', '.join(r.alternatives)}")
    lines.extend(f"  caution: {note}" for note in r.cautions)
    return "\n".join(lines)


def _ask_bool(
    prompt: str, input_fn: Callable[[str], str], output_fn: Callable[[str], None]
) -> bool:  # a yes/no question, repeated until it is understood
    while True:
        answer = input_fn(f"{prompt} [y/N] ").strip().lower()
        if answer in ("", "n", "no"):
            return False
        if answer in ("y", "yes"):
            return True
        output_fn("Please answer y or n.")


def _ask_calls(
    input_fn: Callable[[str], str], output_fn: Callable[[str], None]
) -> int:  # a whole number, repeated until it is valid
    while True:
        raw = input_fn("Approx LLM calls per run? [1] ").strip() or "1"
        if raw.isdigit() and int(raw) <= MAX_LLM_CALLS:
            return int(raw)
        output_fn(f"Please enter a whole number from 0 to {MAX_LLM_CALLS}.")


def run_interactive(
    input_fn: Callable[[str], str] = input, output_fn: Callable[[str], None] = print
) -> Recommendation:
    typed = _ask_bool(
        "Typed state / explicit state schema?", input_fn, output_fn
    )  # the questions, in the lesson's order
    roles = _ask_bool("Specialist roles with distinct goals?", input_fn, output_fn)
    dialogue = _ask_bool(
        "Multi-agent dialogue (speaker order emerges from the chat)?",
        input_fn,
        output_fn,
    )
    fanout = _ask_bool("Parallel fan-out across N sub-workers?", input_fn, output_fn)
    resume = _ask_bool("Must resume after a process restart?", input_fn, output_fn)
    interrupt = _ask_bool("Needs human approval mid-run?", input_fn, output_fn)
    calls = _ask_calls(input_fn, output_fn)
    memory = _ask_bool("Needs durable per-user session memory?", input_fn, output_fn)
    return recommend(
        Problem(typed, roles, dialogue, fanout, resume, interrupt, calls, memory)
    )


def main(
    argv: Optional[Sequence[str]] = None,
) -> int:  # returns an exit code: 0 ok, 2 bad input, 130 cancelled
    parser = argparse.ArgumentParser(
        description="Recommend an agent framework for a problem shape."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--ask", action="store_true", help="answer the questions interactively"
    )
    mode.add_argument(
        "--json",
        metavar="PROBLEM",
        help='a problem as JSON, e.g. \'{"has_roles": true, "total_llm_calls": 4}\'',
    )
    mode.add_argument(
        "--gateway", action="store_true", help="classify this project's own components"
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="with --json: also show which rules were checked",
    )
    args = parser.parse_args(argv)
    try:
        if args.ask:
            print(json.dumps(run_interactive().to_dict(), indent=2))
        elif args.json is not None:
            problem = Problem.from_dict(json.loads(args.json))
            result = recommend(problem).to_dict()
            if args.trace:
                result["rules_checked"] = [
                    {"rule": n, "applies": a, "chosen": c}
                    for n, a, c in explain(problem)
                ]
            print(json.dumps(result, indent=2))
        elif args.gateway:
            for name, rec in gateway_report():
                print(f"{name}\n  -> {format_recommendation(rec)}\n")
        else:
            parser.print_help()
    except (ValueError, json.JSONDecodeError) as exc:  # bad JSON or an invalid problem
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (EOFError, KeyboardInterrupt):  # the user closed the input or pressed Ctrl+C
        print("cancelled", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
