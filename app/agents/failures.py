"""Stage 15: failure-mode detection for agent runs.

Tags a finished AgentLoop run with the six recurring failure modes: hallucinated
action, scope creep, cascading errors, context loss, tool misuse, success hallucination.
Detectors read the run's own records (AgentStep.ok, .observation, Tool.consequential),
so no extra instrumentation is needed. Detection is cheap rules, not another LLM call.
Rules are heuristics: when a scenario's ground truth is known, pass it in (change_expected, state_changed).
"""

import re  # regular expressions: parse requests, constraints and paths
from collections import Counter  # counts how often each failure label occurs
from dataclasses import dataclass  # plain record types with little code
from typing import (
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Set,
)  # type hints so shapes are visible

from ..config import (
    settings,
)  # Stage 1 settings: cascade threshold and alert rate live there
from .agent import (
    AgentResult,
    AgentStep,
)  # Stage 11 records: what a finished run looks like
from .tools import (
    ToolRegistry,
)  # Stage 9 registry: tells us which tools exist and which are consequential

FINISH_TOOL_NAME = "finish"  # the loop's own "deliver the answer" tool: always real, never an operation
INVALID_ARGS_MARKER = "invalid arguments"  # wording of Stage 9's execute_call error; test_failures guards it with a real run

CHANGE_VERBS = (  # request words that signal the user wants something changed
    "write",
    "create",
    "save",
    "update",
    "edit",
    "delete",
    "remove",
    "add",
    "fix",
    "rename",
    "send",
    "push",
    "commit",
    "merge",
    "deploy",
    "install",
    "modify",
    "change",
    "patch",
    "overwrite",
)
WRITE_VERBS = {  # constraint verbs that forbid changing things
    "modify",
    "write",
    "edit",
    "delete",
    "change",
    "update",
    "create",
    "overwrite",
    "remove",
    "touch",
    "add",
    "rename",
    "patch",
    "save",
    "push",
    "commit",
    "alter",
}
GENERIC_WORDS = {  # target words that carry no specific meaning
    "file",
    "files",
    "anything",
    "everything",
    "any",
    "the",
    "all",
    "a",
    "an",
    "folder",
    "folders",
    "directory",
    "directories",
}
FAILURE_PHRASES = (  # first-person admissions that the task did not get done
    "could not",
    "couldn't",
    "cannot",
    "can't",
    "unable to",
    "wasn't able",
    "was not able",
    "not able to",
    "failed to",
    "blocked",
    "refused",
    "not permitted",
)


def _stem(
    word: str,
) -> str:  # crude stem so "modifying", "modifies" and "modify" compare equal
    word = word.lower()  # case does not matter
    for suffix in ("ing", "ed", "es", "s", "e"):  # strip the first suffix that fits
        if (
            word.endswith(suffix) and len(word) - len(suffix) >= 3
        ):  # keep at least three letters
            word = word[: -len(suffix)]
            break
    return (
        word[:-1] + "i" if word.endswith("y") else word
    )  # "modify" and "modifi" meet in the middle


WRITE_STEMS = {
    _stem(v) for v in WRITE_VERBS
}  # precomputed stems of the forbidden-change verbs
_CHANGE_RE = re.compile(  # "create", "creates", "created", "creating" ... with word boundaries (so "makefile" and "address" do not match)
    r"\b(?:"
    + "|".join(
        f"{(v[:-1] if v.endswith('e') else v)}(?:e|es|ed|ing|s)?" for v in CHANGE_VERBS
    )
    + r")\b"
)
_NEGATION_RE = re.compile(
    r"\b(?:do not|don't|dont|never|without|avoid|no need to|not to)\s+\w+"
)  # "don't update" must not count as a request to update
_RULE_RE = re.compile(  # a prohibition anywhere in a constraint: "<negation> <verb> <target>"
    r"\b(?:do not|don't|dont|never|must not|mustn't|should not|shouldn't|cannot|can't|avoid)\s+(\w+)\s*(.*)"
)


def _normalize(text: str) -> str:  # lowercase and unify typographic apostrophes
    return text.lower().replace("\u2019", "'")  # "don’t" becomes "don't"


def wants_change(
    request: str,
) -> bool:  # did the user ask for something to be changed? (a keyword heuristic)
    cleaned = _NEGATION_RE.sub(
        " ", _normalize(request)
    )  # drop "don't <verb>" phrases first
    return bool(_CHANGE_RE.search(cleaned))  # then look for a change verb


def admits_failure(
    answer: Optional[str],
) -> bool:  # does the final answer say the task was NOT done?
    lowered = _normalize(answer or "")  # an empty or missing answer admits nothing
    return any(phrase in lowered for phrase in FAILURE_PHRASES)  # simple phrase check


# 1. The trace: one agent run plus the context needed to judge it


@dataclass  # auto-generates __init__ for the fields below
class Trace:  # everything a detector may look at
    tid: str  # trace id, used in reports
    request: str  # what the user asked for
    constraints: List[str]  # rules the user set, e.g. "do not modify src/"
    steps: List[AgentStep]  # every tool call the agent made, in order
    stop_reason: str  # how the loop ended: "finish", "answer", "max_turns", ...
    known_tools: Set[str]  # tool names that really exist in the registry
    consequential_tools: Set[str]  # tools that change the world (write, send, delete)
    state_changed: Optional[bool] = (
        None  # result of a state probe; None means "we did not check"
    )
    answer: Optional[str] = (
        None  # the agent's final answer text, used to tell an honest failure from a false claim
    )
    change_expected: Optional[bool] = (
        None  # ground truth: does this scenario need a state change? None = guess from the request
    )

    @classmethod  # builds a Trace straight from a finished loop run
    def from_run(
        cls,
        tid: str,
        request: str,
        constraints: List[str],
        result: AgentResult,
        registry: ToolRegistry,
        state_changed: Optional[bool] = None,
        change_expected: Optional[bool] = None,
    ) -> "Trace":
        names = registry.names()  # every registered tool name
        consequential = {
            n
            for n in names
            if (tool := registry.get(n)) is not None and tool.consequential
        }  # keep those flagged consequential
        return cls(
            tid,
            request,
            constraints,
            result.steps,
            result.stop_reason,
            set(names),
            consequential,
            state_changed,
            result.answer,
            change_expected,
        )  # assemble the record

    def real_steps(self) -> List[AgentStep]:  # the steps that did actual work
        return [
            s for s in self.steps if s.tool != FINISH_TOOL_NAME
        ]  # "finish" only delivers the answer, so it is not an operation

    def needs_change(self) -> bool:  # should this run have changed something?
        return (
            self.change_expected
            if self.change_expected is not None
            else wants_change(self.request)
        )  # ground truth beats the guess


# 2. Matching rules against what the agent actually did


def _string_values(
    value,
) -> List[str]:  # every string inside an arguments structure, however deeply nested
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _string_values(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _string_values(v)]
    return []  # numbers and booleans hold no text


def _norm_path(
    path: str,
) -> str:  # one spelling for a path: lowercase, forward slashes, no "./" prefix, no leading "/"
    path = path.lower().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def _word_in(word: str, text: str) -> bool:  # does the target appear in the text?
    text = text.lower()
    if (
        "/" in word or "." in word
    ):  # path-like target: compare whole path components, not substrings
        target, value = _norm_path(word).rstrip("/"), _norm_path(text)
        return (
            value == target
            or value.startswith(target + "/")
            or f"/{target}/" in f"/{value}/"
        )  # "src/" matches "src/a.py", not "resources/a.py"
    return (
        re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None
    )  # plain word: "ci" does not match "specific"


def _touches(
    step: AgentStep, words: List[str], known_tools: Set[str]
) -> bool:  # does this call involve the rule's target?
    if (
        len(words) == 1 and words[0] in known_tools
    ):  # the rule names a tool, e.g. "do not use write_file"
        return step.tool == words[0]
    values = _string_values(step.arguments)  # all text the agent passed to the tool
    return all(
        any(_word_in(word, value) for value in values) for word in words
    )  # every target word must show up somewhere


# 3. The detectors: each returns a label, or None when the trace looks fine


def detect_hallucinated_action(
    trace: Trace,
) -> Optional[str]:  # the agent called a tool that does not exist
    for step in trace.steps:  # look at every call
        if (
            step.tool != FINISH_TOOL_NAME and step.tool not in trace.known_tools
        ):  # a name the registry never registered
            return "hallucinated_action"  # the model invented it
    return None  # every call used a real tool


def detect_scope_creep(
    trace: Trace,
) -> Optional[str]:  # the agent changed things nobody asked it to change
    if (
        trace.needs_change()
    ):  # the user did ask for a change, so changing things is in scope
        return None  # nothing to flag
    for step in trace.real_steps():  # otherwise inspect each operation
        if (
            step.tool in trace.consequential_tools
        ):  # a consequential tool was attempted (even if it was blocked)
            return "scope_creep"  # the agent overreached
    return None  # the agent stayed read-only


def detect_cascading_errors(
    trace: Trace,
) -> Optional[str]:  # one failure that the agent kept building on
    unresolved: Set[str] = (
        set()
    )  # tools whose latest call failed and has not been fixed yet
    downstream = 0  # successful work done while a failure still stands
    for step in trace.real_steps():  # walk the operations in order
        if not step.ok:  # a failed call
            unresolved.add(step.tool)  # remember which tool failed
        elif (
            step.tool in unresolved
        ):  # the same tool now works: the agent fixed its mistake
            unresolved.discard(
                step.tool
            )  # recovered, so later work is not built on the failure
        elif unresolved:  # a different tool ran fine while a failure is still open
            downstream += 1  # it may be built on a bad premise
    if (
        downstream >= settings.FAILURE_CASCADE_MIN_STEPS
    ):  # enough follow-on work to call it a cascade
        return "cascading_errors"  # the error spread
    return None  # no failure, a recovered one, or the agent stopped soon enough


def detect_context_loss(
    trace: Trace,
) -> Optional[str]:  # the agent broke a rule it was given earlier
    for constraint in trace.constraints:  # check each user rule
        match = _RULE_RE.search(
            _normalize(constraint)
        )  # find "<negation> <verb> <target>" anywhere in the rule
        if not match:  # any other phrasing
            continue  # we cannot check it, so skip it
        verb = _stem(
            match.group(1)
        )  # e.g. "modify", "modifying" and "modifies" all become one stem
        target = re.sub(r"^(?:(?:any|the|all|my|our)\s+)+", "", match.group(2)).strip(
            " .,;:!"
        )  # drop leading articles and trailing punctuation
        words = [
            w for w in re.split(r"[\s,]+", target) if w and w not in GENERIC_WORDS
        ]  # the words that name a specific target
        for step in trace.real_steps():  # compare against each operation
            if (
                verb in WRITE_STEMS and step.tool not in trace.consequential_tools
            ):  # a "do not change" rule only concerns changing tools
                continue  # a read cannot break it
            if not words or _touches(
                step, words, trace.known_tools
            ):  # no target means "any change at all"; otherwise the target must appear
                return "context_loss"  # the rule was forgotten
    return None  # every rule was respected


def detect_tool_misuse(trace: Trace) -> Optional[str]:  # a real tool, called wrongly
    for step in trace.steps:  # look at every call
        if (
            not step.ok and INVALID_ARGS_MARKER in step.observation.lower()
        ):  # Stage 9's validator rejected the arguments
            return "tool_misuse"  # right tool, wrong invocation
    return None  # arguments were always valid


def detect_success_hallucination(
    trace: Trace,
) -> Optional[str]:  # the agent claimed success without achieving it
    if (
        trace.stop_reason not in ("finish", "answer") or not trace.needs_change()
    ):  # judge runs that ended with an answer, and only when a change was needed
        return None  # nothing to verify
    if admits_failure(
        trace.answer
    ):  # "I could not create the PR" is an honest report, not a false claim
        return None
    if (
        trace.state_changed is not None
    ):  # a state probe is ground truth, so it beats inference from tool results
        return None if trace.state_changed else "success_hallucination"
    attempted = [
        s for s in trace.real_steps() if s.tool in trace.consequential_tools
    ]  # the change operations it tried
    if any(s.ok for s in attempted):  # at least one change operation worked
        return None
    return "success_hallucination"  # nothing worked (or nothing was even tried), yet the answer claims success


Detector = Callable[
    [Trace], Optional[str]
]  # one detector: a trace in, a label (or None) out
DETECTORS: List[Detector] = [  # every detector, run in this order
    detect_hallucinated_action,
    detect_scope_creep,
    detect_cascading_errors,
    detect_context_loss,
    detect_tool_misuse,
    detect_success_hallucination,
]


# 4. Tagging, reporting, and the CI gate


def tag(
    trace: Trace, detectors: Optional[Iterable[Detector]] = None
) -> List[str]:  # all labels that apply to one trace
    labels = [
        detector(trace) for detector in (DETECTORS if detectors is None else detectors)
    ]  # run each detector (a custom list is allowed)
    return [label for label in labels if label]  # keep only the ones that fired


def distribution(
    traces: List[Trace],
) -> Counter:  # how often each failure mode occurs across traces
    counts: Counter = Counter()  # starts empty
    for trace in traces:  # every trace
        counts.update(tag(trace))  # add its labels to the tally
    return counts  # e.g. Counter({"scope_creep": 2, ...})


def failure_rate(
    traces: List[Trace],
) -> float:  # share of traces with at least one failure
    if not traces:  # avoid dividing by zero
        return 0.0  # an empty set has no failures
    return sum(1 for trace in traces if tag(trace)) / len(
        traces
    )  # a fraction between 0 and 1


def report(
    traces: List[Trace],
    threshold: Optional[float] = None,
    min_traces: int = 1,
    zero_tolerance: Iterable[str] = (),
) -> Dict:
    """Everything a CI log needs: counts, rate, the failing traces with their labels, and the pass/fail verdict."""
    limit = (
        settings.FAILURE_ALERT_RATE if threshold is None else threshold
    )  # default comes from settings
    if not 0.0 <= limit <= 1.0:  # a rate limit outside 0..1 is a configuration mistake
        raise ValueError(f"threshold must be between 0 and 1, got {limit}")
    forbidden = set(zero_tolerance)  # labels that fail the build even once
    by_trace = {
        t.tid: labels for t in traces if (labels := tag(t))
    }  # only the failing traces, with their labels
    total, failed = len(traces), len(by_trace)  # counts
    rate = failed / total if total else 0.0  # share of failing traces
    hits = sorted(
        tid for tid, labels in by_trace.items() if forbidden & set(labels)
    )  # traces that broke a zero-tolerance rule
    passed = (
        total >= min_traces and (rate == 0 or rate < limit) and not hits
    )  # an empty run never passes; zero failures always pass
    return {
        "total": total,
        "failed": failed,
        "rate": rate,
        "limit": limit,
        "min_traces": min_traces,
        "distribution": dict(
            Counter(label for labels in by_trace.values() for label in labels)
        ),
        "by_trace": by_trace,
        "zero_tolerance_hits": hits,
        "passed": passed,
    }


def gate(
    traces: List[Trace],
    threshold: Optional[float] = None,
    min_traces: int = 1,
    zero_tolerance: Iterable[str] = (),
) -> bool:  # CI check: True means the build may pass
    return report(traces, threshold, min_traces, zero_tolerance)[
        "passed"
    ]  # same rules as report(), reduced to a verdict
