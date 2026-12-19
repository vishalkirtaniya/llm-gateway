"""Stage 26 - Role specialization: planner, executor, critic, verifier.

Different jobs, different tools, strict I/O schemas:

    planner    wish  -> Spec (signature, tests; holds private facts)
    executor   Spec  -> Artifact (code); asks the planner instead of inventing
    critic     Artifact -> CriticReport      subjective, read-only, can be fooled
    verifier   Artifact -> CheckReport       deterministic code, cannot be fooled

The lesson's load-bearing rule is enforced by the builder, not by hope:
`build_pipeline` refuses a roster with no deterministic (kind="code") check.
Generated code is never `exec`'d in this process: it is AST-screened, then run
in an isolated subprocess with a wall-clock timeout.

Run:  python -m app.adv_frameworks.roles
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from ..config import settings

# 1. Role I/O schemas (frozen: a role cannot edit another role's output)


@dataclass(frozen=True)
class Spec:
    task_name: str
    signature: str
    description: str  # what the executor is allowed to read
    tests: Tuple[Tuple[tuple, int], ...]
    facts: Dict[str, str] = field(
        default_factory=dict, hash=False, compare=False
    )  # planner-private details


@dataclass(frozen=True)
class Artifact:
    code: str


@dataclass(frozen=True)
class CriticReport:
    approved: bool
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckReport:
    name: str
    passed: bool
    failures: Tuple[str, ...] = ()  # evidence, not opinion


class NeedInfo(Exception):
    """Communicative dehallucination: the executor asks instead of guessing."""

    def __init__(self, key: str, question: str):
        super().__init__(question)
        self.key, self.question = key, question


class AllLLMError(ValueError):
    """The MAST anti-pattern: every role is an opinion, no check is code."""


# 2. Deterministic checks: static screen + isolated runtime

_ALLOWED = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Store,
    ast.IfExp,
    ast.Tuple,
    ast.List,
    ast.Subscript,
    ast.Slice,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)
_SAFE_CALLS = {
    "min",
    "max",
    "abs",
    "sum",
    "len",
    "range",
    "int",
    "float",
    "str",
    "bool",
    "sorted",
}


def screen(code: str) -> List[str]:
    """Reject anything outside a tiny arithmetic subset BEFORE any execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc.msg}"]
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            problems.append(f"disallowed syntax: {type(node).__name__}")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            problems.append(f"disallowed name: {node.id}")
        elif isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Name)
            and (node.func.id in _SAFE_CALLS or node.func.id in _defined(tree))
        ):
            problems.append("disallowed call")
    return sorted(set(problems))


def _defined(tree: ast.AST) -> set:
    return {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


_RUNNER = """
import builtins, json, sys
job = json.load(sys.stdin)
safe = {k: getattr(builtins, k) for k in job["builtins"]}
ns = {"__builtins__": safe}
exec(job["code"], ns, ns)
fn = ns.get(job["name"])
out = []
for args in job["calls"]:
    try:
        out.append({"got": fn(*args)})
    except Exception as exc:
        out.append({"error": type(exc).__name__ + ": " + str(exc)})
print(json.dumps(out))
"""


def runtime_check(spec: Spec, art: Artifact) -> CheckReport:
    bad = screen(art.code)
    if bad:
        return CheckReport(
            "runtime", False, tuple(f"blocked before running: {b}" for b in bad)
        )
    job = {
        "code": art.code,
        "name": spec.task_name,
        "calls": [list(a) for a, _ in spec.tests],
        "builtins": sorted(_SAFE_CALLS),
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER],
            input=json.dumps(job),
            capture_output=True,
            text=True,
            timeout=settings.ROLE_VERIFY_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return CheckReport(
            "runtime", False, (f"timed out after {settings.ROLE_VERIFY_TIMEOUT_S}s",)
        )
    if proc.returncode != 0:
        last = proc.stderr.strip().splitlines()[-1:] or ["crashed"]
        return CheckReport("runtime", False, (f"code failed to load: {last[0]}",))
    results = json.loads(proc.stdout)
    failures = []
    for (args, expected), res in zip(spec.tests, results):
        if "error" in res:
            failures.append(f"call {args} raised {res['error']}")
        elif res["got"] != expected:
            failures.append(f"call {args}: expected {expected}, got {res['got']}")
    return CheckReport("runtime", not failures, tuple(failures))


def static_check(spec: Spec, art: Artifact) -> CheckReport:
    """Cheap structural facts the runtime test cannot see (exercise 1)."""
    try:
        tree = ast.parse(art.code)
    except SyntaxError as exc:
        return CheckReport("static", False, (f"syntax error: {exc.msg}",))
    fns = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == spec.task_name
    ]
    if not fns:
        return CheckReport("static", False, (f"no function named {spec.task_name}",))
    fn = fns[0]
    failures = []
    if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)):
        failures.append("function never returns a value")
    want = spec.signature.split("(")[1].split(")")[0].count(":")
    if len(fn.args.args) != want:
        failures.append(f"takes {len(fn.args.args)} argument(s), spec says {want}")
    return CheckReport("static", not failures, tuple(failures))


# 3. The critic: opinionated, read-only, pattern-matching (a stand-in for an LLM reviewer)


def pattern_critic(spec: Spec, art: Artifact) -> CriticReport:
    notes = []
    if "def" not in art.code:
        notes.append("missing def statement")
    if "return" not in art.code:
        notes.append("missing return")
    if spec.task_name not in art.code:
        notes.append(f"function name does not match spec '{spec.task_name}'")
    return CriticReport(not notes, tuple(notes))


# 4. Roster, with the anti-pattern guard


@dataclass(frozen=True)
class Check:
    name: str
    fn: Callable[[Spec, Artifact], CheckReport]
    kind: str  # "code" = deterministic, "llm" = opinion


DEFAULT_CHECKS = (
    Check("static", static_check, "code"),
    Check("runtime", runtime_check, "code"),
)


@dataclass
class Outcome:
    status: str  # shipped | escalated | needs_info
    artifact: Optional[Artifact]
    attempts: int
    clarifications: Dict[str, str]
    trace: List[str]
    verifier_runs: int = 0


@dataclass
class Pipeline:
    planner: Callable[[str], Spec]
    executor: Callable[[Spec, List[str], Dict[str, str]], Artifact]
    critic: Callable[[Spec, Artifact], CriticReport]
    checks: Tuple[Check, ...]
    max_revisions: int


def build_pipeline(
    planner, executor, critic=pattern_critic, checks=DEFAULT_CHECKS, max_revisions=None
) -> Pipeline:
    if not any(c.kind == "code" for c in checks):
        raise AllLLMError(
            "at least one verifier must be deterministic code, not an LLM"
        )
    revs = settings.ROLE_MAX_REVISIONS if max_revisions is None else max_revisions
    return Pipeline(planner, executor, critic, tuple(checks), revs)


def clarify(spec: Spec, key: str) -> Optional[str]:
    """The planner answers from facts it holds. If it does not know, nobody invents."""
    return spec.facts.get(key)


MAX_CLARIFICATIONS = 3


def run(pipe: Pipeline, wish: str) -> Outcome:
    spec = pipe.planner(wish)
    trace = [f"planner: {spec.signature}"]
    feedback: List[str] = []
    answers: Dict[str, str] = {}
    verifier_runs = 0
    for attempt in range(1, pipe.max_revisions + 2):
        art = None
        for _ in range(MAX_CLARIFICATIONS + 1):
            try:
                art = pipe.executor(spec, feedback, answers)
                break
            except NeedInfo as need:
                reply = clarify(spec, need.key)
                trace.append(f"executor asks planner: {need.question}")
                if reply is None:
                    trace.append("planner does not know -> escalate, not invent")
                    return Outcome(
                        "needs_info", None, attempt, answers, trace, verifier_runs
                    )
                answers[need.key] = reply
                trace.append(f"planner answers: {reply}")
        if art is None:
            return Outcome("needs_info", None, attempt, answers, trace, verifier_runs)
        trace.append(f"executor attempt {attempt}")
        review = pipe.critic(spec, art)  # cheap first
        trace.append(
            f"critic: {'approved' if review.approved else 'rejected ' + str(list(review.notes))}"
        )
        if not review.approved:
            feedback = list(review.notes)
            continue
        failed: List[str] = []
        for check in pipe.checks:  # slow, objective second
            verifier_runs += 1
            report = check.fn(spec, art)
            trace.append(
                f"verifier[{check.name}]: {'pass' if report.passed else 'FAIL ' + str(list(report.failures))}"
            )
            failed += list(report.failures)
        if not failed:
            return Outcome("shipped", art, attempt, answers, trace, verifier_runs)
        feedback = failed
    trace.append(f"revision budget ({pipe.max_revisions}) spent -> human")
    return Outcome(
        "escalated", None, pipe.max_revisions + 1, answers, trace, verifier_runs
    )


# 5. Planner and executors for the demo


def planner(wish: str) -> Spec:
    if "capped" in wish:
        return Spec(
            "add_capped",
            "add_capped(a: int, b: int) -> int",
            wish,
            (((1, 2), 3), ((60, 70), 100), ((-5, 5), 0)),
            facts={"cap": "100"},
        )
    return Spec(
        "add_two",
        "add_two(a: int, b: int) -> int",
        wish,
        (((1, 2), 3), ((10, 20), 30), ((-5, 5), 0)),
    )


def executor_correct(spec, feedback, answers):
    return Artifact("def add_two(a, b):\n    return a + b\n")


def executor_buggy(spec, feedback, answers):
    return Artifact("def add_two(a, b):\n    return a * b\n")


def executor_learns(spec, feedback, answers):
    """Wrong first, right once it has been told what failed."""
    return (
        executor_correct(spec, feedback, answers)
        if feedback
        else executor_buggy(spec, feedback, answers)
    )


def executor_asks(spec, feedback, answers):
    if "cap" not in answers:
        raise NeedInfo("cap", "what is the maximum allowed result?")
    return Artifact(
        f"def add_capped(a, b):\n    return min(a + b, {int(answers['cap'])})\n"
    )


def executor_guesses(spec, feedback, answers):
    return Artifact("def add_capped(a, b):\n    return min(a + b, 10)\n")


def executor_asks_unknown(spec, feedback, answers):
    raise NeedInfo("currency", "which currency?")


def demo() -> None:
    wish = "A function that returns the sum of two integers."
    for label, ex, w in [
        ("correct executor", executor_correct, wish),
        ("buggy executor (plausible, wrong)", executor_buggy, wish),
        ("executor that learns from feedback", executor_learns, wish),
        (
            "executor that asks before guessing",
            executor_asks,
            "sum of two integers, capped",
        ),
        (
            "executor that guesses the cap",
            executor_guesses,
            "sum of two integers, capped",
        ),
    ]:
        out = run(build_pipeline(planner, ex), w)
        print(
            f"\n=== {label}: {out.status.upper()} after {out.attempts} attempt(s) ==="
        )
        for line in out.trace:
            print("  " + line)
    print("\nanti-pattern guard:")
    try:
        build_pipeline(
            planner,
            executor_buggy,
            checks=(Check("vibes", lambda s, a: CheckReport("vibes", True), "llm"),),
        )
    except AllLLMError as exc:
        print(f"  refused: {exc}")


def main(argv: Optional[List[str]] = None) -> int:
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
