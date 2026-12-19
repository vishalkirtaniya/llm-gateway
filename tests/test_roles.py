"""Stage 26 checks - run: python tests/test_roles.py"""

import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.adv_frameworks.roles import (
    AllLLMError,
    Artifact,
    Check,
    CheckReport,
    CriticReport,
    build_pipeline,
    executor_asks,
    executor_asks_unknown,
    executor_buggy,
    executor_correct,
    executor_guesses,
    executor_learns,
    pattern_critic,
    planner,
    run,
    runtime_check,
    screen,
    static_check,
)

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"ok {passed}: {name}")


WISH = "A function that returns the sum of two integers."
CAPPED = "sum of two integers, capped"
spec = planner(WISH)

ok = run(build_pipeline(planner, executor_correct), WISH)
check(
    "a correct artifact ships on the first attempt",
    ok.status == "shipped" and ok.attempts == 1,
)

check(
    "the critic is fooled by plausible wrong code",
    pattern_critic(spec, executor_buggy(spec, [], {})).approved,
)
bug = run(build_pipeline(planner, executor_buggy), WISH)
check(
    "the deterministic verifier blocks what the critic approved",
    bug.status == "escalated" and bug.artifact is None,
)
check(
    "the evidence names the failing call",
    any("expected 3, got 2" in line for line in bug.trace),
)

try:
    build_pipeline(
        planner,
        executor_buggy,
        checks=(Check("vibes", lambda s, a: CheckReport("vibes", True), "llm"),),
    )
    refused = False
except AllLLMError:
    refused = True
check("an all-LLM roster is refused at build time", refused)

llm_only = build_pipeline(
    planner,
    executor_buggy,
    checks=(Check("lgtm", lambda s, a: CheckReport("lgtm", True), "code"),),
)
check(
    "(control) a roster with a fake 'code' check would ship the bug",
    run(llm_only, WISH).status == "shipped",
)

learn = run(build_pipeline(planner, executor_learns), WISH)
check(
    "feedback from the verifier lets the executor fix itself",
    learn.status == "shipped" and learn.attempts == 2,
)
check(
    "the revision budget is settings.ROLE_MAX_REVISIONS + 1 attempts",
    bug.attempts == settings.ROLE_MAX_REVISIONS + 1,
)

asked = run(build_pipeline(planner, executor_asks), CAPPED)
check(
    "executor asks the planner and ships with the real answer",
    asked.status == "shipped" and asked.clarifications == {"cap": "100"},
)
guess = run(build_pipeline(planner, executor_guesses), CAPPED)
check("an executor that invents the detail is caught", guess.status == "escalated")
unknown = run(build_pipeline(planner, executor_asks_unknown), WISH)
check(
    "a question nobody can answer escalates instead of being invented",
    unknown.status == "needs_info" and unknown.artifact is None,
)

check("static screen blocks imports", screen("import os\ndef f(a): return a") != [])
check(
    "static screen blocks dunder tricks",
    screen("def f(a):\n    return a.__class__") != []
    or screen("def f(a):\n    return __import__('os')") != [],
)
check(
    "static screen allows plain arithmetic",
    screen("def f(a, b):\n    return min(a + b, 5)") == [],
)

t0 = time.time()
loop = runtime_check(
    spec, Artifact("def add_two(a, b):\n    while True:\n        pass\n")
)
check(
    "an infinite loop is killed by the timeout",
    not loop.passed
    and "timed out" in loop.failures[0]
    and time.time() - t0 < settings.ROLE_VERIFY_TIMEOUT_S + 2,
)
blocked = runtime_check(
    spec, Artifact("import os\ndef add_two(a, b):\n    return a + b\n")
)
check(
    "blocked code never runs",
    not blocked.passed and "blocked before running" in blocked.failures[0],
)
raises = runtime_check(spec, Artifact("def add_two(a, b):\n    return a / 0\n"))
check(
    "a raising function is reported per call",
    not raises.passed and "ZeroDivisionError" in raises.failures[0],
)

check(
    "static check catches a missing return",
    not static_check(spec, Artifact("def add_two(a, b):\n    pass\n")).passed,
)
check(
    "static check catches wrong arity",
    not static_check(spec, Artifact("def add_two(a):\n    return a\n")).passed,
)

calls = {"verifier": 0}


def counting(s, a):
    calls["verifier"] += 1
    return CheckReport("count", True)


strict = lambda s, a: CriticReport(False, ("too vague",))
r = run(
    build_pipeline(
        planner,
        executor_correct,
        critic=strict,
        checks=(Check("count", counting, "code"),),
    ),
    WISH,
)
check(
    "the cheap critic runs first: a rejection skips the verifier",
    r.status == "escalated" and calls["verifier"] == 0,
)

try:
    Artifact("x").code = "y"
    mutable = True
except dataclasses.FrozenInstanceError:
    mutable = False
check("an Artifact cannot be modified after the executor produces it", not mutable)

print(f"\nall {passed} checks passed")
