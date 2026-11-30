"""Stage 16 check: runs offline. It ends with 'All checks passed' when everything behaves."""

import contextlib
import io
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)  # lets "python tests/test_picker.py" find the app package
from app.frameworks.picker import (
    AGNO,
    AUTOGEN,
    CREWAI,
    FRAMEWORKS,
    LANGGRAPH,
    MAX_LLM_CALLS,
    PLAIN,
    RULES,
    Problem,
    Recommendation,
    explain,
    format_recommendation,
    gateway_report,
    main,
    recommend,
    run_interactive,
)


def pick(**fields):  # shorthand: describe a problem, get the recommendation
    return recommend(Problem(**fields))


def cli(*argv):  # run the command line and capture what it prints
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def refuses(**fields):  # True when the Problem is rejected
    try:
        Problem(**fields)
    except ValueError:
        return True
    return False


# 1. the lesson's seven cases keep their answers
LESSON_CASES = [
    ("two-call summarizer, no state", dict(total_llm_calls=2), PLAIN),
    (
        "long-running workflow with human approval",
        dict(has_typed_state=True, needs_human_interrupt=True, total_llm_calls=8),
        LANGGRAPH,
    ),
    (
        "research with parallel fanout to three retrievers",
        dict(has_typed_state=True, has_parallel_fanout=True, total_llm_calls=5),
        LANGGRAPH,
    ),
    (
        "proposer-critic coding loop",
        dict(has_dialogue=True, total_llm_calls=10),
        AUTOGEN,
    ),
    (
        "marketing pipeline with researcher/writer/editor roles",
        dict(has_roles=True, total_llm_calls=4),
        CREWAI,
    ),
    (
        "chat assistant with persistent user memory",
        dict(needs_session_memory=True, total_llm_calls=6),
        AGNO,
    ),
    (
        "workflow that must resume after crash",
        dict(has_typed_state=True, needs_resume=True, total_llm_calls=12),
        LANGGRAPH,
    ),
]
for label, fields, expected in LESSON_CASES:
    assert pick(**fields).framework == expected, label
print("1. the lesson's seven cases: PASS")

# 2. extra cases of my own (exercise 3), each checking the extra information
r = pick(has_roles=True, has_dialogue=True, total_llm_calls=5)
assert (r.framework, r.alternatives, r.confidence) == (
    AUTOGEN,
    (CREWAI,),
    "medium",
)  # CrewAI is no longer silently dropped
r = pick(total_llm_calls=6)
assert (r.framework, r.confidence, r.rule) == (
    LANGGRAPH,
    "low",
    "fallback",
) and "sketch" in r.cautions[0]
r = pick(has_typed_state=True, needs_session_memory=True, total_llm_calls=5)
assert (
    r.framework == AGNO
    and r.alternatives == (LANGGRAPH,)
    and "typed workflow state" in r.cautions[0]
)
r = pick(has_dialogue=True, has_typed_state=True, total_llm_calls=6)
assert (
    r.framework == LANGGRAPH and r.rule == "typed_state" and r.alternatives == ()
)  # typed state removes AutoGen from the running
r = pick(total_llm_calls=2, needs_session_memory=True)
assert (
    r.framework == PLAIN and r.alternatives == () and "SQLite" in r.cautions[0]
)  # the reason no longer claims "no state"
r = pick(has_roles=True, needs_resume=True, total_llm_calls=7)
assert (
    r.framework == LANGGRAPH
    and r.rule == "durable"
    and r.alternatives == ()
    and "subgraphs" in r.cautions[0]
)
assert (
    pick(total_llm_calls=0).framework == PLAIN
    and "ordinary code" in pick(total_llm_calls=0).cautions[0]
)
r = pick(
    needs_session_memory=True, needs_resume=False, has_roles=True, total_llm_calls=5
)
assert r.framework == CREWAI and "durable per-crew store" in r.cautions[0]
r = pick(has_dialogue=True, needs_session_memory=True, total_llm_calls=9)
assert (
    r.framework == AUTOGEN
    and any("transcripts" in c for c in r.cautions)
    and any("speaker_selection_method" in c for c in r.cautions)
)
print("2. extra cases with alternatives, confidence and cautions: PASS")

# 3. nonsense is refused instead of silently misclassified
for bad in (
    dict(total_llm_calls=-1),
    dict(total_llm_calls="5"),
    dict(total_llm_calls=1.5),
    dict(total_llm_calls=True),
    dict(total_llm_calls=MAX_LLM_CALLS + 1),
    dict(has_roles="no"),
    dict(has_roles=1),
    dict(needs_resume=None),
):
    assert refuses(**bad), bad
assert not refuses(total_llm_calls=0) and not refuses(total_llm_calls=MAX_LLM_CALLS)
for bad_json in ({"has_role": True}, [1, 2], "text", None):
    try:
        Problem.from_dict(bad_json)
        raise AssertionError(f"accepted {bad_json!r}")
    except ValueError:
        pass
assert Problem.from_dict({"has_roles": True, "total_llm_calls": 4}) == Problem(
    has_roles=True, total_llm_calls=4
)
print("3. invalid problems are rejected: PASS")

# 4. every possible problem: the tree never fails, and its invariants hold
flags = (
    "has_typed_state",
    "has_roles",
    "has_dialogue",
    "has_parallel_fanout",
    "needs_resume",
    "needs_human_interrupt",
    "needs_session_memory",
)
checked = 0
for combo in itertools.product([False, True], repeat=len(flags)):
    for calls in (0, 1, 2, 3, 10):
        p = Problem(**dict(zip(flags, combo)), total_llm_calls=calls)
        r = recommend(p)
        checked += 1
        assert r.framework in FRAMEWORKS and isinstance(r, Recommendation)
        applicable = [rule.name for rule in RULES if rule.applies(p)]
        assert r.rule == applicable[0]  # the first applicable rule decides
        assert (
            r.framework not in r.alternatives
            and len(set(r.alternatives)) == len(r.alternatives)
            and PLAIN not in r.alternatives
        )
        assert (r.confidence == "low") == (r.rule == "fallback")
        assert (r.confidence == "medium") == bool(r.alternatives)
        if (
            r.framework == PLAIN
        ):  # a framework is skipped only for small, structure-free tasks
            assert calls <= 2 and not (
                p.has_roles
                or p.has_dialogue
                or p.needs_resume
                or p.has_parallel_fanout
                or p.needs_human_interrupt
            )
        if (
            p.needs_resume or p.needs_human_interrupt or p.has_parallel_fanout
        ):  # these needs always mean LangGraph
            assert r.framework == LANGGRAPH
        if (
            p.has_typed_state and not p.needs_session_memory
        ):  # typed state with nothing stronger: LangGraph
            assert r.framework in (LANGGRAPH, PLAIN)
        assert recommend(p) == r  # deterministic
assert checked == 2**7 * 5
print(f"4. all {checked} problem shapes satisfy the invariants: PASS")

# 5. explain() shows the walk through the table
trace = explain(Problem(has_roles=True, total_llm_calls=4))
assert [name for name, _, _ in trace] == [rule.name for rule in RULES]
assert [name for name, _, chosen in trace if chosen] == ["roles"] and dict(
    (n, a) for n, a, _ in trace
)["tiny"] is False
assert (
    dict((n, a) for n, a, _ in trace)["fallback"] is True
)  # the fallback always applies, but only decides when nothing else does
print("5. explain shows which rule decided: PASS")

# 6. this project's own components
report = dict(gateway_report())
assert set(report) == {
    "Stages 1-8: question -> LLM -> optional JSON",
    "Stage 9: approval gate for state-changing tools",
    "Stage 11 + 14: agent loop with paged memory",
    "Stage 13: plan, run parallel waves, solve",
    "Stage 15: failure-mode checks (rules, no LLM)",
}
assert {name.split(":")[0]: rec.framework for name, rec in report.items()} == {
    "Stages 1-8": PLAIN,
    "Stage 9": LANGGRAPH,
    "Stage 11 + 14": AGNO,
    "Stage 13": LANGGRAPH,
    "Stage 15": PLAIN,
}
assert "caution:" in format_recommendation(
    report["Stages 1-8: question -> LLM -> optional JSON"]
)
print("6. the gateway's own components: PASS")

# 7. command line
code, out, err = cli("--json", '{"has_roles": true, "total_llm_calls": 4}')
assert code == 0 and json.loads(out)["framework"] == CREWAI and err == ""
code, out, _ = cli("--json", '{"has_roles": true, "total_llm_calls": 4}', "--trace")
rules = json.loads(out)["rules_checked"]
assert [r["rule"] for r in rules if r["chosen"]] == ["roles"] and len(rules) == len(
    RULES
)
for bad_args in (
    ("--json", "{not json"),
    ("--json", '{"has_role": true}'),
    ("--json", '{"total_llm_calls": "5"}'),
    ("--json", "[1]"),
):
    code, out, err = cli(*bad_args)
    assert code == 2 and out == "" and err.startswith("error:"), (
        bad_args
    )  # a clear message, no traceback
code, out, _ = cli("--gateway")
assert (
    code == 0 and out.count("\n  -> ") == 5
)  # one answer line per component (the names contain arrows too)
code, out, _ = cli()
assert code == 0 and "usage:" in out.lower()
print("7. command line: PASS")

# 8. interactive mode: scripted answers, with a bad answer in the middle that is asked again
answers = iter(
    ["n", "y", "maybe", "n", "n", "n", "n", "about 5", "-2", "4", "n"]
)  # roles=yes; "maybe" and the call-count mistakes are re-asked
messages = []
result = run_interactive(lambda prompt: next(answers), messages.append)
assert (
    result.framework == CREWAI and len(messages) == 3
)  # one bad yes/no and two bad call counts, each explained
answers = iter(
    ["", "", "", "", "", "", "", "", ""]
)  # every default: no flags, and 1 call
assert run_interactive(lambda prompt: next(answers), lambda m: None).framework == PLAIN
print("8. interactive mode re-asks instead of crashing: PASS")

print("All checks passed")
