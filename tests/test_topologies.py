"""Stage 24 checks - run: python tests/test_topologies.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.adv_frameworks.topologies import (
    PARTS,
    SPECIALISTS,
    TEAMS,
    Profile,
    many_specialists,
    pick_topology,
    run_debate,
    run_hierarchical,
    run_supervisor,
    run_supervisor_as_tools,
    run_swarm,
)

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"ok {passed}: {name}")


sup = run_supervisor(PARTS, SPECIALISTS)
check("supervisor completes the task", sup.done and len(sup.results) == 4)
check("supervisor ops = route + work per part + synthesis", sup.meter.ops == 2 * 4 + 1)

swarm = run_swarm(PARTS, SPECIALISTS)
check("swarm completes the task", swarm.done and len(swarm.results) == 4)
check(
    "swarm is cheaper than supervisor when handoffs are obvious",
    swarm.meter.ops < sup.meter.ops,
)

hier = run_hierarchical(PARTS, TEAMS)
check("hierarchical completes the task", hier.done and len(hier.results) == 4)
check(
    "hierarchical costs more ops than flat supervisor", hier.meter.ops > sup.meter.ops
)
check(
    "hierarchical coordinators hold less context",
    hier.meter.ctx_words < sup.meter.ctx_words,
)

same = sorted(r.split("]")[0] for r in sup.results) == sorted(
    r.split("]")[0] for r in hier.results
)
check("all topologies pick the same specialists", same)

orphan = ["translate this poem"]
loop = run_swarm(orphan, SPECIALISTS, bounce_guard=False, max_hops=4)
check(
    "swarm without guard hits the hop limit",
    not loop.done and loop.reason == "hop_limit",
)
guarded = run_swarm(orphan, SPECIALISTS)
check(
    "bounce guard stops the ping-pong", not guarded.done and guarded.reason == "bounce"
)
check(
    "hop limit comes from settings by default",
    run_swarm(orphan, SPECIALISTS, bounce_guard=False).meter.handoffs
    == settings.ORCH_MAX_HOPS,
)

many = many_specialists(12)
flat = run_supervisor(["topic11 question"], many, budget=settings.ORCH_CONTEXT_BUDGET)
check(
    "flat supervisor loses specialists that do not fit its context",
    flat.reason == "unroutable",
)
check(
    "same specialists are fine without the budget",
    run_supervisor(["topic11 question"], many).done,
)

agree = run_debate("q", [lambda q, o: "yes", lambda q, o: "yes"])
check("debate stops after round 1 on agreement", agree.done and agree.meter.ops == 2)
split = run_debate("q", [lambda q, o: "yes", lambda q, o: "no"])
check(
    "a 1-1 split reaches no consensus",
    not split.done and split.reason == "no_consensus",
)
flip = run_debate("q", [lambda q, o: "yes", lambda q, o: "yes" if o else "no"])
check(
    "a debater that revises after seeing others converges",
    flip.done and flip.results == ["yes"],
)

tools = run_supervisor_as_tools(PARTS, SPECIALISTS)
check("tool-call supervisor completes", tools.done)
check("tool-call supervisor matches the plain supervisor", tools.results == sup.results)
check(
    "unroutable part ends the tool supervisor cleanly",
    not run_supervisor_as_tools(orphan, SPECIALISTS).done,
)

check(
    "one agent is enough -> single_agent",
    pick_topology(Profile(one_agent_with_tools_works=True))[0] == "single_agent",
)
check(
    "fixed steps -> workflow",
    pick_topology(Profile(steps_known_upfront=True))[0] == "workflow",
)
check(
    "contested answer -> debate",
    pick_topology(
        Profile(subtasks_dynamic=True, answer_contested_or_costly_if_wrong=True)
    )[0]
    == "debate",
)
check(
    "many specialists -> hierarchical",
    pick_topology(Profile(subtasks_dynamic=True, specialists=12))[0] == "hierarchical",
)
check(
    "natural handoffs -> swarm with a caution",
    pick_topology(
        Profile(
            subtasks_dynamic=True, specialists=3, handoffs_natural_and_low_stakes=True
        )
    )[1]
    != [],
)
check(
    "default dynamic task -> supervisor",
    pick_topology(Profile(subtasks_dynamic=True, specialists=3))[0] == "supervisor",
)

print(f"\nall {passed} checks passed")
