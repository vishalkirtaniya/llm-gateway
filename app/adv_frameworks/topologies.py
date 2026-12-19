"""Stage 24 - Orchestration patterns: the same task through four topologies.

A topology is only a rule for who may talk to whom. This file builds the four
common ones on deterministic stand-in specialists, so the only thing that
changes between runs is the shape - and every run reports what the shape cost:

    ops         LLM-call equivalents (route decisions + worker calls + synthesis)
    handoffs    times control moved from one agent to another
    ctx_words   the most description text any ONE coordinator had to hold

Patterns:  supervisor | swarm | hierarchical | debate
Plus:      a supervisor built as *tool calls* on the Stage 9 registry and the
           Stage 11 AgentLoop (parity-tested against the plain supervisor),
           and `pick_topology`, the "do you even need this" checklist.

Run:  python -m app.adv_frameworks.topologies
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..agents.agent import AgentLoop
from ..agents.tools import Tool, ToolRegistry
from ..config import settings

# 1. Specialists and the meter


@dataclass(frozen=True)
class Specialist:
    name: str
    skills: Tuple[str, ...]  # keywords this specialist can handle
    blurb: str  # what a coordinator reads to decide (this is the context cost)

    def can(self, part: str) -> bool:
        low = part.lower()
        return any(skill in low for skill in self.skills)

    def work(self, part: str) -> str:
        return f"[{self.name}] {part}"


@dataclass
class Meter:
    ops: int = 0
    handoffs: int = 0
    ctx_words: int = 0  # max over coordinators, not a sum

    def call(self, n: int = 1) -> None:
        self.ops += n

    def hand_off(self) -> None:
        self.handoffs += 1

    def read(self, words: int) -> None:
        self.ctx_words = max(self.ctx_words, words)


def blurb_words(specs: Sequence[Specialist]) -> int:
    return sum(len(s.blurb.split()) for s in specs)


@dataclass
class Outcome:
    pattern: str
    done: bool
    reason: str  # "ok" | "hop_limit" | "bounce" | "unroutable" | "no_consensus"
    results: List[str]
    meter: Meter
    trace: List[str] = field(default_factory=list)


# 2. The router: a stand-in for "the supervisor LLM reading blurbs"


class KeywordRouter:
    """Picks a specialist by keyword. With a context budget it models the real
    failure: blurbs that do not fit in the coordinator's context are never seen,
    so the specialists listed last silently become unroutable."""

    def __init__(self, specs: Sequence[Specialist], budget: Optional[int] = None):
        self.specs = list(specs)
        self.budget = budget
        self.visible = self._visible()

    def _visible(self) -> List[Specialist]:
        if self.budget is None:
            return self.specs
        seen: List[Specialist] = []
        used = 0
        for spec in self.specs:
            used += len(spec.blurb.split())
            if used > self.budget:
                break
            seen.append(spec)
        return seen

    def context_words(self) -> int:
        return (
            blurb_words(self.visible)
            if self.budget is not None
            else blurb_words(self.specs)
        )

    def route(self, part: str, meter: Meter) -> Optional[Specialist]:
        meter.call()  # one routing decision = one LLM call
        meter.read(blurb_words(self.specs))  # it was handed everything...
        for spec in self.visible:  # ...but can only use what fit
            if spec.can(part):
                return spec
        return None


# 3. Pattern 1 - supervisor


def run_supervisor(
    parts: Sequence[str], specs: Sequence[Specialist], budget: Optional[int] = None
) -> Outcome:
    meter, trace, results = Meter(), [], []
    router = KeywordRouter(specs, budget)
    for part in parts:
        worker = router.route(part, meter)
        if worker is None:
            trace.append(f"supervisor: nobody for {part!r}")
            return Outcome("supervisor", False, "unroutable", results, meter, trace)
        meter.hand_off()
        meter.call()
        results.append(worker.work(part))
        trace.append(f"supervisor -> {worker.name}: {part}")
    meter.call()  # synthesis
    return Outcome("supervisor", True, "ok", results, meter, trace)


# 4. Pattern 2 - swarm (peer to peer)


def run_swarm(
    parts: Sequence[str],
    specs: Sequence[Specialist],
    start: Optional[str] = None,
    max_hops: Optional[int] = None,
    bounce_guard: bool = True,
) -> Outcome:
    """No coordinator. Each agent either handles the part or passes it to the
    next peer. Cheap when handoffs are obvious; loops when nobody owns a part."""
    limit = max_hops if max_hops is not None else settings.ORCH_MAX_HOPS
    meter, trace, results = Meter(), [], []
    by_name = {s.name: s for s in specs}
    order = [s.name for s in specs]
    current = start or order[0]
    for part in parts:
        visited = set()
        hops = 0
        while True:
            agent = by_name[current]
            meter.call()  # every agent turn is a call
            meter.read(
                len(agent.blurb.split())
                + sum(len(p.blurb.split()) for p in specs if p is not agent) // 4
            )
            if agent.can(part):
                results.append(agent.work(part))
                trace.append(f"{agent.name} handles: {part}")
                break
            if bounce_guard and (current, part) in visited:
                trace.append(f"bounce: {current} saw {part!r} twice")
                return Outcome("swarm", False, "bounce", results, meter, trace)
            visited.add((current, part))
            if hops >= limit:
                trace.append(f"hop limit ({limit}) on {part!r}")
                return Outcome("swarm", False, "hop_limit", results, meter, trace)
            capable = next((p for p in specs if p.can(part)), None)
            # a peer that knows the owner points at it; otherwise it just tries the next peer
            nxt = (
                capable.name
                if capable
                else order[(order.index(current) + 1) % len(order)]
            )
            trace.append(f"{current} -> {nxt}")
            meter.hand_off()
            current = nxt
            hops += 1
    return Outcome("swarm", True, "ok", results, meter, trace)


# 5. Pattern 3 - hierarchical


def run_hierarchical(
    parts: Sequence[str], teams: Dict[str, Sequence[Specialist]]
) -> Outcome:
    """Top supervisor sees one blurb per TEAM; each lead sees only its own team.
    More hops, far less context per coordinator."""
    meter, trace, results = Meter(), [], []
    leads = [
        Specialist(
            name=lead,
            skills=tuple(sk for s in members for sk in s.skills),
            blurb=f"{lead} team: "
            + ", ".join(sorted({sk for s in members for sk in s.skills})[:3]),
        )
        for lead, members in teams.items()
    ]
    top = KeywordRouter(leads)
    used_leads = set()
    for part in parts:
        lead = top.route(part, meter)
        if lead is None:
            trace.append(f"top: no team for {part!r}")
            return Outcome("hierarchical", False, "unroutable", results, meter, trace)
        meter.hand_off()
        used_leads.add(lead.name)
        sub = KeywordRouter(teams[lead.name])
        worker = sub.route(part, meter)
        if worker is None:
            trace.append(f"{lead.name}: nobody for {part!r}")
            return Outcome("hierarchical", False, "unroutable", results, meter, trace)
        meter.hand_off()
        meter.call()
        results.append(worker.work(part))
        trace.append(f"top -> {lead.name} -> {worker.name}: {part}")
    meter.call(len(used_leads))  # each lead summarises its team
    meter.call()  # top synthesis
    return Outcome("hierarchical", True, "ok", results, meter, trace)


# 6. Pattern 4 - debate

Debater = Callable[
    [str, List[str]], str
]  # (question, positions others took last round) -> position


def run_debate(
    question: str,
    debaters: Sequence[Debater],
    rounds: int = 2,
    judge: Optional[Callable[[List[str]], Optional[str]]] = None,
) -> Outcome:
    """Everyone answers, sees the others, may revise. Stops early on agreement.
    Costs debaters x rounds calls - spend it only where being wrong is expensive."""
    meter, trace = Meter(), []
    positions: List[str] = []
    for r in range(1, rounds + 1):
        others = list(positions)
        positions = []
        for i, debater in enumerate(debaters):
            meter.call()
            positions.append(debater(question, others))
        meter.read(sum(len(p.split()) for p in positions) * len(debaters))
        trace.append(f"round {r}: {positions}")
        if len(set(positions)) == 1:
            return Outcome("debate", True, "ok", [positions[0]], meter, trace)
    meter.call()  # judge
    verdict = (judge or _majority)(positions)
    if verdict is None:
        return Outcome("debate", False, "no_consensus", positions, meter, trace)
    return Outcome("debate", True, "ok", [verdict], meter, trace)


def _majority(positions: List[str]) -> Optional[str]:
    best = max(set(positions), key=positions.count)
    return best if positions.count(best) * 2 > len(positions) else None


# 7. Supervision as tool calls (Stage 9 registry + Stage 11 loop)


def supervisor_registry(
    specs: Sequence[Specialist], meter: Meter, sink: Optional[List[str]] = None
) -> ToolRegistry:
    """One tool per specialist. 'Delegation' is then just a tool call, so the
    Stage 11 loop's budgets, timeouts and logging apply to it for free."""
    registry = ToolRegistry()
    for spec in specs:

        def make(s: Specialist):
            def run(args: dict) -> dict:
                meter.call()
                meter.hand_off()
                out = s.work(args["task"])
                if sink is not None:
                    sink.append(out)
                return {"result": out}

            return run

        registry.register(
            Tool(
                name=f"ask_{spec.name}",
                description=f"Delegate one sub-task to the {spec.name} specialist. {spec.blurb}",
                input_schema={
                    "type": "object",
                    "properties": {"task": {"type": "string", "minLength": 1}},
                    "required": ["task"],
                },
                executor=make(spec),
            )
        )
    return registry


def run_supervisor_as_tools(
    parts: Sequence[str], specs: Sequence[Specialist]
) -> Outcome:
    meter, results = Meter(), []
    router = KeywordRouter(specs)
    registry = supervisor_registry(specs, meter, results)
    pending = list(parts)

    def decide(history: List[dict], tools: List[dict]) -> dict:
        if pending:
            part = pending.pop(0)
            worker = router.route(part, meter)
            if worker is None:
                return {"content": f"UNROUTABLE: {part}"}
            return {
                "thought": f"{part!r} belongs to {worker.name}",
                "tool_calls": [
                    {
                        "id": f"c{len(parts) - len(pending)}",
                        "name": f"ask_{worker.name}",
                        "arguments": {"task": part},
                    }
                ],
            }
        meter.call()  # synthesis
        return {
            "tool_calls": [
                {"id": "fin", "name": "finish", "arguments": {"answer": "done"}}
            ]
        }

    result = asyncio.run(
        AgentLoop(registry, decide, max_turns=len(parts) + 3).run("go")
    )
    ok = result.stop_reason == "finish"
    return Outcome(
        "supervisor-tools", ok, "ok" if ok else result.stop_reason, results, meter, []
    )


# 8. Choosing: the order Anthropic recommends


@dataclass(frozen=True)
class Profile:
    one_agent_with_tools_works: bool = False
    steps_known_upfront: bool = False
    subtasks_dynamic: bool = False
    specialists: int = 1
    handoffs_natural_and_low_stakes: bool = False
    answer_contested_or_costly_if_wrong: bool = False


def pick_topology(p: Profile) -> Tuple[str, List[str]]:
    """Simplest thing that could work, in order. Returns (choice, cautions)."""
    cautions: List[str] = []
    if p.one_agent_with_tools_works:
        return "single_agent", [
            "Stop here. Add agents only when a measured limit forces you."
        ]
    if p.steps_known_upfront and not p.subtasks_dynamic:
        return "workflow", [
            "Fixed steps want a fixed graph (Stage 17/19), not a manager."
        ]
    if p.answer_contested_or_costly_if_wrong:
        cautions.append(
            "Debate costs debaters x rounds calls; use it on the checked step only."
        )
        return "debate", cautions
    if p.specialists * 15 > settings.ORCH_CONTEXT_BUDGET:
        cautions.append(
            "One supervisor cannot hold this many blurbs; group them into teams."
        )
        return "hierarchical", cautions
    if p.handoffs_natural_and_low_stakes:
        cautions.append(
            "Swarm needs a hop limit and bounce detection or it can loop forever."
        )
        return "swarm", cautions
    return "supervisor", ["Make sure each specialist's blurb says when NOT to use it."]


# 9. Demo and bench

SPECIALISTS = [
    Specialist(
        "flights", ("flight", "airport"), "Books and compares flights and airports."
    ),
    Specialist("hotels", ("hotel", "stay"), "Finds hotels and places to stay."),
    Specialist("visas", ("visa", "passport"), "Checks visa and passport rules."),
    Specialist("weather", ("weather", "forecast"), "Gives weather forecasts."),
]
PARTS = [
    "find a flight to Lisbon",
    "pick a hotel near the centre",
    "check visa rules",
    "weather forecast for May",
]

TEAMS = {
    "booking": [SPECIALISTS[0], SPECIALISTS[1]],
    "info": [SPECIALISTS[2], SPECIALISTS[3]],
}


def many_specialists(n: int = 12) -> List[Specialist]:
    return [
        Specialist(
            f"s{i:02d}",
            (f"topic{i:02d}",),
            f"Handles everything about topic{i:02d} in great detail and depth.",
        )
        for i in range(n)
    ]


def bench() -> List[Outcome]:
    return [
        run_supervisor(PARTS, SPECIALISTS),
        run_swarm(PARTS, SPECIALISTS),
        run_hierarchical(PARTS, TEAMS),
        run_debate(
            "is a visa needed?",
            [lambda q, o: "yes", lambda q, o: "yes", lambda q, o: "no"],
        ),
    ]


def demo() -> None:
    print(f"{'pattern':<14}{'ok':<6}{'ops':>5}{'handoffs':>10}{'ctx_words':>11}")
    for o in bench():
        print(
            f"{o.pattern:<14}{str(o.done):<6}{o.meter.ops:>5}{o.meter.handoffs:>10}{o.meter.ctx_words:>11}"
        )
    print("\nfailure modes:")
    bad = run_swarm(
        ["translate this poem"], SPECIALISTS, bounce_guard=False, max_hops=4
    )
    print(
        f"  swarm, nobody owns the part, no guard : {bad.reason} after {bad.meter.handoffs} handoffs"
    )
    bad = run_swarm(["translate this poem"], SPECIALISTS)
    print(
        f"  swarm with bounce guard               : {bad.reason} after {bad.meter.handoffs} handoffs"
    )
    many = many_specialists()
    flat = run_supervisor(
        ["topic11 question"], many, budget=settings.ORCH_CONTEXT_BUDGET
    )
    print(
        f"  flat supervisor, 12 specialists       : {flat.reason} (last blurbs never fit)"
    )


def main(argv: Optional[List[str]] = None) -> int:
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
