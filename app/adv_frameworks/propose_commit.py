"""Stage 23 (Phase 15, Lesson 15): human-in-the-loop as propose-then-commit.

Stage 9's `confirm(tool, arguments)` hook is the 2023-style "Approve?" prompt: it answers yes or no on the spot and
the tool then runs. It cannot wait two days, cannot survive a restart, cannot tell a retry from a new request, and
nothing makes the reviewer actually look. This module is the durable version, in four phases:

    propose   the agent's call is SAVED as a proposal (not run), with a key that makes resubmission a no-op
    surface   a reviewer is shown intent, lineage, permissions, blast radius and rollback plan
    commit    only after a positive, structured acknowledgement; claimed atomically so it runs at most once
    verify    the target is read back; if the effect is not there we roll back or alert

Where the lesson's toy stops, this goes further on purpose: SQLite instead of a JSON file (atomic transitions, an
audit trail), a `committing` state so a crash between "ran" and "recorded" cannot double-execute, and recovery that
VERIFIES before it ever retries.

Run:
    python -m app.adv_frameworks.propose_commit     # offline demo: approval, retries, rubber stamps, crash, agent, restart
"""

import argparse  # command-line options
import asyncio  # the Stage 11 loop is async; the ledger itself is plain sync code
import contextlib  # one transaction per ledger operation
import dataclasses  # copies a Tool with a different executor
import hashlib  # the idempotency key is a hash
import inspect  # executors may be sync or async
import json  # records and events are stored as JSON text
import sqlite3  # the durable store: stdlib, atomic, one file
import sys  # exit codes
import tempfile  # throwaway folders for the demo
import time  # audit timestamps (injectable, so tests control the clock)
from dataclasses import asdict, dataclass, field  # plain record types
from pathlib import Path  # file paths
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple  # type hints

from ..agents.tools import (
    Tool,
    ToolRegistry,
)  # Stage 9: the tools we put the gate in front of
from ..config import settings  # Stage 1 settings: all our limits live there
from ..frameworks.state_machine import (
    END,
    JsonFileSaver,
    MemorySaver,
    StateGraph,
    append_channel,
    overwrite_channel,
)  # Stage 19

# 1. The proposal


@dataclass(frozen=True)
class Proposal:
    thread_id: str  # which conversation or run proposed it
    action: str  # the tool name, e.g. "email.send" or "save_note"
    payload: dict  # the exact arguments
    intent: str  # why the agent wants this
    lineage: str  # what source led to it (the user's request, a runbook, a dashboard)
    permissions: Tuple[str, ...]  # which scopes, files or endpoints it touches
    blast_radius: str  # the worst case if it goes wrong
    rollback_plan: str  # how to undo it
    proposed_by: str = (
        "agent"  # who proposed it: a reviewer may never be this same identity
    )
    nonce: str = ""  # set it to repeat an IDENTICAL action on purpose (otherwise the repeat is a no-op)

    def key(self) -> str:
        """The idempotency key: same thread + action + payload (+ nonce) always gives the same key."""
        signature = json.dumps(
            {"t": self.thread_id, "a": self.action, "p": self.payload, "n": self.nonce},
            sort_keys=True,
        )
        return hashlib.sha256(signature.encode()).hexdigest()[:32]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict) -> "Proposal":
        return Proposal(**{**data, "permissions": tuple(data.get("permissions", ()))})


@dataclass(frozen=True)
class ActionSpec:  # what we know about one kind of action: the review metadata and how to check it
    permissions: Tuple[str, ...] = ()
    blast_radius: str = "unknown: treat as the worst case"  # fail closed: an unknown action is not "harmless"
    rollback_plan: str = "none known: a reviewer must provide one"
    intent: str = (
        "Run {action}"  # a template over the arguments, e.g. "Save the note: {text}"
    )
    extra_questions: Tuple[
        Tuple[str, str], ...
    ] = ()  # (id, question) pairs added to the checklist
    verify: Optional[Callable[[dict, Any], bool]] = (
        None  # (payload, result) -> did the effect really happen?
    )
    rollback: Optional[Callable[[dict, Any], None]] = (
        None  # (payload, result) -> undo it
    )


BASE_CHECKLIST: Tuple[
    Tuple[str, str], ...
] = (  # challenge-and-response: the three questions from the lesson
    ("understood", "Do you understand what resource this touches?"),
    ("blast_radius", "Have you verified the blast radius is acceptable?"),
    ("rollback", "Do you have a rollback plan if this fails?"),
)

# 2. The ledger: a durable record of every proposal, with a state machine and an audit trail
#
#    waiting -> approved -> committing -> committed
#       |           |            |-> failed -> (committing again, safe: the key dedupes)
#       |           |            |-> rolled_back | verify_failed   (verify said the effect is not there)
#       |           '-> (recover) committing -> approved
#       '-> rejected

TERMINAL = {"rejected", "committed", "rolled_back", "verify_failed"}


class StateError(
    Exception
):  # an illegal move, e.g. committing a proposal nobody approved
    def __init__(self, key: str, current: str, wanted: str) -> None:
        super().__init__(f"proposal {key}: cannot go from {current!r} to {wanted!r}")
        self.key, self.current, self.wanted = key, current, wanted


@dataclass
class Review:  # the outcome of an approve() attempt
    approved: bool
    reasons: List[str] = field(
        default_factory=list
    )  # why it was refused (empty when approved)


class Ledger:
    def __init__(
        self,
        path: Any,
        clock: Callable[[], float] = time.time,
        min_review_s: Optional[float] = None,
    ) -> None:
        self.path = str(path)
        self.clock = clock  # injectable: tests use a fake clock instead of sleeping
        self.min_review_s = (
            settings.APPROVAL_MIN_REVIEW_S if min_review_s is None else min_review_s
        )
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL")  # readers do not block the writer
            conn.execute(
                "CREATE TABLE IF NOT EXISTS proposals (key TEXT PRIMARY KEY, status TEXT NOT NULL, proposal TEXT NOT NULL,"
                " reviewer TEXT, ack_mode TEXT, result TEXT, created REAL NOT NULL, updated REAL NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL,"
                " at REAL NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL)"
            )
        finally:
            conn.close()

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One IMMEDIATE transaction: the check and the update inside it cannot be interleaved with another writer."""
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _event(
        self,
        conn: sqlite3.Connection,
        key: str,
        kind: str,
        detail: Optional[dict] = None,
    ) -> None:
        conn.execute(
            "INSERT INTO events (key, at, kind, detail) VALUES (?, ?, ?, ?)",
            (key, self.clock(), kind, json.dumps(detail or {}, default=str)),
        )

    def _row(self, conn: sqlite3.Connection, key: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM proposals WHERE key = ?", (key,)).fetchone()
        if row is None:
            raise KeyError(f"no proposal {key!r}")
        return row

    def _move(
        self,
        conn: sqlite3.Connection,
        key: str,
        allowed: Tuple[str, ...],
        to: str,
        kind: str,
        detail: Optional[dict] = None,
        **columns: Any,
    ) -> None:
        """Compare-and-set: move to `to` only if the CURRENT status is allowed, inside the same transaction."""
        current = self._row(conn, key)["status"]
        if current not in allowed:
            raise StateError(key, current, to)
        sets = ", ".join(["status = ?", "updated = ?"] + [f"{c} = ?" for c in columns])
        conn.execute(
            f"UPDATE proposals SET {sets} WHERE key = ?",
            (to, self.clock(), *columns.values(), key),
        )
        self._event(conn, key, kind, {**(detail or {}), "from": current, "to": to})

    # -- phase 1: propose ---------------------------------------------------------------------------------------------

    def propose(self, p: Proposal) -> Tuple[str, bool]:
        """Save a proposal. Returns (key, created). Submitting the same one again returns the SAME record: a no-op."""
        key = p.key()
        with self._tx() as conn:
            if conn.execute("SELECT 1 FROM proposals WHERE key = ?", (key,)).fetchone():
                self._event(conn, key, "resubmitted", {})
                return key, False
            now = self.clock()
            conn.execute(
                "INSERT INTO proposals (key, status, proposal, created, updated) VALUES (?, 'waiting', ?, ?, ?)",
                (key, json.dumps(p.to_dict(), default=str), now, now),
            )
            self._event(
                conn, key, "proposed", {"action": p.action, "by": p.proposed_by}
            )
        return key, True

    def get(self, key: str) -> dict:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            row = self._row(conn, key)
        finally:
            conn.close()
        return {
            **json.loads(row["proposal"]),
            "key": key,
            "status": row["status"],
            "reviewer": row["reviewer"],
            "ack_mode": row["ack_mode"],
            "result": json.loads(row["result"]) if row["result"] else None,
            "created": row["created"],
            "updated": row["updated"],
        }

    def proposal(self, key: str) -> Proposal:
        record = self.get(key)
        return Proposal.from_dict(
            {f.name: record[f.name] for f in dataclasses.fields(Proposal)}
        )

    def events(self, key: str) -> List[dict]:  # the audit trail, oldest first
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT at, kind, detail FROM events WHERE key = ? ORDER BY id", (key,)
            ).fetchall()
        finally:
            conn.close()
        return [
            {"at": r["at"], "kind": r["kind"], **json.loads(r["detail"])} for r in rows
        ]

    # -- phase 2: surface ---------------------------------------------------------------------------------------------

    def surface(
        self, key: str, reviewer: str, extra_questions: Tuple[Tuple[str, str], ...] = ()
    ) -> dict:
        """Show a proposal to a reviewer. Logged: approve() later requires that THIS reviewer saw it, long enough."""
        with self._tx() as conn:
            row = self._row(conn, key)
            self._event(conn, key, "surfaced", {"reviewer": reviewer})
            data = json.loads(row["proposal"])
        return {
            **{
                k: data[k]
                for k in (
                    "action",
                    "payload",
                    "intent",
                    "lineage",
                    "permissions",
                    "blast_radius",
                    "rollback_plan",
                    "proposed_by",
                )
            },
            "key": key,
            "status": row["status"],
            "checklist": [q for _, q in BASE_CHECKLIST + tuple(extra_questions)],
        }

    def approve(
        self,
        key: str,
        reviewer: str,
        answers: Dict[str, bool],
        extra_questions: Tuple[Tuple[str, str], ...] = (),
    ) -> Review:
        """Challenge-and-response: every check must be a positive answer, from a different identity who really looked."""
        with self._tx() as conn:
            row = self._row(conn, key)
            data = json.loads(row["proposal"])
            reasons: List[str] = []
            if row["status"] != "waiting":
                reasons.append(f"proposal is {row['status']}, not waiting")
            if not reviewer.strip():
                reasons.append("a reviewer must identify themselves")
            elif reviewer == data["proposed_by"]:
                reasons.append(
                    "the reviewer cannot be the same identity that proposed it"
                )
            seen_at = None  # when THIS reviewer was last shown the proposal (server-side proof that they looked)
            for e in conn.execute(
                "SELECT at, detail FROM events WHERE key = ? AND kind = 'surfaced' ORDER BY id DESC",
                (key,),
            ):
                if json.loads(e["detail"]).get("reviewer") == reviewer:
                    seen_at = e["at"]
                    break
            if seen_at is None:
                reasons.append("the reviewer has not been shown this proposal yet")
            elif self.clock() - seen_at < self.min_review_s:
                reasons.append(
                    f"approved after {self.clock() - seen_at:.1f}s on screen; at least {self.min_review_s}s is required"
                )
            for check_id, question in BASE_CHECKLIST + tuple(extra_questions):
                if (
                    answers.get(check_id) is not True
                ):  # only an explicit True counts: missing or truthy-but-not-True fails
                    reasons.append(f"not confirmed: {question}")
            if reasons:
                self._event(
                    conn,
                    key,
                    "approve_refused",
                    {"reviewer": reviewer, "reasons": reasons},
                )
                return Review(False, reasons)
            self._move(
                conn,
                key,
                ("waiting",),
                "approved",
                "approved",
                {"reviewer": reviewer},
                reviewer=reviewer,
                ack_mode="challenge_response",
            )
            return Review(True)

    def reject(self, key: str, reviewer: str, reason: str = "") -> None:
        with self._tx() as conn:
            self._move(
                conn,
                key,
                ("waiting",),
                "rejected",
                "rejected",
                {"reviewer": reviewer, "reason": reason},
                reviewer=reviewer,
            )

    # -- phase 3 and 4 bookkeeping, used by the Committer -------------------------------------------------------------

    def claim(self, key: str) -> None:
        """approved (or failed) -> committing, atomically. Of two callers racing, exactly one wins; the other gets StateError."""
        with self._tx() as conn:
            self._move(conn, key, ("approved", "failed"), "committing", "claimed")

    def finish(
        self,
        key: str,
        to: str,
        kind: str,
        detail: Optional[dict] = None,
        result: Any = None,
        allowed: Tuple[str, ...] = ("committing",),
    ) -> None:
        with self._tx() as conn:
            columns = (
                {"result": json.dumps(result, default=str)}
                if result is not None
                else {}
            )
            self._move(conn, key, allowed, to, kind, detail, **columns)

    def stuck(self, older_than_s: Optional[float] = None) -> List[str]:
        """Keys that have been `committing` for too long: a worker died after claiming."""
        limit = (
            settings.APPROVAL_STUCK_AFTER_S if older_than_s is None else older_than_s
        )
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            rows = conn.execute(
                "SELECT key FROM proposals WHERE status = 'committing' AND updated <= ?",
                (self.clock() - limit,),
            ).fetchall()
        finally:
            conn.close()
        return [r[0] for r in rows]


# 3. The committer: execute at most once, then verify

Executor = Callable[
    [dict, str], Any
]  # (payload, idempotency_key) -> result. A backend that honours the key dedupes too.


@dataclass
class CommitResult:
    status: (
        str  # committed | in_progress | refused | failed | rolled_back | verify_failed
    )
    executed: bool  # did THIS call run the side effect?
    verified: Optional[bool]  # None when there is no verifier
    note: str
    result: Any = None


class Committer:
    def __init__(
        self,
        ledger: Ledger,
        executors: Dict[str, Executor],
        specs: Optional[Dict[str, ActionSpec]] = None,
        on_alert: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.ledger, self.executors, self.specs = ledger, executors, specs or {}
        self.alerts: List[
            Tuple[str, str]
        ] = []  # (key, message): what a pager would receive
        self.on_alert = on_alert

    def _alert(self, key: str, message: str) -> None:
        self.alerts.append((key, message))
        if self.on_alert:
            self.on_alert(key, message)

    def _verify(self, action: str, payload: dict, result: Any) -> Optional[bool]:
        spec = self.specs.get(action)
        return spec.verify(payload, result) if spec and spec.verify else None

    def commit(self, key: str) -> CommitResult:
        record = self.ledger.get(key)
        if record["status"] == "committed":  # a retry of something already done
            return CommitResult(
                "committed",
                False,
                None,
                "idempotent: already committed, nothing re-executed",
                record["result"],
            )
        try:
            self.ledger.claim(
                key
            )  # the atomic gate: only an approved (or failed) proposal, and only one caller
        except StateError as exc:
            status = "in_progress" if exc.current == "committing" else "refused"
            return CommitResult(
                status, False, None, f"not executed: status is {exc.current!r}"
            )
        action, payload = record["action"], record["payload"]
        executor = self.executors.get(action)
        if executor is None:
            self.ledger.finish(
                key, "failed", "failed", {"error": f"no executor for {action!r}"}
            )
            return CommitResult(
                "failed", False, None, f"no executor registered for {action!r}"
            )
        try:
            result = executor(payload, key)
            if inspect.isawaitable(result):
                result = asyncio.run(_await(result))
        except Exception as exc:  # did it fail BEFORE or AFTER the effect? A timeout cannot tell us. Ask the target.
            if self._verify(action, payload, None) is True:
                self.ledger.finish(
                    key, "committed", "committed_after_error", {"error": repr(exc)}
                )
                return CommitResult(
                    "committed",
                    True,
                    True,
                    f"executor raised {exc!r} but the effect is present",
                )
            self.ledger.finish(key, "failed", "failed", {"error": repr(exc)})
            return CommitResult(
                "failed",
                True,
                False if self.specs.get(action) and self.specs[action].verify else None,
                f"executor raised {exc!r}",
            )
        verified = self._verify(action, payload, result)
        if verified is False:  # "the commit ran" is not "the side effect happened"
            spec = self.specs[action]
            if spec.rollback:
                spec.rollback(payload, result)
                self.ledger.finish(key, "rolled_back", "rolled_back", {}, result)
                self._alert(key, f"{action}: verify failed, rolled back")
                return CommitResult(
                    "rolled_back", True, False, "verify failed; rolled back", result
                )
            self.ledger.finish(key, "verify_failed", "verify_failed", {}, result)
            self._alert(key, f"{action}: verify failed and no rollback exists")
            return CommitResult(
                "verify_failed",
                True,
                False,
                "verify failed; no rollback available: alert raised",
                result,
            )
        self.ledger.finish(
            key,
            "committed",
            "committed",
            {"verified": verified},
            result if result is not None else {},
        )
        return CommitResult(
            "committed",
            True,
            verified,
            "committed" + ("" if verified else " (no verifier: effect not confirmed)"),
            result,
        )

    async def acommit(
        self, key: str
    ) -> CommitResult:  # for async code: do not block the event loop
        return await asyncio.to_thread(self.commit, key)

    def recover(self, key: str) -> CommitResult:
        """A worker died after claiming. NEVER just run it again: look at the target first."""
        record = self.ledger.get(key)
        if record["status"] != "committing":
            return CommitResult(record["status"], False, None, "nothing to recover")
        verified = self._verify(record["action"], record["payload"], None)
        if verified is True:
            self.ledger.finish(key, "committed", "recovered_committed", {})
            return CommitResult(
                "committed",
                False,
                True,
                "the effect was already there: marked committed, not re-run",
            )
        if verified is False:
            self.ledger.finish(key, "approved", "recovered_retryable", {})
            return CommitResult(
                "approved",
                False,
                False,
                "the effect is not there: safe to commit again",
            )
        self._alert(
            key,
            f"{record['action']}: stuck in committing and there is no verifier, needs a human",
        )
        return CommitResult(
            "committing",
            False,
            None,
            "cannot tell whether it ran: left alone, alert raised",
        )


async def _await(awaitable: Any) -> Any:
    return await awaitable


# 4. The gate: put propose-then-commit in front of the Stage 9 registry, so the Stage 11 loop needs no changes


class ApprovalGate:
    """A copy of the registry in which every `consequential` tool PROPOSES instead of running.

    Use: AgentLoop(gate.registry, decide, confirm=gate.confirm). `confirm` says yes because the gated tool only
    writes a proposal. The real tools run later, through gate.committer, after a human approves.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        ledger: Ledger,
        thread_id: str,
        specs: Optional[Dict[str, ActionSpec]] = None,
        lineage: str = "",
        proposed_by: str = "agent",
        on_alert: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.ledger, self.thread_id, self.lineage, self.proposed_by = (
            ledger,
            thread_id,
            lineage,
            proposed_by,
        )
        self.specs = specs or {}
        executors: Dict[str, Executor] = {}
        self.registry = ToolRegistry()
        for name in registry.names():
            tool = registry.get(name)
            assert tool is not None
            if tool.consequential:
                executors[name] = _adapt(
                    tool
                )  # the REAL executor, kept for the committer only
                self.registry.register(
                    dataclasses.replace(tool, executor=self._proposer(tool))
                )
            else:
                self.registry.register(
                    tool
                )  # reads and harmless tools pass straight through
        self.committer = Committer(ledger, executors, self.specs, on_alert)

    def confirm(self, tool: Tool, arguments: dict) -> bool:
        return True  # safe: the gated executor below only writes a proposal

    def _proposer(self, tool: Tool) -> Callable[[dict], dict]:
        def propose(arguments: dict) -> dict:
            spec = self.specs.get(tool.name, ActionSpec())
            try:
                intent = spec.intent.format(action=tool.name, **arguments)
            except (KeyError, IndexError, ValueError):
                intent = f"Run {tool.name}"
            proposal = Proposal(
                self.thread_id,
                tool.name,
                arguments,
                intent,
                self.lineage,
                spec.permissions,
                spec.blast_radius,
                spec.rollback_plan,
                self.proposed_by,
            )
            key, _ = self.ledger.propose(proposal)
            status = self.ledger.get(key)["status"]
            if (
                status == "committed"
            ):  # the model retried a call that already went through
                return {
                    "status": "committed",
                    "proposal_id": key,
                    "result": self.ledger.get(key)["result"],
                }
            if status in TERMINAL:
                return {
                    "status": status,
                    "proposal_id": key,
                    "message": "This was not executed. Do not retry it.",
                }
            return {
                "status": "pending_approval",
                "proposal_id": key,
                "message": "NOT executed yet: a human reviewer must approve it first. Do not retry this call.",
            }

        return propose

    def extra_questions(self, key: str) -> Tuple[Tuple[str, str], ...]:
        spec = self.specs.get(self.ledger.get(key)["action"])
        return spec.extra_questions if spec else ()


def _adapt(
    tool: Tool,
) -> Executor:  # a Stage 9 executor takes one dict; the committer passes (payload, key)
    return lambda payload, key: tool.executor(payload)


def note_spec(path: Path) -> ActionSpec:
    """Review metadata, verify and rollback for the Stage 9 save_note tool (it appends one line to a file)."""

    def lines() -> List[str]:
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []

    def verify(payload: dict, result: Any) -> bool:  # read the file back
        return payload["text"].strip() in lines()

    def rollback(
        payload: dict, result: Any
    ) -> None:  # remove the last copy of that line
        existing = lines()
        for i in range(len(existing) - 1, -1, -1):
            if existing[i] == payload["text"].strip():
                del existing[i]
                break
        path.write_text("".join(line + "\n" for line in existing), encoding="utf-8")

    return ActionSpec(
        permissions=(f"append:{path.name}",),
        blast_radius="appends one line to the notes file; nothing else is touched",
        rollback_plan="delete that line from the notes file",
        intent="Save the note: {text}",
        verify=verify,
        rollback=rollback,
    )


# 5. A durable approval workflow: the graph waits in the checkpoint, the decision lives in the ledger


def build_commit_graph(
    ledger: Ledger, committer: Committer, checkpointer: Optional[Any] = None
):
    """propose -> (wait for a human) -> commit -> finish. The approval arrives through the LEDGER, possibly in another
    process, days later; resuming the graph just makes it look again. A still-waiting proposal pauses it once more."""

    def route_after_propose(state: dict) -> str:
        return "finish" if state["status"] in TERMINAL else "await_approval"

    def route_after_await(state: dict) -> str:
        if state["status"] in (
            "approved",
            "failed",
        ):  # failed = approved earlier, the effect did not happen: retry
            return "commit"
        return (
            "finish" if state["status"] in TERMINAL else "await_approval"
        )  # still waiting: pause again

    def propose_node(state: dict) -> dict:
        key, _ = ledger.propose(
            Proposal.from_dict(state["proposal"])
        )  # idempotent: a restart cannot double-propose
        return {"key": key, "status": ledger.get(key)["status"], "trace": ["propose"]}

    def await_node(state: dict) -> dict:
        return {
            "status": ledger.get(state["key"])["status"],
            "trace": ["await_approval"],
        }

    def commit_node(state: dict) -> dict:
        outcome = committer.commit(state["key"])
        return {
            "status": outcome.status
            if outcome.status in TERMINAL
            else ledger.get(state["key"])["status"],
            "output": outcome.note,
            "trace": ["commit"],
        }

    def finish_node(state: dict) -> dict:
        return {
            "output": state.get("output") or f"finished: {state['status']}",
            "trace": ["finish"],
        }

    graph = StateGraph(
        {
            "proposal": overwrite_channel(None),
            "key": overwrite_channel(None),
            "status": overwrite_channel(None),
            "output": overwrite_channel(None),
            "trace": append_channel(),
        }
    )
    for name, fn in {
        "propose": propose_node,
        "await_approval": await_node,
        "commit": commit_node,
        "finish": finish_node,
    }.items():
        graph.add_node(name, fn)
    graph.set_entry_point("propose")
    graph.add_conditional_edges("propose", route_after_propose)
    graph.add_conditional_edges("await_approval", route_after_await)
    graph.add_edge("commit", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer, interrupt_before=["await_approval"])


# 6. Offline demo


class FakeBackend:  # pretends to be the real system the action changes
    def __init__(self, honors_key: bool = True) -> None:
        self.effects: List[str] = []
        self.seen: Dict[str, Any] = {}
        self.honors_key = honors_key

    def execute(self, payload: dict, key: str) -> dict:
        if (
            self.honors_key and key in self.seen
        ):  # like Stripe: the same key returns the first result
            return self.seen[key]
        self.effects.append(json.dumps(payload, sort_keys=True))
        self.seen[key] = {"ok": True}
        return self.seen[key]

    def has(self, payload: dict) -> bool:
        return json.dumps(payload, sort_keys=True) in self.effects


class FakeClock:  # tests and the demo move time by hand instead of sleeping
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


EMAIL = Proposal(
    "t-001",
    "email.send",
    {"to": "team@example.com", "subject": "release"},
    "Announce the v1.2 release to the team list",
    "Release notes page /releases/1.2",
    ("smtp:send",),
    "37 recipients; a wrong send is external embarrassment",
    "no in-band rollback; send a correction email",
)
DROP = Proposal(
    "t-003",
    "db.drop_table",
    {"table": "old_users"},
    "Drop an unused table (per cleanup runbook)",
    "runbook #RB-17",
    ("db:ddl",),
    "destructive; 420k rows dropped; not reversible within 24h",
    "restore from the weekly backup; up to 6 days of data lost",
)
ALL_YES = {"understood": True, "blast_radius": True, "rollback": True}


def review(
    ledger: Ledger,
    clock: FakeClock,
    key: str,
    reviewer: str,
    answers: Dict[str, bool],
    dwell: float = 5.0,
) -> Review:
    ledger.surface(key, reviewer)  # the reviewer is shown the proposal ...
    clock.advance(dwell)  # ... reads it for a while ...
    return ledger.approve(key, reviewer, answers)  # ... and answers the checklist


def demo() -> int:
    clock, backend = FakeClock(), FakeBackend()
    with tempfile.TemporaryDirectory() as folder:
        ledger = Ledger(Path(folder) / "approvals.db", clock=clock)
        specs = {
            "email.send": ActionSpec(verify=lambda p, r: backend.has(p)),
            "db.drop_table": ActionSpec(verify=lambda p, r: backend.has(p)),
        }
        committer = Committer(
            ledger,
            {"email.send": backend.execute, "db.drop_table": backend.execute},
            specs,
        )

        print(
            "1. clean approval: propose, surface, challenge-and-response, commit, verify"
        )
        key, created = ledger.propose(EMAIL)
        shown = ledger.surface(key, "alice")
        print(
            f"   proposal {key[:8]} created={created}; reviewer sees: {shown['intent']!r}, blast radius: {shown['blast_radius']!r}"
        )
        clock.advance(6)
        print(f"   approve -> {ledger.approve(key, 'alice', ALL_YES)}")
        print(
            f"   commit  -> {committer.commit(key).note}; side effects: {len(backend.effects)}"
        )

        print("2. retries: the same approved proposal is committed twice more")
        for _ in range(2):
            print(f"   {committer.commit(key).note}")
        print(f"   side effects after 2 retries: {len(backend.effects)} (still 1)")

        print("3. rubber stamps are refused (the ledger has no 'just approve' path)")
        key2, _ = ledger.propose(DROP)
        print(
            f"   never shown to alice:        {ledger.approve(key2, 'alice', ALL_YES).reasons}"
        )
        ledger.surface(key2, "alice")
        print(
            f"   approved instantly:          {ledger.approve(key2, 'alice', ALL_YES).reasons}"
        )
        clock.advance(6)
        print(
            f"   rollback box not ticked:     {ledger.approve(key2, 'alice', {**ALL_YES, 'rollback': False}).reasons}"
        )
        print(
            f"   agent approves its own work: {ledger.approve(key2, 'agent', ALL_YES).reasons[:1]}"
        )
        print(f"   commit of an unapproved one: {committer.commit(key2).note}")

        print(
            "4. crash: a worker claims, runs the effect, dies before recording it; recovery VERIFIES, never re-runs"
        )
        crash = Proposal(
            "t-004",
            "email.send",
            {"to": "ops@example.com", "subject": "crash"},
            "demo",
            "demo",
            (),
            "demo",
            "demo",
        )
        key3, _ = ledger.propose(crash)
        print(f"   {review(ledger, clock, key3, 'bob', ALL_YES)}")
        ledger.claim(key3)
        backend.execute(
            crash.payload, key3
        )  # the effect happens ... and then the process dies
        clock.advance(settings.APPROVAL_STUCK_AFTER_S + 1)
        print(f"   stuck proposals found: {[k[:8] for k in ledger.stuck()]}")
        print(
            f"   recover -> {committer.recover(key3).note}; side effects for it: {sum('crash' in e for e in backend.effects)}"
        )

    print("5. an agent proposes, a human commits (Stage 11 loop through the gate)")
    return demo_agent()


def demo_agent() -> int:
    from ..agents.agent import AgentLoop
    from ..agents.tools import build_default_registry

    clock = FakeClock()
    with tempfile.TemporaryDirectory() as folder:
        notes = Path(folder) / "notes.txt"
        ledger = Ledger(Path(folder) / "approvals.db", clock=clock)
        gate = ApprovalGate(
            build_default_registry(notes_path=notes),
            ledger,
            "agent-run-1",
            {"save_note": note_spec(notes)},
            lineage="user asked: save a note about the release",
        )

        def decide(history: List[dict], tools: List[dict]) -> dict:
            last = history[-1]
            if last["role"] == "user":
                return {
                    "thought": "the user wants a note",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "name": "save_note",
                            "arguments": {"text": "v1.2 ships Friday"},
                        }
                    ],
                }
            return {
                "content": f"I proposed saving the note; it needs approval first. ({json.loads(last['content'])['status']})"
            }

        result = asyncio.run(
            AgentLoop(gate.registry, decide, confirm=gate.confirm).run(
                "save a note: v1.2 ships Friday"
            )
        )
        key = json.loads(result.steps[0].observation)["proposal_id"]
        print(f"   agent: {result.answer}")
        print(
            f"   file exists after the agent run: {notes.exists()}  (nothing ran yet)"
        )
        spec = gate.specs["save_note"]
        print(
            f"   reviewer sees: {ledger.surface(key, 'carol')['intent']!r} / {spec.rollback_plan!r}"
        )
        clock.advance(5)
        print(
            f"   approve -> {ledger.approve(key, 'carol', ALL_YES).approved}; commit -> {gate.committer.commit(key).note}"
        )
        print(f"   file now: {notes.read_text().strip()!r}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argparse.ArgumentParser(
        description="Stage 23: propose-then-commit human-in-the-loop (offline demo)"
    ).parse_args(argv)
    return demo()


if __name__ == "__main__":
    sys.exit(main())
