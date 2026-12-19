"""Stage 23 check: propose-then-commit human-in-the-loop. Runs offline; ends with 'All checks passed'."""

import asyncio  # the agent loop and the graph are async
import json  # tool observations are JSON text
import sys  # fixes the import path
import tempfile  # throwaway folders: each check gets its own ledger file
import threading  # the race check
import time  # the slow backend
from dataclasses import replace  # a Proposal with one field changed
from pathlib import Path  # file paths

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)  # lets "python tests/test_propose_commit.py" find app
from app.agents.agent import AgentLoop  # Stage 11
from app.agents.tools import build_default_registry  # Stage 9
from app.adv_frameworks.propose_commit import (  # the code under test
    ALL_YES,
    DROP,
    EMAIL,
    ActionSpec,
    ApprovalGate,
    Committer,
    FakeBackend,
    FakeClock,
    Ledger,
    Proposal,
    StateError,
    build_commit_graph,
    main,
    note_spec,
    review,
)
from app.frameworks.state_machine import Command, JsonFileSaver  # Stage 19
from app.config import settings


def expect_error(fn, kind=Exception):  # the call must raise
    try:
        fn()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


def fresh(
    folder, backend=None, specs=None
):  # a ledger, a fake backend and a committer wired together
    clock = FakeClock()
    ledger = Ledger(Path(folder) / "approvals.db", clock=clock)
    backend = backend or FakeBackend()
    specs = (
        specs
        if specs is not None
        else {
            a: ActionSpec(verify=lambda p, r, b=backend: b.has(p))
            for a in ("email.send", "db.drop_table")
        }
    )
    committer = Committer(
        ledger, {"email.send": backend.execute, "db.drop_table": backend.execute}, specs
    )
    return clock, ledger, backend, committer


def sub(
    folder, name
):  # a fresh subfolder, so a check can build a second, independent ledger
    path = Path(folder) / name
    path.mkdir()
    return path


def approved(
    ledger, clock, proposal, reviewer="alice"
):  # propose and get a valid approval
    key, _ = ledger.propose(proposal)
    assert review(ledger, clock, key, reviewer, ALL_YES).approved
    return key


with tempfile.TemporaryDirectory() as folder:
    # 1. The idempotency key: same thread + action + payload gives the same key; any change gives a different one
    assert (
        EMAIL.key() == replace(EMAIL, intent="other words", lineage="elsewhere").key()
    )  # the story does not matter
    assert (
        EMAIL.key() != replace(EMAIL, payload={**EMAIL.payload, "subject": "x"}).key()
    )
    assert EMAIL.key() != replace(EMAIL, thread_id="t-002").key()
    assert (
        EMAIL.key() != replace(EMAIL, nonce="2").key()
    )  # a deliberate repeat needs a nonce
    print("1. idempotency key: ok")

    # 2. propose is idempotent, and the ledger is durable (a new Ledger object on the same file sees it)
    clock, ledger, backend, committer = fresh(folder)
    key, created = ledger.propose(EMAIL)
    assert created and ledger.get(key)["status"] == "waiting"
    assert ledger.propose(EMAIL) == (key, False)  # resubmission returns the SAME record
    assert Ledger(Path(folder) / "approvals.db").get(key)["intent"] == EMAIL.intent
    assert ledger.proposal(key) == EMAIL
    print("2. propose idempotent and durable: ok")

    # 3. Nothing runs before approval, and the commit path refuses unapproved proposals
    result = committer.commit(key)
    assert result.status == "refused" and not backend.effects
    print("3. unapproved proposal is not executed: ok")

    # 4. Challenge-and-response: every way of rubber-stamping is refused, and refusals are in the audit trail
    key2, _ = ledger.propose(DROP)
    assert (
        "has not been shown" in ledger.approve(key2, "alice", ALL_YES).reasons[0]
    )  # never looked
    ledger.surface(key2, "alice")
    assert (
        "on screen" in ledger.approve(key2, "alice", ALL_YES).reasons[0]
    )  # approved at once
    clock.advance(settings.APPROVAL_MIN_REVIEW_S + 1)
    refused = ledger.approve(key2, "alice", {**ALL_YES, "rollback": False})
    assert (
        not refused.approved and "rollback plan" in refused.reasons[0]
    )  # one unticked box
    assert not ledger.approve(key2, "alice", {}).approved  # no answers at all
    assert not ledger.approve(
        key2, "alice", {k: "yes" for k in ALL_YES}
    ).approved  # truthy but not True
    assert (
        "same identity" in ledger.approve(key2, "agent", ALL_YES).reasons[0]
    )  # the agent cannot review itself
    assert "reviewer must identify" in ledger.approve(key2, "  ", ALL_YES).reasons[0]
    other = ledger.approve(
        key2, "mallory", ALL_YES
    )  # a DIFFERENT person who never opened it
    assert not other.approved and "not been shown" in other.reasons[0]
    assert ledger.get(key2)["status"] == "waiting" and not backend.effects
    assert sum(e["kind"] == "approve_refused" for e in ledger.events(key2)) >= 6
    print(
        "4. rubber stamps refused (not shown, too fast, unticked, empty, truthy, self-review, anonymous): ok"
    )

    # 5. A good approval, then commit executes ONCE, verifies, and retries are no-ops
    assert review(ledger, clock, key2, "alice", ALL_YES).approved
    assert (
        ledger.get(key2)["ack_mode"] == "challenge_response"
        and ledger.get(key2)["reviewer"] == "alice"
    )
    first = committer.commit(key2)
    assert first.status == "committed" and first.executed and first.verified is True
    for _ in range(3):
        again = committer.commit(key2)
        assert again.status == "committed" and not again.executed
    assert len(backend.effects) == 1
    kinds = [e["kind"] for e in ledger.events(key2)]
    assert (
        kinds[0] == "proposed"
        and "surfaced" in kinds
        and "approved" in kinds
        and kinds[-1] == "committed"
    ), kinds
    print("5. approve -> commit once -> retries are no-ops, audit trail complete: ok")

    # 6. Illegal moves are refused: approve twice, reject then commit, commit a rejected proposal
    key3, _ = ledger.propose(replace(EMAIL, thread_id="t-9"))
    ledger.reject(key3, "alice", "wrong list")
    assert ledger.get(key3)["status"] == "rejected"
    assert committer.commit(key3).status == "refused"
    expect_error(lambda: ledger.reject(key3, "alice"), StateError)
    assert not ledger.approve(
        key3, "alice", ALL_YES
    ).approved  # a rejected proposal cannot be approved afterwards
    print("6. illegal transitions refused: ok")

with tempfile.TemporaryDirectory() as folder:
    # 7. The race: two workers commit the same approved proposal at the same moment. Exactly one runs it.
    class SlowBackend(FakeBackend):
        def execute(self, payload, key):
            time.sleep(
                0.3
            )  # long enough for the other thread to arrive while this one is mid-commit
            return super().execute(payload, key)

    backend = SlowBackend(
        honors_key=False
    )  # worst case: the backend does NOT dedupe, only our claim protects us
    clock, ledger, backend, committer = fresh(folder, backend)
    key = approved(ledger, clock, EMAIL)
    results, gate = [], threading.Barrier(2)

    def worker():
        gate.wait()
        results.append(committer.commit(key))

    threads = [threading.Thread(target=worker) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(backend.effects) == 1, backend.effects
    assert sorted(r.status for r in results) == ["committed", "in_progress"], [
        r.status for r in results
    ]
    assert (
        sum(r.executed for r in results) == 1
        and ledger.get(key)["status"] == "committed"
    )
    print("7. two simultaneous commits: exactly one executes: ok")

with tempfile.TemporaryDirectory() as folder:
    # 8. Crash between "ran" and "recorded": recovery VERIFIES instead of re-running
    clock, ledger, backend, committer = fresh(folder)
    key = approved(ledger, clock, EMAIL)
    ledger.claim(key)  # a worker claims ...
    backend.execute(EMAIL.payload, key)  # ... the effect happens ...
    # ... and the worker dies. The proposal is stuck in `committing`.
    assert (
        committer.commit(key).status == "in_progress" and len(backend.effects) == 1
    )  # nobody else may barge in
    assert ledger.stuck() == [] and ledger.stuck(older_than_s=0) == [key]
    clock.advance(settings.APPROVAL_STUCK_AFTER_S + 1)
    assert ledger.stuck() == [key]
    recovered = committer.recover(key)
    assert (
        recovered.status == "committed"
        and not recovered.executed
        and len(backend.effects) == 1
    )
    # the other branch: the worker died BEFORE the effect, so recovery makes the proposal retryable
    before = replace(
        EMAIL, thread_id="t-b", payload={"to": "b@example.com", "subject": "b"}
    )
    key_b = approved(ledger, clock, before)
    ledger.claim(key_b)
    assert not backend.has(before.payload)
    again = committer.recover(key_b)
    assert again.status == "approved" and ledger.get(key_b)["status"] == "approved"
    assert committer.commit(key_b).status == "committed" and backend.has(
        before.payload
    )  # and now it can be committed
    # no verifier: we cannot tell, so we do NOT guess; a human is alerted
    clock2, ledger2, backend2, committer2 = fresh(sub(folder, "b"), specs={})
    key_c = approved(ledger2, clock2, EMAIL)
    ledger2.claim(key_c)
    assert (
        committer2.recover(key_c).status == "committing"
        and committer2.alerts
        and ledger2.get(key_c)["status"] == "committing"
    )
    print(
        "8. crash recovery: verify first, retry only when safe, alert when unknowable: ok"
    )

with tempfile.TemporaryDirectory() as folder:
    # 9. Verify catches "the commit ran but the effect is not there": roll back, or alert when there is no rollback
    class LyingBackend(
        FakeBackend
    ):  # says ok, persists nothing (a network partition, a lost write)
        def execute(self, payload, key):
            return {"ok": True}

    undone = []
    lying = LyingBackend()
    spec = ActionSpec(
        verify=lambda p, r: lying.has(p), rollback=lambda p, r: undone.append(p)
    )
    clock, ledger, _, committer = fresh(folder, lying, {"email.send": spec})
    key = approved(ledger, clock, EMAIL)
    result = committer.commit(key)
    assert (
        result.status == "rolled_back"
        and result.verified is False
        and undone == [EMAIL.payload]
        and committer.alerts
    )
    key_n = approved(ledger, clock, replace(EMAIL, thread_id="t-n"))
    committer_n = Committer(
        ledger,
        {"email.send": lying.execute},
        {"email.send": ActionSpec(verify=lambda p, r: lying.has(p))},
    )
    result = committer_n.commit(key_n)
    assert (
        result.status == "verify_failed"
        and committer_n.alerts
        and ledger.get(key_n)["status"] == "verify_failed"
    )
    assert (
        committer_n.commit(key_n).status == "refused"
    )  # a known-bad state is never retried by itself
    print("9. verify failure: rollback or alert: ok")

with tempfile.TemporaryDirectory() as folder:
    # 10. The executor raises: if the effect is nevertheless there (a timeout after success) we do not double-run
    class FlakyBackend(FakeBackend):
        def __init__(self, fail_after_effect):
            super().__init__()
            self.fail_after_effect, self.calls = fail_after_effect, 0

        def execute(self, payload, key):
            self.calls += 1
            if self.fail_after_effect or self.calls == 1:
                if self.fail_after_effect:
                    super().execute(payload, key)
                raise TimeoutError("backend timed out")
            return super().execute(payload, key)

    flaky = FlakyBackend(fail_after_effect=True)
    clock, ledger, _, committer = fresh(folder, flaky)
    key = approved(ledger, clock, EMAIL)
    result = committer.commit(key)
    assert (
        result.status == "committed"
        and "effect is present" in result.note
        and len(flaky.effects) == 1
    )
    flaky2 = FlakyBackend(fail_after_effect=False)  # fails BEFORE the effect, once
    clock, ledger, _, committer = fresh(sub(folder, "x"), flaky2)
    key = approved(ledger, clock, EMAIL)
    assert committer.commit(key).status == "failed" and not flaky2.effects
    retry = committer.commit(key)  # `failed` is retryable without a new approval
    assert retry.status == "committed" and len(flaky2.effects) == 1
    print("10. executor errors: no double-run, failed is retryable: ok")

with tempfile.TemporaryDirectory() as folder:
    # 11. The lesson's exercise 1: a key that changes on retry defeats idempotency. A deliberate repeat uses a nonce.
    clock, ledger, backend, committer = fresh(folder)
    k1 = approved(ledger, clock, EMAIL)
    k2 = approved(ledger, clock, replace(EMAIL, nonce="second send, on purpose"))
    committer.commit(k1), committer.commit(k2)
    assert (
        k1 != k2 and len(backend.effects) == 2
    )  # two intended sends, two effects; each one still retry-safe
    committer.commit(k1), committer.commit(k2)
    assert len(backend.effects) == 2
    print("11. nonce for intentional repeats: ok")

with tempfile.TemporaryDirectory() as folder:
    # 12. The gate in front of the Stage 9 registry, driven by the Stage 11 loop (the loop needs no changes)
    notes = Path(folder) / "notes.txt"
    clock = FakeClock()
    ledger = Ledger(Path(folder) / "approvals.db", clock=clock)
    gate = ApprovalGate(
        build_default_registry(notes_path=notes),
        ledger,
        "run-1",
        {"save_note": note_spec(notes)},
        lineage="user asked for a note",
    )

    def decide(history, tools):
        if history[-1]["role"] == "user":
            return {
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "save_note",
                        "arguments": {"text": "v1.2 ships Friday"},
                    },
                    {"id": "c2", "name": "add", "arguments": {"a": 17, "b": 25}},
                ]
            }
        return {"content": "done"}

    result = asyncio.run(
        AgentLoop(gate.registry, decide, confirm=gate.confirm).run(
            "save a note and add 17 and 25"
        )
    )
    saved, added = (json.loads(s.observation) for s in result.steps)
    assert saved["status"] == "pending_approval" and "NOT executed" in saved["message"]
    assert added == {"sum": 42}  # a harmless tool passes straight through the gate
    assert not notes.exists()  # the consequential tool did NOT run
    key = saved["proposal_id"]
    shown = ledger.surface(key, "carol")
    assert shown["intent"] == "Save the note: v1.2 ships Friday" and shown[
        "permissions"
    ] == ["append:notes.txt"]
    assert (
        shown["lineage"] == "user asked for a note" and shown["proposed_by"] == "agent"
    )
    clock.advance(5)
    assert ledger.approve(key, "carol", ALL_YES).approved
    assert (
        gate.committer.commit(key).status == "committed"
        and notes.read_text() == "v1.2 ships Friday\n"
    )
    # the model retries the same call later: it learns the truth and nothing is written twice
    result = asyncio.run(
        AgentLoop(gate.registry, decide, confirm=gate.confirm).run("save a note again")
    )
    assert json.loads(result.steps[0].observation)["status"] == "committed"
    assert notes.read_text() == "v1.2 ships Friday\n"
    # verify reads the file back; rollback removes the line again
    spec = note_spec(notes)
    assert spec.verify({"text": "v1.2 ships Friday"}, None) and not spec.verify(
        {"text": "never written"}, None
    )
    spec.rollback({"text": "v1.2 ships Friday"}, None)
    assert notes.read_text() == "" and not spec.verify(
        {"text": "v1.2 ships Friday"}, None
    )
    # a consequential tool with NO spec is still gated, with the pessimistic defaults
    bare = ApprovalGate(
        build_default_registry(notes_path=notes),
        Ledger(Path(folder) / "b.db", clock=clock),
        "run-2",
    )
    bare_result = asyncio.run(
        AgentLoop(bare.registry, decide, confirm=bare.confirm).run("x")
    )
    only = bare.ledger.get(json.loads(bare_result.steps[0].observation)["proposal_id"])
    assert "unknown" in only["blast_radius"] and "none known" in only["rollback_plan"]
    print(
        "12. gate + Stage 11 loop: propose only, harmless tools pass, retries learn the truth: ok"
    )

with tempfile.TemporaryDirectory() as folder:
    # 13. Durable workflow: the graph waits in its checkpoint, the approval arrives later from ANOTHER process
    clock = FakeClock()
    db = Path(folder) / "approvals.db"
    backend = FakeBackend()
    specs = {"email.send": ActionSpec(verify=lambda p, r: backend.has(p))}

    def process():  # everything a process owns; nothing is shared with the next one except the two files
        ledger = Ledger(db, clock=clock)
        committer = Committer(ledger, {"email.send": backend.execute}, specs)
        return ledger, build_commit_graph(
            ledger, committer, JsonFileSaver(Path(folder))
        )

    ledger, graph = process()
    paused = asyncio.run(graph.invoke({"proposal": EMAIL.to_dict()}, "wf-1"))
    assert (
        paused.status == "interrupt"
        and paused.next == "await_approval"
        and paused.state["status"] == "waiting"
    )
    assert not backend.effects
    ledger, graph = process()  # "two days later, after a restart"
    early = asyncio.run(
        graph.invoke(Command(resume=True), "wf-1")
    )  # somebody pokes it before anyone approved
    assert (
        early.status == "interrupt"
        and early.state["status"] == "waiting"
        and not backend.effects
    )  # still safe
    ledger, graph = process()
    assert review(
        ledger, clock, paused.state["key"], "dana", ALL_YES
    ).approved  # the reviewer, in a different process
    done = asyncio.run(graph.invoke(Command(resume=True), "wf-1"))
    assert (
        done.status == "done"
        and done.state["status"] == "committed"
        and len(backend.effects) == 1
    )
    assert done.state["trace"][-3:] == ["await_approval", "commit", "finish"]
    # a rejection ends the workflow without running anything
    ledger, graph = process()
    other = replace(EMAIL, thread_id="t-rej")
    paused = asyncio.run(graph.invoke({"proposal": other.to_dict()}, "wf-2"))
    ledger.reject(paused.state["key"], "dana", "wrong list")
    done = asyncio.run(graph.invoke(Command(resume=True), "wf-2"))
    assert done.state["status"] == "rejected" and len(backend.effects) == 1
    # submitting an already-committed proposal again goes straight to the end
    again = asyncio.run(graph.invoke({"proposal": EMAIL.to_dict()}, "wf-3"))
    assert (
        again.status == "done"
        and again.state["status"] == "committed"
        and len(backend.effects) == 1
    )
    print(
        "13. durable workflow: approval after a restart, early poke is safe, rejection, resubmission: ok"
    )

assert main([]) == 0  # the offline demo runs end to end
print("All checks passed")
