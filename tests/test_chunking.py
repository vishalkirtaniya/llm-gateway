"""Stage 29 checks - run: python tests/test_chunking.py"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app.rag.chunking_strategies import (
    CASES,
    CONTRACT,
    CORPUS,
    ContextCost,
    add_overlap,
    chunk_fixed,
    chunk_parent_child,
    chunk_recursive,
    chunk_semantic,
    chunk_sentence,
    chunk_stats,
    chunk_turns,
    compare_strategies,
    contextual_chunker,
    contextualize_chunks,
    enforce_bounds,
    late_pool,
    make_chunker,
    outline_llm,
    overlap_ablation,
    recommend,
    split_sentences,
)
from app.rag.rag_pipeline import RAG, SAMPLE_DOCS, Chunk

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"ok {passed}: {name}")


def run(coro):
    return asyncio.run(coro)


TEXT = "word " * 400

try:
    chunk_fixed("abc", 3, 3)
    bad = False
except ValueError:
    bad = True
check("fixed: overlap >= size is rejected", bad)
check(
    "fixed: pieces are at most `size` and overlap by `overlap`",
    all(len(c) <= 100 for c in chunk_fixed(TEXT, 100, 20))
    and chunk_fixed("abcdefghij", 4, 2)[1].startswith("cd"),
)

long_word = "x" * 500
rec = chunk_recursive(long_word + "\n\n" + TEXT, 120)
check(
    "recursive: never exceeds size, even for one giant unbroken word",
    all(len(c) <= 120 for c in rec),
)
check(
    "recursive: nothing is lost",
    "".join("".join(c.split()) for c in chunk_recursive(CONTRACT, 150))
    == "".join(CONTRACT.split()),
)
par = chunk_recursive(
    "First paragraph here.\n\nSecond paragraph is a bit longer than the first one.", 60
)
check(
    "recursive: prefers paragraph boundaries",
    par[0] == "First paragraph here." and len(par) == 2,
)
sent = chunk_recursive("Alpha beta gamma. Delta epsilon zeta. Eta theta iota.", 36)
check(
    "recursive: sentence splits keep their full stop",
    all(c.endswith(".") for c in sent),
)
check(
    "overlap adds the previous tail and grows chunks",
    add_overlap(["alpha beta gamma", "delta epsilon"], 8)[1].startswith("gamma")
    and len(add_overlap(["x" * 30, "y" * 30], 5)[1]) > 30,
)

check(
    "sentences: abbreviations do not split",
    split_sentences("Use tools, e.g. a hammer. Dr. Lee agrees.")
    == ["Use tools, e.g. a hammer.", "Dr. Lee agrees."],
)
check(
    "sentences: decimals and percentages do not split",
    len(split_sentences("Uptime is 99.9% monthly. Credits are 10% of fees.")) == 2,
)
check(
    "sentence windows group N sentences",
    len(chunk_sentence("A b. C d. E f. G h.", 2)) == 2,
)

sem = chunk_semantic(CONTRACT, min_chars=150, max_chars=400)
check("semantic: min_chars stops tiny fragments", all(len(c) >= 100 for c in sem[:-1]))
check("semantic: max_chars stops giant chunks", all(len(c) <= 400 + 120 for c in sem))
check(
    "semantic with a threshold that never fires still respects max_chars",
    all(len(c) < 520 for c in chunk_semantic(CONTRACT, threshold=-1.0, max_chars=300)),
)

turns = chunk_turns("Ann: hello there\nstill Ann talking\nBob: hi\n\nAnn: bye")
check(
    "turns: one chunk per speaker, continuation lines merged",
    turns == ["Ann: hello there still Ann talking", "Bob: hi", "Ann: bye"],
)

check(
    "bounds: oversized pieces are split",
    all(len(p) <= 100 for p in enforce_bounds(["word " * 100], 10, 100)),
)
check(
    "bounds: crumbs merge into neighbours",
    enforce_bounds(["tiny", "a much longer piece of text here"], 10, 100)
    == ["tiny a much longer piece of text here"],
)
check(
    "bounds: a trailing crumb merges backwards",
    len(enforce_bounds(["a long enough first piece here", "end"], 10, 100)) == 1,
)
try:
    enforce_bounds(["x"], 50, 10)
    bounds_bad = False
except ValueError:
    bounds_bad = True
check("bounds: min above max is rejected", bounds_bad)

pcs = chunk_parent_child(CONTRACT, "contract.md", parent_size=400, child_size=120)
check(
    "parent/child: every child knows its parent and fits in it",
    all(
        c.parent and c.text in c.parent and len(c.text) <= 120 and len(c.parent) <= 400
        for c in pcs
    ),
)
rag = RAG(
    chunker=make_chunker("parent_child", size=120, parent_size=500),
    top_k=3,
    min_score=0.0,
)
run(rag.index({"contract.md": CONTRACT}))
hits = run(rag.retrieve("When can either party terminate?"))
check(
    "parent/child: retrieval returns each parent once",
    len({h.chunk.parent for h in hits}) == len(hits),
)
check(
    "parent/child: the model is shown the parent, the search used the child",
    "ninety days" in hits[0].chunk.shown
    and len(hits[0].chunk.shown) > len(hits[0].chunk.text),
)

for name in [
    "fixed",
    "recursive",
    "sentence",
    "semantic",
    "parent_child",
    "turns",
    "document",
]:
    got = make_chunker(name, size=300)(CONTRACT, "contract.md")
    if not got or not all(
        isinstance(c, Chunk) and c.source == "contract.md" for c in got
    ):
        raise AssertionError(name)
check("every strategy yields Chunks tagged with their source", True)
try:
    make_chunker("nonsense")
    unknown = False
except ValueError:
    unknown = True
check("an unknown strategy is rejected", unknown)

stats = chunk_stats(
    make_chunker("recursive", size=200)(CONTRACT, "c"), min_chars=25, max_chars=200
)
check(
    "guarded recursive chunks stay within bounds",
    stats["over_max"] == 0 and stats["under_min"] == 0,
)

noise = RAG(chunker=make_chunker("document"), min_score=0.0, top_k=2)
run(noise.index({"a.md": "alpha text", "b.md": "beta text"}))
check(
    "chunks never span two documents",
    {c.source for c in noise.store.chunks} == {"a.md", "b.md"}
    and len(noise.store.chunks) == 2,
)

calls = []


async def fake_llm(prompt):
    calls.append(prompt)
    return "This chunk is about termination."


cost = ContextCost()
out = run(contextualize_chunks("DOC", ["c1", "c2", "c3"], fake_llm, cost))
check(
    "contextual: one LLM call per chunk, context prepended",
    cost.llm_calls == 3
    and out[0] == "This chunk is about termination.\n\nc1"
    and "<document>DOC</document>" in calls[0],
)


async def flaky(prompt):
    if "c2" in prompt:
        raise RuntimeError("llm down")
    return "ctx"


cost2 = ContextCost()
out2 = run(contextualize_chunks("DOC", ["c1", "c2"], flaky, cost2))
check(
    "contextual: a failed call keeps the plain chunk and is counted",
    out2 == ["ctx\n\nc1", "c2"] and cost2.failures == 1,
)

cost3 = ContextCost()
offline = run(
    contextualize_chunks(CONTRACT, chunk_recursive(CONTRACT, 300), outline_llm, cost3)
)
check(
    "contextual: the offline stand-in works end to end without failures",
    cost3.failures == 0 and any("Termination" in c.split("\n")[0] for c in offline),
)

cx = RAG(
    chunker=contextual_chunker(make_chunker("recursive", size=300), outline_llm),
    top_k=3,
    min_score=0.0,
)
run(cx.index({"contract.md": CONTRACT}))
check(
    "contextual chunker plugs into RAG",
    any(c.text.startswith("From the section") for c in cx.store.chunks),
)

tok = np.arange(24, dtype=np.float32).reshape(8, 3)
pooled = late_pool(tok, [(0, 4), (4, 8)])
check(
    "late pooling gives one unit vector per chunk span",
    pooled.shape == (2, 3)
    and np.allclose(np.linalg.norm(pooled, axis=1), 1.0, atol=1e-5),
)

chunkers = {
    "recursive": make_chunker("recursive", size=300),
    "fixed": make_chunker("fixed", size=300),
    "parent_child": make_chunker("parent_child", size=200, parent_size=800),
}
rows = run(compare_strategies(CORPUS, CASES, chunkers))
check(
    "the comparison reports every strategy with size stats and recall by query type",
    [r["strategy"] for r in rows] == list(chunkers)
    and all({"factoid", "analytical", "multi_hop"} <= set(r["by_kind"]) for r in rows),
)
check(
    "all metrics are valid probabilities",
    all(0 <= r["recall@k"] <= 1 and 0 <= r["mrr"] <= 1 for r in rows),
)
by = {r["strategy"]: r for r in rows}
check(
    "boundary-aware chunkers find every factoid answer",
    by["recursive"]["by_kind"]["factoid"] == 1.0
    and by["parent_child"]["by_kind"]["factoid"] == 1.0,
)
check(
    "fixed-size cuts can slice an answer in half, so it never beats recursive here",
    by["fixed"]["recall@k"] <= by["recursive"]["recall@k"],
)

ab = run(overlap_ablation(CORPUS, CASES))
check(
    "overlap ablation reports both settings",
    [r["overlap"] for r in ab] == [0.0, 0.2] and all(r["chunks"] > 0 for r in ab),
)

check(
    "default advice: recursive, no overlap",
    recommend().strategy == "recursive" and recommend().overlap == 0,
)
check(
    "contracts get contextual retrieval",
    recommend("multi_hop", "contracts").strategy == "contextual",
)
check(
    "multi-hop on generic text gets parent/child",
    recommend("multi_hop").strategy == "parent_child",
)
check(
    "dialog gets turn-level chunks, short texts get one chunk each",
    recommend(corpus="dialog").strategy == "turns"
    and recommend(corpus="short").strategy == "document",
)
check(
    "factoid questions get 256-512 token chunks",
    256 <= recommend("factoid").size_tokens <= 512,
)
try:
    recommend(overlap=0.3)
    refused = False
except ValueError:
    refused = True
check(
    "overlap above 20% is refused without an ablation",
    refused and recommend(overlap=0.3, overlap_ablation_done=True).overlap == 0.3,
)
check(
    "semantic advice warns about the min-token floor",
    any("min-token floor" in n for n in recommend(strategy="semantic").notes),
)

base = RAG(chunk_size=50, overlap=10)
run(base.index(SAMPLE_DOCS))
check("the Stage 28 default word chunker is unchanged", len(base.store.chunks) == 15)

print(f"\nall {passed} checks passed")
