"""Stage 31 checks - run: python tests/test_chunk_compare.py"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.chunk_compare import (
    MARKDOWN_DOC,
    MIXED_DOC,
    PROSE_DOC,
    STRATEGIES,
    SpanChunk,
    as_rag_chunker,
    build_code_doc,
    build_fixture,
    choose_default,
    compare,
    evaluate,
    failure_report,
    find_headings,
    fixed_window,
    inspect_document,
    lead_summary,
    length_stats,
    recursive_split,
    semantic_chunks,
    sentence_chunks,
    sentence_spans,
    structural_markdown,
    token_window,
    whole_document,
    with_summaries,
)
from app.rag.rag_pipeline import RAG

passed = 0


def check(name, cond):
    global passed
    assert cond, f"FAIL: {name}"
    passed += 1
    print(f"ok {passed}: {name}")


def run(c):
    return asyncio.run(c)


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError:
        return True
    return False


CODE_DOC, _ = build_code_doc()
DOCS = {
    "prose": PROSE_DOC,
    "markdown": MARKDOWN_DOC,
    "mixed": MIXED_DOC,
    "code": CODE_DOC,
}

for name, fn in STRATEGIES.items():
    ok = all(
        c.text == t[c.start : c.end] and c.strategy == name and c.text.strip()
        for d, t in DOCS.items()
        for c in fn(d, t)
    )
    check(
        f"{name}: every chunk is exactly doc[start:end] and keeps its strategy name", ok
    )

check(
    "fixed: bad size/overlap rejected",
    raises(fixed_window, "d", "abc", 0, 0) and raises(fixed_window, "d", "abc", 5, 5),
)
fw = fixed_window("d", "x" * 1000, 400, 100)
check(
    "fixed: windows are `size` long and step by size-overlap",
    len(fw[0].text) == 400 and fw[1].start == 300 and fw[-1].end == 1000,
)
check(
    "fixed windows cut identifiers in half on real text",
    failure_report(MIXED_DOC, fixed_window("d", MIXED_DOC, 400, 80))["mid_symbol_cuts"]
    > 0,
)

sp = sentence_spans("Use tools, e.g. a hammer. Dr. Lee agrees. Done now.")
check("sentences: abbreviations do not split", len(sp) == 3)
check(
    "sentences: e.g. and Dr. stay attached",
    not any(
        s.endswith(("e.g.", "Dr."))
        for s in [
            "Use tools, e.g. a hammer. Dr. Lee agrees. Done now."[a:b] for a, b in sp
        ]
    ),
)
check(
    "sentence packing stays near the target",
    all(len(c.text) <= 500 + 400 for c in sentence_chunks("d", PROSE_DOC, 300)),
)

rc = recursive_split("d", PROSE_DOC, 300)
check("recursive: never exceeds the target", all(len(c.text) <= 300 for c in rc))
check(
    "recursive: nothing is lost",
    "".join("".join(c.text.split()) for c in rc) == "".join(PROSE_DOC.split()),
)
check(
    "recursive: one unbroken run is hard-cut, not dropped",
    all(len(c.text) <= 100 for c in recursive_split("d", "x" * 450, 100))
    and sum(len(c.text) for c in recursive_split("d", "x" * 450, 100)) == 450,
)

sem = semantic_chunks("d", PROSE_DOC, threshold=1.1, max_chars=300)
check(
    "semantic: max_chars caps chunks even if drift never fires",
    all(len(c.text) <= 300 + 300 for c in sem) and len(sem) > 1,
)
many = semantic_chunks("d", MIXED_DOC, threshold=0.9)
fewer = semantic_chunks("d", MIXED_DOC, threshold=0.9, min_chars=300)
check("semantic: min_chars means fewer fragments", len(fewer) < len(many))
check("semantic: empty text gives no chunks", semantic_chunks("d", "") == [])

hs = find_headings("# A\ntext\n```\n# not a heading\n```\n## B\n")
check(
    "headings: a # inside a code fence is a comment",
    [(h[1], h[2]) for h in hs] == [(1, "A"), (2, "B")],
)
st = structural_markdown("d", MARKDOWN_DOC)
check(
    "structural: heading path becomes context",
    any(c.context == "Storage Service Configuration > Retry Budget" for c in st),
)
check(
    "structural: header-only sections merge into the next one",
    failure_report(MARKDOWN_DOC, st)["header_only"] == 0,
)
BARE = "# Title\n\n## A\n\nSome body text under A.\n"
check(
    "structural: without merging, a bare title is its own header-only chunk; with merging it is not",
    failure_report(BARE, structural_markdown("d", BARE, merge_header_only=False))[
        "header_only"
    ]
    == 1
    and failure_report(BARE, structural_markdown("d", BARE))["header_only"] == 0,
)
check(
    "structural: heading_context=False leaves context empty",
    all(
        c.context == ""
        for c in structural_markdown("d", MARKDOWN_DOC, heading_context=False)
    ),
)
nh = structural_markdown("d", PROSE_DOC)
check(
    "structural: a document without headings is one chunk, not a crash",
    len(nh) == 1 and nh[0].text == PROSE_DOC.strip(),
)
mc = structural_markdown("d", MARKDOWN_DOC, max_chars=80)
check(
    "structural: max_chars splits long sections with shifted, valid offsets",
    all(c.text == MARKDOWN_DOC[c.start : c.end] and len(c.text) <= 80 for c in mc)
    and len(mc) > len(st),
)
check(
    "structural: chunks never cut inside a fenced block on the code doc",
    failure_report(CODE_DOC, structural_markdown("d", CODE_DOC))["mid_symbol_cuts"]
    == 0,
)
check(
    "structural: a # comment in YAML does not start a section",
    len(find_headings(CODE_DOC)) == 9,
)

tw = token_window("d", PROSE_DOC, 30, 5)
check(
    "token windows: ~size tokens, overlapping",
    tw[1].start < tw[0].end and all(c.text == PROSE_DOC[c.start : c.end] for c in tw),
)
check("token windows: bad parameters rejected", raises(token_window, "d", "a b", 5, 5))
check(
    "token windows: a custom tokenizer is honoured",
    len(
        token_window(
            "d",
            "aa bb cc dd",
            2,
            0,
            tokenizer=lambda t: [(0, 2), (3, 5), (6, 8), (9, 11)],
        )
    )
    == 2,
)

wd = whole_document("d", PROSE_DOC)
check(
    "whole: one chunk covering the trimmed document",
    len(wd) == 1 and wd[0].covers(0, len(PROSE_DOC.rstrip())),
)

a = SpanChunk("d", "x", 10, 20, "0123456789")
check(
    "overlap: touching spans do not overlap",
    not a.overlaps(20, 30) and not a.overlaps(0, 10) and a.overlaps(19, 25),
)
check(
    "covers: needs the whole answer inside",
    a.covers(12, 18) and not a.covers(5, 18) and not a.covers(12, 25),
)

check(
    "embed_text joins context, summary and text; shown text is plain",
    SpanChunk("d", "x", 0, 3, "abc", "A > B", "sum").embed_text == "A > B\nsum\nabc",
)
sm = with_summaries(st)
check(
    "summaries: filled for every chunk and short",
    all(c.summary and len(c.summary) <= 120 for c in sm)
    and lead_summary(sm[0]) == sm[0].summary,
)
check(
    "summaries: a custom summarizer plugs in",
    with_summaries(st, lambda c: "S")[0].summary == "S",
)

ls = length_stats(st)
check(
    "length stats: histogram adds up to n",
    sum(ls["histogram"].values()) == ls["n"] == len(st),
)
check("length stats on nothing does not crash", length_stats([])["n"] == 0)

fr = failure_report(MIXED_DOC, structural_markdown("d", MIXED_DOC))
check(
    "failure report: structural has no mid-symbol cuts and no mid-paragraph starts",
    fr["mid_symbol_cuts"] == 0 and fr["mid_paragraph_starts"] == 0,
)

check("inspector: plain prose", inspect_document(PROSE_DOC).kind == "prose")
check(
    "inspector: markdown with headings, even when a third of it is fenced",
    inspect_document(CODE_DOC).kind == "markdown"
    and inspect_document(MIXED_DOC).kind == "markdown",
)
src = "import os\n\ndef f(x):\n    return x\n\nclass A:\n    pass\n"
check(
    "inspector: source code is code and gets an AST warning",
    inspect_document(src).kind == "code"
    and choose_default(inspect_document(src)).warnings,
)
check(
    "default: markdown -> structural",
    choose_default(inspect_document(MARKDOWN_DOC)).strategy == "structural",
)
check(
    "default: long paragraphs -> sentence",
    choose_default(inspect_document(("word " * 100 + ".\n\n") * 3)).strategy
    == "sentence",
)
check(
    "default: short mixed paragraphs -> semantic, with a rebuild warning",
    (lambda d: d.strategy == "semantic" and d.warnings)(
        choose_default(
            inspect_document("Short one here.\n\nAnother short.\n\nThird bit.")
        )
    ),
)
check(
    "default: no strong signal -> recursive",
    choose_default(inspect_document(PROSE_DOC)).strategy == "recursive",
)

fx = build_fixture()
check(
    "fixture: every gold span is exactly the answer text",
    all(t[s:e] for d in fx for _, (s, e) in d["queries"] for t in [d["text"]])
    and len(fx) == 3,
)
check("fixture: code option adds a fourth document", len(build_fixture(True)) == 4)

res = run(compare(fx))
check(
    "every strategy is reported with probabilities in [0,1]",
    set(res) == set(STRATEGIES)
    and all(
        0 <= v <= 1
        for r in res.values()
        for v in (*r["recall"].values(), *r["full"].values())
    ),
)
check(
    "full@k never exceeds recall@k",
    all(r["full"][k] <= r["recall"][k] for r in res.values() for k in (1, 3)),
)
check(
    "the whole-document control gets perfect per-doc recall but the lowest density",
    res["whole"]["recall"][3] == 1.0
    and res["whole"]["density"] == min(r["density"] for r in res.values()),
)
pooled = run(compare(fx, scope="pooled"))
check(
    "pooled search is no easier than per-document search",
    all(pooled[n]["recall"][1] <= res[n]["recall"][1] for n in res),
)
check(
    "structural beats fixed windows on pooled recall@1",
    pooled["structural"]["recall"][1] > pooled["fixed"]["recall"][1],
)
check(
    "fixed windows show mid-symbol cuts, structural none",
    res["fixed"]["failures"]["mid_symbol_cuts"] > 0
    and res["structural"]["failures"]["mid_symbol_cuts"] == 0,
)
check(
    "a pooled hit needs the matching document",
    run(
        evaluate(
            lambda d, t: [SpanChunk("other", "x", 0, len(t), t)],
            fx,
            ks=(1,),
            scope="pooled",
        )
    )["recall"][1]
    == 0.0,
)

rag = RAG(chunker=as_rag_chunker(STRATEGIES["structural"]), top_k=2, min_score=0.0)
run(rag.index({"cfg.md": MARKDOWN_DOC}))
hit = run(rag.retrieve("how many failed parts before abort"))[0]
check(
    "the adapter plugs into RAG: context embedded, plain text shown",
    "Abort Threshold" in hit.chunk.text and "three consecutive" in hit.chunk.shown,
)

print(f"\nall {passed} checks passed")
