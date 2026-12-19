"""Stage 31 - Chunking strategies, compared against gold-labelled answer spans.

Stage 29 gave you the chunkers and the decision table. This stage is the benchmark that
decides between them: every chunk knows its exact character span in the source document,
every question carries the span that answers it, and the harness reports

    recall@k   does any top-k chunk OVERLAP the answer span  (the lesson's metric)
    full@k     does a top-k chunk fully CONTAIN the answer span (an answer cut in half is not found)
    density    answer length / chunk length (a whole-document "chunk" overlaps everything, and says nothing)
    failures   mid-symbol cuts, header-only chunks, orphan / oversized chunks, mid-paragraph starts

Strategies: fixed | sentence | recursive | semantic | structural (markdown, fence-aware) | token | whole.
Also: heading-path context, per-chunk summaries, an inspector that picks a default WITHOUT running
the benchmark, and an adapter that plugs any chunker into the Stage 28 `RAG`.

Run:  python -m app.rag.chunk_compare
"""

from __future__ import annotations

import asyncio
import re
import sys
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..foundation.embeddings import normalize
from .embedding_models import HashEmbedder
from .rag_pipeline import Chunk

Span = Tuple[int, int]

# 1. A chunk that knows where it came from


@dataclass(frozen=True)
class SpanChunk:
    doc_id: str
    strategy: (
        str  # kept on every chunk so a regression can be attributed to a chunker later
    )
    start: int
    end: int
    text: str  # always exactly doc[start:end]
    context: str = ""  # heading path, e.g. "Storage > Retry Budget"
    summary: str = ""

    def overlaps(self, gold_start: int, gold_end: int) -> bool:
        return not (self.end <= gold_start or self.start >= gold_end)

    def covers(self, gold_start: int, gold_end: int) -> bool:
        return self.start <= gold_start and self.end >= gold_end

    @property
    def embed_text(self) -> str:
        """What gets embedded: context and summary help retrieval, the plain text is what is shown."""
        return "\n".join(p for p in (self.context, self.summary, self.text) if p)


def _trim(text: str, s: int, e: int) -> Span:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def _make(
    doc_id: str, strategy: str, text: str, spans: Sequence[Span], context: str = ""
) -> List[SpanChunk]:
    out = []
    for s, e in spans:
        s, e = _trim(text, s, e)
        if e > s:
            out.append(SpanChunk(doc_id, strategy, s, e, text[s:e], context))
    return out


# 2. Fixed window


def fixed_window(
    doc_id: str, text: str, size: int = 400, overlap: int = 80
) -> List[SpanChunk]:
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be non-negative and smaller than size")
    spans, i = [], 0
    while i < len(text):
        end = min(i + size, len(text))
        spans.append((i, end))
        if end == len(text):
            break
        i += size - overlap
    return [
        SpanChunk(doc_id, "fixed", s, e, text[s:e])
        for s, e in spans
        if text[s:e].strip()
    ]


# 3. Sentences


_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_ABBREVIATIONS = ("e.g.", "i.e.", "Dr.", "Mr.", "Mrs.", "Ms.", "vs.")


def sentence_spans(text: str, lo: int = 0, hi: Optional[int] = None) -> List[Span]:
    hi = len(text) if hi is None else hi
    spans, cursor = [], lo
    for m in _BOUNDARY.finditer(text, lo, hi):
        if text[lo : m.start()].endswith(_ABBREVIATIONS):
            continue
        if m.start() > cursor:
            spans.append((cursor, m.start()))
        cursor = m.end()
    if cursor < hi:
        spans.append((cursor, hi))
    return spans


def sentence_chunks(doc_id: str, text: str, target: int = 500) -> List[SpanChunk]:
    spans: List[Span] = []
    cur: Optional[Span] = None
    for s, e in sentence_spans(text):
        if cur and e - cur[0] > target:
            spans.append(cur)
            cur = (s, e)
        else:
            cur = (cur[0], e) if cur else (s, e)
    if cur:
        spans.append(cur)
    return _make(doc_id, "sentence", text, spans)


# 4. Recursive split (offset-native: pieces are verbatim slices, separators are never lost)

_SEPS = [
    re.compile(r"\n\s*\n"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?])\s+"),
    re.compile(r"\s+"),
]


def _parts(text: str, lo: int, hi: int, sep: "re.Pattern[str]") -> List[Span]:
    parts, cursor = [], lo
    for m in sep.finditer(text, lo, hi):
        if m.start() > cursor:
            parts.append((cursor, m.start()))
        cursor = m.end()
    if cursor < hi:
        parts.append((cursor, hi))
    return parts


def _recurse(text: str, lo: int, hi: int, level: int, target: int) -> List[Span]:
    s, e = _trim(text, lo, hi)
    if e <= s:
        return []
    if e - s <= target:
        return [(s, e)]
    if level >= len(_SEPS):
        return [
            (i, min(i + target, e)) for i in range(s, e, target)
        ]  # one unbroken run: hard cut
    parts = _parts(text, s, e, _SEPS[level])
    if len(parts) <= 1:
        return _recurse(text, s, e, level + 1, target)
    out: List[Span] = []
    cur: Optional[Span] = None
    for ps, pe in parts:
        if pe - ps > target:
            if cur:
                out.append(cur)
                cur = None
            out.extend(_recurse(text, ps, pe, level + 1, target))
        elif cur and pe - cur[0] <= target:
            cur = (cur[0], pe)
        else:
            if cur:
                out.append(cur)
            cur = (ps, pe)
    if cur:
        out.append(cur)
    return out


def recursive_split(doc_id: str, text: str, target: int = 500) -> List[SpanChunk]:
    return _make(doc_id, "recursive", text, _recurse(text, 0, len(text), 0, target))


# 5. Semantic clustering (centroid drift)


def _hash_embed(sentences: Sequence[str]) -> np.ndarray:
    emb = HashEmbedder(96)
    return normalize(np.vstack([emb._vec(s) for s in sentences]))


def semantic_chunks(
    doc_id: str,
    text: str,
    threshold: float = 0.55,
    max_chars: int = 900,
    min_chars: int = 0,
    embed: Callable[[Sequence[str]], np.ndarray] = _hash_embed,
) -> List[SpanChunk]:
    """Cut when the next sentence drifts from the running centroid. max_chars stops one giant chunk;
    min_chars stops fragments. NOTE: the chunks depend on `embed`, so pin it separately from retrieval."""
    sents = sentence_spans(text)
    if not sents:
        return []
    vecs = embed([text[s:e] for s, e in sents])
    spans: List[Span] = []
    cur = [sents[0]]
    centroid, n = vecs[0].copy(), 1
    for (s, e), v in zip(sents[1:], vecs[1:]):
        size = cur[-1][1] - cur[0][0]
        drift = (
            float(centroid @ v)
            / ((np.linalg.norm(centroid) * np.linalg.norm(v)) or 1.0)
            < threshold
        )
        if (drift and size >= min_chars) or (e - cur[0][0]) > max_chars:
            spans.append((cur[0][0], cur[-1][1]))
            cur, centroid, n = [(s, e)], v.copy(), 1
        else:
            cur.append((s, e))
            centroid = (centroid * n + v) / (n + 1)
            n += 1
    spans.append((cur[0][0], cur[-1][1]))
    return _make(doc_id, "semantic", text, spans)


# 6. Structural markdown (fence-aware, with heading-path context)

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def find_headings(text: str) -> List[Tuple[int, int, str]]:
    """(offset, level, title) for real headings. A '#' line inside a ``` fence is a comment, not a heading."""
    out, in_fence, pos = [], False, 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
        elif not in_fence:
            m = _HEADING.match(line.rstrip("\n"))
            if m:
                out.append((pos, len(m.group(1)), m.group(2)))
        pos += len(line)
    return out


def structural_markdown(
    doc_id: str,
    text: str,
    merge_header_only: bool = True,
    heading_context: bool = True,
    max_chars: Optional[int] = None,
) -> List[SpanChunk]:
    heads = find_headings(text)
    if not heads:
        return (
            [SpanChunk(doc_id, "structural", *_trim(text, 0, len(text)), text.strip())]
            if text.strip()
            else []
        )
    bounds = [h[0] for h in heads] + [len(text)]
    sections: List[Tuple[int, int, str]] = []
    stack: List[Tuple[int, str]] = []
    if heads[0][0] > 0 and text[: heads[0][0]].strip():
        sections.append((0, heads[0][0], ""))
    for i, (off, level, title) in enumerate(heads):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        sections.append(
            (
                off,
                bounds[i + 1],
                " > ".join(t for _, t in stack) if heading_context else "",
            )
        )
    if merge_header_only:  # a heading with nothing under it (before the next heading) joins the section after it
        merged: List[Tuple[int, int, str]] = []
        carry: Optional[int] = None
        for s, e, ctx in sections:
            body = [
                ln
                for ln in text[s:e].splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
            if not body and e < len(text):
                carry = s if carry is None else carry
                continue
            merged.append((carry if carry is not None else s, e, ctx))
            carry = None
        if carry is not None:
            merged.append((carry, len(text), sections[-1][2]))
        sections = merged
    out: List[SpanChunk] = []
    for s, e, ctx in sections:
        if max_chars and e - s > max_chars:
            for c in recursive_split(
                doc_id, text[s:e], max_chars
            ):  # offsets are relative to the slice: shift them back
                out.append(
                    replace(
                        c,
                        strategy="structural",
                        context=ctx,
                        start=c.start + s,
                        end=c.end + s,
                    )
                )
        else:
            out.extend(_make(doc_id, "structural", text, [(s, e)], ctx))
    return out


# 7. Token window (exercise 1) and the whole-document baseline

_TOKEN = re.compile(r"\w+|[^\w\s]")


def token_window(
    doc_id: str,
    text: str,
    size: int = 100,
    overlap: int = 20,
    tokenizer: Optional[Callable[[str], List[Span]]] = None,
) -> List[SpanChunk]:
    """Windows of N TOKENS, not characters. Default tokenizer is a regex (words and punctuation, closer to BPE
    than splitting on spaces); pass a tiktoken-based one for exact model tokens."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    toks = tokenizer(text) if tokenizer else [m.span() for m in _TOKEN.finditer(text)]
    out, i = [], 0
    while i < len(toks):
        j = min(i + size, len(toks))
        s, e = toks[i][0], toks[j - 1][1]
        out.append(SpanChunk(doc_id, "token", s, e, text[s:e]))
        if j == len(toks):
            break
        i += size - overlap
    return out


def whole_document(doc_id: str, text: str) -> List[SpanChunk]:
    """The control that exposes the metric: it overlaps every answer and tells you nothing."""
    s, e = _trim(text, 0, len(text))
    return [SpanChunk(doc_id, "whole", s, e, text[s:e])] if e > s else []


# 8. Summaries (exercise 4)


def lead_summary(chunk: SpanChunk, limit: int = 120) -> str:
    """Offline stand-in for an LLM one-liner: the chunk's first sentence."""
    first = re.split(r"(?<=[.!?])\s", chunk.text.strip(), maxsplit=1)[0]
    first = re.sub(r"^#+\s*", "", first)
    return first if len(first) <= limit else first[: limit - 3] + "..."


def with_summaries(
    chunks: Sequence[SpanChunk], summarize: Callable[[SpanChunk], str] = lead_summary
) -> List[SpanChunk]:
    return [replace(c, summary=summarize(c)) for c in chunks]


# 9. Failure modes the recall table will not show


def _inside_word(text: str, p: int) -> bool:
    return (
        0 < p < len(text)
        and (text[p - 1].isalnum() or text[p - 1] == "_")
        and (text[p].isalnum() or text[p] == "_")
    )


def failure_report(
    text: str, chunks: Sequence[SpanChunk], target: int = 500
) -> Dict[str, int]:
    cuts = {p for c in chunks for p in (c.start, c.end) if 0 < p < len(text)}
    return {
        "mid_symbol_cuts": sum(_inside_word(text, p) for p in cuts),
        "header_only": sum(
            all(ln.lstrip().startswith("#") for ln in c.text.splitlines() if ln.strip())
            for c in chunks
        ),
        "undersized": sum(len(c.text) < target * 0.25 for c in chunks),
        "oversized": sum(len(c.text) > target * 1.5 for c in chunks),
        "mid_paragraph_starts": sum(
            c.start > 0 and not text[: c.start].rstrip(" \t").endswith("\n")
            for c in chunks
        ),
    }


def length_stats(chunks: Sequence[SpanChunk]) -> Dict[str, Any]:
    sizes = sorted(len(c.text) for c in chunks) or [0]
    edges = [100, 300, 600, 1000]
    labels = ["<100", "100-300", "300-600", "600-1000", ">1000"]
    hist = dict.fromkeys(labels, 0)
    for s in sizes:
        hist[labels[sum(s >= e for e in edges)]] += 1
    return {
        "n": len(chunks),
        "mean": round(sum(sizes) / len(sizes), 1),
        "p50": sizes[len(sizes) // 2],
        "min": sizes[0],
        "max": sizes[-1],
        "histogram": hist,
    }


# 10. Pick a default without running the benchmark


@dataclass
class DocInfo:
    kind: str  # prose | markdown | code
    headings: int
    code_ratio: float
    avg_paragraph_chars: float


def inspect_document(text: str) -> DocInfo:
    headings = len(find_headings(text))
    fenced, in_fence = 0, False
    for line in text.splitlines(keepends=True):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            fenced += len(line)
        elif in_fence:
            fenced += len(line)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    codey = sum(
        bool(
            re.match(
                r"\s*(def |class |import |from \w+ import|function |const |let |#include|public |\}|\{)",
                ln,
            )
        )
        for ln in lines
    )
    ratio = fenced / len(text) if text else 0.0
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    avg = sum(len(p) for p in paragraphs) / len(paragraphs) if paragraphs else 0.0
    # "code" means source code. A markdown reference with fenced snippets stays "markdown": the structural
    # chunker is fence-aware and measured best on it (see the demo), so fenced share alone must not demote it.
    kind = (
        "code"
        if ((ratio >= 0.5 and headings < 2) or (lines and codey / len(lines) >= 0.3))
        else "markdown"
        if headings >= 2
        else "prose"
    )
    return DocInfo(kind, headings, round(ratio, 3), round(avg, 1))


@dataclass
class Default:
    strategy: str
    params: Dict[str, Any]
    reasons: List[str]
    warnings: List[str]


def choose_default(info: DocInfo) -> Default:
    if info.kind == "code":
        return Default(
            "recursive",
            {"target": 800},
            ["code needs an AST-aware splitter"],
            [
                "AST-aware chunking is out of scope here: recursive is only a fallback, and fixed windows would cut identifiers in half"
            ],
        )
    if info.kind == "markdown":
        return Default(
            "structural",
            {"merge_header_only": True, "max_chars": 1500},
            [
                f"{info.headings} headings give explicit structure: cut where the author did"
            ],
            [],
        )
    if info.avg_paragraph_chars >= 400:
        return Default(
            "sentence",
            {"target": 500},
            ["long paragraphs: sentence packing keeps each idea whole"],
            [],
        )
    if info.avg_paragraph_chars and info.avg_paragraph_chars < 200:
        return Default(
            "semantic",
            {"threshold": 0.6, "max_chars": 900, "min_chars": 80},
            ["short mixed-topic paragraphs: cut where meaning shifts"],
            [
                "the chunks depend on the embedding model: rebuild the index if you change it"
            ],
        )
    return Default(
        "recursive",
        {"target": 800},
        ["no strong signal: recursive is the strongest single baseline"],
        [],
    )


# 11. Fixture corpus with gold answer spans (the lesson's documents, plus a code-heavy one)

PROSE_DOC = (
    "The retry budget is the safety valve. It exists so that a downstream outage "
    "does not turn into a cascading failure. The budget is consumed every time a "
    "client retries after a non-fatal error. When the budget hits zero, the client "
    "stops retrying for a configured cooldown window.\n\n"
    "Aborts work differently. An abort signals to the server that the operation "
    "should be cancelled and its partial state cleaned up. A multipart upload abort "
    "instructs the storage layer to drop the partial parts and release the reserved "
    "key. The abort threshold is configured per bucket at three failed parts.\n\n"
    "Authorization sits one layer above. Every retry and every abort flows through "
    "the central permission check before the storage call goes out. The check "
    "evaluates a policy whose inputs are the principal, the resource, and the action. "
    "The same check runs for human users and for service accounts."
)
PROSE_QUERIES = [
    (
        "what is the abort threshold per bucket",
        "abort threshold is configured per bucket at three failed parts",
    ),
    (
        "when does the retry budget reset",
        "stops retrying for a configured cooldown window",
    ),
    (
        "how is authorization performed for service accounts",
        "The same check runs for human users and for service accounts",
    ),
]
MARKDOWN_DOC = (
    "# Storage Service Configuration\n\n"
    "This document describes the storage service knobs.\n\n"
    "## Retry Budget\n\n"
    "Each client carries a retry budget. The default is 64 retries per minute. When the "
    "budget reaches zero the client stops retrying.\n\n"
    "## Abort Threshold\n\n"
    "A multipart upload is aborted after three consecutive failed parts. The threshold is "
    "per bucket and is configured in budgets.yaml.\n\n"
    "## Authorization\n\n"
    "All operations are authorized through the central permission check before any storage "
    "call is issued."
)
MARKDOWN_QUERIES = [
    ("default retry budget value", "The default is 64 retries per minute"),
    (
        "how many failed parts before abort",
        "aborted after three consecutive failed parts",
    ),
    ("where is the abort threshold configured", "configured in budgets.yaml"),
]
MIXED_DOC = (
    "# Operations Runbook\n\n"
    "Incident response begins with paging the on-call. The on-call confirms the "
    "alert is real and acknowledges in the incident tool within five minutes.\n\n"
    "## Triage\n\n"
    "The runbook directs the responder to the dashboard. The first widget shows "
    "p99 latency across the public endpoints. The second widget shows the error "
    "rate broken down by service.\n\n"
    "## Mitigation\n\n"
    "If the error rate exceeds five percent the responder rolls back the most recent "
    "deploy. The rollback command is one line and is documented in the deploy guide. "
    "If rollback fails the responder pages the platform team.\n\n"
    "## Postmortem\n\n"
    "Every incident with customer impact requires a postmortem within five business "
    "days. The postmortem lists timeline, root cause, contributing factors, and "
    "corrective actions with owners and dates."
)
MIXED_QUERIES = [
    (
        "when does the on-call acknowledge",
        "acknowledges in the incident tool within five minutes",
    ),
    ("what error rate triggers rollback", "If the error rate exceeds five percent"),
    ("when is a postmortem due", "within five business days"),
]

_AREAS = ["retry", "abort", "cache", "timeout", "quota", "backoff", "ttl", "shard"]


def build_code_doc(sections: int = 8) -> Tuple[str, List[Tuple[str, str]]]:
    """A config reference where about a third of the text is YAML in fenced blocks (exercise 2)."""
    parts, queries = ["# Budgets Reference\n"], []
    for name in _AREAS[:sections]:
        key = f"{name}_limit_per_minute"
        parts.append(
            f"## {name.title()} limits\n\nThe {name} subsystem is limited per client. Tune it with care and watch the dashboards after each change.\n\n```yaml\n# {name} settings\n{key}: {len(name) * 8}\n{name}_cooldown_seconds: {len(name) * 3}\n```\n"
        )
        queries.append((f"what is the {key} value", f"{key}: {len(name) * 8}"))
    return "\n".join(parts), queries


def _locate(doc: str, span_text: str) -> Span:
    start = doc.index(span_text)
    return start, start + len(span_text)


def build_fixture(include_code: bool = False) -> List[Dict[str, Any]]:
    docs = [
        ("prose", PROSE_DOC, PROSE_QUERIES),
        ("markdown", MARKDOWN_DOC, MARKDOWN_QUERIES),
        ("mixed", MIXED_DOC, MIXED_QUERIES),
    ]
    if include_code:
        code, cq = build_code_doc()
        docs.append(("code", code, cq))
    return [
        {"doc_id": d, "text": t, "queries": [(q, _locate(t, s)) for q, s in qs]}
        for d, t, qs in docs
    ]


# 12. The harness

ChunkFn = Callable[[str, str], List[SpanChunk]]

STRATEGIES: Dict[str, ChunkFn] = {
    "fixed": lambda d, t: fixed_window(d, t, 400, 80),
    "sentence": lambda d, t: sentence_chunks(d, t, 500),
    "recursive": lambda d, t: recursive_split(d, t, 500),
    "semantic": lambda d, t: semantic_chunks(d, t, 0.55, 900),
    "structural": lambda d, t: structural_markdown(d, t),
    "token": lambda d, t: token_window(d, t, 80, 16),
    "whole": whole_document,
}


async def evaluate(
    chunker: ChunkFn,
    fixture: Sequence[Dict[str, Any]],
    ks: Sequence[int] = (1, 3),
    scope: str = "doc",
    embedder_factory: Callable[[], Any] = lambda: HashEmbedder(96),
    target: int = 500,
) -> Dict[str, Any]:
    """scope='doc': search only the source document (the lesson). scope='pooled': search every document
    together, which is closer to production and a harder test."""
    per_doc = {d["doc_id"]: chunker(d["doc_id"], d["text"]) for d in fixture}
    groups = (
        [[c for cs in per_doc.values() for c in cs]]
        if scope == "pooled"
        else [per_doc[d["doc_id"]] for d in fixture]
    )
    hits = {k: 0 for k in ks}
    full = {k: 0 for k in ks}
    dens: List[float] = []
    total = 0
    for gi, doc in enumerate(fixture):
        chunks = groups[0] if scope == "pooled" else groups[gi]
        emb = embedder_factory()
        texts = [c.embed_text for c in chunks]
        await emb.fit(texts)
        matrix = await emb.embed_docs(texts)
        for query, (gs, ge) in doc["queries"]:
            total += 1
            scores = matrix @ await emb.embed_query(query)
            order = list(np.argsort(scores)[::-1])
            for k in ks:
                top = [chunks[i] for i in order[:k]]
                good = [
                    c for c in top if c.doc_id == doc["doc_id"] and c.overlaps(gs, ge)
                ]
                hits[k] += bool(good)
                full[k] += any(c.covers(gs, ge) for c in good)
            best = chunks[order[0]]
            if best.doc_id == doc["doc_id"] and best.overlaps(gs, ge):
                dens.append((ge - gs) / len(best.text))
    all_chunks = [c for cs in per_doc.values() for c in cs]
    fails = {
        k: sum(
            failure_report(d["text"], per_doc[d["doc_id"]], target)[k] for d in fixture
        )
        for k in (
            "mid_symbol_cuts",
            "header_only",
            "undersized",
            "oversized",
            "mid_paragraph_starts",
        )
    }
    return {
        "recall": {k: round(hits[k] / (total or 1), 4) for k in ks},
        "full": {k: round(full[k] / (total or 1), 4) for k in ks},
        "density": round(sum(dens) / len(dens), 4) if dens else 0.0,
        "chunks": len(all_chunks),
        "mean_chars": length_stats(all_chunks)["mean"],
        "failures": fails,
    }


async def compare(
    fixture: Sequence[Dict[str, Any]],
    strategies: Optional[Dict[str, ChunkFn]] = None,
    **kw: Any,
) -> Dict[str, Dict[str, Any]]:
    return {
        name: await evaluate(fn, fixture, **kw)
        for name, fn in (strategies or STRATEGIES).items()
    }


# 13. Plug any of these into the Stage 28 RAG


def as_rag_chunker(fn: ChunkFn) -> Callable[[str, str], List[Chunk]]:
    """`RAG(chunker=as_rag_chunker(...))`: the embedded text includes the heading path / summary, the answer shows the plain text."""

    def chunker(text: str, source: str) -> List[Chunk]:
        return [
            Chunk(
                c.embed_text,
                source,
                i,
                parent=c.text if c.embed_text != c.text else None,
            )
            for i, c in enumerate(fn(source, text))
        ]

    return chunker


# 14. Demo


def _print(title: str, results: Dict[str, Dict[str, Any]], ks: Sequence[int]) -> None:
    print(f"\n{title}")
    head = (
        " ".join(f"r@{k:<3}" for k in ks) + " " + " ".join(f"full@{k:<2}" for k in ks)
    )
    print(
        f"{'strategy':<11}{head}  density chunks mean  cuts hdr-only tiny big  mid-para"
    )
    for name, r in results.items():
        f = r["failures"]
        print(
            f"{name:<11}"
            + " ".join(f"{r['recall'][k]:<5.2f}" for k in ks)
            + " "
            + " ".join(f"{r['full'][k]:<7.2f}" for k in ks)
            + f"  {r['density']:<7.3f}{r['chunks']:<7}{r['mean_chars']:<6}{f['mid_symbol_cuts']:<5}{f['header_only']:<9}{f['undersized']:<5}{f['oversized']:<4}{f['mid_paragraph_starts']}"
        )


async def _demo() -> None:
    fixture = build_fixture()
    _print(
        "lesson fixture, each document searched on its own (recall = overlap, full = answer entirely inside one chunk)",
        await compare(fixture),
        (1, 3),
    )
    _print(
        "lesson fixture, all documents searched together (harder)",
        await compare(fixture, scope="pooled"),
        (1, 3),
    )
    with_code = build_fixture(include_code=True)
    _print(
        "with a code-heavy document added (exercise 2)",
        await compare(with_code, scope="pooled"),
        (1, 3),
    )
    print("\ndefaults picked WITHOUT running the benchmark:")
    for d in with_code:
        info = inspect_document(d["text"])
        pick = choose_default(info)
        print(
            f"  {d['doc_id']:<9} kind={info.kind:<9} headings={info.headings} avg_paragraph={info.avg_paragraph_chars:<6} -> {pick.strategy} {pick.params}"
        )


def main(argv: Optional[List[str]] = None) -> int:
    asyncio.run(_demo())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
