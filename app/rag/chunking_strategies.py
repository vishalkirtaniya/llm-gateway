"""Stage 29 - Chunking strategies for RAG, side by side.

Chunking changes retrieval quality as much as the embedding model does, and the
"obvious" choice (semantic, 20% overlap, big chunks) is often wrong. So this file
gives you every strategy behind ONE interface, a guard that enforces size limits,
and a harness that measures them on your own documents:

    strategies   fixed | recursive | sentence | semantic | parent_child | turns | document
    contextual   an LLM-written "where this chunk sits" prefix, with cost accounting
    late         the pooling step of late chunking (needs a long-context embedder to feed it)
    guards       enforce_bounds: no 5-character crumbs, no 5000-character walls
    measure      compare_strategies (recall@k, MRR, size stats, per query type), overlap ablation
    recommend    the lesson's decision table as code, including its refusals

A chunker is `(text, source) -> [Chunk]` (sync or async), so any of them plugs into
`RAG(chunker=...)` from Stage 28. Sizes here are CHARACTERS (about 4 per token).

Run:  python -m app.rag.chunking_strategies
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import re
import sys
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..foundation.embeddings import normalize
from .rag_pipeline import (
    RAG,
    SAMPLE_CASES,
    SAMPLE_DOCS,
    Chunk,
    EvalCase,
    chunk_document,
    evaluate_retrieval,
)

CHARS_PER_TOKEN = (
    4  # rough rule of thumb, good enough to translate the lesson's token advice
)


def chars_for_tokens(tokens: int) -> int:
    return tokens * CHARS_PER_TOKEN


# 1. Sentences


_PROTECT = {
    "e.g.": "e<dot>g<dot>",
    "i.e.": "i<dot>e<dot>",
    "Dr.": "Dr<dot>",
    "Mr.": "Mr<dot>",
    "Mrs.": "Mrs<dot>",
    "Ms.": "Ms<dot>",
    "vs.": "vs<dot>",
}


def split_sentences(text: str) -> List[str]:
    """Split after . ! ? followed by whitespace, without breaking on common abbreviations."""
    for k, v in _PROTECT.items():
        text = text.replace(k, v)
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.replace("<dot>", ".").strip() for p in parts if p.strip()]


# 2. Fixed and recursive


def chunk_fixed(text: str, size: int, overlap: int = 0) -> List[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be between 0 and size - 1")
    step = size - overlap
    return [
        text[i : i + size]
        for i in range(0, len(text), step)
        if text[i : i + size].strip()
    ]


# (splitter, joiner), coarse to fine. The sentence level keeps the full stop on its sentence.
_LEVELS: List[Tuple[Callable[[str], List[str]], str]] = [
    (lambda t: t.split("\n\n"), "\n\n"),
    (lambda t: t.split("\n"), "\n"),
    (lambda t: re.split(r"(?<=[.!?])\s+", t), " "),
    (lambda t: t.split(" "), " "),
]


def _recurse(text: str, size: int, level: int) -> List[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    if level >= len(_LEVELS):
        return chunk_fixed(text, size)
    split, joiner = _LEVELS[level]
    parts = split(text)
    if len(parts) == 1:  # this separator is absent: try a finer one
        return _recurse(text, size, level + 1)
    out, buf = [], ""
    for part in parts:
        if (
            len(part) > size
        ):  # one piece alone is too big: break it with finer separators
            if buf:
                out.append(buf)
                buf = ""
            out.extend(_recurse(part, size, level + 1))
            continue
        candidate = buf + joiner + part if buf else part
        if len(candidate) <= size:
            buf = candidate
        else:
            out.append(buf)
            buf = part
    if buf:
        out.append(buf)
    return [c.strip() for c in out if c.strip()]


def add_overlap(pieces: List[str], overlap: int) -> List[str]:
    """Prefix each piece with the tail of the previous one (cut at a word boundary).
    Pieces grow by up to `overlap` characters. Measure before you pay for this (see overlap_ablation)."""
    if overlap <= 0 or len(pieces) < 2:
        return pieces
    out = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:]):
        tail = prev[-overlap:]
        if " " in tail and len(prev) > overlap:
            tail = tail.split(" ", 1)[1]
        out.append(f"{tail} {cur}".strip())
    return out


def chunk_recursive(text: str, size: int, overlap: int = 0) -> List[str]:
    """Never returns a piece longer than `size` (before overlap): the lesson's loose version could."""
    return add_overlap(_recurse(text, size, 0), overlap)


# 3. Sentence windows and semantic


def chunk_sentence(text: str, per_chunk: int = 3) -> List[str]:
    sentences = split_sentences(text)
    return [
        " ".join(sentences[i : i + per_chunk])
        for i in range(0, len(sentences), per_chunk)
    ]


def _hash_embed(sentences: Sequence[str], dim: int = 256) -> np.ndarray:
    """The lesson's hashing trick: noisy but deterministic and dependency-free. Swap in a real embedder."""
    out = np.zeros((len(sentences), dim), dtype=np.float32)
    for row, s in enumerate(sentences):
        for tok in re.findall(r"[a-z0-9]+", s.lower()):
            h = hashlib.md5(tok.encode()).digest()
            out[row, int.from_bytes(h[:4], "big") % dim] += 1.0 if h[4] % 2 else -1.0
    return normalize(out)


def chunk_semantic(
    text: str,
    embed: Callable[[Sequence[str]], np.ndarray] = _hash_embed,
    threshold: float = 0.3,
    min_chars: int = 200,
    max_chars: int = 1000,
) -> List[str]:
    """Split where adjacent sentences stop being similar. min_chars stops tiny fragments;
    max_chars stops one giant chunk when the threshold never fires."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    vecs = embed(sentences)
    groups, size = [[sentences[0]]], len(sentences[0])
    for i in range(1, len(sentences)):
        similar = float(vecs[i] @ vecs[i - 1]) >= threshold
        if (not similar and size >= min_chars) or size >= max_chars:
            groups.append([sentences[i]])
            size = len(sentences[i])
        else:
            groups[-1].append(sentences[i])
            size += len(sentences[i]) + 1
    return [" ".join(g) for g in groups]


# 4. Turns (dialogue) and whole-document


_SPEAKER = re.compile(r"^[A-Za-z][\w .'-]{0,30}:\s")


def chunk_turns(text: str) -> List[str]:
    """One chunk per speaker turn; a line without a speaker label continues the previous turn."""
    turns: List[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if _SPEAKER.match(line) or not turns:
            turns.append(line.strip())
        else:
            turns[-1] += " " + line.strip()
    return turns


# 5. Size guard (the lesson's "no min/max enforcement" pitfall)


def enforce_bounds(pieces: List[str], min_chars: int, max_chars: int) -> List[str]:
    if min_chars > max_chars:
        raise ValueError("min_chars must not exceed max_chars")
    split: List[str] = []
    for p in pieces:
        split.extend([p] if len(p) <= max_chars else chunk_recursive(p, max_chars))
    merged: List[str] = []
    for p in split:
        if (
            merged
            and len(merged[-1]) < min_chars
            and len(merged[-1]) + 1 + len(p) <= max_chars
        ):
            merged[-1] += " " + p  # a crumb joins the next piece
        else:
            merged.append(p)
    if (
        len(merged) > 1
        and len(merged[-1]) < min_chars
        and len(merged[-2]) + 1 + len(merged[-1]) <= max_chars
    ):
        crumb = merged.pop()  # a trailing crumb joins the previous piece
        merged[-1] += " " + crumb
    return merged


def chunk_stats(
    chunks: Sequence[Chunk], min_chars: int = 0, max_chars: int = 10**9
) -> Dict[str, Any]:
    sizes = [len(c.text) for c in chunks] or [0]
    return {
        "chunks": len(chunks),
        "mean": round(sum(sizes) / len(sizes), 1),
        "min": min(sizes),
        "max": max(sizes),
        "under_min": sum(s < min_chars for s in sizes),
        "over_max": sum(s > max_chars for s in sizes),
    }


# 6. Strategies as chunkers: (text, source) -> [Chunk]

Chunker = Callable[[str, str], Any]


def _wrap(pieces: List[str], source: str) -> List[Chunk]:
    return [Chunk(p, source, i) for i, p in enumerate(pieces) if p.strip()]


def chunk_parent_child(
    text: str, source: str, parent_size: int = 800, child_size: int = 200
) -> List[Chunk]:
    """Search the small child, show the larger parent (RAG de-duplicates parents at retrieval)."""
    out: List[Chunk] = []
    for parent in chunk_recursive(text, parent_size):
        for child in chunk_recursive(parent, child_size):
            out.append(Chunk(child, source, len(out), parent=parent))
    return out


def make_chunker(
    strategy: str,
    size: int = 500,
    overlap: int = 0,
    min_chars: Optional[int] = None,
    **params: Any,
) -> Chunker:
    """Every strategy, per document, with the size guard applied by default."""
    lo = size // 8 if min_chars is None else min_chars
    hi = size + overlap

    def guarded(pieces: List[str]) -> List[str]:
        return enforce_bounds(pieces, lo, hi)

    if strategy == "fixed":
        return lambda text, src: _wrap(guarded(chunk_fixed(text, size, overlap)), src)
    if strategy == "recursive":
        return lambda text, src: _wrap(
            guarded(chunk_recursive(text, size, overlap)), src
        )
    if strategy == "sentence":
        per = params.get("per_chunk", 3)
        return lambda text, src: _wrap(guarded(chunk_sentence(text, per)), src)
    if strategy == "semantic":
        kw = {
            "threshold": params.get("threshold", 0.3),
            "min_chars": max(lo, 1),
            "max_chars": size,
        }
        if "embed" in params:
            kw["embed"] = params["embed"]
        return lambda text, src: _wrap(guarded(chunk_semantic(text, **kw)), src)
    if strategy == "parent_child":
        parent = params.get("parent_size", size * 4)
        return lambda text, src: chunk_parent_child(text, src, parent, size)
    if strategy == "turns":
        return lambda text, src: _wrap(chunk_turns(text), src)
    if strategy == "document":
        return lambda text, src: _wrap([text.strip()], src)
    raise ValueError(f"unknown chunking strategy {strategy!r}")


# 7. Contextual retrieval (Anthropic): prefix each chunk with where it sits in the document

LLM = Callable[[str], Awaitable[str]]


def context_prompt(document: str, chunk: str) -> str:
    return (
        f"<document>{document}</document>\nHere is the chunk to situate: <chunk>{chunk}</chunk>\n"
        "Write 50-100 words placing this chunk in the document's context. Reply with the context only."
    )


async def outline_llm(prompt: str) -> str:
    """Offline stand-in for the LLM, same shape (prompt -> text): name the nearest heading above the chunk."""
    doc = re.search(r"<document>(.*)</document>", prompt, re.S)
    chunk = re.search(r"<chunk>(.*)</chunk>", prompt, re.S)
    if not doc or not chunk:
        raise ValueError("not a contextual-retrieval prompt")
    at = doc.group(1).find(chunk.group(1)[:60])
    before = doc.group(1)[: max(at, 0)]
    heads = re.findall(
        r"((?:Chapter|Section|Part)\s+\d+\.\s+[A-Z][\w -]{2,40})\.",
        before + " " + chunk.group(1)[:60],
    )
    return (
        f"From the section '{heads[-1]}'."
        if heads
        else "From the start of the document."
    )


@dataclass
class ContextCost:
    llm_calls: int = 0
    failures: int = 0
    prompt_chars: int = 0


async def contextualize_chunks(
    document: str,
    chunks: List[str],
    llm: LLM,
    cost: Optional[ContextCost] = None,
    concurrency: int = 4,
) -> List[str]:
    """One LLM call per chunk. A failed call keeps the plain chunk: indexing never aborts on one error."""
    cost = cost if cost is not None else ContextCost()
    sem = asyncio.Semaphore(concurrency)

    async def one(chunk: str) -> str:
        async with sem:
            prompt = context_prompt(document, chunk)
            cost.llm_calls += 1
            cost.prompt_chars += len(prompt)
            try:
                ctx = (await llm(prompt)).strip()
            except Exception:
                cost.failures += 1
                return chunk
            return f"{ctx}\n\n{chunk}" if ctx else chunk

    return list(await asyncio.gather(*(one(c) for c in chunks)))


def contextual_chunker(
    base: Chunker, llm: LLM, cost: Optional[ContextCost] = None
) -> Chunker:
    async def chunker(text: str, source: str) -> List[Chunk]:
        made = base(text, source)
        made = await made if inspect.isawaitable(made) else made
        texts = await contextualize_chunks(text, [c.text for c in made], llm, cost)
        return [Chunk(t, c.source, c.position, c.parent) for t, c in zip(texts, made)]

    return chunker


# 8. Late chunking: the pooling step


def late_pool(
    token_vectors: np.ndarray, spans: Sequence[Tuple[int, int]]
) -> np.ndarray:
    """Embed the WHOLE document at token level first (so every token has seen the full text),
    then average the token vectors inside each chunk's (start, end) token span.
    Producing token_vectors needs a long-context embedder such as BGE-M3 or Jina v3."""
    pooled = np.vstack([token_vectors[a:b].mean(axis=0) for a, b in spans if b > a])
    return normalize(pooled)


# 9. Measuring: the only honest way to choose

CONTRACT = """Chapter 1. Introduction. This contract is between Acme Corp and Beta Inc. The parties agree to the following terms.

Chapter 2. Payment. Acme will pay Beta thirty thousand dollars on the first of each month. Late payments incur a five percent fee.

Chapter 3. Termination. Either party may terminate this agreement with ninety days written notice. Termination for cause requires only thirty days notice. Breach of payment constitutes cause.

Chapter 4. Confidentiality. Both parties agree to keep trade secrets confidential. This obligation survives termination of the agreement.

Chapter 5. Miscellaneous. This agreement is governed by the laws of the State of California. Disputes shall be resolved by arbitration."""

CORPUS = {"contract.md": CONTRACT, **SAMPLE_DOCS}
CASES = [
    EvalCase(
        "When can either party terminate?", "ninety days", "contract.md", "factoid"
    ),
    EvalCase("What is the late payment fee?", "five percent", "contract.md", "factoid"),
    EvalCase("Which state laws apply?", "California", "contract.md", "factoid"),
    EvalCase(
        "Does the confidentiality duty continue after the agreement ends?",
        "survives termination",
        "contract.md",
        "analytical",
    ),
    EvalCase(
        "Which payment breach allows termination with thirty days notice?",
        "Breach of payment constitutes cause",
        "contract.md",
        "multi_hop",
    ),
    *[
        EvalCase(c.question, c.answer_contains, c.source, "factoid")
        for c in SAMPLE_CASES
    ],
]


async def compare_strategies(
    corpus: Dict[str, str],
    cases: Sequence[EvalCase],
    chunkers: Dict[str, Chunker],
    k: int = 3,
) -> List[Dict[str, Any]]:
    rows = []
    for name, chunker in chunkers.items():
        rag = RAG(chunker=chunker, top_k=k, min_score=0.0)
        await rag.index(corpus)
        overall = await evaluate_retrieval(rag, cases, k)
        by_kind = {}
        for kind in sorted({c.kind for c in cases}):
            sub = [c for c in cases if c.kind == kind]
            by_kind[kind] = (await evaluate_retrieval(rag, sub, k))["recall@k"]
        rows.append(
            {
                "strategy": name,
                **chunk_stats(rag.store.chunks),
                "recall@k": overall["recall@k"],
                "mrr": overall["mrr"],
                "by_kind": by_kind,
            }
        )
    return rows


async def overlap_ablation(
    corpus: Dict[str, str],
    cases: Sequence[EvalCase],
    size: int = 300,
    ratios: Sequence[float] = (0.0, 0.2),
    k: int = 3,
) -> List[Dict[str, Any]]:
    """Does overlap earn its index cost? Run both and look: do not assume."""
    rows = []
    for ratio in ratios:
        chunker = make_chunker("recursive", size=size, overlap=int(size * ratio))
        r = (await compare_strategies(corpus, cases, {"x": chunker}, k))[0]
        rows.append(
            {
                "overlap": ratio,
                "chunks": r["chunks"],
                "recall@k": r["recall@k"],
                "mrr": r["mrr"],
            }
        )
    return rows


# 10. The lesson's decision table, with its refusals


@dataclass(frozen=True)
class Recommendation:
    strategy: str
    size_tokens: int
    overlap: float
    min_tokens: int
    max_tokens: int
    notes: Tuple[str, ...]


_SIZE_BY_QUERY = {
    "factoid": (256, 512),
    "analytical": (512, 1024),
    "multi_hop": (512, 1024),
    "section": (1024, 2048),
}


def recommend(
    query_kind: str = "unknown",
    corpus: str = "generic",
    overlap: float = 0.0,
    overlap_ablation_done: bool = False,
    strategy: Optional[str] = None,
) -> Recommendation:
    notes: List[str] = []
    if overlap > 0.2 and not overlap_ablation_done:
        raise ValueError(
            "overlap above 20% needs an ablation showing it helps (see overlap_ablation)"
        )
    low, high = _SIZE_BY_QUERY.get(query_kind, (512, 512))
    picked = strategy or "recursive"
    if strategy is None:
        if corpus in ("contracts", "papers"):
            picked = "contextual"
            notes.append(
                "heavy cross-reference: contextual retrieval (or late chunking) pays for its indexing cost"
            )
        elif corpus == "dialog":
            picked, low, high = "turns", 64, 256
            notes.append("one chunk per turn, keep the speaker label")
        elif corpus == "short":
            picked, low, high = "document", 0, 0
            notes.append("short texts: one document = one chunk")
        elif query_kind in ("analytical", "multi_hop"):
            picked = "parent_child"
            notes.append("small children find the answer, parents give it room")
    size = (
        high
        if picked in ("recursive", "parent_child", "contextual")
        else (low + high) // 2
    )
    min_tokens = max(8, size // 8) if picked not in ("document", "turns") else 1
    if picked == "semantic":
        notes.append(
            "semantic chunking needs a min-token floor: without it you get 40-token fragments"
        )
    if overlap == 0:
        notes.append(
            "overlap 0: studies find it often adds index cost and no recall; measure before adding"
        )
    notes.append(
        "evaluate recall@5 on a ~50 query set stratified by query type before trusting this"
    )
    return Recommendation(
        picked, size, overlap, min_tokens, max(size, 1) * 2 if size else 0, tuple(notes)
    )


# 11. Demo


async def _demo() -> None:
    strategies = {
        "words(stage 28)": None,
        "fixed 300": make_chunker("fixed", size=300, overlap=50),
        "recursive 300": make_chunker("recursive", size=300),
        "recursive 300+20%": make_chunker("recursive", size=300, overlap=60),
        "sentence x3": make_chunker("sentence", size=400, per_chunk=3),
        "semantic": make_chunker("semantic", size=400),
        "parent/child": make_chunker("parent_child", size=200, parent_size=800),
    }
    chunkers = {
        n: (c or (lambda t, s: chunk_document(t, s, 50, 10)))
        for n, c in strategies.items()
    }
    rows = await compare_strategies(CORPUS, CASES, chunkers)
    print(
        f"{'strategy':<20}{'chunks':>7}{'mean':>7}{'min':>5}{'max':>6}{'recall@3':>10}{'mrr':>7}   by query type"
    )
    for r in rows:
        print(
            f"{r['strategy']:<20}{r['chunks']:>7}{r['mean']:>7}{r['min']:>5}{r['max']:>6}{r['recall@k']:>10}{r['mrr']:>7}   {r['by_kind']}"
        )
    print("\noverlap ablation (recursive, 300 chars):")
    for r in await overlap_ablation(CORPUS, CASES):
        print(
            f"  overlap={r['overlap']:.0%}  chunks={r['chunks']}  recall={r['recall@k']}  mrr={r['mrr']}"
        )
    cost = ContextCost()
    cx = await contextualize_chunks(
        CONTRACT, chunk_recursive(CONTRACT, 300), outline_llm, cost
    )
    print(
        f"\ncontextual retrieval (offline stand-in): {cost.llm_calls} calls, {cost.failures} failed, for ONE short contract; a chunk becomes:\n  {cx[2][:110]!r}"
    )
    print(
        "\nrecommendation for contracts with multi-hop questions:",
        recommend("multi_hop", "contracts").strategy,
    )


def main(argv: Optional[List[str]] = None) -> int:
    asyncio.run(_demo())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
