"""Stage 35 - Cross-encoder reranker (Phase 19, Lesson 66).

A small trainable cross-encoder written in numpy (no torch dependency): token + segment + position embeddings,
one multi-head self-attention block, a feed-forward block, masked mean pooling, one linear head -> one relevance
scalar per packed `[CLS] query [SEP] document [SEP]` sequence. The backward pass is written by hand and checked
against finite differences in the tests.

It plugs into Stage 32 through `CrossEncoderReranker.score(query, docs)`, the same interface as CoverageReranker.
`two_stage` is the retrieve-top-N-then-rerank-to-K pipeline; `sweep_n` measures where more candidates stop helping.

The weights here are trained on a handful of labelled pairs, so this is the SHAPE of a production reranker, not a
useful one: for real quality load a trained checkpoint (e.g. ms-marco-MiniLM) behind the same `score` interface.

Run the demo: python -m app.rag.cross_encoder
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .retrieval import tokenize

VOCAB_SIZE = 8192
PAD_ID, SEP_ID, CLS_ID = 0, 1, 2
SEED = 19660101
EPOCHS = 200


def token_id(token: str) -> int:
    h = 0
    for ch in token:
        h = ((h * 1315423911) ^ ord(ch)) & 0xFFFFFFFF
    return 3 + (h % (VOCAB_SIZE - 3))


def tokenize_pair(query: str, document: str, max_len: int = 96) -> Tuple[List[int], List[int]]:
    """[CLS] query [SEP] document [SEP], padded to max_len. The query always comes first. If it is too long the
    document is cut but the closing [SEP] is kept (and the query is cut to leave room for the first document token)."""
    q = [token_id(t) for t in tokenize(query)][: max(1, max_len - 4)]
    d = [token_id(t) for t in tokenize(document)][: max(0, max_len - len(q) - 3)]
    ids = [CLS_ID, *q, SEP_ID, *d, SEP_ID]
    types = [0] * (len(q) + 2) + [1] * (len(d) + 1)
    pad = max_len - len(ids)
    return ids + [PAD_ID] * pad, types + [0] * pad


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    t = np.tanh(0.7978845608028654 * (x + 0.044715 * x**3))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608028654 * (1 + 3 * 0.044715 * x * x)


def _ln(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
    mu = x.mean(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(x.var(-1, keepdims=True) + eps)
    xhat = (x - mu) * rstd
    return xhat * g + b, (xhat, rstd, g)


def _ln_back(dy: np.ndarray, cache):
    xhat, rstd, g = cache
    dxhat = dy * g
    dx = rstd * (dxhat - dxhat.mean(-1, keepdims=True) - xhat * (dxhat * xhat).mean(-1, keepdims=True))
    return dx, (dy * xhat).sum((0, 1)), dy.sum((0, 1))


@dataclass(frozen=True)
class Triple:
    query: str
    document: str
    label: float  # 1.0 relevant ... 0.0 irrelevant; in between = partly relevant


class CrossEncoder:
    def __init__(self, d_model: int = 64, n_heads: int = 4, ff_hidden: int = 128, max_len: int = 96, seed: int = SEED):
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        rng = np.random.default_rng(seed)
        d, f = d_model, ff_hidden
        self.d, self.h, self.max_len = d, n_heads, max_len
        w = lambda *shape: rng.normal(0.0, 1.0 / np.sqrt(shape[0]), shape)
        self.p: Dict[str, np.ndarray] = {
            "tok": rng.normal(0.0, 0.1, (VOCAB_SIZE, d)), "typ": rng.normal(0.0, 0.1, (2, d)),
            "pos": rng.normal(0.0, 0.1, (max_len, d)),
            "Wq": w(d, d), "Wk": w(d, d), "Wv": w(d, d), "Wo": w(d, d),
            "g1": np.ones(d), "b1": np.zeros(d), "W1": w(d, f), "c1": np.zeros(f), "W2": w(f, d), "c2": np.zeros(d),
            "g2": np.ones(d), "b2": np.zeros(d), "wh": w(d), "bh": np.zeros(()),
        }
        self.p["tok"][PAD_ID] = 0.0
        self.forward_calls = 0

    # ----- forward (returns scores and the cache the backward pass needs)
    def _forward(self, ids: np.ndarray, types: np.ndarray):
        p, (B, S), H = self.p, ids.shape, self.h
        dh = self.d // H
        x0 = p["tok"][ids] + p["typ"][types] + p["pos"][:S]
        split = lambda m: m.reshape(B, S, H, dh).transpose(0, 2, 1, 3)
        Q, K, V = split(x0 @ p["Wq"]), split(x0 @ p["Wk"]), split(x0 @ p["Wv"])
        pad = ids == PAD_ID
        s = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(dh)
        s = np.where(pad[:, None, None, :], -1e9, s)  # nobody attends to padding
        e = np.exp(s - s.max(-1, keepdims=True))
        att = e / e.sum(-1, keepdims=True)
        ctx = (att @ V).transpose(0, 2, 1, 3).reshape(B, S, self.d)
        n1, c1 = _ln(x0 + ctx @ p["Wo"], p["g1"], p["b1"])
        hid = n1 @ p["W1"] + p["c1"]
        n2, c2 = _ln(n1 + _gelu(hid) @ p["W2"] + p["c2"], p["g2"], p["b2"])
        keep = (~pad)[..., None].astype(n2.dtype)
        cnt = np.maximum(keep.sum(1), 1.0)
        pooled = (n2 * keep).sum(1) / cnt
        return pooled @ p["wh"] + p["bh"], (ids, types, x0, Q, K, V, att, ctx, n1, hid, keep, cnt, pooled, c1, c2)

    def forward(self, ids: np.ndarray, types: np.ndarray) -> np.ndarray:
        self.forward_calls += 1
        return self._forward(ids, types)[0]

    def loss_and_grads(self, ids: np.ndarray, types: np.ndarray, y: np.ndarray):
        """Mean squared error and d(loss)/d(parameter) for every parameter."""
        p, H = self.p, self.h
        out, (ids, types, x0, Q, K, V, att, ctx, n1, hid, keep, cnt, pooled, c1, c2) = self._forward(ids, types)
        B, S = ids.shape
        dh = self.d // H
        loss = float(((out - y) ** 2).mean())
        g: Dict[str, np.ndarray] = {}
        dout = 2.0 * (out - y) / B
        g["wh"], g["bh"] = pooled.T @ dout, dout.sum()
        dn2 = (dout[:, None] * p["wh"])[:, None, :] * keep / cnt[:, None, :]
        dr2, g["g2"], g["b2"] = _ln_back(dn2, c2)
        flat = lambda a: a.reshape(B * S, -1)
        act = _gelu(hid)
        g["W2"], g["c2"] = flat(act).T @ flat(dr2), dr2.sum((0, 1))
        dhid = (dr2 @ p["W2"].T) * _gelu_grad(hid)
        g["W1"], g["c1"] = flat(n1).T @ flat(dhid), dhid.sum((0, 1))
        dr1, g["g1"], g["b1"] = _ln_back(dr2 + dhid @ p["W1"].T, c1)
        g["Wo"] = flat(ctx).T @ flat(dr1)
        dctx = (dr1 @ p["Wo"].T).reshape(B, S, H, dh).transpose(0, 2, 1, 3)
        datt, dV = dctx @ V.transpose(0, 1, 3, 2), att.transpose(0, 1, 3, 2) @ dctx
        ds = att * (datt - (datt * att).sum(-1, keepdims=True)) / np.sqrt(dh)
        dQ, dK = ds @ K, ds.transpose(0, 1, 3, 2) @ Q
        merge = lambda m: m.transpose(0, 2, 1, 3).reshape(B, S, self.d)
        dQ, dK, dV = merge(dQ), merge(dK), merge(dV)
        g["Wq"], g["Wk"], g["Wv"] = flat(x0).T @ flat(dQ), flat(x0).T @ flat(dK), flat(x0).T @ flat(dV)
        dx0 = dr1 + dQ @ p["Wq"].T + dK @ p["Wk"].T + dV @ p["Wv"].T
        g["tok"], g["typ"] = np.zeros_like(p["tok"]), np.zeros_like(p["typ"])
        np.add.at(g["tok"], ids, dx0)
        g["tok"][PAD_ID] = 0.0
        np.add.at(g["typ"], types, dx0)
        g["pos"] = np.zeros_like(p["pos"])
        g["pos"][:S] = dx0.sum(0)
        return loss, g

    # ----- training and inference
    def encode(self, pairs: Sequence[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
        enc = [tokenize_pair(q, d, self.max_len) for q, d in pairs]
        ids, types = np.array([e[0] for e in enc]), np.array([e[1] for e in enc])
        width = int((ids != PAD_ID).sum(1).max())  # padding is masked, so dropping all-pad columns changes nothing
        return ids[:, :width], types[:, :width]

    def fit(self, triples: Sequence[Triple], epochs: int = 60, lr: float = 5e-3) -> List[float]:
        """Full-batch Adam. Returns the loss after each epoch."""
        ids, types = self.encode([(t.query, t.document) for t in triples])
        y = np.array([t.label for t in triples], dtype=np.float64)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        losses = []
        for step in range(1, epochs + 1):
            loss, grads = self.loss_and_grads(ids, types, y)
            losses.append(loss)
            for k, grad in grads.items():
                m[k] = 0.9 * m[k] + 0.1 * grad
                v2[k] = 0.999 * v2[k] + 0.001 * grad * grad
                self.p[k] = self.p[k] - lr * (m[k] / (1 - 0.9**step)) / (np.sqrt(v2[k] / (1 - 0.999**step)) + 1e-8)
        return losses

    def predict(self, query: str, docs: Sequence[str]) -> List[float]:
        """One batched forward pass for all candidates (skipping the batch multiplies latency by N)."""
        if not docs:
            return []
        ids, types = self.encode([(query, d) for d in docs])
        return [float(s) for s in self.forward(ids, types)]


class CrossEncoderReranker:
    """Stage 32's reranker interface (`await score(query, docs) -> scores`), with a (query, document) score cache:
    the same query against a stable corpus reranks to the same order, so repeats cost nothing."""

    def __init__(self, model: CrossEncoder, cache_size: int = 4096):
        self.model, self.cache_size = model, cache_size
        self._cache: Dict[str, float] = {}

    @staticmethod
    def _key(query: str, doc: str) -> str:
        return hashlib.sha256(f"{query}\x00{doc}".encode()).hexdigest()

    async def score(self, query: str, docs: Sequence[str]) -> List[float]:
        keys = [self._key(query, d) for d in docs]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing:
            fresh = self.model.predict(query, [docs[i] for i in missing])
            if len(self._cache) + len(fresh) > self.cache_size:
                self._cache.clear()
            self._cache.update({keys[i]: s for i, s in zip(missing, fresh)})
        return [self._cache[k] for k in keys]


@dataclass(frozen=True)
class Candidate:
    doc_id: str
    text: str
    retriever_score: float = 0.0


@dataclass
class RerankResult:
    candidates: List[Candidate]  # stage 1 output, best first
    reranked: List[Tuple[Candidate, float]]  # stage 2 output, best first
    confident: bool  # False when the best cross-encoder score is below min_score: likely out of domain
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0


Retrieve = Callable[[str, int], Awaitable[List[Candidate]]]


async def two_stage(
    query: str, retrieve: Retrieve, reranker: Any, top_n: int = 20, top_k: int = 5, min_score: Optional[float] = None
) -> RerankResult:
    """Retrieve top_n cheaply, rerank them, keep top_k. The reranker can reorder the pool but never add to it, so
    top_n < top_k is refused and top_n == top_k can only shuffle (aim for top_n of at least 3 x top_k)."""
    if top_k < 1 or top_n < top_k:
        raise ValueError("need 1 <= top_k <= top_n")
    t0 = time.perf_counter()
    pool = await retrieve(query, top_n)
    t1 = time.perf_counter()
    scores = await reranker.score(query, [c.text for c in pool]) if pool else []
    t2 = time.perf_counter()
    ranked = sorted(zip(pool, scores), key=lambda p: -p[1])
    confident = bool(ranked) and (min_score is None or ranked[0][1] >= min_score)
    return RerankResult(pool, ranked[:top_k], confident, (t1 - t0) * 1000, (t2 - t1) * 1000)


async def sweep_n(
    cases: Sequence[Tuple[str, Set[str]]], retrieve: Retrieve, reranker: Any, ns: Sequence[int] = (1, 2, 4, 8)
) -> Dict[int, float]:
    """Share of queries whose reranked #1 is relevant, for each pool size N. cases = [(query, {relevant doc_ids})]."""
    out: Dict[int, float] = {}
    for n in ns:
        hits = 0
        for query, relevant in cases:
            r = await two_stage(query, retrieve, reranker, top_n=n, top_k=1)
            hits += bool(r.reranked) and r.reranked[0][0].doc_id in relevant
        out[n] = round(hits / len(cases), 4) if cases else 0.0
    return out


CORPUS = [
    Candidate("d1", "AbortMultipartOnFail aborts an in-flight S3 multipart upload and decrements the per-bucket retry budget when the upload fails."),
    Candidate("d2", "Uploading large files: the storage service splits a file into parts. The client tracks parts. Cancelled uploads release reserved keys."),
    Candidate("d3", "Per-bucket budgets: each bucket carries a retry budget that limits how often a failed operation can be retried within a window."),
    Candidate("d4", "check_permission: authorization is centralized in check_permission which evaluates a policy against principal, resource, and action."),
    Candidate("d5", "Policy engine: wraps an Open Policy Agent runtime and exposes evaluate. Cached for a configured TTL."),
    Candidate("d6", "Search ranking: production search combines lexical and semantic retrieval through a rank fusion step."),
    Candidate("d7", "Index sizing: the vector index sits in memory; plan for 1 KB per vector at 256 dimensions in float32."),
    Candidate("d8", "Cancelling jobs: long-running jobs accept a cancellation signal that stops the worker and releases the queue slot."),
]
_T = lambda q, i, y: Triple(q, CORPUS[i].text, y)
TRAIN = [
    _T("how do we abort a multipart upload", 0, 1.0), _T("how do we abort a multipart upload", 1, 0.3), _T("how do we abort a multipart upload", 3, 0.0),
    _T("retry budget per bucket configuration", 2, 1.0), _T("retry budget per bucket configuration", 0, 0.5), _T("retry budget per bucket configuration", 4, 0.0),
    _T("centralized authorization check function", 3, 1.0), _T("centralized authorization check function", 4, 0.5), _T("centralized authorization check function", 6, 0.0),
    _T("how does rank fusion work", 5, 1.0), _T("how does rank fusion work", 2, 0.0),
    _T("how do we cancel a job", 7, 1.0), _T("how do we cancel a job", 1, 0.3), _T("how do we cancel a job", 0, 0.2),
]


def full_grid(triples: Sequence[Triple], corpus: Sequence[Candidate]) -> List[Triple]:
    """Every (query, document) pair, labelled from `triples` and 0.0 otherwise. With only a few hand-picked pairs a
    document that is always a positive teaches the model 'this document is good', not 'this document answers this
    query'; crossing every query with every document forces it to read the pair."""
    given = {(t.query, t.document): t.label for t in triples}
    queries = list(dict.fromkeys(t.query for t in triples))
    return [Triple(q, c.text, given.get((q, c.text), 0.0)) for q in queries for c in corpus]


CASES = [("how do we abort a multipart upload", {"d1"}), ("centralized authorization check function", {"d4"}), ("how do we cancel a job", {"d8"})]


def make_retriever(candidates: Sequence[Candidate], embedder: Any = None) -> Retrieve:
    """A bi-encoder stage 1: cosine over the Stage 34 hash embedder (swap in any Stage 28 embedder)."""
    from .hybrid_fusion import HashEmbedder
    from .retrieval import DenseIndex

    index = DenseIndex(embedder or HashEmbedder())
    built = {"done": False}

    async def retrieve(query: str, n: int) -> List[Candidate]:
        if not built["done"]:
            await index.build([c.text for c in candidates])
            built["done"] = True
        ranked = await index.rank(query, n)
        return [Candidate(candidates[i].doc_id, candidates[i].text, s) for s, i in ranked]

    return retrieve


async def _demo() -> None:
    model = CrossEncoder()
    losses = model.fit(full_grid(TRAIN, CORPUS), epochs=EPOCHS)
    print(f"trained: loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    retrieve, reranker = make_retriever(CORPUS), CrossEncoderReranker(model)
    for query, relevant in CASES:
        r = await two_stage(query, retrieve, reranker, top_n=8, top_k=3)
        print(f"{query!r}: stage 1 {[c.doc_id for c in r.candidates[:3]]} -> stage 2 {[c.doc_id for c, _ in r.reranked]} (relevant {sorted(relevant)})")
    print("hit@1 by pool size N:", await sweep_n(CASES, retrieve, reranker))


if __name__ == "__main__":
    asyncio.run(_demo())
