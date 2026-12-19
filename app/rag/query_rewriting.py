"""Stage 36 - Query rewriting: HyDE, multi-query, decomposition (Phase 19, Lesson 67).

Stage 33 already has simple multi-query / HyDE transforms. This stage turns them into proper rewriters on top of
the Stage 34 hybrid index (BM25 + dense + RRF) and adds what the lesson and the README ask for:
  - three rewriters with one interface: HyDE (embed a fake answer), multi-query (N paraphrases), decomposition
  - the ORIGINAL query is always searched too, so a bad rewrite can only add candidates, never remove the original
  - one hit per document (de-duplicated) with provenance: which rewritten queries found it
  - a hard cap on LLM calls per question, a timeout per call, and a fallback to the original query on any failure
  - recall@k and MRR, to compare each rewriter against no rewriting on the same cases
  - a deterministic mock LLM so everything runs offline (swap it for the real `complete` function in production)

The LLM is any async function `complete(system, user, max_tokens) -> str` (the same shape Stage 33 uses).

Run the demo: python -m app.rag.query_rewriting
"""

from __future__ import annotations  # lets type hints refer to classes defined later in the file

import asyncio  # gather() runs the searches in parallel, wait_for() enforces the timeout
import re  # used for bullet stripping and for the mock LLM's parsing
from dataclasses import dataclass, field  # small typed records
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple  # type hints

import numpy as np  # the HyDE vector is a numpy array

from ..config import settings  # Stage 36 limits live in config.py
from .chunking_strategies import split_sentences  # sentence splitter, used to cap the HyDE passage
from .hybrid_fusion import Doc, HybridIndex  # Stage 34: the documents and the hybrid index we search
from .retrieval import Ranking, reciprocal_rank_fusion, tokenize  # Stage 32: RRF and the shared tokenizer

Complete = Callable[[str, str, int], Awaitable[str]]  # (system, user, max_tokens) -> text, same as Stage 33

REWRITERS = ("none", "hyde", "multi_query", "decompose", "all")  # names make_rewriter() accepts

# --------------------------------------------------------------------------------------------------------------
# prompts (the lesson's prompts, tightened so the output is easy to parse)
# --------------------------------------------------------------------------------------------------------------

HYDE_PROMPT = (  # asks for a fake answer written in the corpus's own voice
    "Write a short passage (two or three sentences) that answers the question below, using the vocabulary and "
    "phrasing technical documentation in this domain would use. Do not refuse. Do not say you do not know. "
    "Reply with the passage only."
)
MULTI_QUERY_PROMPT = (  # {n} is filled in with the number of paraphrases wanted
    "Rewrite the question in {n} different ways. Each rewrite must keep the original intent but use different "
    "wording. One rewrite per line. No numbering, no explanations."
)
DECOMPOSE_PROMPT = (  # the last sentence tells the model not to invent sub-questions for an atomic question
    "Decompose the question into independent sub-questions that can each be answered on their own. One per line. "
    "No numbering, no explanations. If the question is about a single topic, return it unchanged."
)

# --------------------------------------------------------------------------------------------------------------
# small helpers: parsing model output, near-duplicate detection, the call budget, a safe LLM call
# --------------------------------------------------------------------------------------------------------------

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")  # matches "- ", "* ", "1. ", "2) " at the start of a line


def _jaccard(a: str, b: str) -> float:
    """Word overlap between two texts: 1.0 = same words, 0.0 = nothing in common."""
    sa, sb = set(tokenize(a)), set(tokenize(b))  # unique tokens of each text
    if not sa and not sb:  # two empty texts count as identical
        return 1.0  # identical
    return len(sa & sb) / len(sa | sb)  # intersection over union


def _clean_lines(raw: str) -> List[str]:
    """One candidate per non-empty line, with list bullets and numbering removed."""
    lines = (_BULLET.sub("", line).strip() for line in raw.splitlines())  # strip bullets from every line
    return [line for line in lines if line]  # drop the lines that are now empty


def _distinct(lines: Sequence[str], seen: Sequence[str], limit: int) -> List[str]:
    """Keep up to `limit` lines that are not near-duplicates of `seen` or of each other (Jaccard >= threshold)."""
    kept: List[str] = []  # the lines we accept
    for line in lines:  # go through the candidates in order
        pool = [*seen, *kept]  # compare against the texts already seen and the ones already kept
        if any(_jaccard(line, other) >= settings.REWRITE_DUP_JACCARD for other in pool):  # near-duplicate?
            continue  # skip it
        kept.append(line)  # new enough: keep it
        if len(kept) >= limit:  # stop at the cap
            break  # no more
    return kept  # the accepted lines


@dataclass
class CallBudget:
    """How many LLM calls one question may spend. Create one per question and share it between rewriters."""

    limit: int = field(default_factory=lambda: settings.REWRITE_MAX_LLM_CALLS)  # maximum calls allowed
    used: int = 0  # calls spent so far

    def take(self) -> bool:
        """Spend one call. False means the budget is gone and the caller must not call the LLM."""
        if self.used >= self.limit:  # nothing left
            return False  # refuse
        self.used += 1  # spend one call (a call that later fails still cost money, so it still counts)
        return True  # allowed


async def _ask(
    complete: Optional[Complete], budget: CallBudget, system: str, user: str, max_tokens: int
) -> Tuple[Optional[str], int]:
    """(text, calls made). text is None when there is no model, no budget, a timeout, an error or an empty reply."""
    if complete is None or not budget.take():  # no model configured, or the call budget is exhausted
        return None, 0  # nothing was called
    try:  # the model may fail in any number of ways, none of which may break retrieval
        raw = await asyncio.wait_for(complete(system, user, max_tokens), settings.REWRITE_TIMEOUT_S)  # timed call
    except Exception:  # timeout, HTTP error, bad JSON... all handled the same way
        return None, 1  # one call was spent, and it gave us nothing
    text = (raw or "").strip() if isinstance(raw, str) else ""  # ignore replies that are not text
    return (text or None), 1  # an empty reply counts as a failure


# --------------------------------------------------------------------------------------------------------------
# the rewriters
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RewriteResult:
    strategy: str  # which rewriter produced this
    queries: Tuple[str, ...]  # queries to search with; the original is always first
    hypothetical: Optional[str] = None  # HyDE only: the fake answer to embed
    llm_calls: int = 0  # how many LLM calls this rewrite spent
    fell_back: bool = False  # True when the LLM failed or the budget ran out, so only the original is used


def _fallback(strategy: str, query: str, calls: int) -> RewriteResult:
    """The safe result: search with the original query only."""
    return RewriteResult(strategy, (query,), None, calls, True)  # fell_back=True tells the caller what happened


class Rewriter:
    """Interface: `await rewriter.rewrite(query, budget)` -> RewriteResult. Never raises on LLM trouble."""

    name = "base"  # overridden by each subclass

    def __init__(self, complete: Optional[Complete] = None):
        self.complete = complete  # the async LLM function (None = no model, always falls back)

    async def rewrite(self, query: str, budget: Optional[CallBudget] = None) -> RewriteResult:
        raise NotImplementedError  # subclasses implement this


class IdentityRewriter(Rewriter):
    """No rewriting: the baseline every other strategy is compared with."""

    name = "none"  # shows up in reports

    async def rewrite(self, query: str, budget: Optional[CallBudget] = None) -> RewriteResult:
        return RewriteResult(self.name, (query,))  # just the original, zero LLM calls


class HyDERewriter(Rewriter):
    """HyDE: ask the LLM for a fake answer and embed THAT. The fake answer is wrong about facts but written in the
    corpus's voice, so its vector lands near the real passage. BM25 still runs on the original query text."""

    name = "hyde"  # shows up in reports

    async def rewrite(self, query: str, budget: Optional[CallBudget] = None) -> RewriteResult:
        budget = budget if budget is not None else CallBudget()  # a fresh budget if the caller did not pass one
        raw, calls = await _ask(self.complete, budget, HYDE_PROMPT, query, 160)  # one LLM call
        if raw is None:  # failed, timed out, empty or out of budget
            return _fallback(self.name, query, calls)  # use the original query alone
        passage = " ".join(split_sentences(raw)[: settings.REWRITE_HYDE_SENTENCES])  # cap at 2-3 sentences: more is noise
        if not passage:  # nothing usable after trimming
            return _fallback(self.name, query, calls)  # use the original query alone
        return RewriteResult(self.name, (query,), passage, calls)  # original query + the hypothetical passage


class MultiQueryRewriter(Rewriter):
    """Multi-query: N paraphrases of the question, each searched, merged by RRF."""

    name = "multi_query"  # shows up in reports

    def __init__(self, complete: Optional[Complete] = None, n: Optional[int] = None):
        super().__init__(complete)  # store the LLM function
        self.n = settings.QUERY_VARIANTS if n is None else n  # how many paraphrases to ask for
        if self.n < 1:  # asking for zero paraphrases makes no sense
            raise ValueError("n must be >= 1")  # fail early

    async def rewrite(self, query: str, budget: Optional[CallBudget] = None) -> RewriteResult:
        budget = budget if budget is not None else CallBudget()  # a fresh budget if the caller did not pass one
        raw, calls = await _ask(self.complete, budget, MULTI_QUERY_PROMPT.format(n=self.n), query, 200)  # one call
        if raw is None:  # failed, timed out, empty or out of budget
            return _fallback(self.name, query, calls)  # use the original query alone
        variants = _distinct(_clean_lines(raw), [query], self.n)  # drop paraphrases that just repeat the query
        if not variants:  # a weak model returned only copies of the query
            return _fallback(self.name, query, calls)  # nothing new to search with
        return RewriteResult(self.name, (query, *variants), None, calls)  # the original first, then the paraphrases


class DecomposeRewriter(Rewriter):
    """Decomposition: split a multi-part question into sub-questions that are searched separately."""

    name = "decompose"  # shows up in reports

    def __init__(self, complete: Optional[Complete] = None, max_sub: Optional[int] = None):
        super().__init__(complete)  # store the LLM function
        self.max_sub = settings.REWRITE_MAX_SUBQUERIES if max_sub is None else max_sub  # cap on sub-questions
        if self.max_sub < 2:  # fewer than two sub-questions is not a decomposition
            raise ValueError("max_sub must be >= 2")  # fail early

    async def rewrite(self, query: str, budget: Optional[CallBudget] = None) -> RewriteResult:
        budget = budget if budget is not None else CallBudget()  # a fresh budget if the caller did not pass one
        raw, calls = await _ask(self.complete, budget, DECOMPOSE_PROMPT, query, 200)  # one LLM call
        if raw is None:  # failed, timed out, empty or out of budget
            return _fallback(self.name, query, calls)  # use the original query alone
        subs = _distinct(_clean_lines(raw), [], self.max_sub)  # sub-questions that differ from each other
        if len(subs) < 2:  # atomic question (or an over-split that collapsed): not a failure, nothing to split
            return RewriteResult(self.name, (query,), None, calls)  # search the original only
        extra = _distinct(subs, [query], self.max_sub)  # skip a sub-question that is just the original again
        return RewriteResult(self.name, (query, *extra), None, calls)  # the original plus the sub-questions


class AllRewriter(Rewriter):
    """Runs HyDE, multi-query and decomposition together and merges what they produce. One shared CallBudget caps
    the total: with a budget of 2 the third rewriter (decompose) gets no call and simply adds nothing."""

    name = "all"  # shows up in reports

    def __init__(self, complete: Optional[Complete] = None):
        super().__init__(complete)  # store the LLM function
        self.parts: List[Rewriter] = [  # the order is also the order the budget is handed out in
            HyDERewriter(complete),  # first call
            MultiQueryRewriter(complete),  # second call
            DecomposeRewriter(complete),  # third call
        ]

    async def rewrite(self, query: str, budget: Optional[CallBudget] = None) -> RewriteResult:
        budget = budget if budget is not None else CallBudget()  # a fresh budget if the caller did not pass one
        results = await asyncio.gather(*(p.rewrite(query, budget) for p in self.parts))  # run the three together
        queries: List[str] = [query]  # the original is always first
        for r in results:  # merge the rewrites of every part
            for q in r.queries[1:]:  # [0] is the original, which we already have
                if q.lower() not in {x.lower() for x in queries}:  # exact-duplicate check, ignoring case
                    queries.append(q)  # new query
        hypothetical = next((r.hypothetical for r in results if r.hypothetical), None)  # HyDE's passage, if any
        calls = sum(r.llm_calls for r in results)  # total LLM calls spent
        return RewriteResult(self.name, tuple(queries), hypothetical, calls, all(r.fell_back for r in results))


def make_rewriter(name: str, complete: Optional[Complete] = None) -> Rewriter:
    """Build a rewriter by name; `none` ignores the model."""
    if name == "none":  # baseline
        return IdentityRewriter(complete)  # no rewriting
    if name == "hyde":  # fake-answer embedding
        return HyDERewriter(complete)  # HyDE
    if name == "multi_query":  # paraphrases
        return MultiQueryRewriter(complete)  # multi-query
    if name == "decompose":  # sub-questions
        return DecomposeRewriter(complete)  # decomposition
    if name == "all":  # everything together
        return AllRewriter(complete)  # combined
    raise ValueError(f"unknown rewriter {name!r}; choose from {REWRITERS}")  # a typo should not silently do nothing


# --------------------------------------------------------------------------------------------------------------
# retrieval through a rewriter
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RewrittenHit:
    doc: Doc  # the document (one hit per doc_id)
    score: float  # fused RRF score across all the searches
    found_by: Tuple[str, ...]  # which searches returned it: "original", a rewritten query, or "hyde"


@dataclass(frozen=True)
class Retrieval:
    rewrite: RewriteResult  # what the rewriter produced (and whether it fell back)
    hits: List[RewrittenHit]  # the final, de-duplicated top-k

    @property
    def doc_ids(self) -> List[str]:
        return [h.doc.doc_id for h in self.hits]  # ids in rank order, handy for metrics


async def _search_one(
    index: HybridIndex, bm25_text: str, dense_text: str, k_each: int, vector: Optional[np.ndarray] = None
) -> Ranking:
    """One hybrid search: BM25 on `bm25_text`, dense on `dense_text` (or on a ready-made `vector` for HyDE)."""
    sparse = index.bm25.rank(bm25_text, k_each)  # lexical ranking
    dense = await index.dense.rank(dense_text, k_each, vector=vector)  # semantic ranking
    return reciprocal_rank_fusion([sparse, dense], index.rrf_k, index.weights)[:k_each]  # Stage 34's fusion


async def retrieve_with_rewriter(
    index: HybridIndex,
    query: str,
    rewriter: Rewriter,
    k_each: int = 8,
    k_out: int = 5,
    budget: Optional[CallBudget] = None,
) -> Retrieval:
    """Rewrite, search with every query in parallel, fuse by RRF, keep one hit per document."""
    if k_each < 1 or k_out < 1:  # a non-positive k can never return anything
        raise ValueError("k_each and k_out must be >= 1")  # fail early
    budget = budget if budget is not None else CallBudget()  # per-question LLM call limit
    try:  # a buggy rewriter must not break the pipeline either
        rw = await rewriter.rewrite(query, budget)  # ask the rewriter
    except Exception:  # anything unexpected
        rw = _fallback(rewriter.name, query, 0)  # original query only
    if not index._built:  # the index builds lazily, same as HybridIndex.search does
        await index.build()  # embed the documents once

    labels: List[str] = []  # a name for each search, used for provenance
    jobs: List[Awaitable[Ranking]] = []  # the searches to run in parallel
    for i, q in enumerate(rw.queries):  # every query to search with; [0] is the original
        labels.append("original" if i == 0 else q)  # label the first one "original"
        jobs.append(_search_one(index, q, q, k_each))  # plain hybrid search with that query
    if rw.hypothetical:  # HyDE: embed the fake answer instead of the question
        vector = await index.dense.embedder.embed_query(rw.hypothetical)  # vector of the hypothetical passage
        norm = float(np.linalg.norm(vector))  # length of that vector
        vector = vector / norm if norm else vector  # unit length, like the document vectors
        labels.append("hyde")  # label for provenance
        jobs.append(_search_one(index, query, rw.hypothetical, k_each, vector))  # BM25 keeps the original text
    rankings = await asyncio.gather(*jobs)  # run all searches together

    voters: Dict[int, List[str]] = {}  # doc index -> which searches returned it
    for label, ranking in zip(labels, rankings):  # pair every search with its label
        for _, idx in ranking:  # every doc that search returned
            voters.setdefault(idx, []).append(label)  # remember who voted for it
    fused = reciprocal_rank_fusion(list(rankings), index.rrf_k)  # merge all rankings into one
    hits: List[RewrittenHit] = []  # the final list
    seen: Set[str] = set()  # doc_ids already in the list
    for score, idx in fused:  # best first
        doc = index.docs[idx]  # the document behind this index
        if doc.doc_id in seen:  # de-duplicate by document, not by position
            continue  # already have it
        seen.add(doc.doc_id)  # remember it
        hits.append(RewrittenHit(doc, round(float(score), 6), tuple(voters[idx])))  # keep score and provenance
        if len(hits) >= k_out:  # enough results
            break  # stop
    return Retrieval(rw, hits)  # the rewrite info plus the hits


# --------------------------------------------------------------------------------------------------------------
# metrics: recall@k and MRR
# --------------------------------------------------------------------------------------------------------------


def recall_at_k(ranked_ids: Sequence[str], relevant: Set[str], k: int) -> float:
    """Share of the relevant documents that appear in the top k."""
    if not relevant:  # recall is undefined without a gold set
        raise ValueError("relevant must not be empty")  # fail early
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)  # found / total relevant


def reciprocal_rank(ranked_ids: Sequence[str], relevant: Set[str]) -> float:
    """1 / rank of the first relevant document, or 0 if none is retrieved."""
    for rank, doc_id in enumerate(ranked_ids, 1):  # ranks start at 1
        if doc_id in relevant:  # the first relevant document
            return 1.0 / rank  # reciprocal of its rank
    return 0.0  # no relevant document retrieved


async def evaluate_rewriters(
    index: HybridIndex,
    cases: Sequence[Tuple[str, Set[str]]],
    rewriters: Mapping[str, Rewriter],
    k: int = 3,
    k_each: int = 8,
) -> Dict[str, Dict[str, float]]:
    """{rewriter name: {recall@k, mrr, llm_calls}} averaged over cases = [(query, {relevant doc_ids})]."""
    if not cases:  # an average over nothing is meaningless
        raise ValueError("cases must not be empty")  # fail early
    report: Dict[str, Dict[str, float]] = {}  # the result
    for name, rewriter in rewriters.items():  # one row per strategy
        recalls: List[float] = []  # recall@k per case
        rrs: List[float] = []  # reciprocal rank per case
        calls: List[int] = []  # LLM calls per case
        for query, relevant in cases:  # every evaluation case
            got = await retrieve_with_rewriter(index, query, rewriter, k_each=k_each, k_out=max(k, k_each))  # search
            recalls.append(recall_at_k(got.doc_ids, relevant, k))  # recall for this case
            rrs.append(reciprocal_rank(got.doc_ids, relevant))  # reciprocal rank for this case
            calls.append(got.rewrite.llm_calls)  # cost for this case
        n = len(cases)  # number of cases
        report[name] = {  # the averages
            f"recall@{k}": round(sum(recalls) / n, 4),  # mean recall
            "mrr": round(sum(rrs) / n, 4),  # mean reciprocal rank
            "llm_calls": round(sum(calls) / n, 2),  # mean calls per question
        }
    return report  # ready to print or assert on


# --------------------------------------------------------------------------------------------------------------
# mock LLM + fixture (offline, deterministic)
# --------------------------------------------------------------------------------------------------------------

_SYNONYMS = {  # tiny synonym map used when the mock meets a question it has no canned answer for
    "abort": ["cancel", "stop", "terminate"],  # abort ~ cancel
    "cancel": ["abort", "stop"],  # cancel ~ abort
    "upload": ["transfer", "ingest"],  # upload ~ transfer
    "fail": ["error", "failure"],  # fail ~ error
    "budget": ["quota", "limit"],  # budget ~ quota
    "retry": ["attempt", "resend"],  # retry ~ attempt
    "permission": ["authorization", "authz"],  # permission ~ authorization
    "service": ["worker"],  # service ~ worker
    "policy": ["rule"],  # policy ~ rule
    "rank": ["score", "ordering"],  # rank ~ score
    "fusion": ["merge", "combine"],  # fusion ~ merge
}

_HYDE_TABLE = {  # question -> the passage a model would write (in the corpus's own vocabulary)
    "what do we do when a transfer breaks halfway": (  # phrasing mismatch: "transfer breaks" vs "upload fails"
        "AbortMultipartOnFail terminates an S3 multipart transfer and decrements the per-bucket retry quota when "
        "the transfer fails. The bucket then enters a cooldown window."
    ),
    "how is access control handled across user types": (  # "access control" vs "authorization"
        "Authorization is centralized in check_permission which evaluates a policy against principal, resource, "
        "and action. The same function applies to user accounts and to service accounts equally."
    ),
    "how does the search service merge two retrievers": (  # "merge two retrievers" vs "rank fusion"
        "The search service merges lexical and semantic retrievers through reciprocal rank fusion. Rank fusion is "
        "the production technique for combining two ranked lists; the fusion operates on ranks, not on scores, so "
        "calibration is not required."
    ),
}

_MQ_TABLE = {  # question -> paraphrases a model would write
    "what do we do when a transfer breaks halfway": [  # one paraphrase lands on corpus words
        "how do multipart uploads behave on failure",  # mentions multipart + failure
        "what action does the storage service take when a multipart upload fails",  # same idea, more words
        "how is an in-flight multipart upload aborted on persistent failure",  # uses "aborted", the corpus word
    ],
    "how is access control handled across user types": [  # paraphrases of the access-control question
        "how does the system perform authorization checks",  # "authorization"
        "where is the central permission check implemented",  # "permission check"
        "how are service accounts authorized for storage operations",  # "service accounts"
    ],
    "how does the search service merge two retrievers": [  # paraphrases of the merge question
        "how is lexical and semantic retrieval combined",  # "lexical and semantic"
        "what algorithm fuses BM25 and dense rankings",  # "fuses ... rankings"
        "how does rank fusion work in production search",  # "rank fusion"
    ],
}

_DECOMP_TABLE = {  # question -> sub-questions a model would write
    "what happens when an upload fails and the retry budget is exhausted": [  # two topics, two documents
        "how is an in-flight multipart upload aborted",  # answered by the abort document
        "what happens when the retry quota reaches zero",  # answered by the quota document
    ],
    "how is authorization handled and how do policies get evaluated": [  # two topics again
        "how is authorization performed",  # the check_permission document
        "how are policies evaluated",  # the policy engine document
    ],
}


def _key(question: str) -> str:
    return question.lower().strip().rstrip("?").strip()  # same normalisation for every table lookup


class MockLLM:
    """Deterministic stand-in for a real model: canned answers for the fixture questions, rule-based fallbacks for
    anything else. It decides what to do from the system prompt, exactly like one function wrapping a real API."""

    async def __call__(self, system: str, user: str, max_tokens: int = 200) -> str:
        key = _key(user)  # normalised question
        if system.startswith("Write a short passage"):  # HyDE task
            return self._hyde(user, key)  # a fake answer
        if system.startswith("Rewrite the question"):  # multi-query task
            found = re.search(r"in (\d+) different", system)  # how many paraphrases were asked for
            return "\n".join(self._paraphrase(user, key, int(found.group(1)) if found else 3))  # one per line
        if system.startswith("Decompose the question"):  # decomposition task
            return "\n".join(self._decompose(user, key))  # one sub-question per line
        raise ValueError("MockLLM does not know this task")  # a real model would just improvise

    def _hyde(self, query: str, key: str) -> str:
        if key in _HYDE_TABLE:  # a canned passage exists
            return _HYDE_TABLE[key]  # use it
        words: List[str] = []  # fallback: the query words plus their synonyms
        for tok in tokenize(query):  # every word of the question
            words.append(tok)  # the word itself
            words.extend(_SYNONYMS.get(tok, []))  # and its synonyms
        return " ".join(words)  # a synonym-expanded restatement

    def _paraphrase(self, query: str, key: str, n: int) -> List[str]:
        if key in _MQ_TABLE:  # canned paraphrases exist
            return _MQ_TABLE[key][:n]  # use the first n
        toks = tokenize(query)  # fallback: swap words for synonyms
        out: List[str] = []  # the paraphrases
        for shift in range(n):  # a different swap pattern for each paraphrase
            swapped = []  # the words of this paraphrase
            for i, tok in enumerate(toks):  # every word
                options = _SYNONYMS.get(tok, [])  # its synonyms
                swapped.append(options[shift % len(options)] if options and (i + shift) % 2 == 0 else tok)  # swap or keep
            out.append(" ".join(swapped))  # one finished paraphrase
        return out  # n paraphrases

    def _decompose(self, query: str, key: str) -> List[str]:
        if key in _DECOMP_TABLE:  # canned sub-questions exist
            return _DECOMP_TABLE[key]  # use them
        if " and " in query.lower():  # fallback: split on " and "
            parts = re.split(r"\s+and\s+", query, flags=re.IGNORECASE)  # the pieces
            return [p.strip().rstrip("?") for p in parts if p.strip()]  # tidy them
        return [query]  # atomic question: return it unchanged


CORPUS = [  # the lesson's fixture documents
    Doc("d1", "AbortMultipartOnFail", "AbortMultipartOnFail terminates an S3 multipart transfer and decrements the per-bucket retry quota on persistent failure."),  # abort + quota
    Doc("d2", "Transfer manager", "The transfer manager breaks a file into parts and tracks each part. Aborted transfers release the reserved key."),  # distractor about transfers
    Doc("d3", "Quota cooldown", "Each storage bucket carries a retry quota. When the quota reaches zero the bucket enters a cooldown window and rejects further attempts."),  # quota exhausted
    Doc("d4", "check_permission", "Authorization is centralized in check_permission which evaluates a policy against principal, resource, and action. Equally applied to user and service accounts."),  # authorization
    Doc("d5", "Policy engine", "The policy engine wraps an OPA runtime and exposes evaluate. Cached for a configured TTL."),  # policy evaluation
    Doc("d6", "Rank fusion", "Production search engines combine lexical and semantic retrieval through reciprocal rank fusion. The fusion operates on ranks, not scores."),  # fusion
    Doc("d7", "Index sizing", "The vector index sits in memory. Plan for 1 KB per vector at 256 dimensions."),  # unrelated
    Doc("d8", "Cancelling jobs", "Long-running jobs accept a cancellation signal that stops the worker and releases the queue slot."),  # distractor about cancelling
]

CASES: List[Tuple[str, Set[str], str]] = [  # (question, relevant doc_ids, strategy the lesson expects to win)
    ("what do we do when a transfer breaks halfway", {"d1"}, "multi_query"),  # vague phrasing: a paraphrase finds the words
    ("how does the search service merge two retrievers", {"d6"}, "hyde"),  # vocabulary gap: the fake answer bridges it
    ("what happens when an upload fails and the retry budget is exhausted", {"d1", "d3"}, "decompose"),  # two topics, two docs
]


def build_index() -> HybridIndex:
    return HybridIndex(CORPUS)  # Stage 34's hybrid index over the fixture; it builds itself on first search


def _ranks_of(ids: Sequence[str], relevant: Set[str]) -> str:
    """Rank of every relevant document, e.g. 'd1@1 d3@2' ('-' when it was not retrieved)."""
    return " ".join(f"{d}@{ids.index(d) + 1 if d in ids else '-'}" for d in sorted(relevant))  # one entry per gold doc


async def _demo() -> None:
    index = await build_index().build()  # embed the fixture once
    llm = MockLLM()  # the offline model
    rewriters = {name: make_rewriter(name, llm) for name in REWRITERS}  # every strategy, same model
    print(f"{'strategy':<12} | {'gold doc ranks':<14} | question")  # table header
    for query, relevant, winner in CASES:  # each fixture question
        for name, rewriter in rewriters.items():  # each strategy
            got = await retrieve_with_rewriter(index, query, rewriter, k_each=8, k_out=8)  # search
            mark = "  <- expected winner" if name == winner else ""  # the lesson's expectation
            print(f"{name:<12} | {_ranks_of(got.doc_ids, relevant):<14} | {query[:50]}{mark}")  # one row
        print()  # blank line between questions
    plain = [(q, rel) for q, rel, _ in CASES]  # cases without the expected winner
    print("recall@3 / MRR over all cases:")  # metrics header
    for name, row in (await evaluate_rewriters(index, plain, rewriters)).items():  # compare all strategies
        print(f"  {name:<12} {row}")  # one line per strategy

    async def broken(system: str, user: str, max_tokens: int) -> str:  # an LLM that always fails
        raise RuntimeError("model down")  # simulate an outage

    got = await retrieve_with_rewriter(index, CASES[0][0], make_rewriter("all", broken))  # rewrite with a dead model
    print(f"\nmodel down -> fell_back={got.rewrite.fell_back}, queries={list(got.rewrite.queries)}, hits={got.doc_ids}")


if __name__ == "__main__":
    asyncio.run(_demo())  # python -m app.rag.query_rewriting
