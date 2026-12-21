# LLM Gateway

> One FastAPI endpoint where every lesson I study becomes working code.

This project is my hands-on companion to the [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch). Instead of reading each lesson and moving on, I apply it here: each stage takes the theory from one lesson and turns it into a piece of a single backend service, `POST /v1/ask`.

The service sends a question to an LLM through an OpenAI-compatible API (developed against OpenRouter free models) and wraps that call with the techniques the course teaches: safe key handling, prompt patterns, reasoning strategies, validated JSON, retrieval, and context management.

### Core stages

- [x] **Stage 0 · Setup and tooling**: [Phase 0 · Dev Environment](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/00-setup-and-tooling/01-dev-environment), [Python Environments](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/00-setup-and-tooling/06-python-environments)
  - Applied: `uv` manages the virtual environment and dependencies through `pyproject.toml`.
  - Done when: `uv run uvicorn app.main:app --reload` starts without errors.

- [x] **Stage 1 · APIs and keys**: [Phase 0 · APIs & Keys](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/00-setup-and-tooling/04-apis-and-keys)
  - Applied: API key in `.env` (never in code), raw HTTP calls with `httpx`, a 401 raised immediately, 429 and 5xx retried with backoff.
  - Files: `app/config.py`, `app/llm_client.py`
  - Done when: a script calls `chat()` and prints a reply, and a wrong key produces a clear 401 error.

- [x] **Stage 2 · Minimal endpoint**
  - Applied: FastAPI route, Pydantic request and response models, upstream errors mapped to 429 and 502.
  - Files: `app/main.py`
  - Done when: `/docs` accepts a question and returns an answer; an empty question returns a 422.

- [x] **Stage 3 · Prompt engineering**: [Phase 11 · Lesson 01](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/01-prompt-engineering)
  - Applied: persona, rules, prompt-injection guardrail, XML-tagged sections, format instruction placed last.
  - Files: `app/prompts.py`
  - Done when: `python app/prompts.py` prints clean prompts with no empty sections.

- [x] **Stage 4 · Few-shot, chain-of-thought, self-consistency**: [Phase 11 · Lesson 02](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/02-few-shot-cot)
  - Applied: `direct`, `cot` (few-shot plus "think step by step"), and `self_consistency` (sample N paths, majority vote). Tree-of-thought was built and tested, then removed for now (see [lessons learned](#what-i-learned-along-the-way)).
  - Files: `app/reasoning.py`
  - Done when: every strategy answers the train-and-bus question correctly and `self_consistency` returns a `confidence`.

- [x] **Stage 5 · Structured outputs** 🚧 _in progress_: [Phase 11 · Lesson 03](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/03-structured-outputs)
  - Applied: Pydantic schema, `json.loads` plus schema validation, retry loop that feeds the error back to the model, prompt chaining (reason first, format second).
  - Files: `app/structured.py`
  - Done when: `test_structured.py` shows 3 PASS and 6 expected FAIL cases, and `structured: true` returns `structured_attempts`.

- [x] **Stage 6 · Embeddings and retrieval**: [Phase 11 · Lesson 04](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/04-embeddings)
  - Applied: chunking with overlap, embeddings through the API, normalized vectors, cosine similarity search.
  - Files: `app/embeddings.py`, `data/knowledge/*.txt`
  - Done when: searching "rate limit" returns the matching chunk first, and a nonsense query scores below `MIN_SCORE`.

- [x] **Stage 7 · Context engineering**: [Phase 11 · Lesson 05](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/05-context-engineering)
  - Applied: token budget per prompt component, lost-in-the-middle reordering, conversation history compression, per-session memory.
  - Files: `app/context.py`
  - Done when: a unit test shows the best chunk at the start and the second best at the end, and long histories compress.

- [ ] **Stage 8 · Wire it together (RAG)**: [Phase 11 · Lesson 06](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/06-rag)
  - Applied: retrieve, reorder, fit the budget, build the prompt, run the strategy, optionally validate JSON, save the turn.
  - Files: `app/main.py`
  - Done when: a response includes `sources` and `context_budget`, and a follow-up question uses session history.

### Agent track (from scratch, no frameworks)

Seven lessons from Phase 13 (Tools & Protocols) and Phase 14 (Agent Engineering) that turn the gateway from "answers a question" into "takes actions". The core stages are the foundation: prompts, structured output, retrieval, and context management all reappear inside the agent loop.

- [x] **Stage 9 · The tool interface** 🚧 _next_: [Phase 13 · Lesson 01](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/13-tools-and-protocols/01-the-tool-interface)
  - Applied: a tool is a name, a description, a JSON Schema, and an executor; the four-step loop (describe, decide, execute, observe); arguments validated before anything runs; pure versus consequential tools; a turn limit as a circuit breaker.
  - Files: `app/tools.py`, `test_tools.py`
  - Done when: `test_tools.py` prints "All checks passed" (offline, no LLM).
- [x] **Stage 10 · Function calling deep dive**: [Phase 13 · Lesson 02](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/13-tools-and-protocols/02-function-calling-deep-dive)
  - Applied: replace the fake decider with a real model through the provider's tool-calling API; parse tool calls, run them, send results back. Also worth reading: [Phase 11 · Lesson 09, Function Calling & Tool Use](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/09-function-calling).
  - Files: `app/llm_client.py` (tools parameter), `app/tools.py`
  - Done when: the real model calls `add` for "what is 7 plus 35" and answers from the tool result.
- [x] **Stage 11 · The agent loop**: [Phase 14 · Lesson 01](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering/01-the-agent-loop)
  - Applied: a ReAct-style loop on top of the Stage 9 registry, with step limits and stop conditions.
  - Files: `app/agent.py`
  - Done when: a new `agent` strategy answers a two-tool question and stops by itself, and the step limit stops a runaway loop.
- [x] **Stage 12 · Tool use and function calling**: Phase 14 · Lesson 06 ([Phase 14 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering))
  - Applied: tool-use patterns beyond the basic loop, such as error recovery, parallel calls, and tool selection. Check the lesson for its exact focus.
  - Files: `app/tools.py`, `app/agent.py`
  - Done when: a failing tool produces a recovered answer, and parallel calls are matched back by id.
- [x] **Stage 13 · ReWOO and Plan-and-Execute**: Phase 14 · Lesson 02, "Decoupled Planning" ([Phase 14 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering))
  - Applied: the model writes a full plan with placeholders first, tools fill the placeholders, and a final step writes the answer. Compare it with the Stage 11 loop on call count and tokens, which matters on a rate-limited free tier.
  - Files: `app/planner.py`
  - Done when: the same question is answered with fewer LLM calls than the agent loop, with the comparison in the evidence log.
- [x] **Stage 14 · Memory: virtual context**: Phase 14 · Lesson 07, "Virtual Context and MemGPT" ([Phase 14 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering))
  - Applied: the context window as RAM and an external store as disk, with the agent paging between them. Builds on Stage 7 (history compression) and Stage 6 (retrieval).
  - Files: `app/memory.py`
  - Done when: a fact stated 30 turns ago is recalled after it has been evicted from the window.
- [x] **Stage 15 · Failure modes: why agents break**: Phase 14 · Lesson 26 ([Phase 14 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering))
  - Applied: reproduce typical failures (runaway loops, invalid tool arguments, injected instructions inside tool results, context overflow) and add a guard for each.
  - Files: `test_failures.py`
  - Done when: every failure mode has a test that triggers it and a guard that catches it.

### Framework track (LangChain and LangGraph)

The from-scratch agent track ends at Stage 15. These stages meet the same ideas again through frameworks, so I can see what each one gives and what it costs. Stage 16 also classifies this project's own components with the lesson's decision tree.

- [x] **Stage 16 · Agent framework tradeoffs** 🚧 _in progress_: Phase 11 · Lesson 17 ([Phase 11 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering))
  - Applied: pick a framework by the shape of the problem (graph, org chart, chat, single agent), not by popularity. A table-driven decision tree returns the framework, a reason, a confidence level, alternatives, and cautions, and refuses invalid input.
  - Files: `app/frameworks/picker.py`, `tests/test_picker.py`
  - Done when: `tests/test_picker.py` passes (including every one of the 640 problem shapes), and `python -m app.frameworks.picker --gateway` classifies five components of this project. The lesson's two build exercises (the same task in LangGraph, CrewAI, AutoGen and Agno) wait until the frameworks are installed in Stages 19 to 21.
- [x] **Stage 17 · Anthropic's workflow patterns**: Phase 14 · Lesson 12 ([Phase 14 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering))
  - Applied: the workflow patterns from "Building effective agents" (prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer), written as small functions and mapped onto what Stages 3 to 13 already do. Check the lesson for its exact list.
  - Files: `app/workflows/patterns.py`, `tests/test_patterns.py`
  - Done when: each pattern has an offline test with a scripted model, and each existing gateway strategy is labelled with the pattern it implements.
- [x] **Stage 18 · Tool schema design**: Phase 13 · Lesson 05 ([Phase 13 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/13-tools-and-protocols))
  - Applied: review every tool in this project for name, description, argument schema and return shape, because the schema is what the model actually reads. Check the lesson for its exact rules.
  - Files: `app/agents/tools.py`, `tests/test_tool_schemas.py`
  - Done when: a lint over every registered tool passes, and a before and after comparison of tool-selection accuracy is in the evidence log.
- [x] **Stage 19 · Agent state machines: graphs, nodes, checkpoints**: Phase 11 · Lesson 16 ([Phase 11 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering))
  - Applied: the agent loop as explicit states and transitions, with a checkpoint after every node so a run can resume.
  - Files: `app/frameworks/state_machine.py`, `tests/test_state_machine.py`
  - Done when: a run interrupted after step N resumes from its checkpoint and finishes with the same answer.
- [x] **Stage 20 · Stateful graph orchestration (part 1)**: Phase 14 · Lesson 13 ([Phase 14 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering))
  - Applied: the Stage 13 plan-and-execute pipeline rebuilt as a LangGraph StateGraph (typed state, nodes, conditional edges, a checkpointer), then compared with the from-scratch version. Adds the `langgraph` dependency.
  - Files: `app/frameworks/graph_rewoo.py`, `tests/test_graph_rewoo.py`
  - Done when: both versions give the same answers on the same scenarios, with line counts and call counts compared in the evidence log.
- [x] **Stage 21 · LangChain Academy, modules 1 and 2**: [LangChain Academy](https://academy.langchain.com/) (free)
  - Applied: work through the two modules and port one exercise onto a tool from this project.
  - Files: `notes/langchain-academy.md`
  - Done when: both modules are finished, with notes, and one exercise runs against a project tool.

### Multi-Agent Workflow with Human Approval

Week 3. The graph runtime from Stages 19 and 20 grows into multi-agent workflows where a person approves the consequential steps. Stage 22 is built; Stages 23 to 27 are planned, and their Applied, Files and Done-when lines get filled in as each lesson is finished.

- [x] **Stage 22 · Stateful graph orchestration (part 2): durable execution and human gates**: Phase 14 · Lesson 13 ([Phase 14 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering))
  - Applied: the lesson's support-desk graph (classify, route, human gate, send) built on two engines with the same node functions: the Stage 19 scratch engine and real LangGraph. Adds a triage pause for low-confidence tickets, an approval pause that fails closed, two parallel nodes on the bug route merged by a reducer, a SQLite checkpointer, streaming, and a checkpoint-overhead benchmark. Adds the `langgraph-checkpoint-sqlite` dependency and `GRAPH_MIN_CONFIDENCE` in `app/config.py`.
  - Files: `app/frameworks/graph_support.py`, `tests/test_graph_support.py`
  - Done when: `tests/test_graph_support.py` passes with the LangGraph checks running (not skipped), both engines give the same answers on all five scenarios, a run stopped after two nodes resumes from its checkpoint with the same answer, and `python -m app.frameworks.graph_support --bench` numbers are in the evidence log.
- [x] **Stage 23 · Human-in-the-loop: propose, then commit**: Phase 15 · Lesson 15 ([Phase 15 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/15-autonomous-systems))
  - Applied: the durable replacement for Stage 9's yes/no `confirm` hook. A gate turns every consequential tool call into a saved proposal (idempotency key, intent, lineage, permissions, blast radius, rollback plan); a reviewer must have been shown it, must stay on it for a minimum time, and must answer a challenge-and-response checklist as a different identity from the agent; commit is claimed atomically so it runs at most once, then verified by reading the target back, with rollback or an alert when the effect is missing. A crash between "ran" and "recorded" is recovered by verifying first, never by re-running. A Stage 19 graph waits in its checkpoint while the approval arrives later from another process. Adds `APPROVAL_MIN_REVIEW_S` and `APPROVAL_STUCK_AFTER_S` to `app/config.py`.
  - Files: `app/frameworks/propose_commit.py`, `tests/test_propose_commit.py`
  - Done when: `tests/test_propose_commit.py` passes: a retry never re-executes, two simultaneous commits execute once, every rubber-stamp path is refused, a crashed commit is recovered without a second effect, and an approval that arrives after a restart still commits.
- [x] **Stage 24 · Orchestration patterns**: Phase 14 · Lesson 28 ([Phase 14 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering))
  - Applied: supervisor, swarm, hierarchical and debate run on the same task and measured (ops, handoffs, coordinator context); a supervisor built as Stage 9 tool calls on the Stage 11 loop; a `pick_topology` checklist that starts from "one agent is enough".
  - Files: `app/frameworks/topologies.py`, `tests/test_topologies.py`
  - Done when: `tests/test_topologies.py` passes: all topologies route the same task to the same specialists, the cost table shows swarm cheapest and hierarchical most expensive but lightest per coordinator, an orphan task is stopped by the hop limit or bounce guard, and a flat supervisor visibly loses specialists that do not fit its context.
- [x] **Stage 25 · Supervisor / orchestrator-worker pattern**: Phase 16 · Lesson 05 ([Phase 16 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/16-multi-agent-and-swarms))
  - Applied: a lead that scales effort to the query, plans scoped sub-questions, runs fresh-context workers in parallel (hard timeout, straggler kill at 2x median, token cap, one narrower retry) and synthesizes from short answers only, surfacing disagreements and missing workers; workers are injected so scripted and LLM-backed ones share the lead.
  - Files: `app/frameworks/orchestrator.py`, `tests/test_orchestrator.py`
  - Done when: `tests/test_orchestrator.py` passes: parallel wall-clock beats the sequential estimate, the lead reads a fraction of what the workers read, conflicting claims are shown rather than picked, failed/slow/over-budget workers are reported and the rest still answer, and a hallucinated plan falls back to a safe one.
- [x] **Stage 26 · Role specialization: planner, critic, executor, verifier**: Phase 16 · Lesson 08 ([Phase 16 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/16-multi-agent-and-swarms))
  - Applied: planner / executor / critic / verifier with frozen I/O schemas; the builder refuses a roster with no deterministic check; generated code is AST-screened and run in an isolated subprocess with a timeout; the executor asks the planner instead of inventing details; a capped critic/verifier revision loop escalates to a human.
  - Files: `app/frameworks/roles.py`, `tests/test_roles.py`
  - Done when: `tests/test_roles.py` passes: the critic approves plausible wrong code and the verifier blocks it with evidence, an all-LLM roster is refused, feedback fixes a learning executor, a guessing executor is caught, an unanswerable question escalates, and infinite loops or imports in generated code never hurt the host.
- [x] **Stage 27 · Agent observability: Langfuse, Phoenix, Opik**: Phase 14 · Lesson 24 ([Phase 14 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/14-agent-engineering))
  - Applied: one vendor-neutral span tree (agent run -> llm / tool / retriever, OpenTelemetry `gen_ai.*` attributes) with cost, redaction, a log-time PII guardrail, sampling that never drops errors and loop detection; then the evaluation layer on top: sessions, a rule judge and a tool-grounded LLM judge (UNJUDGED instead of a fake zero), a dashboard (failure rate, top failure reasons, score distribution, latency), prompt-version regression, behaviour drift, RAG relevancy, and a Langfuse / Phoenix / Opik picker. The backend is one setting.
  - Files: `app/frameworks/observability.py`, `app/frameworks/obs_eval.py`, `tests/test_observability.py`, `tests/test_obs_eval.py`
  - Done when: both test files pass: spans nest across asyncio tasks, secrets are redacted and the trip is recorded, a broken backend never breaks the agent, failures are counted by reason, a worse prompt version is flagged, a judge that cannot judge is excluded from the mean rather than scored 0, and a new behaviour shape is reported as drift.

### RAG Foundations

Week 4. Retrieval-augmented generation from the ground up: the pipeline, then chunking, embedding models and information retrieval, each compared on the same documents. Stages 28 and 29 are built; Stages 30 to 32 are planned, and their Applied, Files and Done-when lines get filled in as each lesson is finished. Stage 8 wires retrieval into `/v1/ask`; this track builds and measures the pipeline itself.

- [x] **Stage 28 · RAG: retrieval-augmented generation**: Phase 11 · Lesson 06 ([Phase 11 folder](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/06-rag))
  - Applied: chunk (with source and position), embed (offline TF-IDF or your OpenRouter model), store, retrieve above a minimum score, augment (token budget, numbered sources, context marked as data), generate with citations, and abstain without calling the model when nothing relevant is found. Also: live document update/remove, follow-up questions made self-contained, last-3-exchange history, optional Stage 27 tracing, and an evaluation kit (recall@k, precision@k, MRR, abstention rate, faithfulness, chunk-size sweep).
  - Files: `app/rag/pipeline.py`, `tests/test_rag.py`
  - Done when: `tests/test_rag.py` passes: the right document ranks first for each sample question, off-topic questions abstain without a model call, answers cite real sources, an updated document is live at once, injected text stays inside the context block, API embedding batches never drop a text, and TF-IDF is shown to beat bag-of-words.

- [x] **Stage 29 · Chunking strategies for RAG**: Phase 5 · Lesson 23
  - Applied: fixed, recursive, sentence-window, semantic, parent-document, turn-level and whole-document chunkers behind one `(text, source) -> chunks` interface that plugs into the Stage 28 `RAG`; a size guard (no crumbs, no walls, never across two documents); contextual retrieval with call/failure cost accounting; the late-chunking pooling step; a harness that measures every strategy on your own documents (recall@k and MRR overall and per query type) plus an overlap ablation; and the lesson's decision table as `recommend()`, which refuses overlap above 20% without an ablation.
  - Files: `app/rag/chunking.py`, `tests/test_chunking.py` (also extends `app/rag/pipeline.py` with an optional `chunker`, parent chunks and a query `kind`)
  - Done when: `tests/test_chunking.py` passes: recursive never exceeds its size (even for one giant word), sentence splitting survives abbreviations and decimals, a parent is returned once however many children match, a failed contextual call is counted and keeps the plain chunk, and the comparison shows fixed-size cuts losing an answer that boundary-aware chunkers keep.

- [x] **Stage 30 · Embedding models deep dive**: Phase 5 · Lesson 22
  - Applied: dense, sparse and multi-vector (MaxSim) retrieval with RRF, weighted and tiered fusion; Matryoshka truncation (re-normalized, refused below 64 dimensions without validation) and int8 quantization with the damage measured; query/document prefixes; `probe()` to measure your own OpenRouter model (dimension, unit length, determinism, latency tail, how truncation changes neighbours); a model-card table and `pick_model()` that follows the lesson's decision table and its refusals; recall@k, MRR and nDCG@10 per mode. Also adds a clear dimension-mismatch error to the Stage 28 vector store.
  - Files: `app/rag/embedding_models.py`, `tests/test_embedding_models.py`
  - Done when: `tests/test_embedding_models.py` passes: truncation re-normalizes, a non-Matryoshka embedder visibly degrades when cut, int8 keeps the top results, RRF rewards agreement between systems, probe flags a model that is not unit length or not deterministic, switching embedding models without re-indexing is caught, and the picker refuses ColBERT under 10k passages and truncation below 64 dimensions.

- [x] **Stage 31 · Chunking strategies, compared**: Phase 19 · Lesson 64
  - Applied: fixed, recursive, sentence-window, semantic, parent-document, turn-level and whole-document chunkers behind one `(text, source) -> chunks` interface that plugs into the Stage 28 `RAG`; a size guard (no crumbs, no walls, never across two documents); contextual retrieval with call/failure cost accounting; the late-chunking pooling step; a harness that measures every strategy on your own documents (recall@k and MRR overall and per query type) plus an overlap ablation; and the lesson's decision table as `recommend()`, which refuses overlap above 20% without an ablation.
  - Files: `app/rag/chunking.py`, `tests/test_chunking.py` (also extends `app/rag/pipeline.py` with an optional `chunker`, parent chunks and a query `kind`)
  - Done when: `tests/test_chunking.py` passes: recursive never exceeds its size (even for one giant word), sentence splitting survives abbreviations and decimals, a parent is returned once however many children match, a failed contextual call is counted and keeps the plain chunk, and the comparison shows fixed-size cuts losing an answer that boundary-aware chunkers keep.

- [x] **Stage 32 · Information retrieval and search**: Phase 5 · Lesson 14
  - Applied: keyword and ranking methods (such as BM25) next to vector search.
  - Files: _to be added_
  - Done when: _to be added_

  ### Advanced RAG and Evaluation

Week 5. Improve retrieval quality and build a measurable end-to-end RAG system. The focus moves from implementing individual retrieval techniques to understanding how they work together, where they fail, and how to evaluate their impact. Stages 33 to 36 are built; Stages 37 to 39 extend the existing Stage 28 RAG pipeline and Stages 29 to 32 retrieval components.

- [x] **Stage 33 · Advanced RAG**: Phase 11 · Lesson 07
  - Applied: metadata filtering before ranking, multi-query / step-back / HyDE query transforms fused by rank, and a claim-level faithfulness check that verifies numbers. Reuses Stage 32 (BM25, fusion, reranking) and Stage 29 (parent-child).
  - Files: `app/rag/advanced_rag.py`, `tests/test_advanced_rag.py`
  - Done when: `uv run pytest` passes.

- [x] **Stage 34 · Hybrid retrieval: BM25 + dense embeddings**: Phase 19 · Lesson 65
  - Applied: combine sparse BM25 retrieval with dense vector similarity search; normalize and fuse rankings using Reciprocal Rank Fusion (RRF) and weighted fusion; compare sparse-only, dense-only, and hybrid retrieval on the same evaluation queries. Measure recall@k, MRR, and nDCG@10 to understand which search method contributes the most.
  - Files: `app/rag/hybrid_fusion.py`, `tests/test_hybrid_fusion.py`, `tests/conftest.py`
  - Done when: hybrid retrieval outperforms or complements the individual retrieval methods on the evaluation set, RRF handles documents missing from either result list, duplicate results are merged correctly, and all retrieval modes return consistent source metadata.

- [x] **Stage 35 · Cross-encoder reranker**: Phase 19 · Lesson 66
  - Applied: implement a two-stage retrieval pipeline: retrieve a larger candidate set using Stage 34, then score query-document pairs using a cross-encoder and rerank the candidates. Compare bi-encoder similarity against cross-encoder relevance scores; measure the effect of candidate pool size, reranking latency, and top-k selection. Keep the reranker optional so the pipeline can fall back to the original ranking.
  - Files: `app/rag/cross_encoder.py`, `tests/test_cross_encoder.py`
  - Done when: a relevant document ranked lower by initial retrieval moves above less relevant candidates after reranking, document IDs and metadata remain intact, candidate limits are respected, and disabling the reranker preserves the original retrieval order.

- [x] **Stage 36 · Query rewriting: HyDE, multi-query, decomposition**: Phase 19 · Lesson 67
  - Applied: implement three query transformation strategies: HyDE generates a hypothetical answer document for embedding-based retrieval; multi-query generates alternative search queries and fuses their results; query decomposition breaks complex questions into smaller independently searchable questions. Preserve the original query, deduplicate retrieved documents, and compare transformed versus original retrieval using recall@k and MRR. Add call limits and fallback behaviour when query generation fails.
  - Files: `app/rag/query_rewriting.py`, `tests/test_query_rewriting.py`
  - Done when: multi-query retrieves relevant documents missed by the original query, HyDE improves retrieval on suitable questions, decomposition handles multi-part questions, duplicate documents are removed, and a failed transformation falls back to the original query without breaking the pipeline.

- [x] **Stage 37 · RAG evaluation**: Phase 19 · Lesson 68
  - Applied: build a repeatable retrieval and generation evaluation harness using a fixed question set with expected answers and relevant document IDs. Measure precision@k, recall@k, MRR, and nDCG@10 for retrieval; evaluate faithfulness, answer relevance, and context relevance for generated answers. Compare chunking, embedding, hybrid retrieval, reranking, and query rewriting configurations. Store per-query results and aggregate metrics so regressions are visible.
  - Files: `app/rag/evaluation.py`, `tests/test_rag_evaluation.py`, `data/evaluation/`
  - Done when: every retrieval metric matches hand-calculated test cases, evaluation runs against a fixed dataset, results are reproducible, per-query failures can be inspected, and changing retrieval configurations produces a comparable metrics report.

- [x] **Stage 38 · End-to-end RAG system**: Phase 19 · Lesson 69
  - Applied: integrate the individual components into one configurable RAG pipeline: document ingestion, chunking, embedding, hybrid retrieval, metadata filtering, reranking, query transformation, context construction, generation, and source attribution. Add configurable retrieval and reranking limits, token budgets, timeouts, and fallbacks. Expose intermediate retrieval results and evaluation metrics so the entire pipeline can be debugged and benchmarked.
  - Files: `app/rag/system.py`, `tests/test_rag_system.py`
  - Done when: the complete pipeline answers questions using retrieved evidence, returns correctly attributed sources, handles irrelevant questions through abstention, survives optional component failures through fallbacks, and passes integration tests using the existing evaluation dataset.

- [x] **Stage 39 · LLM evaluation: RAGAS, DeepEval, G-Eval**: Phase 5 · Lesson 27
  - Applied: integrate and compare three evaluation approaches: RAGAS for reference-free RAG metrics, DeepEval for test-driven LLM evaluation, and G-Eval for rubric-based model judging. Evaluate faithfulness, answer relevancy, contextual precision, contextual recall, and correctness where reference answers are available. Build a common evaluation interface so different frameworks can run against the same RAG outputs; record judge model, prompts, scores, execution time, and evaluation failures. Compare automated judge scores against a small manually reviewed dataset.
  - Files: `app/rag/evaluators.py`, `tests/test_rag_evaluators.py`, `data/evaluation/`
  - Done when: each evaluator runs against the same test cases, scores are normalized into a common report format, evaluator failures are reported as unjudged rather than zero, and automated evaluation results can be compared with manually reviewed examples.

### Extensions (planned)

- [ ] **Model profiles**: one registry entry per model (token budget, extra payload fields, response parser, text cleaners) so switching models never touches the strategy code.
- [ ] **Tree-of-thought, again**: [Phase 11 · Lesson 02](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/02-few-shot-cot), revisited with a model that does not already reason internally.
- [ ] **Function calling**: [Phase 11 · Lesson 09](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/09-function-calling)
- [ ] **Evaluation harness**: [Phase 11 · Lesson 10](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/10-evaluation). A fixed question set that compares strategies on accuracy, latency, and cost.
- [ ] **Caching, rate limiting, and cost**: [Phase 11 · Lesson 11](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/11-caching-cost)
- [ ] **Guardrails**: [Phase 11 · Lesson 12](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/12-guardrails). A prompt-injection test suite against the system prompt.
- [ ] **Advanced RAG (reranking)**: [Phase 11 · Lesson 07](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/07-advanced-rag)
- [ ] **Production hardening**: [Phase 11 · Lesson 13](https://github.com/rohitg00/ai-engineering-from-scratch/blob/main/phases/11-llm-engineering/13-production-app)

## How a request flows

Dashed boxes are planned (Stages 6 to 8).

```mermaid
flowchart TD
  A["Client request: POST /v1/ask"] --> B["Load session history"]:::planned
  B --> C["Retrieve chunks (embeddings)"]:::planned
  C --> D["Reorder: best chunks at the edges"]:::planned
  D --> E["Fit the token budget"]:::planned
  E --> F["Build prompt: persona, rules, XML sections"]
  F --> G["Reasoning strategy: direct, cot, self_consistency"]
  G --> H["Validated JSON (optional)"]
  H --> I["Response: answer, confidence, usage"]
  classDef planned stroke-dasharray: 5 5,stroke:#888,color:#888;
```

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install uv (skip if `uv --version` already works)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies from pyproject.toml / uv.lock
uv sync

# 3. Create your .env (see Configuration below), then start the server
uv run uvicorn app.main:app --reload
```

The server runs at `http://localhost:8000`, with interactive docs at `http://localhost:8000/docs`. Keep it running in one terminal and use a second terminal for requests.

## API

### `POST /v1/ask`

| Field        | Type                                        | Default  | Meaning                                                                              |
| ------------ | ------------------------------------------- | -------- | ------------------------------------------------------------------------------------ |
| `question`   | string (1 to 4000 chars)                    | required | The question to answer                                                               |
| `strategy`   | `auto`, `direct`, `cot`, `self_consistency` | `auto`   | Reasoning strategy. `auto` picks `cot` for questions with numbers or reasoning words |
| `structured` | boolean                                     | `false`  | Also return a schema-validated JSON object (Stage 5)                                 |

```bash
curl -sS -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"A train leaves at 9:40 and the trip takes 2h 35m. A bus leaves at 10:05 and takes 3h 10m. Which arrives first, and by how many minutes?","strategy":"cot"}' \
  | python3 -m json.tool
```

Response fields: `answer`, `strategy_used`, `confidence` (vote share, `self_consistency` only), `reasoning` (full model output), `details` (for example the votes), plus `structured`, `structured_attempts` and `warnings` once Stage 5 is wired in.

Error codes: `422` invalid request, `429` rate limited upstream, `502` upstream failure, `500` missing API key.

## Configuration

Create a `.env` file in the project root. It is listed in `.gitignore`, so your key is never committed.

```bash
OPENROUTER_API_KEY=sk-or-your-key
DEFAULT_MODEL=your-provider/your-model-id
JSON_MODE_SUPPORTED=false
```

| Variable              | Purpose                                                          |
| --------------------- | ---------------------------------------------------------------- |
| `OPENROUTER_API_KEY`  | API key for the chat provider                                    |
| `DEFAULT_MODEL`       | Model id sent with every request                                 |
| `JSON_MODE_SUPPORTED` | `true` only after confirming the model accepts `response_format` |
| `EMBEDDING_MODEL`     | Embedding model id (needed from Stage 6)                         |

Tunable limits (token budgets, retry count, self-consistency samples) live in `app/config.py`.

## Project structure

```
llm-gateway/
├── app/
│   ├── __init__.py
│   ├── config.py            # settings read from environment variables
│   ├── main.py              # the single endpoint
│   ├── foundation/          # Stages 1-8: the LLM building blocks
│   │   ├── __init__.py
│   │   ├── llm_client.py    # HTTP client: retries, error mapping, usage tracking
│   │   ├── prompts.py       # system prompt, few-shot examples, prompt builder
│   │   ├── reasoning.py     # direct, cot, self_consistency strategies
│   │   ├── structured.py    # Pydantic schema, validation, retry loop
│   │   ├── embeddings.py    # chunking, embeddings, cosine search
│   │   └── context.py       # token budget, reordering, history
├── data/knowledge/          # text files used for retrieval
├── tests/
│   ├── test_tools.py
│   ├── test_agents.py
├── .env                     # API keys and model ids (git-ignored)
├── pyproject.toml           # dependencies, managed by uv
└── uv.lock                  # exact resolved versions
```

## What I learned along the way

Real findings from building this against free models, and what I did about each.

| Finding                                                                                                                                                          | What I did                                                                                              |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Some models "think" before answering, and thinking tokens count against `max_tokens`. A small limit gave an empty reply with `finish_reason=length`.             | Raised the default token budget and made `chat()` raise a clear error on empty replies.                 |
| A `reasoning=False` switch changed nothing on one model (it spent more thinking tokens, not fewer). I only found out by comparing `usage` numbers.               | Removed the parameter; the token budget is the real control.                                            |
| Chain-of-thought and voting added little on a model that already reasons internally.                                                                             | Dropped tree-of-thought for now; it makes about 13 calls per question on a rate-limited free tier.      |
| Self-consistency split its vote over wording ("train by 60 minutes" vs "train arrives first by 60 minutes"), so `confidence` read 0.8 when all 5 samples agreed. | Plan to vote on a structured field instead (Stage 5 follow-up).                                         |
| A regex that parsed a score (`\d*?\d`) silently turned `0.85` into `0`.                                                                                          | Tested the regex on realistic inputs in isolation before blaming the model. Fixed pattern: `\d*\.?\d+`. |
| JSON mode guarantees valid syntax, not the schema you wanted.                                                                                                    | Always validate with Pydantic and retry with the error message.                                         |
| Free endpoints are rate limited, and some log prompts.                                                                                                           | Concurrency limit on parallel calls, and no private data in prompts or knowledge files.                 |

## Credits and license

Course content and lesson numbering come from [rohitg00/ai-engineering-from-scratch](https://github.com/rohitg00/ai-engineering-from-scratch), which is MIT licensed. This project is my own implementation; add a `LICENSE` file of your choice before publishing.
