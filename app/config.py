import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


class Settings:
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free"
    )
    APP_URL: str = os.getenv("APP_URL", "http://locahost:8000")
    APP_NAME: str = os.getenv("APP_NAME", "llm-gateway")

    REQUEST_TIMEOUT: float = 60.0
    MAX_RETRIES: int = 3
    MAX_OUTPUT_TOKENS: int = 2000

    CONTEXT_WINDOW: int = 128_000
    GENERATION_RESERVE: int = 4_000
    MAX_SYSTEM_TOKENS: int = 1_000
    MAX_QUESTION_TOKENS: int = 1_000
    MAX_CONTEXT_TOKENS: int = 3_000
    MAX_HISTORY_TOKENS: int = 3_000
    KEEP_RECENT_TURNS: int = 4
    MAX_SESSIONS: int = 500

    TOP_K: int = 4
    MIN_SCORE: float = 0.30
    CHUNK_WORDS: int = 120
    CHUNK_OVERLAP: int = 20

    SELF_CONSISTENCY_SAMPLES: int = 5
    TOT_BREADTH: int = 2
    TOT_DEPTH: int = 2
    TOT_BEAM: int = 2
    MAX_CONCURRENT_CALLS: int = 2

    KNOWLEDGE_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "knowledge"

    JSON_MODE_SUPPORTED: bool = (
        os.getenv("JSON_MODE_SUPPORTED", "false").lower() == "true"
    )
    STRUCTURED_MAX_RETRIES: int = 3

    EMBED_QUERY_PREFIX: str = os.getenv("EMBED_QUERY_PREFIX", "")
    EMBED_DOC_PREFIX: str = os.getenv("EMBED_DOC_PREFIX", "")
    EMBED_CACHE_PATH: Path = (
        Path(__file__).resolve().parent.parent / ".cache" / "embeddings.json"
    )
    EMBED_BATCH_SIZE: int = 32
    MIN_SCORE: float = 0.18

    MAX_TOOL_TURNS: int = 5
    MAX_TOOL_RESULT_CHARS: int = 4000

    AGENT_MAX_TURNS: int = 12
    AGENT_MAX_TOKENS: int = 8000
    AGENT_MAX_CALLS_PER_TURN: int = 4

    TOOL_TIMEOUT_S: float = 10.0
    TOOL_MAX_CONCURRENCY: int = 4

    REWOO_MAX_STEPS: int = 8
    REWOO_MAX_REPLANS: int = 1
    REWOO_MAX_EVIDENCE_CHARS: int = 6000

    MEMORY_MAX_CONTEXT_TOKENS: int = 400
    MEMORY_CORE_MAX_CHARS: int = 500
    MEMORY_SEARCH_TOP_K: int = 3
    MEMORY_SUMMARY_SHARE: float = 0.25
    MEMORY_SUMMARY_SNIPPET_CHARS: int = 60
    MEMORY_MAX_EVICTED: int = 500
    MEMORY_MAX_CORE_SECTIONS: int = 6
    MEMORY_CORE_SHARE: float = 0.4
    MEMORY_MIN_SCORE: float = 0.4
    MEMORY_MAX_EVICTED: int = 500
    MEMORY_ARCHIVAL_MAX_CHARS: int = 2000

    FAILURE_CASCADE_MIN_STEPS: int = 2
    FAILURE_ALERT_RATE: float = 0.05

    WORKFLOW_VOTE_SAMPLES: int = 5
    WORKFLOW_MAX_INTERATIONS: int = 5

    TOOL_DESCRIPTION_MIN: int = 40
    TOOL_DESCRIPTION_MAX: int = 1024
    TOOL_MAX_ACTIONS: int = 3

    STATE_MACHINE_MAX_STEPS: int = 50

    GRAPH_MIN_CONFIDENCE: float = 0.6

    APPROVAL_MIN_REVIEW_S: float = 2.0
    APPROVAL_STUCK_AFTER_S: float = 300.0

    ORCH_MAX_HOPS: int = 6
    ORCH_CONTEXT_BUDGET: int = 60

    ORCH_MAX_WORKERS: int = 5
    ORCH_WORKER_TIMEOUT_S: float = 30.0
    ORCH_STRAGGLER_FACTOR: float = 2.0
    ORCH_WORKER_TOKEN_CAP: int = 8000

    ROLES_MAX_REVISIONS: int = 2
    ROLES_MAX_ASKS: int = 2
    ROLES_MAX_TIMEOUT_S: float = 2.0
    ROLE_VERIFY_TIMEOUT_S: float = 2.0
    ROLE_MAX_REVISIONS: int = 2

    OBS_BACKEND: str = os.getenv("OBS_BACKEND", "none")
    OBS_SAMPLE_RATE: float = 1.0
    OBS_MAX_ATTR_CHARS: int = 500
    OBS_LOOP_REPEAT: int = 3
    OBS_JSONL_PATH: Path = (
        Path(__file__).resolve().parent.parent / ".cache" / "traces.jsonl"
    )
    OBS_OTLP_ENDPOINT: str = os.getenv("OBS_OTLP_ENDPOINT", "")
    OBS_PASS_SCORE: float = 0.8
    OBS_WARN_SCORE: float = 0.5
    OBS_TOKEN_BUDGET: int = 2000
    OBS_REGRESSION_DROP: float = 0.1
    OBS_OTLP_HEADERS: str = os.getenv("OBS_OTLP_HEADERS", "")

    ROLES_MAX_REVISIONS: int = 2
    ROLES_MAX_ASKS: int = 2
    ROLES_VERIFY_TIMEOUT_S: float = 2.0

    # Stage 32: hybrid retrieval
    BM25_K1: float = 1.5
    BM25_B: float = 0.75
    RETRIEVAL_POOL: int = 30
    RERANK_K: int = 3
    RRF_K: int = 60
    MIN_SPARSE: float = 0.5

    # Stage 33: advanced RAG
    QUERY_VARIANTS: int = 3
    FAITHFUL_MIN_OVERLAP: float = 0.5

    # Stage 36: query rewriting
    REWRITE_MAX_LLM_CALLS: int = 3
    REWRITE_TIMEOUT_S: float = 10.0
    REWRITE_MAX_SUBQUERIES: int = 4
    REWRITE_HYDE_SENTENCES: int = 3
    REWRITE_DUP_JACCARD: float = 0.8


settings = Settings()
