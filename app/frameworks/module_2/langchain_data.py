"""Stage 21, bonus notebooks: an agent that queries a SQL database, and an agent that searches a PDF (RAG).

Both are "give the agent a tool over your data":

    SQL   the model writes the query itself, so we validate it first (read-only, one statement)
    RAG   the PDF is split into chunks, embedded, and searched by meaning

The notebook used OpenAIEmbeddings, which needs an OpenAI key. Here the embeddings go through the project's own
embed() in llm_client.py, so they use OpenRouter, EMBEDDING_MODEL, the prefixes and batch size from config.py.

Run:
    python -m app.frameworks.langchain_data --mode sql "Who is the most popular artist beginning with 'S'?"
    python -m app.frameworks.langchain_data --mode rag "How many days of vacation does an employee get in year one?"
"""

import argparse
import asyncio
import re
from pathlib import Path
from typing import List, Optional

try:
    from langchain.agents import create_agent
    from langchain.messages import HumanMessage
    from langchain.tools import tool
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.utilities import SQLDatabase
    from langchain_core.embeddings import Embeddings
    from langchain_core.tools import BaseTool
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError as exc:
    raise ImportError(
        "The data bonus needs: `uv add langchain-community langchain-text-splitters sqlalchemy pypdf`"
    ) from exc

from ...config import settings
from ...foundation.llm_client import (
    embed,
)  # the project's OpenRouter embeddings call (Stage 6)
from ..module_1.langchain_agent import _text as message_text
from ..module_1.langchain_agent import build_model

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "langchain"
CHINOOK_PATH = DATA_DIR / "Chinook.db"  # a sample music-store SQLite database
HANDBOOK_PATH = DATA_DIR / "acmecorp-employee-handbook.pdf"

# 1. SQL

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|vacuum|reindex)\b|\breplace\s+into\b",
    re.IGNORECASE,
)
_SAFE_PRAGMA = re.compile(
    r"^pragma\s+(table_info|table_xinfo|table_list|foreign_key_list|index_list)\b",
    re.IGNORECASE,
)


def check_read_only(query: str) -> Optional[str]:
    """Return None if the query is safe to run, otherwise a message that tells the model what to change.

    The model writes this SQL, so we treat it like any other untrusted input. This is an allow-list: one
    statement, starting with SELECT / WITH / EXPLAIN (or a schema-inspection PRAGMA), with no write keywords.
    It errs on the side of refusing: a string literal that contains the word "update" is refused too.
    """
    q = query.strip().rstrip(";").strip()
    if not q:
        return "Error: the query is empty."
    if ";" in q:
        return "Error: send exactly one SQL statement per call."
    first = q.split(None, 1)[0].lower()
    if first == "pragma":
        if not _SAFE_PRAGMA.match(q):
            return "Error: only PRAGMA table_info / table_list / foreign_key_list / index_list are allowed."
        return None
    if first not in {"select", "with", "explain"}:
        return "Error: only read-only queries (SELECT) are allowed."
    if _FORBIDDEN.search(q):
        return "Error: this database is read-only; remove INSERT/UPDATE/DELETE/DROP/ALTER/CREATE."
    return None


_db: Optional[SQLDatabase] = None


def get_database() -> SQLDatabase:
    global _db
    if _db is None:
        if not CHINOOK_PATH.exists():
            raise FileNotFoundError(
                f"Missing {CHINOOK_PATH}. Copy Chinook.db into data/langchain/."
            )
        _db = SQLDatabase.from_uri(f"sqlite:///{CHINOOK_PATH.as_posix()}")
    return _db


SQL_TOOL_DESCRIPTION = (
    "Run ONE read-only SQL query (SQLite) against the database and return the rows as text. "
    "To discover the schema first, use: SELECT name FROM sqlite_master WHERE type='table' "
    "and PRAGMA table_info(TableName). Returns an error message if the query is invalid."
)


def build_sql_tool(
    name: str = "sql_query",
    description: str = SQL_TOOL_DESCRIPTION,
    db: Optional[SQLDatabase] = None,
) -> BaseTool:
    database = db or get_database()

    @tool(name, description=description)
    def sql_query(query: str) -> str:
        problem = check_read_only(query)
        if problem:
            return (
                problem  # returned, not raised: the model reads it and fixes its query
            )
        try:
            result = database.run(query)
        except Exception as e:
            return f"Error: {e}"
        text = str(result)
        limit = (
            settings.MAX_TOOL_RESULT_CHARS
        )  # same cap as the Stage 9 tools, so one huge result cannot flood the context
        return (
            text
            if len(text) <= limit
            else text[:limit] + f"\n...[truncated at {limit} characters]"
        )

    return sql_query


def build_sql_agent():
    return create_agent(
        model=build_model(),
        tools=[build_sql_tool()],
        system_prompt=(
            "You answer questions about a music-store SQLite database. Discover the schema before writing "
            "data queries, and answer only from query results."
        ),
    )


# 2. RAG


class OpenRouterEmbeddings(Embeddings):
    """LangChain's Embeddings interface on top of the project's embed(). Use it from async code."""

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        step = settings.EMBED_BATCH_SIZE
        for i in range(
            0, len(texts), step
        ):  # a few texts per request, as in embeddings.py
            batch = [settings.EMBED_DOC_PREFIX + t for t in texts[i : i + step]]
            vectors.extend(await embed(batch))
        return vectors

    async def aembed_query(self, text: str) -> List[float]:
        return (await embed([settings.EMBED_QUERY_PREFIX + text]))[0]

    # The sync versions are required by the base class. asyncio.run fails inside a running event loop, which
    # is fine: all the code in this file uses the async methods (aadd_documents, asimilarity_search).
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return asyncio.run(self.aembed_documents(texts))

    def embed_query(self, text: str) -> List[float]:
        return asyncio.run(self.aembed_query(text))


_store: Optional[InMemoryVectorStore] = None


async def get_handbook_store() -> InMemoryVectorStore:
    """Load, split and embed the PDF once, then reuse the vector store."""
    global _store
    if _store is None:
        if not HANDBOOK_PATH.exists():
            raise FileNotFoundError(
                f"Missing {HANDBOOK_PATH}. Copy the handbook PDF into data/langchain/."
            )
        pages = PyPDFLoader(str(HANDBOOK_PATH)).load()  # one Document per page
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, add_start_index=True
        )
        chunks = splitter.split_documents(pages)
        store = InMemoryVectorStore(OpenRouterEmbeddings())
        await store.aadd_documents(chunks)
        _store = store
    return _store


@tool
async def search_handbook(query: str) -> str:
    """Search the employee handbook (PTO, travel and expense, conduct, NDA) and return the 3 best passages
    with their page numbers. Use for any question about company policy."""
    store = await get_handbook_store()
    hits = await store.asimilarity_search(
        query, k=3
    )  # the notebook returned only the first hit
    if not hits:
        return "No relevant passage found in the handbook."
    parts = []
    for doc in hits:
        page = doc.metadata.get("page")
        parts.append(
            f"[page {page + 1 if isinstance(page, int) else '?'}] {doc.page_content}"
        )
    return "\n\n".join(parts)


def build_rag_agent():
    return create_agent(
        model=build_model(),
        tools=[search_handbook],
        system_prompt=(
            "You are a helpful agent that can search the employee handbook for information. "
            "Answer only from the passages you find, and say so if the handbook does not cover the question."
        ),
    )


# 3. Command line


async def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Bonus: SQL and RAG agents on OpenRouter"
    )
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["sql", "rag"], required=True)
    args = parser.parse_args()

    agent = build_sql_agent() if args.mode == "sql" else build_rag_agent()
    response = await agent.ainvoke({"messages": [HumanMessage(content=args.question)]})
    print(message_text(response["messages"][-1].content))


if __name__ == "__main__":
    asyncio.run(_main())
