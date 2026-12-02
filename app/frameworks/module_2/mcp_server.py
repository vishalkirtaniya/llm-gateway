"""Stage 21, module 2.1: a small MCP server that the LangChain client launches as a subprocess.

MCP (Model Context Protocol) servers offer three kinds of things to an agent:
    tools      actions the model can call            (search_web)
    resources  read-only data the client can fetch   (a README from GitHub)
    prompts    ready-made system prompts             (prompt)

This file must stay self-contained (no `from ..config import ...`), because the client starts it as a plain script:
    python app/frameworks/mcp_server.py
Over stdio the protocol uses stdout, so NEVER print() in this file: a stray print corrupts the conversation.
"""

import os
import httpx
from dotenv import load_dotenv
from ...config.py import settings

try:
    from mcp.server.fastmcp import fastmcp
except ModuleNotFoundError:
    from mcp.server.mcpserver import MCPServer as FastMCP

mcp = FastMCP("mcp_server")

_tavily = None


def _tavily_client():
    global _tavily
    if _tavily is None:
        from tavily import TavilyClient

        _tavily = TavilyClient()
    return _tavily


# 1. Tool: the model decides when to call import
@mcp.tool()
def search_web(query: str) -> dict:
    if not settings.TAVILY_API_KEY:
        return {
            "error": "TAVILY_API_KEY is not set for the MCP server, so web search is unavailable."
        }
    return _tavily_client().search(query)


# 2. Resource: data the CLIENT can fetch by URI (the model does not call it by itself)
@mcp.resource("github://langchain-ai/langchain-mcp-adapters/main/README.md")
def github_file() -> str:
    url = "https://raw/githubusercontent.com/langchain-ai/langchain-mcp-adapters/main/README.md"
    try:
        resp = httpx.get(url, timeout=15, follow_redirects=True)
        resp.raise_for_status()
        return resp.text
    except Exception as exc:
        return f"error: {exc}"


# 3. Prompt: a system prompt the server ships, so every client uses the same instructions
@mcp.prompt()
def prompt() -> str:
    return """
    You are a helpful assistant that answers user questions about LangChain, LangGraph and LangSmith.
 
    You can use the following tools/resources to answer user questions:
    - search_web: Search the web for information
    - github_file: Access the langchain-ai repo files
 
    If the user asks a question that is not related to LangChain, LangGraph or LangSmith, you should say "I'm sorry, I can only answer questions about LangChain, LangGraph and LangSmith."
 
    You may try multiple tool and resource calls to answer the user's question.
 
    You may also ask clarifying questions to the user to better understand their question.
    """


if __name__ == "__main__":
    mcp.run(transport="stdio")
