"""Stage 21, module 2.1: use MCP servers as the agent's tools, with OpenRouter as the model.
 
Notebook 2.1 had three pieces, and each one is a function here:
    local server   build_local_mcp_agent()   a server we run ourselves (app/frameworks/mcp_server.py) over stdio
    remote server  build_travel_agent()      a hosted server (Kiwi flights) over streamable HTTP
    retry layer    RetryMCPInterceptor       from notebook 2.4: retry flaky tool calls, hand errors back to the agent
 
Run:
    uv run  python -m app.frameworks.module_2.langchain_mcp "Tell me about the langchain-mcp-adapters library"
    python -m app.frameworks.module_2.langchain_mcp --travel "Get me a direct flight from San Francisco to Tokyo on March 31st"
"""

import argparse
import asyncio
import sys
from pathlib import Path 
from typing import Any, Dict, List

try:
    from langchain.agents import create_agent
    from langchain.messages import HumanMessage
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.checkpoint.memory import InMemorySaver
    from mcp.shared.exceptions import McpError
    from mcp.types import CallToolResult, TextContent
except ImportError as exc:
    raise ImportError(
            "Module 2 needs the MCP adapters: run `uv sync`"
            ) from exc

from ...config import settings
from ..module_1.langchain_agent import _text as message_text
from ..module_1.langchain_agent import build_model

SERVER_PATH = Path(__file__).resolve().with_name("mcp_server.py")
RETRYABLE_MCP_CODES = {-32603}

# 1. Where the servers are 

def local_server() -> Dict[str, Any]:
    return {"transport": "stdio", "command": sys.executable, "args": [str(SERVER_PATH)]}

KIWI_SERVER: Dict[str, Any] = {"transport": "streamable_htpp", "url": "https://mcp.kiwi.com"}

# 2. A retry layer around every MCP tool call

class RetryMCPInterceptor:
    def __init__(self, max_retries: int = settings.MAX_RETRIES):
        self.max_retries = max_retries

    async def __call__(self, request, handler):
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return await handler(request)
            except McpError as exc:
                last_error = exc
                print(f"[MCP interceptor] {type(exc).__name__} on {request.name} "
                      f"(code {exc.error.code}, attempt {attempt + 1}/{self.max_retries}): {exc}")
                if exc.error.code not in RETRYABLE_MCP_CODES:
                    return CallToolResult(
                        content=[TextContent(type="text", text=f"Tool call failed (non-retryable): {exc}")],
                        isError=False,  # False on purpose: the agent should read it, not abort
                    )
            except Exception as exc:  # network errors and anything unexpected
                last_error = exc
                print(
                    f"[MCP interceptor] {type(exc).__name__} on {request.name} "
                    f"(attempt {attempt + 1}/{self.max_retries}): {exc}"
                )
            if attempt < self.max_retries - 1:
                await asyncio.sleep(2**attempt)  # 1s, 2s, ...: the same backoff as llm_client._post
        print(f"[MCP interceptor] all {self.max_retries} retries exhausted for {request.name}")
        return CallToolResult(
            content=[TextContent(type="text", text=f"Tool call failed after {self.max_retries} attempts: {last_error}")],
            isError=False,
        )

def build_client(servers: Dict[str, Dict[str, Any]], max_retries: int = settings.MAX_RETRIES) -> MultiServerMCPClient:
    return MultiServerMCPClient(servers, tool_intercepters=[RetryMCPInterceptor(max_retries)])

# 3. Agents 

async def build_local_mcp_agent(memory: bool = True):
    client = build_client({"local_server": local_server()})
    tools = await client.get_tools()
    prompt = await client.get_prompt("local_server", "prompt")
    return create_agent(
            model=build_model(),
            tools=tools,
            system_prompt=prompt[0].content,
            checkpointer=InMemorySaver() if memory else None,
            )

async def load_local_resources() -> List[str]:
    client = build_client({"local_server": local_server()})
    blobs = await client.get_resources("local_server")
    return [blob.as_string() for blob in blobs]

async def build_travel_agent():
    client = build_client({"travel_server": KIWI_SERVER})
    tools = await client.get_tools()
    return create_agent(
            model=build_model(),
            tools=tools,
            system_prompt="You are a travel agent, No follow up questions.",
            checkpointer=InMemorySaver(),
            )


# 4. Cammand line 

async def _main() -> None:
    parser = argparse.ArgumentParser(description="Module 2.1: LangChain agent using MCP tools")
    parser.add_argument("question")
    parser.add_arguement("--travel", action="store_true", help="use the hosted kiwi flight server")
    parser.add_argument("--resources", action="store_true", help="print the local server's resources and exit")
    args = parser.parse_args()

    if args.resources:
        for text in await load_local_resources():
            print(text[:500], "...\n")
        return

    agent = await (build_travel_agent() if args.travel else build_local_mcp_agent())
    response = await agaent.ainvoke(
            {"messages": [HumanMessage(content=args.question)]},
            {"configurable": {"thread_id": "cli"}}
            )
    print(message_text(response["messages"][-1].content))


if __name__ == "__main__":
    asyncio.run(_main())
