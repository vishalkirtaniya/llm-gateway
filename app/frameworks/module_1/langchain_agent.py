"""
Stage 21: implementing langchain to Openrouter and creating the first ai agent
"""

import argparse
import asyncio
import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

# 1. Imports, with a helpful failure message
try:
    from langchain.agents import create_agent
    from langchain.messages import HumanMessage
    from langchain.tools import tool
    from langchain_core.tools import BaseTool, StructuredTool
    from langchain_openai import ChatOpenAI
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError as exc:
    raise ImportError(
        "Stage 21 needs LangChain: run `uv add langchain langchain-openai tavily-python`"
    ) from exc

from ...agents.planner import maybe_await
from ...agents.tools import ToolRegistry, build_default_registry
from ...config import settings


# 2. The model (openrouter specific code)
def build_model(
    model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
) -> ChatOpenAI:
    if not settings.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Add it to your .env file.")
    return ChatOpenAI(
        model=model or settings.DEFAULT_MODEL,
        api_key=settings.OPENROUTER_API_KEY,
        base_url=settings.OPENROUTER_BASE_URL,
        temperature=temperature,
        max_completion_tokens=max_tokens or settings.MAX_OUTPUT_TOKENS,
        timeout=settings.REQUEST_TIMEOUT,
        max_retries=settings.MAX_RETRIES,
        default_headers={
            "HTTP-Referer": settings.APP_URL,
            "X-Title": settings.APP_NAME,
        },
    )


# 3. tools, reusing what we already built
def registry_to_langchain_tools(registry: ToolRegistry) -> List[BaseTool]:
    wrapped = []
    for spec in registry.describe():
        registered = registry.get(spec["name"])
        if registered is None:
            continue

        def make_coroutine(executor):
            async def run(**arguments):
                result = await maybe_await(executor(arguments))
                return json.dumps(result, default=str)

            return run

        wrapped.append(
            StructuredTool.from_function(
                coroutine=make_coroutine(registered.executor),
                name=spec["name"],
                description=spec["description"],
                args_schema=spec["input_schema"],
            )
        )
        return wrapped


def build_web_search_tool() -> Optional[BaseTool]:
    import os

    if not os.getenv("TAVILY_API_KEY"):
        return None
    from tavily import TavilyClient

    client = TavilyClient()

    @tool
    def web_search(query: str) -> Dict[str, Any]:
        """Search the web for current information, such as recipes, news or documentations"""
        return client.search(query)

    return web_search


def default_tools(registry: Optional[ToolRegistry] = None) -> List[BaseTool]:
    tools = registry_to_langchain_tools(registry or build_default_registry())
    search = build_web_search_tool()
    if search is not None:
        tools.append(search)
    return tools


# 4. The agent

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Use your tools when they help, and answer from their results. "
    "If no tool is relevant, answer directly."
)

CHEF_SYSTEM_PROMPT = """
You are a personal chef. The user will give you a list of ingredients they have left over in their house.
 
Using the web search tool, search the web for recipes that can be made with the ingredients they have.
 
Return recipe suggestions and eventually the recipe instructions to the user, if requested.
"""


def build_agent(
    tools: Optional[List[BaseTool]] = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    model: Optional[str] = None,
    memory: bool = True,
    response_format: Any = None,
):
    return create_agent(
        model=build_model(model),
        tools=default_tools() if tools is None else tools,
        system_prompt=system_prompt,
        checkpointer=InMemorySaver() if memory else None,
        response_format=response_format,
    )


# 5. Asking a question, with memory:
async def ask(agent, question: str, thread_id: str = "1") -> str:
    config = {"configurable": {"thread_id": thread_id}}
    response = await agent.ainvoke(
        {"messages": [HumanMessage(content=question)]},
        config,
    )
    return _text(response["messages"][-1].content)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )


# 6. Images
def image_message(question: str, image_path: str) -> HumanMessage:
    path = Path(image_path)
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "image/png")
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return HumanMessage(
        content=[
            {"type": "text", "text": question},
            {"type": "image", "base64": b64, "mime_type": mime},
        ]
    )


# 7. The command line
async def _main():
    parser = argparse.ArgumentParser(...)
    parser.add_argument("question")
    parser.add_argument("--chef", action="store_true")
    parser.add_argument("--image")
    parser.add_argument("--model")
    args = parser.parse_args()

    agent = build_agent(
        system_prompt=CHEF_SYSTEM_PROMPT if args.chef else DEFAULT_SYSTEM_PROMPT,
        model=args.model,
    )
    if args.image:
        response = await agent.ainvoke(
            {"messages": [image_message(args.question, args.image)]},
            {"configurable": {"thread_id": "cli"}},
        )
        print(_text(response["messages"][-1].content))
    else:
        print(await ask(agent, args.question, thread_id="cli"))


if __name__ == "__main__":
    asyncio.run(_main())
