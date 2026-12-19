"""Stage 21, modules 2.3 and 2.4: multi-agent systems where specialist agents are tools of a coordinator.

The pattern (called "subagents" or "supervisor"):

    coordinator agent ──calls──► tool "search_flights"  ──runs──► travel agent   (its own prompt and tools)
                      ──calls──► tool "search_venues"   ──runs──► venue agent
                      ──calls──► tool "suggest_playlist"──runs──► playlist agent

To the coordinator a subagent is just a tool. Each specialist has a small prompt and a few tools, which is
easier for a model to follow than one giant agent with every tool. The cost is more LLM calls, which matters on a
rate-limited free tier (compare Stage 13, where the same worry led to ReWOO).

Notebooks use `invoke` inside sync tools. This gateway is async, so every subagent tool is `async` and awaits
`ainvoke`.

Run:
    python -m app.frameworks.langchain_multi_agent --mode math "What is the square root of 456?"
    python -m app.frameworks.langchain_multi_agent --mode wedding "I'm from London and I'd like a wedding in Paris for 100 guests, jazz-genre"
"""

import argparse
import asyncio
import os
from typing import Any, Dict

try:
    from langchain.agents import AgentState, create_agent
    from langchain.messages import HumanMessage, ToolMessage
    from langchain.tools import ToolRuntime, tool
    from langgraph.types import Command
except ImportError as exc:
    raise ImportError("Module 2 needs LangChain: run `uv add langchain`") from exc

from ...config import settings
from ..module_1.langchain_agent import _text as message_text
from ..module_1.langchain_agent import build_model
from .langchain_data import build_sql_tool
from .langchain_mcp import KIWI_SERVER, build_client

# 2.3 Subagents: a coordinator with two math specialists


@tool
def square_root(x: float) -> float:
    """Calculate the square root of a number"""
    return x**0.5


@tool
def square(x: float) -> float:
    """Calculate the square of a number"""
    return x**2


def build_math_team():
    model = build_model()  # one model object shared by all three agents

    root_agent = create_agent(model=model, tools=[square_root])
    square_agent = create_agent(model=model, tools=[square])

    # A subagent is wrapped in a tool. The docstring is what the coordinator reads to decide when to call it.
    @tool
    async def call_square_root_agent(x: float) -> str:
        """Call the square-root specialist in order to calculate the square root of a number"""
        response = await root_agent.ainvoke(
            {"messages": [HumanMessage(content=f"Calculate the square root of {x}")]}
        )
        return message_text(
            response["messages"][-1].content
        )  # only the final answer goes back, not its whole trace

    @tool
    async def call_square_agent(x: float) -> str:
        """Call the square specialist in order to calculate the square of a number"""
        response = await square_agent.ainvoke(
            {"messages": [HumanMessage(content=f"Calculate the square of {x}")]}
        )
        return message_text(response["messages"][-1].content)

    return create_agent(
        model=model,
        tools=[call_square_root_agent, call_square_agent],
        system_prompt="You are a helpful assistant who can call subagents to calculate the square root or square of a number.",
    )


# 2.4 The wedding planner


class WeddingState(AgentState):
    origin: str
    destination: str
    guest_count: str
    genre: str


def build_limited_web_search():
    """The notebook's search tool: the MODEL counts its own searches and the tool enforces the limit."""
    if not os.getenv("TAVILY_API_KEY"):
        raise RuntimeError(
            "The venue agent needs web search: set TAVILY_API_KEY in your .env file."
        )
    from tavily import TavilyClient

    client = TavilyClient()

    @tool
    def web_search(
        query: str, search_number: int, max_search_number: int
    ) -> Dict[str, Any]:
        """Search the web for information. You must track your search count by providing
        search_number (starting at 1) and max_search_number on every call.
        Queries must use only plain text characters. Do not use accented or special characters
        (e.g., use 'capacite' instead of 'capacité').
        """
        if search_number > max_search_number:
            return {
                "message": "Search limit reached. Please summarize your findings and provide your final answer."
            }
        try:
            return client.search(query)
        except (
            Exception
        ) as e:  # tool errors go back to the agent so it can adjust and retry
            return {"error": str(e)}

    return web_search


def _missing(runtime: ToolRuntime, *keys: str):
    """Return a message for the model if some state fields are not set yet, else None."""
    absent = [k for k in keys if not runtime.state.get(k)]
    if absent:
        return f"State is missing {', '.join(absent)}. Ask the user for it, then call update_state first."
    return None


async def build_wedding_planner():
    """Build the coordinator and its three specialists. async because loading MCP tools is async."""
    model = build_model()

    # Specialist 1: flights, through the hosted Kiwi MCP server (with the retry layer)
    client = build_client({"travel_server": KIWI_SERVER})
    travel_agent = create_agent(
        model=model,
        tools=await client.get_tools(),
        system_prompt="""
    You are a travel agent. Search for flights to the desired destination wedding location.
    You are not allowed to ask any more follow up questions, you must find the best flight options based on the following criteria:
    - Price (lowest, economy class)
    - Duration (shortest)
    - Date (time of year which you believe is best for a wedding at this location)
    To make things easy, only look for one ticket, one way.
    You may need to make multiple searches to iteratively find the best options.
    You will be given no extra information, only the origin and destination. It is your job to think critically about the best options.
    If the MCP tool fails, returns malformed output, or does not give you usable flight results, try the tool again.
    Once you have found the best options, let the user know your shortlist of options.
    """,
    )

    # Specialist 2: venues, through web search
    venue_agent = create_agent(
        model=model,
        tools=[build_limited_web_search()],
        system_prompt="""
    You are a venue specialist. Search for venues in the desired location, and with the desired capacity.
    You are not allowed to ask any more follow up questions, you must find the best venue options based on the following criteria:
    - Price (lowest)
    - Capacity (exact match)
    - Reviews (highest)
    You may need to make multiple searches to iteratively find the best options.
    You have a suggested limit of 12 web searches. Count every web_search call you make.
    After 12 searches, you should stop searching and summarize the best options you have
    found so far.
    """,
    )

    # Specialist 3: playlist, through the SQL tool from langchain_data (read-only, validated)
    playlist_agent = create_agent(
        model=model,
        tools=[
            build_sql_tool(
                name="query_playlist_db",
                description=(
                    "Run ONE read-only SQL query (SQLite) on the music database for tracks, albums, genres and "
                    "prices. Discover the schema first with SELECT name FROM sqlite_master WHERE type='table' "
                    "and PRAGMA table_info(TableName). Returns an error message if the query is invalid."
                ),
            )
        ],
        system_prompt="""
    You are a playlist specialist. Query the sql database and curate the perfect playlist for a wedding given a genre.
    Once you have your playlist, calculate the total duration and cost of the playlist, each song has an associated price.
    If you run into errors when querying the database, try to fix them by making changes to the query.
    Do not come back empty handed, keep trying to query the db until you find a list of songs.

    This is a SQLite database. Before writing any data queries, first discover the schema.
    """,
    )

    # The coordinator's tools. Each one reads its inputs from the shared STATE, not from the model's arguments.
    @tool
    async def search_flights(runtime: ToolRuntime) -> str:
        """Travel agent searches for flights to the desired destination wedding location."""
        if (problem := _missing(runtime, "origin", "destination")) is not None:
            return problem
        origin, destination = runtime.state["origin"], runtime.state["destination"]
        response = await travel_agent.ainvoke(
            {
                "messages": [
                    HumanMessage(content=f"Find flights from {origin} to {destination}")
                ]
            }
        )
        return message_text(response["messages"][-1].content)

    @tool
    async def search_venues(runtime: ToolRuntime) -> str:
        """Venue agent chooses the best venue for the given location and capacity."""
        if (problem := _missing(runtime, "destination", "guest_count")) is not None:
            return problem
        destination, capacity = (
            runtime.state["destination"],
            runtime.state["guest_count"],
        )
        response = await venue_agent.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content=f"Find wedding venues in {destination} for {capacity} guests"
                    )
                ]
            }
        )
        return message_text(response["messages"][-1].content)

    @tool
    async def suggest_playlist(runtime: ToolRuntime) -> str:
        """Playlist agent curates the perfect playlist for the given genre."""
        if (problem := _missing(runtime, "genre")) is not None:
            return problem
        genre = runtime.state["genre"]
        response = await playlist_agent.ainvoke(
            {
                "messages": [
                    HumanMessage(content=f"Find {genre} tracks for wedding playlist")
                ]
            }
        )
        return message_text(response["messages"][-1].content)

    @tool
    def update_state(
        origin: str,
        destination: str,
        guest_count: str,
        genre: str,
        runtime: ToolRuntime,
    ) -> Command:
        """Update the state when you know all of the values: origin, destination, guest_count, genre.
        This tool must be called alone, without any other tool calls. It must complete and return to make
        the information available to other tools."""
        return Command(
            update={
                "origin": origin,
                "destination": destination,
                "guest_count": guest_count,
                "genre": genre,
                "messages": [
                    ToolMessage(
                        "Successfully updated state", tool_call_id=runtime.tool_call_id
                    )
                ],
            }
        )

    return create_agent(
        model=model,
        tools=[search_flights, search_venues, suggest_playlist, update_state],
        state_schema=WeddingState,
        system_prompt="""
    You are a wedding coordinator.
    First find all the information you need to update the state. When you have the information, update the state.
    Once that has completed and returned, you can delegate the tasks
    to your specialists for flights, venues, and playlists.
    Once you have received their answers, coordinate the perfect wedding for me.
    """,
    )


# Command line


async def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Modules 2.3 and 2.4: multi-agent systems on OpenRouter"
    )
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["math", "wedding"], required=True)
    args = parser.parse_args()

    agent = build_math_team() if args.mode == "math" else await build_wedding_planner()
    response = await agent.ainvoke(
        {"messages": [HumanMessage(content=args.question)]},
        config={
            "tags": ["WP"],
            "recursion_limit": 40,
        },  # the notebook raised the step limit: this chain is long
    )
    print(message_text(response["messages"][-1].content))


if __name__ == "__main__":
    asyncio.run(_main())
