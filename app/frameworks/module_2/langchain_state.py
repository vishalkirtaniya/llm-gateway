"""Stage 21, module 2.2: agent state and runtime context.

Two ways to give an agent information besides the chat messages:

    state    memory the agent can CHANGE while it runs. Tools write to it with a Command; it is saved by the
             checkpointer, so it survives between calls that share a thread_id.        (ColourState)
    context  settings handed in for ONE call and read-only: who the user is, which tenant, which language.
             Nothing the agent does can modify it, and it is not saved.                 (ColourContext)

Both are reached from a tool through the `runtime: ToolRuntime` argument. LangChain hides that argument from
the model: the model only sees the arguments you want it to fill in.

Run:
    python -m app.frameworks.module_2.langchain_state
"""

import asyncio
from dataclasses import dataclass

try:
    from langchain.agents import AgentState, create_agent
    from langchain.messages import HumanMessage, ToolMessage
    from langchain.tools import ToolRuntime, tool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
except ImportError as exc:
    raise ImportError("Module 2 needs LangChain: run `uv add langchain`") from exc

from ..module_1.langchain_agent import _text as message_text
from ..module_1.langchain_agent import build_model

# 1. State: read and write


class ColourState(AgentState):  # AgentState already holds `messages`; we add one field
    favourite_colour: str


@tool
def update_favourite_colour(favourite_colour: str, runtime: ToolRuntime) -> Command:
    """Update the favourite colour of the user in the state once they've revealed it."""
    return Command(
        update={
            "favourite_colour": favourite_colour,  # the new state value
            # A tool that returns a Command must also answer the model's tool call itself, with a ToolMessage that
            # carries the same tool_call_id. Without it the model's request would be left unanswered.
            "messages": [
                ToolMessage(
                    "Successfully updated favourite colour",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@tool
def read_favourite_colour(runtime: ToolRuntime) -> str:
    """Read the favourite colour of the user from the state."""
    return runtime.state.get("favourite_colour", "No favourite colour found in state")


def build_state_agent():
    return create_agent(
        model=build_model(),
        tools=[update_favourite_colour, read_favourite_colour],
        checkpointer=InMemorySaver(),  # state is only remembered between calls if it is checkpointed
        state_schema=ColourState,
    )


# 2. Context: read-only, passed per call


@dataclass
class ColourContext:
    favourite_colour: str = "blue"
    least_favourite_colour: str = "yellow"


@tool
def get_favourite_colour(runtime: ToolRuntime[ColourContext]) -> str:
    """Get the favourite colour of the user"""
    return runtime.context.favourite_colour


@tool
def get_least_favourite_colour(runtime: ToolRuntime[ColourContext]) -> str:
    """Get the least favourite colour of the user"""
    return runtime.context.least_favourite_colour


def build_context_agent():
    return create_agent(
        model=build_model(),
        tools=[get_favourite_colour, get_least_favourite_colour],
        context_schema=ColourContext,  # tells LangChain what shape `context=` must have
    )


# 3. Demo


async def _demo() -> None:
    state_agent = build_state_agent()
    thread = {"configurable": {"thread_id": "colours"}}

    await state_agent.ainvoke(
        {"messages": [HumanMessage(content="My favourite colour is green")]}, thread
    )
    reply = await state_agent.ainvoke(
        {"messages": [HumanMessage(content="What's my favourite colour?")]}, thread
    )
    print("STATE   :", message_text(reply["messages"][-1].content))

    context_agent = build_context_agent()
    question = {"messages": [HumanMessage(content="What is my favourite colour?")]}
    for ctx in (
        ColourContext(),
        ColourContext(favourite_colour="green"),
    ):  # the same agent, two contexts
        reply = await context_agent.ainvoke(question, context=ctx)
        print(
            f"CONTEXT ({ctx.favourite_colour}):",
            message_text(reply["messages"][-1].content),
        )


if __name__ == "__main__":
    asyncio.run(_demo())
