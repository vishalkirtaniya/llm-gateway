"""Entry point for `langgraph dev` (see langgraph.json): the agent graph without our own checkpointer.

The LangGraph server supplies persistence, so memory=False here. For scripts and tests use
app.frameworks.langchain_agent.build_agent(), which adds an in-memory checkpointer.
"""

from .langchain_agent import CHEF_SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT, build_agent  # noqa: F401

agent = build_agent(system_prompt=DEFAULT_SYSTEM_PROMPT, memory=False)
chef_agent = build_agent(system_prompt=CHEF_SYSTEM_PROMPT, memory=False)
