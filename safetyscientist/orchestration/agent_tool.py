"""Wrap an Agent as a Tool, enabling agent-driven coordination.

This is the *supervisor pattern*: instead of a fixed Pipeline, one
supervisor Agent has sub-agents as tools and decides which to invoke based
on its prompt. Routing logic lives in the supervisor's system prompt --
not in Python. That keeps the architecture contract intact (adding a new
sub-agent is still just adding a YAML file plus passing it in via
``extra_tools``).

The factory below is orchestration infrastructure, not a per-agent tool.
"""
from __future__ import annotations

from ..harness.agent import Agent
from ..tools.registry import Tool


def make_agent_tool(
    agent: Agent,
    tool_name: str | None = None,
    description: str | None = None,
) -> Tool:
    """Return a Tool that runs ``agent.run(task)`` when called.

    Tool name defaults to ``call_<agent.name>`` so several sub-agents can
    coexist as distinct tools on a supervisor. The description should tell
    the *supervisor* model when to delegate -- callers usually pass a custom
    one. Use ``extra_tools=[make_agent_tool(a) for a in subs]`` when loading
    the supervisor with ``load_agent``.
    """

    def call_subagent(task: str) -> str:
        return agent.run(task)

    name = tool_name or f"call_{agent.name}"
    default_desc = (
        f"Delegate a task to the '{agent.name}' sub-agent. Provide a clear, "
        "self-contained task description in `task`; the sub-agent's final "
        "answer is returned as a single string."
    )
    return Tool(
        name=name,
        description=description or default_desc,
        input_schema={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The task to delegate. Be specific.",
                }
            },
            "required": ["task"],
        },
        func=call_subagent,
    )
