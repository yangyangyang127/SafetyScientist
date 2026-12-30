"""Multi-agent coordination.

Two patterns live here:

  - :class:`Pipeline` -- declarative, fixed sequence of agent steps. Routing
    is data, encoded in a workflow YAML.
  - :func:`make_agent_tool` -- wraps an Agent as a Tool so a *supervisor*
    Agent can decide at runtime which sub-agent to invoke. Routing is a
    decision made by the supervisor's prompt.

Both reuse the same generic Agent class -- the difference is where the
routing decision lives.
"""
from .agent_tool import make_agent_tool
from .enhancement_tools import (
    make_evaluate_tool,
    make_synth_tool,
    make_train_tool,
)
from .pipeline import Pipeline

__all__ = [
    "Pipeline",
    "make_agent_tool",
    "make_evaluate_tool",
    "make_synth_tool",
    "make_train_tool",
]
