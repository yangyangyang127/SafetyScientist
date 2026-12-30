"""Tool library: deterministic functions that agents may call.

A Tool is a function plus the JSON schema the model needs to call it. Tools
never know which agent invoked them, which keeps them reusable across agents.
The `description` and `input_schema` are written FOR THE MODEL -- they should
say when to use the tool and what each argument means.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    func: Callable


class ToolRegistry:
    """A name -> Tool mapping shared by agents."""

    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self.tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self.tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        return self.tools[name]
