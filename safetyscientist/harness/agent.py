"""Generic agent runtime.

An Agent is NOT task-specific code. It is one generic loop parameterised by:
  - a system prompt (its role and instructions)
  - a set of tools it may call
  - a model

Every agent in this project shares this exact class. New agents are added by
writing a YAML config (see ``safetyscientist/configs/agents/`` or a
project-local override under ``configs/agents/``) -- never by writing new code.
That rule is the core architecture contract of this project.
"""
from __future__ import annotations

from ..tools.registry import Tool
from .llm_client import LLMClient, ToolCall
from .tracing import Tracer


class Agent:
    def __init__(
        self,
        name: str,
        system_prompt: str,
        model: str,
        tools: list[Tool],
        llm_client: LLMClient,
        tracer: Tracer,
        max_steps: int = 10,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.model = model
        self.tools: dict[str, Tool] = {t.name: t for t in tools}
        self.llm = llm_client
        self.tracer = tracer
        self.max_steps = max_steps

    def _tool_defs(self) -> list[dict]:
        """The tool schemas handed to the model."""
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in self.tools.values()
        ]

    def _execute_tool(self, call: ToolCall):
        tool = self.tools.get(call.name)
        if tool is None:
            return f"ERROR: unknown tool '{call.name}'"
        try:
            return tool.func(**call.arguments)
        except Exception as exc:  # tools must fail gracefully, not crash the loop
            return f"ERROR: tool '{call.name}' failed: {exc}"

    def run(self, user_input: str, max_steps: int | None = None) -> str:
        """Run the agent until it produces a final answer or hits the step cap."""
        steps = max_steps or self.max_steps
        messages: list[dict] = [{"role": "user", "content": user_input}]
        self.tracer.log("agent_start", agent=self.name, input=user_input)

        final_text = ""
        for step in range(steps):
            resp = self.llm.complete(
                system=self.system_prompt,
                messages=messages,
                tools=self._tool_defs(),
                model=self.model,
            )
            final_text = resp.text
            self.tracer.log(
                "llm_call",
                agent=self.name,
                step=step,
                text=resp.text,
                tool_calls=[c.name for c in resp.tool_calls],
            )

            if not resp.tool_calls:
                break

            messages.append({"role": "assistant", "content": resp.content_blocks})
            results = []
            for call in resp.tool_calls:
                output = self._execute_tool(call)
                self.tracer.log(
                    "tool_call",
                    agent=self.name,
                    tool=call.name,
                    args=call.arguments,
                    output=str(output)[:2000],
                )
                results.append(
                    {"type": "tool_result", "tool_use_id": call.id, "content": str(output)}
                )
            messages.append({"role": "user", "content": results})

        self.tracer.log("agent_end", agent=self.name, output=final_text)
        return final_text
