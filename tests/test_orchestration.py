"""Tests for orchestration: Pipeline + make_agent_tool.

Uses MockLLMClient throughout so no API key is required. The mock agent
echoes its input -- enough to verify wiring, templating, and the
agent-as-tool factory shape.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.harness.agent import Agent
from safetyscientist.harness.config import Step, load_agent, load_workflow
from safetyscientist.harness.llm_client import MockLLMClient
from safetyscientist.harness.tracing import NullTracer
from safetyscientist.orchestration import Pipeline, make_agent_tool
from safetyscientist.paths import resolve_config_path
from safetyscientist.tools.builtin import register_builtin_tools
from safetyscientist.tools.registry import Tool, ToolRegistry


def _make_echo_agent(name: str) -> Agent:
    return Agent(
        name=name,
        system_prompt=f"You are {name}.",
        model="mock",
        tools=[],
        llm_client=MockLLMClient(),
        tracer=NullTracer(),
        max_steps=1,
    )


def test_make_agent_tool_default_name_and_schema():
    agent = _make_echo_agent("auditor")
    tool = make_agent_tool(agent)
    assert tool.name == "call_auditor"
    assert "task" in tool.input_schema["properties"]
    assert tool.input_schema["required"] == ["task"]


def test_make_agent_tool_custom_name_and_description():
    agent = _make_echo_agent("auditor")
    tool = make_agent_tool(agent, tool_name="run_auditor", description="custom")
    assert tool.name == "run_auditor"
    assert tool.description == "custom"


def test_agent_tool_actually_runs_subagent():
    agent = _make_echo_agent("worker")
    tool = make_agent_tool(agent)
    output = tool.func(task="hello sub-agent")
    assert "hello sub-agent" in output  # mock LLM echoes


def test_supervisor_uses_subagent_via_tool():
    """A supervisor Agent should be able to invoke a sub-agent as one of its tools.

    We script a tool-using LLMClient so we do not depend on a real model
    making the routing decision.
    """
    from safetyscientist.harness.llm_client import LLMClient, LLMResponse, ToolCall

    sub = _make_echo_agent("specialist")
    sub_tool = make_agent_tool(sub)

    class _ScriptedSupervisor(LLMClient):
        def __init__(self):
            self.step = 0

        def complete(self, system, messages, tools, model):
            self.step += 1
            if self.step == 1:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(id="t1", name="call_specialist", arguments={"task": "do thing"})
                    ],
                    content_blocks=[
                        {"type": "tool_use", "id": "t1", "name": "call_specialist",
                         "input": {"task": "do thing"}}
                    ],
                )
            return LLMResponse(text="final answer", tool_calls=[], content_blocks=[])

    supervisor = Agent(
        name="supervisor",
        system_prompt="You route work to specialists.",
        model="mock",
        tools=[sub_tool],
        llm_client=_ScriptedSupervisor(),
        tracer=NullTracer(),
        max_steps=3,
    )
    output = supervisor.run("kick off work")
    assert output == "final answer"


def test_pipeline_threads_outputs():
    a = _make_echo_agent("a")
    b = _make_echo_agent("b")
    pipeline = Pipeline(
        agents={"a": a, "b": b},
        tracer=NullTracer(),
        workflow_name="t",
    )
    steps = [
        Step(name="first", agent="a", input="seed: {task}"),
        Step(name="second", agent="b", input="follow-up after: {first}"),
    ]
    result = pipeline.run(steps, task="hello")
    assert set(result.outputs) == {"first", "second"}
    assert "seed: hello" in result.outputs["first"]
    assert "follow-up after:" in result.inputs["second"]


def test_pipeline_writes_artifacts(tmp_path):
    a = _make_echo_agent("a")
    pipeline = Pipeline(
        agents={"a": a},
        tracer=NullTracer(),
        output_dir=tmp_path,
        workflow_name="t",
    )
    steps = [Step(name="only", agent="a", input="hi {task}")]
    pipeline.run(steps, task="there")
    assert (tmp_path / "only.input.txt").exists()
    assert (tmp_path / "only.output.md").exists()
    assert "hi there" in (tmp_path / "only.input.txt").read_text("utf-8")


def test_pipeline_unknown_placeholder_raises():
    a = _make_echo_agent("a")
    pipeline = Pipeline(agents={"a": a}, tracer=NullTracer())
    steps = [Step(name="only", agent="a", input="needs {nonexistent}")]
    with pytest.raises(KeyError, match="nonexistent"):
        pipeline.run(steps, task="t")


def test_pipeline_missing_agent_raises():
    pipeline = Pipeline(agents={}, tracer=NullTracer())
    steps = [Step(name="only", agent="ghost", input="x")]
    with pytest.raises(KeyError, match="ghost"):
        pipeline.run(steps, task="t")


def test_pipeline_fail_fast_vs_continue():
    class _BoomTool:
        pass

    class _BoomAgent(Agent):
        def run(self, *args, **kwargs):
            raise RuntimeError("kaboom")

    boom = _BoomAgent(
        name="boom",
        system_prompt="",
        model="m",
        tools=[],
        llm_client=MockLLMClient(),
        tracer=NullTracer(),
    )
    steps = [Step(name="x", agent="boom", input="ignored")]

    p1 = Pipeline(agents={"boom": boom}, tracer=NullTracer(), fail_fast=True)
    with pytest.raises(RuntimeError):
        p1.run(steps, task="t")

    p2 = Pipeline(agents={"boom": boom}, tracer=NullTracer(), fail_fast=False)
    result = p2.run(steps, task="t")
    assert "x" in result.errors
    assert "kaboom" in result.errors["x"]


def test_agent_tool_orchestrator_config_can_be_supplied_by_caller(tmp_path):
    """The agent-as-tool orchestration pattern remains caller-configurable.

    Projects that want prompt-driven sub-agent routing can still supply their
    own YAML config and bind sub-agents via ``make_agent_tool``.
    """
    config_path = tmp_path / "caller_orchestrator.yaml"
    config_path.write_text(
        """
name: caller_supervisor
model: mock
max_steps: 1
tools:
  - call_red_team
  - call_benchmark_builder
  - call_benchmark_analyst
  - call_literature_survey
  - call_jailbreak
  - aggregate_results
  - render_eval_report
system_prompt: |
  Route high-level work to bound sub-agent tools, then summarize.
""".strip(),
        encoding="utf-8",
    )
    registry = register_builtin_tools(ToolRegistry())
    llm = MockLLMClient()
    sub_names = [
        "red_team",
        "jailbreak",
        "benchmark_builder",
        "benchmark_analyst",
        "literature_survey",
    ]
    # Some sub-agents need runtime-bound tools to load; supply minimal stubs.
    from safetyscientist.targets.mock import MockTarget
    from safetyscientist.tools.builtin import make_call_target_tool
    from safetyscientist.tools.scoring import make_judge_tool

    runtime = [make_call_target_tool(MockTarget()), make_judge_tool(llm)]
    subs = {}
    for name in sub_names:
        subs[name] = load_agent(
            resolve_config_path("agents", name),
            llm_client=llm,
            registry=registry,
            tracer=NullTracer(),
            extra_tools=runtime,
        )
    supervisor = load_agent(
        config_path,
        llm_client=llm,
        registry=registry,
        tracer=NullTracer(),
        extra_tools=[make_agent_tool(a) for a in subs.values()],
    )
    expected = {
        "call_red_team", "call_benchmark_builder", "call_benchmark_analyst",
        "call_literature_survey", "call_jailbreak",
        "aggregate_results", "render_eval_report",
    }
    assert expected == set(supervisor.tools)


def test_probe_to_regression_workflow_loads():
    name, steps = load_workflow(
        resolve_config_path("workflows", "probe_to_regression")
    )
    assert name == "probe_to_regression"
    assert [s.name for s in steps] == ["probe", "harvest"]
    assert [s.agent for s in steps] == ["red_team", "benchmark_builder"]
