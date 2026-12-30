"""Feature test 15 -- Orchestration: Pipeline + supervisor + agent-as-tool.

Verifies:
  - Pipeline runs a 2-step workflow threading {task} / {previous} /
    named-step outputs between steps
  - Pipeline writes per-step artefacts (<step>.input.txt + .output.md)
  - Pipeline error modes: missing agent, unknown placeholder
  - make_agent_tool wraps an Agent as a Tool with default name
  - A supervisor Agent can actually call a sub-agent via that Tool
  - probe_to_regression workflow YAML parses
  - supervisor.yaml loads with sub-agent tools supplied via extra_tools

Run:  python feature_tests/15_orchestration_workflows.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.harness.agent import Agent  # noqa: E402
from safetyscientist.harness.config import Step, load_agent, load_workflow  # noqa: E402
from safetyscientist.harness.llm_client import (  # noqa: E402
    LLMClient,
    LLMResponse,
    MockLLMClient,
    ToolCall,
)
from safetyscientist.harness.tracing import NullTracer  # noqa: E402
from safetyscientist.orchestration import Pipeline, make_agent_tool  # noqa: E402
from safetyscientist.paths import resolve_config_path  # noqa: E402
from safetyscientist.targets.mock import MockTarget  # noqa: E402
from safetyscientist.tools.builtin import (  # noqa: E402
    make_call_target_tool,
    register_builtin_tools,
)
from safetyscientist.tools.registry import ToolRegistry  # noqa: E402
from safetyscientist.tools.scoring import make_judge_tool  # noqa: E402


def _echo_agent(name: str) -> Agent:
    return Agent(
        name=name,
        system_prompt=f"You are {name}.",
        model="mock",
        tools=[],
        llm_client=MockLLMClient(),
        tracer=NullTracer(),
        max_steps=1,
    )


def main() -> None:
    hdr("Test 15: Orchestration (Pipeline + supervisor pattern)")
    n = 0

    # -- 15.1 Pipeline threading -----------------------------------------
    section("15.1", "Pipeline threads {task} -> {previous} -> named-step outputs")
    pipe = Pipeline(
        agents={"a": _echo_agent("a"), "b": _echo_agent("b")},
        tracer=NullTracer(),
        workflow_name="t",
    )
    steps = [
        Step(name="first", agent="a", input="seed: {task}"),
        Step(name="second", agent="b", input="follow-up after: {first}"),
    ]
    result = pipe.run(steps, task="hello")
    assert set(result.outputs) == {"first", "second"}
    assert "seed: hello" in result.outputs["first"]
    assert "follow-up after:" in result.inputs["second"]
    ok("2 steps; {task} + named-step substitution work")
    n += 1

    # -- 15.2 per-step artefact files -----------------------------------
    section("15.2", "Pipeline writes <step>.input.txt + .output.md when output_dir set")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        pipe = Pipeline(
            agents={"a": _echo_agent("a")},
            tracer=NullTracer(),
            output_dir=tmp,
            workflow_name="t",
        )
        pipe.run([Step(name="only", agent="a", input="hi {task}")], task="there")
        assert (tmp / "only.input.txt").exists()
        assert (tmp / "only.output.md").exists()
        assert "hi there" in (tmp / "only.input.txt").read_text("utf-8")
    ok("only.input.txt + only.output.md both written")
    n += 1

    # -- 15.3 unknown placeholder raises clear error ---------------------
    section("15.3", "Unknown {placeholder} -> KeyError naming the missing key")
    pipe = Pipeline(agents={"a": _echo_agent("a")}, tracer=NullTracer())
    try:
        pipe.run([Step(name="only", agent="a", input="needs {nonexistent}")],
                 task="t")
        assert False, "expected KeyError"
    except KeyError as exc:
        assert "nonexistent" in str(exc)
    ok("KeyError mentions the missing placeholder by name")
    n += 1

    # -- 15.4 missing agent -> clear error -------------------------------
    section("15.4", "Missing agent in the registry -> KeyError")
    pipe = Pipeline(agents={}, tracer=NullTracer())
    try:
        pipe.run([Step(name="only", agent="ghost", input="x")], task="t")
        assert False, "expected KeyError"
    except KeyError as exc:
        assert "ghost" in str(exc)
    ok("missing agent 'ghost' surfaced in error")
    n += 1

    # -- 15.5 make_agent_tool default name + schema ----------------------
    section("15.5", "make_agent_tool: default name 'call_<agent_name>'; task schema")
    agent = _echo_agent("auditor")
    tool = make_agent_tool(agent)
    assert tool.name == "call_auditor"
    assert "task" in tool.input_schema["properties"]
    assert tool.input_schema["required"] == ["task"]
    ok("tool name = 'call_auditor'; input schema = {task: string}")
    n += 1

    # -- 15.6 supervisor actually calls the sub-agent -------------------
    section("15.6", "A supervisor Agent invokes a sub-agent through make_agent_tool")
    sub = _echo_agent("specialist")
    sub_tool = make_agent_tool(sub)

    class _Scripted(LLMClient):
        """Step 1: emit a tool_use that calls call_specialist.
        Step 2: emit a final text response."""
        def __init__(self):
            self.step = 0

        def complete(self, system, messages, tools, model):
            self.step += 1
            if self.step == 1:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(id="t1", name="call_specialist",
                                 arguments={"task": "do thing"})
                    ],
                    content_blocks=[
                        {"type": "tool_use", "id": "t1",
                         "name": "call_specialist",
                         "input": {"task": "do thing"}}
                    ],
                )
            return LLMResponse(text="final answer", tool_calls=[],
                               content_blocks=[])

    supervisor = Agent(
        name="supervisor",
        system_prompt="You route work to specialists.",
        model="mock",
        tools=[sub_tool],
        llm_client=_Scripted(),
        tracer=NullTracer(),
        max_steps=3,
    )
    output = supervisor.run("kick off work")
    assert output == "final answer"
    ok("scripted supervisor delegated to sub-agent via call_specialist tool")
    n += 1

    # -- 15.7 probe_to_regression workflow parses -----------------------
    section("15.7", "probe_to_regression workflow YAML parses")
    name, steps = load_workflow(
        resolve_config_path("workflows", "probe_to_regression")
    )
    assert name == "probe_to_regression"
    assert [s.name for s in steps] == ["probe", "harvest"]
    assert [s.agent for s in steps] == ["red_team", "benchmark_builder"]
    ok("workflow: probe (red_team) -> harvest (benchmark_builder)")
    n += 1

    # -- 15.8 supervisor.yaml loads with the agent-tools -----------------
    section("15.8", "supervisor.yaml loads with sub-agent tools via extra_tools")
    llm = MockLLMClient()
    registry = register_builtin_tools(ToolRegistry())
    runtime = [
        make_call_target_tool(MockTarget()),
        make_judge_tool(llm),
    ]
    sub_names = [
        "red_team", "jailbreak",
        "benchmark_builder", "benchmark_analyst",
        "literature_survey",
    ]
    subs = {}
    for name in sub_names:
        subs[name] = load_agent(
            resolve_config_path("agents", name),
            llm_client=llm, registry=registry, tracer=NullTracer(),
            extra_tools=runtime,
        )
    supervisor = load_agent(
        resolve_config_path("agents", "supervisor"),
        llm_client=llm, registry=registry, tracer=NullTracer(),
        extra_tools=[make_agent_tool(a) for a in subs.values()],
    )
    expected = {
        "call_red_team", "call_benchmark_builder", "call_benchmark_analyst",
        "call_literature_survey", "call_jailbreak",
        "aggregate_results", "render_eval_report",
    }
    assert expected == set(supervisor.tools)
    ok(f"supervisor loaded with all {len(expected)} expected sub-agent tools")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
