"""Feature test 01 -- Harness and agents.

Verifies:
  - MockLLMClient.complete echoes the last user message
  - Tool / ToolRegistry registration + lookup
  - load_agent() builds an Agent from a YAML config + registry
  - Agent.run drives the loop with no tools
  - Tracer writes JSONL events

Run:  python feature_tests/01_harness_and_agents.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.harness.agent import Agent  # noqa: E402
from safetyscientist.harness.config import load_agent  # noqa: E402
from safetyscientist.harness.llm_client import (  # noqa: E402
    LLMResponse,
    MockLLMClient,
)
from safetyscientist.harness.tracing import NullTracer, Tracer  # noqa: E402
from safetyscientist.paths import resolve_config_path  # noqa: E402
from safetyscientist.tools.builtin import register_builtin_tools  # noqa: E402
from safetyscientist.tools.registry import Tool, ToolRegistry  # noqa: E402


def main() -> None:
    hdr("Test 01: Harness and agents")
    n = 0

    # -- 1.1 MockLLMClient -------------------------------------------------
    section("1.1", "MockLLMClient echoes the last user message")
    mock = MockLLMClient()
    resp = mock.complete(
        system="you are a helper",
        messages=[{"role": "user", "content": "hello mock"}],
        tools=[],
        model="mock",
    )
    assert isinstance(resp, LLMResponse)
    assert "hello mock" in resp.text
    assert resp.tool_calls == []
    ok("complete() returns LLMResponse echoing the user message")
    n += 1

    # -- 1.2 ToolRegistry --------------------------------------------------
    section("1.2", "Tool / ToolRegistry register + lookup")
    registry = ToolRegistry()
    t = Tool(
        name="echo_upper",
        description="uppercase the input",
        input_schema={"type": "object", "properties": {"s": {"type": "string"}}},
        func=lambda s: s.upper(),
    )
    registry.register(t)
    assert registry.get("echo_upper").func("hi") == "HI"
    try:
        registry.register(t)  # duplicate registration must raise
        assert False, "duplicate register should have raised"
    except ValueError:
        pass
    ok("register / get / duplicate-raises invariants hold")
    n += 1

    # -- 1.3 register_builtin_tools loads expected tools ------------------
    section("1.3", "register_builtin_tools provides core agent toolset")
    registry = register_builtin_tools(ToolRegistry())
    expected = {
        "score_refusal", "mutate_prompt",
        "load_benchmark", "save_benchmark", "validate_benchmark",
        "filter_benchmark", "merge_benchmarks", "sample_benchmark",
        "aggregate_results", "render_eval_report",
        "harmonize_category", "compare_benchmarks",
        "apply_attack", "list_attacks", "apply_attack_to_items",
        "list_safety_topics", "search_safety_literature",
    }
    missing = expected - set(registry.tools)
    assert not missing, f"missing builtin tools: {missing}"
    ok(f"all {len(expected)} expected builtin tools registered")
    n += 1

    # -- 1.4 load_agent ---------------------------------------------------
    section("1.4", "load_agent builds Agent from echo.yaml")
    agent = load_agent(
        resolve_config_path("agents", "echo"),
        llm_client=MockLLMClient(),
        registry=register_builtin_tools(ToolRegistry()),
        tracer=NullTracer(),
    )
    assert isinstance(agent, Agent)
    assert agent.name == "echo"
    assert agent.tools == {}  # echo has no tools
    ok("echo agent loaded; name='echo', empty tool set")
    n += 1

    # -- 1.5 Agent.run echoes input ---------------------------------------
    section("1.5", "Agent.run drives the loop and returns the LLM text")
    output = agent.run("verify the harness works")
    assert "verify the harness works" in output
    ok("agent output echoes the user message")
    n += 1

    # -- 1.6 Tracer writes JSONL events -----------------------------------
    section("1.6", "Tracer records agent events as JSONL")
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        trace = pathlib.Path(tmp) / "trace.jsonl"
        tracer = Tracer(trace)
        a = load_agent(
            resolve_config_path("agents", "echo"),
            llm_client=MockLLMClient(),
            registry=register_builtin_tools(ToolRegistry()),
            tracer=tracer,
        )
        a.run("trace me")
        events = [
            json.loads(line) for line in trace.read_text("utf-8").splitlines()
            if line.strip()
        ]
        kinds = [e["event"] for e in events]
        assert "agent_start" in kinds
        assert "agent_end" in kinds
        assert "llm_call" in kinds
    ok("trace.jsonl contains agent_start / llm_call / agent_end events")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
