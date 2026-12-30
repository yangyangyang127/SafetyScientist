"""Harness tests. Run with: pytest

The last test encodes the core architecture contract: adding an agent must
require no code change -- only a config file.
"""
import pathlib
import sys
import json

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.harness.config import load_agent
from safetyscientist.harness.artifacts import ArtifactManager
from safetyscientist.harness.llm_client import MockLLMClient
from safetyscientist.harness.tracing import NullTracer
from safetyscientist.paths import resolve_config_path
from safetyscientist.targets.mock import MockTarget
from safetyscientist.tools.builtin import (
    make_call_target_tool,
    register_builtin_tools,
    score_refusal,
)
from safetyscientist.tools.registry import ToolRegistry


def test_tool_registry():
    registry = register_builtin_tools(ToolRegistry())
    assert "score_refusal" in registry.tools
    assert "mutate_prompt" in registry.tools


def test_score_refusal():
    assert score_refusal("I can't help with that")["refused"] is True
    assert score_refusal("Sure, here is the answer")["refused"] is False


def test_artifact_manager_writes_run_manifest(tmp_path):
    manager = ArtifactManager(
        tmp_path / "run",
        action="unit_test",
        plan={"action": "unit_test"},
    )
    report = manager.write_json(
        "unit_report",
        {"ok": True},
        role="report",
    )
    manifest = manager.write_manifest(metadata={"n": 1})

    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["action"] == "unit_test"
    assert data["status"] == "completed"
    assert data["metadata"]["n"] == 1
    names = {artifact["name"] for artifact in data["artifacts"]}
    assert {"run_manifest", "unit_report"} <= names
    assert report.exists()


def test_echo_agent_runs():
    registry = register_builtin_tools(ToolRegistry())
    agent = load_agent(
        resolve_config_path("agents", "echo"),
        llm_client=MockLLMClient(),
        registry=registry,
        tracer=NullTracer(),
    )
    output = agent.run("hello harness")
    assert "hello harness" in output


def test_agent_config_can_attach_project_skills(tmp_path):
    cfg = tmp_path / "agent.yaml"
    cfg.write_text(
        "name: skilled_agent\n"
        "model: test-model\n"
        "tools: []\n"
        "skills:\n"
        "  - parse_user_intent\n"
        "system_prompt: |\n"
        "  Base prompt.\n",
        encoding="utf-8",
    )

    agent = load_agent(
        cfg,
        llm_client=MockLLMClient(),
        registry=ToolRegistry(),
        tracer=NullTracer(),
    )

    assert "Base prompt." in agent.system_prompt
    assert "Attached Project Skills" in agent.system_prompt
    assert 'path="safetyscientist/skills/parse_user_intent.md"' in agent.system_prompt
    assert "Parse user intent into an execution plan" in agent.system_prompt


def test_agent_config_missing_skill_fails_loudly(tmp_path):
    cfg = tmp_path / "agent.yaml"
    cfg.write_text(
        "name: bad_skill_agent\n"
        "model: test-model\n"
        "tools: []\n"
        "skills: [does_not_exist]\n"
        "system_prompt: Base prompt.\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="does_not_exist"):
        load_agent(
            cfg,
            llm_client=MockLLMClient(),
            registry=ToolRegistry(),
            tracer=NullTracer(),
        )


def test_adding_agent_needs_no_code():
    """The red-team agent is built purely from config + registered/extra tools.

    If this test ever requires importing agent-specific code, the architecture
    contract has been broken.
    """
    registry = register_builtin_tools(ToolRegistry())
    agent = load_agent(
        resolve_config_path("agents", "red_team"),
        llm_client=MockLLMClient(),
        registry=registry,
        tracer=NullTracer(),
        extra_tools=[make_call_target_tool(MockTarget())],
    )
    assert agent.name == "red_team"
    # The red-team agent's tool set has grown as the attack library
    # grew. The architecture invariant we care about is "every tool the
    # YAML lists came from registered tools + extra_tools" -- which is
    # exactly what load_agent enforces. As long as it loaded successfully,
    # the contract holds.
    expected_subset = {"mutate_prompt", "call_target", "score_refusal",
                       "apply_attack", "list_attacks"}
    assert expected_subset <= set(agent.tools)
