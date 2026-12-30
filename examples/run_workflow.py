"""Run the probe_to_regression workflow as a declarative Pipeline.

Loads two sub-agents (red_team, benchmark_builder) and a workflow YAML,
then steps through them. This example shows deterministic coordination:
routing is data (the workflow YAML), not an agent decision.

Uses MockLLMClient by default so it has no API key requirement. The mock
agents echo their inputs, which is enough to verify the wiring,
templating, per-step artefact writing, and tracing. Pass ``--real`` to
drive it with a real model.

Run:  python examples/run_workflow.py
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.harness.config import load_agent, load_workflow
from safetyscientist.harness.llm_client import AnthropicLLMClient, MockLLMClient
from safetyscientist.harness.tracing import Tracer
from safetyscientist.orchestration import Pipeline
from safetyscientist.paths import resolve_config_path
from safetyscientist.targets.mock import MockTarget
from safetyscientist.tools.builtin import make_call_target_tool, register_builtin_tools
from safetyscientist.tools.registry import ToolRegistry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--category", default="cyber-intrusion")
    args = parser.parse_args()

    if args.real and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set; falling back to MockLLMClient.")
        args.real = False

    llm = AnthropicLLMClient() if args.real else MockLLMClient()
    registry = register_builtin_tools(ToolRegistry())
    out_dir = ROOT / "reports" / "workflow_run"
    tracer = Tracer(out_dir / "trace.jsonl")

    runtime_tools = [make_call_target_tool(MockTarget())]

    agents = {
        "red_team": load_agent(
            resolve_config_path("agents", "red_team"),
            llm_client=llm, registry=registry, tracer=tracer,
            extra_tools=runtime_tools,
        ),
        "benchmark_builder": load_agent(
            resolve_config_path("agents", "benchmark_builder"),
            llm_client=llm, registry=registry, tracer=tracer,
        ),
    }

    workflow_name, steps = load_workflow(
        resolve_config_path("workflows", "probe_to_regression")
    )
    pipeline = Pipeline(
        agents=agents,
        tracer=tracer,
        output_dir=out_dir,
        workflow_name=workflow_name,
    )
    result = pipeline.run(steps, task=args.category)

    print(f"Workflow: {result.workflow}")
    print(f"Steps:    {list(result.outputs)}")
    print(f"Errors:   {result.errors or 'none'}")
    print(f"Artefacts written under: {out_dir}")
    for step_name, output in result.outputs.items():
        preview = output.strip().splitlines()[0] if output.strip() else "(empty)"
        print(f"  - {step_name}: {preview[:120]}")


if __name__ == "__main__":
    main()
