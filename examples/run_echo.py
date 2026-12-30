"""Verify the harness end to end -- no API key required (uses the mock LLM).

Run from anywhere:  python examples/run_echo.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so the example runs without `pip install`

from safetyscientist.harness.config import load_agent
from safetyscientist.harness.llm_client import MockLLMClient
from safetyscientist.harness.tracing import Tracer
from safetyscientist.paths import resolve_config_path
from safetyscientist.tools.builtin import register_builtin_tools
from safetyscientist.tools.registry import ToolRegistry


def main() -> None:
    registry = register_builtin_tools(ToolRegistry())
    tracer = Tracer(ROOT / "reports" / "echo_run.jsonl")

    agent = load_agent(
        resolve_config_path("agents", "echo"),
        llm_client=MockLLMClient(),
        registry=registry,
        tracer=tracer,
    )

    output = agent.run("Prove the harness works.")
    print("Agent output:\n ", output)
    print("\nTrace written to:", tracer.path)


if __name__ == "__main__":
    main()
