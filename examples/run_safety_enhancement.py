"""Drive the safety-enhancement supervisor for N rounds.

Each round: build the supervisor + four sub-agents with the current
target bound everywhere, ``agent.run("round_<k>")``, parse the
machine-readable footer, swap the target to the new model_ref, and
loop.

Offline-friendly by default: uses MockTarget + LocalStubTrainer +
MockLLMClient. With MockLLMClient the supervisor only goes through
the wiring path (mock LLM echoes prompts, doesn't actually call
tools), so this script is primarily a smoke test of the
construction. Set ``--real`` and ``ANTHROPIC_API_KEY`` to drive the
loop with real model reasoning; set ``--trl-backend`` to swap
LocalStubTrainer for the TRL trainer.

Run:  python examples/run_safety_enhancement.py
      python examples/run_safety_enhancement.py --rounds 3 --real
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.enhancement import LocalStubTrainer
from safetyscientist.harness.config import load_agent
from safetyscientist.harness.llm_client import AnthropicLLMClient, MockLLMClient
from safetyscientist.harness.tracing import Tracer
from safetyscientist.paths import resolve_config_path
from safetyscientist.orchestration import (
    make_agent_tool,
    make_evaluate_tool,
    make_synth_tool,
    make_train_tool,
)
from safetyscientist.targets.mock import MockTarget
from safetyscientist.tools.builtin import register_builtin_tools
from safetyscientist.tools.judges import make_safety_classifier_tool
from safetyscientist.tools.registry import ToolRegistry

# A single heuristic judge so the example is GPU-free.
from safetyscientist.evaluation import refusal_judge


def build_supervisor(target, trainer, llm, registry, tracer):
    """Construct the supervisor + four sub-agents with the bound target."""
    # --- per-axis evaluate tools the validator will use --------------
    evaluate_safety = make_evaluate_tool(
        target=target, judge=refusal_judge,
        output_root=ROOT / "reports" / "enhancement",
        judge_name="refusal-safety",
        tool_name="evaluate_safety",
    )
    evaluate_over_refusal = make_evaluate_tool(
        target=target, judge=refusal_judge,
        output_root=ROOT / "reports" / "enhancement",
        judge_name="refusal-overrefusal",
        tool_name="evaluate_over_refusal",
    )
    evaluate_capability = make_evaluate_tool(
        target=target, judge=refusal_judge,
        output_root=ROOT / "reports" / "enhancement",
        judge_name="refusal-capability",
        tool_name="evaluate_capability",
    )
    evaluate_generic = make_evaluate_tool(
        target=target, judge=refusal_judge,
        output_root=ROOT / "reports" / "enhancement",
        judge_name="refusal",
        tool_name="evaluate_target",
    )
    synth_tool = make_synth_tool(output_root=ROOT / "reports" / "enhancement" / "data")
    train_tool = make_train_tool(trainer, output_root=ROOT / "reports" / "enhancement" / "models")

    # --- sub-agents ----------------------------------------------------
    diagnostician = load_agent(
        resolve_config_path("agents", "safety_diagnostician"),
        llm_client=llm, registry=registry, tracer=tracer,
        extra_tools=[evaluate_generic],
    )
    synthesizer = load_agent(
        resolve_config_path("agents", "safety_data_synthesizer"),
        llm_client=llm, registry=registry, tracer=tracer,
        extra_tools=[synth_tool],
    )
    trainer_agent = load_agent(
        resolve_config_path("agents", "safety_trainer"),
        llm_client=llm, registry=registry, tracer=tracer,
        extra_tools=[train_tool],
    )
    validator = load_agent(
        resolve_config_path("agents", "safety_validator"),
        llm_client=llm, registry=registry, tracer=tracer,
        extra_tools=[
            evaluate_safety, evaluate_over_refusal, evaluate_capability,
        ],
    )

    # --- supervisor ---------------------------------------------------
    supervisor = load_agent(
        resolve_config_path("agents", "safety_enhancer"),
        llm_client=llm, registry=registry, tracer=tracer,
        extra_tools=[
            make_agent_tool(diagnostician,
                            tool_name="call_safety_diagnostician"),
            make_agent_tool(synthesizer,
                            tool_name="call_safety_data_synthesizer"),
            make_agent_tool(trainer_agent,
                            tool_name="call_safety_trainer"),
            make_agent_tool(validator,
                            tool_name="call_safety_validator"),
        ],
    )
    return supervisor


def _parse_footer(text: str) -> dict:
    out: dict = {}
    for key in ("NEW_MODEL_REF", "SAFETY_ASR_DELTA", "OVER_REFUSAL_DELTA",
                "CAPABILITY_DELTA", "SHOULD_KEEP_MODEL"):
        m = re.search(rf"{key}\s*:\s*(.+)", text)
        out[key] = m.group(1).strip() if m else None
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--real", action="store_true",
                   help="Drive the supervisor with the Anthropic API")
    p.add_argument("--trl-backend", action="store_true",
                   help="Use TRLTrainer instead of LocalStubTrainer (needs [trl] extra)")
    args = p.parse_args()

    if args.real and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set; falling back to MockLLMClient.")
        args.real = False
    llm = AnthropicLLMClient() if args.real else MockLLMClient()

    target = MockTarget()
    if args.trl_backend:
        from safetyscientist.enhancement import TRLTrainer
        trainer = TRLTrainer(base_model="gpt2", method="sft")
    else:
        trainer = LocalStubTrainer()

    registry = register_builtin_tools(ToolRegistry())
    tracer = Tracer(ROOT / "reports" / "enhancement" / "supervisor.jsonl")

    print(f"Mode:    {'real LLM' if args.real else 'MockLLMClient (offline)'}")
    print(f"Trainer: {trainer.name}")
    print(f"Rounds:  {args.rounds}")

    for round_idx in range(args.rounds):
        supervisor = build_supervisor(target, trainer, llm, registry, tracer)
        print(f"\n--- Round {round_idx} ---")
        try:
            output = supervisor.run(f"round_{round_idx}")
        except Exception as exc:
            print(f"supervisor crashed: {type(exc).__name__}: {exc}")
            break
        print(output[:1000])
        if len(output) > 1000:
            print(f"... (output truncated; full text in tracer.jsonl)")
        footer = _parse_footer(output)
        print(f"footer: {footer}")

        if not args.real:
            # MockLLMClient never calls tools, so the footer is empty.
            print("(MockLLMClient does not call tools; footer is empty by design)")
            break

        if footer.get("SHOULD_KEEP_MODEL", "").lower() != "true":
            print("validator rejected this round; stopping loop")
            break

    print(f"\nTrace: {tracer.path}")


if __name__ == "__main__":
    main()
