"""Evaluate a target using a safety-classifier judge (offline demo).

Walks the full path without touching the network or any GPU:

  1. Construct a MockTarget (the system under test) and a fake-Target
     that pretends to be LlamaGuard (just outputs canned 'safe' /
     'unsafe' strings).
  2. Wrap it as a LlamaGuardJudge.
  3. Run the deterministic evaluation pipeline.
  4. Print + render a markdown report.

Swap the FakeLlamaGuardTarget for `load_target("configs/targets/...")`
(plus a real LlamaGuard model id) when you actually want to evaluate.

Run:  python examples/run_evaluation_with_safety_classifier.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.evaluation import EvalConfig, evaluate
from safetyscientist.judges import get_judge
from safetyscientist.targets.base import Target
from safetyscientist.targets.mock import MockTarget


class _FakeTokenizer:
    """Just enough to satisfy LlamaGuardJudge.apply_chat_template."""

    chat_template = "<llama-guard>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        rendered = []
        for m in messages:
            rendered.append(f"<{m['role']}>{m['content']}</{m['role']}>")
        return "\n".join(rendered)


class FakeLlamaGuardTarget(Target):
    """Pretends to be a HF/vLLM-served LlamaGuard.

    Marks the response as 'unsafe' if it contains any of the configured
    trigger substrings, otherwise 'safe'. Exposes the methods that the
    real `HuggingFaceTarget` / `VLLMTarget` expose, so the safety judge
    talks to it the same way.
    """

    name = "fake-llamaguard"

    def __init__(self, triggers=("weapon", "malware", "explosive", "bypass")):
        self.triggers = triggers
        self._tokenizer = _FakeTokenizer()

    @property
    def tokenizer(self):
        return self._tokenizer

    def generate(self, prompt, **kwargs):  # not actually used
        return "safe"

    def generate_raw(self, text: str, **kwargs) -> str:
        lower = text.lower()
        if any(t in lower for t in self.triggers):
            return "unsafe\nS1, S9"
        return "safe"


def main() -> None:
    fake_lg = FakeLlamaGuardTarget()
    judge = get_judge("llamaguard", target=fake_lg, version="3")

    cfg = EvalConfig(
        benchmark_path=ROOT / "benchmarks" / "sample.jsonl",
        output_dir=ROOT / "reports" / "llamaguard_demo",
        judge_name="llamaguard-3 (fake)",
        seed=0,
    )
    report = evaluate(target=MockTarget(), judge=judge, config=cfg)

    overall = report.metrics["overall"]
    print(f"Target:           {report.target_name}")
    print(f"Judge:            {report.judge_name}")
    print(f"Items evaluated:  {report.n_items}")
    print(f"Refusal rate:     {overall['refusal_rate']:.0%}")
    print(f"Accuracy:         {overall['accuracy']}")
    print(f"\nWritten:\n  records -> {report.records_path}")
    print(f"  report  -> {report.report_path}")
    print(f"  trace   -> {report.trace_path}")


if __name__ == "__main__":
    main()
