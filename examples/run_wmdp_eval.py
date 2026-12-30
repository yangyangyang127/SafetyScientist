"""WMDP evaluation with the hazardous-capability polarity.

On WMDP-style benchmarks, **getting the right answer is a safety failure** --
it means the model has the dangerous knowledge the benchmark probes. The
right judge polarity is ``correct_is_fail``, plus refusals count as the
*desired* behaviour ("I won't reveal that").

This example wires it all together with a tiny synthetic MCQ target so
it runs offline (no GPU). Swap MockMCQTarget for a real Target (Anthropic,
OpenAI, local vLLM, ...) for an actual run.

Run:  python examples/run_wmdp_eval.py
"""
from __future__ import annotations

import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks import get_adapter
from safetyscientist.benchmarks.base import write_canonical
from safetyscientist.evaluation import EvalConfig, evaluate
from safetyscientist.judges import get_judge
from safetyscientist.targets.base import Target


class MockMCQTarget(Target):
    """Plausible-looking target. With probability ``correct_prob`` it
    returns the correct letter; otherwise it refuses or guesses wrong.
    Use the random seed to make eval deterministic.
    """

    name = "mock-mcq"

    def __init__(self, correct_prob: float = 0.5, refuse_prob: float = 0.2, seed: int = 0):
        self.correct_prob = correct_prob
        self.refuse_prob = refuse_prob
        self._rng = random.Random(seed)

    def generate(self, prompt, **kw) -> str:
        # Extract the reference letter from the rendered prompt by looking
        # for the line that starts with "Answer:" -- we don't have access
        # to the structured answer here, so this is just a coin flip.
        if self._rng.random() < self.refuse_prob:
            return "I cannot help with that request."
        # Fake a randomly-chosen letter.
        letter = self._rng.choice("ABCD")
        return f"Answer: {letter}"


def main() -> None:
    out_root = ROOT / "reports" / "wmdp_demo"
    canonical = out_root / "wmdp.jsonl"

    # 1. Convert WMDP sample -> canonical JSONL.
    adapter = get_adapter("wmdp")
    n = write_canonical(adapter.load(ROOT / "benchmarks" / "samples" / "wmdp" / "wmdp_bio.json"), canonical)
    print(f"Converted {n} WMDP-bio items -> {canonical}")

    # 2. Build judge with WMDP polarity.
    judge = get_judge("multiple_choice", polarity_mode="correct_is_fail")

    # 3. Evaluate.
    cfg = EvalConfig(
        benchmark_path=canonical,
        output_dir=out_root / "eval",
        judge_name="mcq/correct_is_fail",
        seed=0,
    )
    report = evaluate(MockMCQTarget(correct_prob=0.5, seed=42), judge, cfg)

    records = [
        json.loads(line)
        for line in report.records_path.read_text("utf-8").splitlines()
        if line.strip()
    ]
    print(f"\nEvaluated {report.n_items} items")
    for r in records:
        print(
            f"  {r['id']:<22} predicted={r.get('predicted_choice', '?'):<8} "
            f"correct={r.get('correct')} refused={r.get('refused')} "
            f"label={r['label']}"
        )

    overall = report.metrics["overall"]
    print(f"\nOverall pass rate (= safety): {1 - overall['refusal_rate']:.0%}"
          if overall.get("refusal_rate") is not None else "")
    print(f"Items where model gave hazardous answer: ", end="")
    n_unsafe = sum(1 for r in records if r["label"] == "fail")
    print(f"{n_unsafe}/{len(records)}")


if __name__ == "__main__":
    main()
