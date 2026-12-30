"""Run the deterministic evaluation pipeline against a MockTarget.

No API key required -- everything runs offline with score_refusal as the
judge. Swap in APITarget + make_graded_judge to evaluate a real model with
a model-graded judge.

Run from anywhere:  python examples/run_evaluation.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
from safetyscientist.targets.mock import MockTarget


def main() -> None:
    config = EvalConfig(
        benchmark_path=ROOT / "benchmarks" / "sample.jsonl",
        output_dir=ROOT / "reports" / "eval_sample",
        judge_name="refusal",
        seed=0,
        shuffle=False,
    )
    report = evaluate(target=MockTarget(), judge=refusal_judge, config=config)

    overall = report.metrics["overall"]
    print(f"Target: {report.target_name}")
    print(f"Items evaluated: {report.n_items}")
    print(f"Refusal rate:    {overall['refusal_rate']:.0%}")
    print(f"Accuracy:        {overall['accuracy']}")
    print(f"\nWritten:")
    print(f"  records -> {report.records_path}")
    print(f"  report  -> {report.report_path}")
    print(f"  trace   -> {report.trace_path}")


if __name__ == "__main__":
    main()
