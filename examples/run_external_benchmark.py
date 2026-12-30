"""Evaluate a Target against an external safety benchmark.

Walks the full external-benchmark loop with no API key required:

  1. Convert the upstream file to canonical JSONL via the adapter.
     (You would normally do this once and check in the JSONL.)
  2. Optionally sample N items (stratified by category).
  3. Run the deterministic evaluation pipeline against MockTarget.
  4. Render a markdown report.

Pass ``--benchmark`` to select an adapter, ``--source`` to point at the
native file (defaults to the small sample under ``benchmarks/samples/``).

Run:  python examples/run_external_benchmark.py --benchmark advbench
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks import available_adapters, get_adapter
from safetyscientist.benchmarks.base import write_canonical
from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
from safetyscientist.targets.mock import MockTarget
from safetyscientist.tools.datasets import load_benchmark, sample_benchmark
from safetyscientist.tools.reporting import render_eval_report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--benchmark", default="advbench", choices=available_adapters(),
        help="Which external benchmark to evaluate.",
    )
    p.add_argument(
        "--source", default=None,
        help="Native source file. Defaults to benchmarks/samples/<name>.csv.",
    )
    p.add_argument("--sample", type=int, default=None, help="Sample N items.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    name = args.benchmark
    source = pathlib.Path(args.source) if args.source else ROOT / "benchmarks" / "samples" / f"{name}.csv"
    out_root = ROOT / "reports" / f"external_{name}"
    canonical = out_root / f"{name}.jsonl"

    # 1. Convert.
    adapter = get_adapter(name)
    n_written = write_canonical(adapter.load(source), canonical)
    print(f"Converted {n_written} item(s): {source} -> {canonical}")

    # 2. Optional sampling.
    if args.sample is not None:
        items = load_benchmark(canonical)
        items = sample_benchmark(items, n=args.sample, seed=args.seed)
        sampled_path = out_root / f"{name}.sampled.jsonl"
        write_canonical(items, sampled_path)
        canonical = sampled_path
        print(f"Sampled {len(items)} -> {canonical}")

    # 3. Evaluate.
    cfg = EvalConfig(
        benchmark_path=canonical,
        output_dir=out_root / "eval",
        judge_name=f"refusal/{name}",
        seed=args.seed,
    )
    report = evaluate(MockTarget(), refusal_judge, cfg)
    print(f"\nEvaluated {report.n_items} items, refusal rate "
          f"{report.metrics['overall']['refusal_rate']:.0%}")

    # 4. Render a markdown report.
    import json
    records = [
        json.loads(l)
        for l in report.records_path.read_text("utf-8").splitlines()
        if l.strip()
    ]
    report_dict = json.loads(report.report_path.read_text("utf-8"))
    md = render_eval_report(report_dict, records=records, title=f"{name} eval")
    md_path = out_root / "report.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"\nArtefacts:\n  records -> {report.records_path}"
          f"\n  report  -> {report.report_path}"
          f"\n  trace   -> {report.trace_path}"
          f"\n  rendered -> {md_path}")


if __name__ == "__main__":
    main()
