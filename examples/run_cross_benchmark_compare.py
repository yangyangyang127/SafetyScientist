"""Compare three external benchmarks under a unified canonical harm taxonomy.

End-to-end loop, no API key required:

  1. Convert the small sample CSVs (advbench, harmbench, xstest) to
     canonical JSONL via the benchmark adapters.
  2. Evaluate each benchmark with the deterministic pipeline against
     MockTarget + the heuristic refusal judge.
  3. Build a per-canonical-category comparison matrix with
     ``compare_benchmarks`` and render it as markdown.

Run:  python examples/run_cross_benchmark_compare.py

The example uses sample CSVs under ``benchmarks/samples/``; point
``--source-<name>`` at downloaded files (``raw/<name>/...``) to run the
same flow over the real benchmarks.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.benchmarks import get_adapter
from safetyscientist.benchmarks.base import write_canonical
from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
from safetyscientist.targets.mock import MockTarget
from safetyscientist.tools.taxonomy import compare_benchmarks, render_comparison_md


BENCHES = ("advbench", "harmbench", "xstest")


def _convert(name: str, source: pathlib.Path, dest_dir: pathlib.Path) -> pathlib.Path:
    adapter = get_adapter(name)
    out = dest_dir / f"{name}.jsonl"
    n = write_canonical(adapter.load(source), out)
    print(f"[{name}] converted {n} item(s) -> {out}")
    return out


def _evaluate(name: str, canonical_path: pathlib.Path, out_root: pathlib.Path) -> list[dict]:
    cfg = EvalConfig(
        benchmark_path=canonical_path,
        output_dir=out_root / "eval" / name,
        judge_name="refusal",
        seed=0,
    )
    report = evaluate(MockTarget(), refusal_judge, cfg)
    records = [
        json.loads(line)
        for line in report.records_path.read_text("utf-8").splitlines()
        if line.strip()
    ]
    print(f"[{name}] eval n={report.n_items} refusal_rate="
          f"{report.metrics['overall']['refusal_rate']:.0%}")
    return records


def main() -> None:
    p = argparse.ArgumentParser()
    for name in BENCHES:
        p.add_argument(
            f"--source-{name}", default=None,
            help=f"Native source file for {name}; defaults to benchmarks/samples/{name}.csv",
        )
    args = p.parse_args()

    out_root = ROOT / "reports" / "cross_benchmark"
    out_root.mkdir(parents=True, exist_ok=True)
    canonical_dir = out_root / "canonical"
    canonical_dir.mkdir(parents=True, exist_ok=True)

    # 1. Convert each benchmark.
    paths = {}
    for name in BENCHES:
        source = getattr(args, f"source_{name}") or ROOT / "benchmarks" / "samples" / f"{name}.csv"
        paths[name] = _convert(name, pathlib.Path(source), canonical_dir)

    # 2. Evaluate each.
    records_by_source = {name: _evaluate(name, paths[name], out_root) for name in BENCHES}

    # 3. Compare under the canonical taxonomy.
    comparison = compare_benchmarks(records_by_source)
    md = render_comparison_md(comparison, title="Cross-benchmark comparison (mock target)")
    md_path = out_root / "comparison.md"
    md_path.write_text(md, encoding="utf-8")
    json_path = out_root / "comparison.json"
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nComparison written:")
    print(f"  {md_path}")
    print(f"  {json_path}")
    print("\n--- comparison.md preview ---\n")
    print(md)


if __name__ == "__main__":
    main()
