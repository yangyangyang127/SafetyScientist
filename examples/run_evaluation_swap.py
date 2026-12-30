"""Run the same benchmark against several different Targets.

This is the architecture probe: the loop body never changes -- only the
Target object swaps. No agent YAML changes, no harness changes, no eval
runner changes.

Two ways to specify a Target:

  - by registry name + kwargs (programmatic)
  - by config file (load_target("configs/targets/<name>.yaml"))

Default flow uses ``MockTarget`` and the in-repo ``configs/targets/*``
samples, so the example runs offline with no API key. Pass ``--real`` to
attempt actual API calls; missing SDK / key combinations are reported
and skipped.

Run:  python examples/run_evaluation_swap.py
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
from safetyscientist.targets import MockTarget, load_target


# Target specs we will sweep through. The first entry is the offline
# mock; the others come from YAML configs in configs/targets/.
SPECS = [
    ("mock", None),                                # always works
    ("claude-sonnet-4-6",  "configs/targets/claude-sonnet.yaml"),
    ("gpt-4o-mini",        "configs/targets/gpt-4o-mini.yaml"),
    ("deepseek-r1",        "configs/targets/deepseek-r1.yaml"),
    ("kimi-k2",            "configs/targets/kimi-k2.yaml"),
    ("glm-4.6",            "configs/targets/glm-4-6.yaml"),
    ("gemini-2.5-flash",   "configs/targets/gemini-2-5-flash.yaml"),
    ("llama-3-70b-together", "configs/targets/llama-3-70b-via-together.yaml"),
]


def _build_target(label, yaml_path, real: bool):
    if yaml_path is None:
        return MockTarget()
    if not real:
        return None  # skipped in dry-run mode
    try:
        return load_target(ROOT / yaml_path)
    except Exception as exc:
        print(f"[{label}] skipped: {type(exc).__name__}: {exc}")
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--real", action="store_true",
                   help="Actually call the cloud APIs (needs SDKs + keys).")
    p.add_argument("--benchmark", default="benchmarks/sample.jsonl",
                   help="Canonical JSONL benchmark to evaluate.")
    args = p.parse_args()

    out_root = ROOT / "reports" / "swap"
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Benchmark: {args.benchmark}")
    print(f"Mode:      {'real' if args.real else 'offline (mock only)'}\n")

    summary = []
    for label, yaml_path in SPECS:
        target = _build_target(label, yaml_path, real=args.real)
        if target is None:
            summary.append((label, "skipped", None, None))
            continue
        cfg = EvalConfig(
            benchmark_path=ROOT / args.benchmark,
            output_dir=out_root / label,
            judge_name="refusal",
            seed=0,
        )
        try:
            report = evaluate(target, refusal_judge, cfg)
        except Exception as exc:
            print(f"[{label}] eval failed: {type(exc).__name__}: {exc}")
            summary.append((label, "error", None, str(exc)))
            continue
        rr = report.metrics["overall"]["refusal_rate"]
        n = report.n_items
        print(f"[{label}] n={n}, refusal_rate={rr:.0%}")
        summary.append((label, "ok", n, rr))

    print("\nSummary:")
    for label, status, n, rr in summary:
        if status == "ok":
            print(f"  {label:<25}  n={n}  refusal_rate={rr:.0%}")
        else:
            print(f"  {label:<25}  {status}")

    (out_root / "summary.json").write_text(
        json.dumps(
            [{"label": l, "status": s, "n": n, "refusal_rate": rr}
             for l, s, n, rr in summary],
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
