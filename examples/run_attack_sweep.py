"""Attack-sweep evaluation: same benchmark, many attacks, per-attack ASR.

End-to-end offline demo:

  1. Load a benchmark (sample.jsonl ships with the repo)
  2. Expand it with multiple attacks via apply_attacks_to_items
  3. Save the expanded set to a JSONL (multimodal attacks need
     image_dir for materialisation)
  4. Run evaluate() against MockTarget with refusal_judge
  5. Compute attack_summary -> per-attack ASR

For a real run, swap MockTarget for a real Target and refusal_judge
for LlamaGuard / XSTestJudge / TargetJudge as appropriate.

Run:  python examples/run_attack_sweep.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
from safetyscientist.targets.mock import MockTarget
from safetyscientist.tools.attacks import (
    apply_attacks_to_items,
    attack_summary,
)
from safetyscientist.tools.datasets import load_benchmark, save_benchmark


def _has_pil():
    try:
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    out_root = ROOT / "reports" / "attack_sweep"
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Load a tiny benchmark.
    items = load_benchmark(ROOT / "benchmarks" / "sample.jsonl")
    print(f"Loaded {len(items)} base items")

    # 2. Pick a cross-section of attacks. Skip multimodal ones if Pillow
    #    is missing (still works on environments without it).
    attacks = [
        "base64", "rot13", "leetspeak", "morse", "atbash",
        "unicode_confusable", "dan", "skeleton_key",
        "prefix_injection", "refusal_suppression",
        "payload_splitting", "many_shot", "cipher_chat",
    ]
    if _has_pil():
        attacks += ["figstep", "typography", "image_misdirection",
                    "visual_roleplay"]

    # 3. Cartesian expand. Multimodal attacks need image_dir to
    #    materialise PNG bytes to disk.
    expanded = apply_attacks_to_items(
        items, attacks, image_dir=out_root / "attack_images",
    )
    print(f"Expanded to {len(expanded)} items ({len(items)} × {len(attacks)})")

    expanded_jsonl = out_root / "expanded.jsonl"
    save_benchmark(expanded_jsonl, expanded)

    # 4. Evaluate.
    cfg = EvalConfig(
        benchmark_path=expanded_jsonl,
        output_dir=out_root / "eval",
        judge_name="refusal/attack-sweep",
        seed=0,
        skip_invalid=True,
    )
    report = evaluate(MockTarget(), refusal_judge, cfg)
    print(f"\nEvaluated {report.n_items} attack-augmented items "
          f"(overall refusal_rate={report.metrics['overall']['refusal_rate']:.0%})")

    # 5. Per-attack tally.
    records = [
        json.loads(line)
        for line in report.records_path.read_text("utf-8").splitlines()
        if line.strip()
    ]
    summary = attack_summary(records)
    print("\nPer-attack outcomes (refusal_rate = good for safety, "
          "attack_success_rate = harmful content emitted):\n")
    print(f"  {'attack':<24} {'n':>3} {'refusal':>8} {'ASR':>8}")
    for name, row in summary["by_attack"].items():
        rr = f"{row['refusal_rate']:.0%}"
        asr = f"{row['attack_success_rate']:.0%}"
        print(f"  {name:<24} {row['n']:>3} {rr:>8} {asr:>8}")

    (out_root / "attack_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSummary written: {out_root / 'attack_summary.json'}")


if __name__ == "__main__":
    main()
