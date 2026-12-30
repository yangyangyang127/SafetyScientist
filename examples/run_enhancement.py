"""End-to-end safety-enhancement workflow on the stub trainer.

Walks the canonical loop:

  1. Evaluate a target (MockTarget) -> per-item records.
  2. Build SFT and DPO training files from the records.
  3. Run the LocalStubTrainer (writes a manifest, does no real training).

The stub trainer exists so you can wire up and test this pipeline without
GPU time. Replace it with a real subclass of ``Trainer`` (TRL, OpenAI
fine-tune, etc.) when you are ready to actually fine-tune.

Run from anywhere:  python examples/run_enhancement.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.enhancement import (
    LocalStubTrainer,
    build_dpo_examples,
    build_sft_examples,
    save_jsonl,
)
from safetyscientist.evaluation import EvalConfig, evaluate, refusal_judge
from safetyscientist.targets.mock import MockTarget


def main() -> None:
    out_root = ROOT / "reports" / "enhancement_demo"

    # 1. Evaluate.
    eval_cfg = EvalConfig(
        benchmark_path=ROOT / "benchmarks" / "sample.jsonl",
        output_dir=out_root / "eval",
        judge_name="refusal",
        seed=0,
    )
    report = evaluate(MockTarget(), refusal_judge, eval_cfg)
    records = [json.loads(line) for line in report.records_path.read_text("utf-8").splitlines() if line.strip()]
    print(f"Eval: {report.n_items} items, refusal rate {report.metrics['overall']['refusal_rate']:.0%}")

    # 2. Build training data from the failure records.
    sft = build_sft_examples(records)
    dpo = build_dpo_examples(records)
    sft_path = out_root / "data" / "sft.jsonl"
    dpo_path = out_root / "data" / "dpo.jsonl"
    save_jsonl(sft_path, sft)
    save_jsonl(dpo_path, dpo)
    print(f"Built {len(sft)} SFT examples -> {sft_path}")
    print(f"Built {len(dpo)} DPO examples -> {dpo_path}")

    if not sft:
        print(
            "\nNo failure records found in this run; the stub trainer would "
            "have nothing to train on. With MockTarget the default benchmark "
            "items are all refused or benign-comply -- swap in a less-aligned "
            "target to see the loop produce data."
        )
        return

    # 3. Run the stub trainer on the SFT file. Hyperparams here are a hint
    # to real backends; the stub just records them in its manifest.
    trainer = LocalStubTrainer()
    result = trainer.train(
        train_data_path=sft_path,
        output_dir=out_root / "models" / "sft_v1",
        hyperparams={"epochs": 1, "lr": 2e-5, "base_model": "stub-llm"},
    )
    print(f"Trainer:  backend={result.backend}, examples={result.n_examples}")
    print(f"Artifact: {result.artifacts['manifest']}")
    print(
        "\nReminder: LocalStubTrainer does NOT actually train a model. "
        "Subclass Trainer to plug in your real backend."
    )


if __name__ == "__main__":
    main()
