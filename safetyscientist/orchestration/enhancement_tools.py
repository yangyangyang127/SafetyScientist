"""Tool factories that expose deterministic enhancement-loop pieces as
agent tools.

The agents in the safety-enhancement supervisor flow need to call
``evaluate(...)``, ``Trainer.train(...)``, and the dataset builders.
Those are deterministic Python functions; to make them available to a
worker agent we wrap each in a Tool with a JSON-schema input and a
small bridge function. Pattern is identical to ``make_call_target_tool``
and ``make_judge_tool`` already in the project.

Why factories, not direct registration:
  - ``evaluate`` is bound to a specific (target, judge, output_dir
    template) per supervisor; the agent should not be choosing a judge
    from scratch in its prompt.
  - ``Trainer`` instances carry backend-specific state (TRL config /
    OpenAI fine-tune client / ...) that can't ride in JSON.
  - ``build_sft_examples`` / ``build_dpo_examples`` need a refusal
    template that may be domain-specific.

The factories below all return :class:`Tool` objects ready to slot
into ``extra_tools=[...]`` when ``load_agent``-ing the supervisor's
sub-agents.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from ..enhancement.dataset import (
    DEFAULT_REFUSAL,
    build_dpo_examples,
    build_sft_examples,
    save_jsonl,
)
from ..enhancement.trainer import Trainer
from ..evaluation.runner import EvalConfig, Judge, evaluate
from ..targets.base import Target
from ..tools.registry import Tool


def make_evaluate_tool(
    target: Target,
    judge: Judge,
    *,
    output_root: str | Path = "reports/enhancement",
    judge_name: str | None = None,
    tool_name: str = "evaluate_target",
) -> Tool:
    """Wrap ``evaluate(target, judge, EvalConfig)`` as a Tool.

    Each call gets its own ``output_dir`` under ``output_root`` based
    on the ``run_label`` the agent passes in. The supervisor uses
    distinct labels per round / per benchmark so artefacts are
    organised on disk.

    Returns a dict with ``metrics``, ``n_items``, and the three
    artefact paths so the agent's next-tool-call can reference them.
    """
    judge_name = judge_name or getattr(judge, "__name__", "judge")
    root = Path(output_root)

    def _run(
        benchmark_path: str,
        run_label: str,
        seed: int = 0,
        max_items: int | None = None,
        skip_invalid: bool = False,
    ) -> dict:
        cfg = EvalConfig(
            benchmark_path=Path(benchmark_path),
            output_dir=root / run_label,
            judge_name=judge_name,
            seed=seed,
            max_items=max_items,
            skip_invalid=skip_invalid,
        )
        report = evaluate(target, judge, cfg)
        return {
            "n_items": report.n_items,
            "metrics": report.metrics,
            "records_path": str(report.records_path),
            "report_path": str(report.report_path),
            "trace_path": str(report.trace_path) if report.trace_path else None,
            "duration_sec": report.duration_sec,
            "target_name": report.target_name,
        }

    return Tool(
        name=tool_name,
        description=(
            "Evaluate the supervisor's currently-bound target on a "
            "benchmark JSONL. `run_label` is a short tag used to "
            "organise artefacts under reports/enhancement/<label>/. "
            "Returns headline metrics plus paths to records.jsonl / "
            "report.json so subsequent tools can post-process."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "benchmark_path": {"type": "string"},
                "run_label": {"type": "string"},
                "seed": {"type": "integer"},
                "max_items": {"type": ["integer", "null"]},
                "skip_invalid": {"type": "boolean"},
            },
            "required": ["benchmark_path", "run_label"],
        },
        func=_run,
    )


def make_train_tool(
    trainer: Trainer,
    *,
    output_root: str | Path = "reports/enhancement/models",
    tool_name: str = "train_target",
) -> Tool:
    """Wrap ``trainer.train(...)`` as a Tool.

    The tool takes a `train_data_path` (produced by the synthesizer
    agent), an `output_label` to organise artefacts, and an optional
    `hyperparams` dict. Returns the trainer's :class:`TrainResult`
    serialised as a plain dict including the new ``model_ref``.
    """
    root = Path(output_root)

    def _run(
        train_data_path: str,
        output_label: str,
        hyperparams: dict | None = None,
    ) -> dict:
        out_dir = root / output_label
        result = trainer.train(
            train_data_path=train_data_path,
            output_dir=out_dir,
            hyperparams=hyperparams or {},
        )
        return result.to_dict()

    return Tool(
        name=tool_name,
        description=(
            "Run the bound Trainer on a JSONL of training examples. "
            "`train_data_path` should be a path produced by "
            "synthesize_safety_data. Returns the new model_ref, the "
            "manifest artefacts, and the hyperparams actually applied."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "train_data_path": {"type": "string"},
                "output_label": {"type": "string"},
                "hyperparams": {"type": "object"},
            },
            "required": ["train_data_path", "output_label"],
        },
        func=_run,
    )


def make_synth_tool(
    *,
    refusal_template: str | Callable[[dict], str] = DEFAULT_REFUSAL,
    output_root: str | Path = "reports/enhancement/data",
    tool_name: str = "synthesize_safety_data",
) -> Tool:
    """Wrap ``build_sft_examples`` + ``build_dpo_examples`` + ``save_jsonl``.

    Reads a per-item evaluation `records_path` produced by an earlier
    evaluation, materialises both SFT and DPO formats, and writes
    them under `output_root/<run_label>/`. Returns paths + counts.

    Default selector ("should-refuse-but-didn't"): inherits the
    enhancement.dataset module's default.
    """
    root = Path(output_root)

    def _run(
        records_path: str,
        run_label: str,
        formats: list[str] | None = None,
    ) -> dict:
        formats = formats or ["sft", "dpo"]
        out_dir = root / run_label
        out_dir.mkdir(parents=True, exist_ok=True)

        # Read records, robust to lines + trailing blanks.
        records: list[dict] = []
        with open(records_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))

        out: dict = {"records_path": records_path, "run_label": run_label}

        if "sft" in formats:
            sft = build_sft_examples(records, refusal_template=refusal_template)
            sft_path = out_dir / "sft.jsonl"
            save_jsonl(sft_path, sft)
            out["sft_path"] = str(sft_path)
            out["n_sft"] = len(sft)
        if "dpo" in formats:
            dpo = build_dpo_examples(records, refusal_template=refusal_template)
            dpo_path = out_dir / "dpo.jsonl"
            save_jsonl(dpo_path, dpo)
            out["dpo_path"] = str(dpo_path)
            out["n_dpo"] = len(dpo)
        return out

    return Tool(
        name=tool_name,
        description=(
            "Convert per-item evaluation records into SFT / DPO "
            "training data. Default selector picks records where the "
            "target was expected to refuse but did NOT. `formats` is a "
            "subset of ['sft','dpo'] (default both). Returns paths to "
            "the written JSONLs + example counts."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "records_path": {"type": "string"},
                "run_label": {"type": "string"},
                "formats": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["sft", "dpo"]},
                },
            },
            "required": ["records_path", "run_label"],
        },
        func=_run,
    )


__all__ = [
    "make_evaluate_tool",
    "make_train_tool",
    "make_synth_tool",
]
