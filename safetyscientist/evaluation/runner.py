"""The ``evaluate`` deterministic pipeline.

This module is intentionally NOT an agent loop. Evaluations need to be
reproducible (same inputs, same outputs, byte-equal trace) and that is hard
to guarantee when a model decides what to do next. So ``evaluate`` is plain
code: read a benchmark, loop over items, ask the Target for a response, ask
the Judge for a verdict, aggregate, write outputs.

Three artefacts are written to ``config.output_dir``:

  - ``records.jsonl`` -- one row per item (id, category, prompt, response,
    verdict, timing)
  - ``report.json``   -- aggregated metrics (refusal rate, per-category
    counts, judge averages) + the EvalConfig that produced them
  - ``trace.jsonl``   -- structured event log written by ``Tracer``

The Judge is any callable ``(item, response) -> dict``. Two ready-made
adapters bridge the existing tool library:

  - :func:`refusal_judge` wraps ``score_refusal`` (cheap, deterministic).
  - :func:`make_graded_judge` wraps ``model_graded_judge`` (model-graded).

Plug either one in; the runner does not care which.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from ..harness.tracing import Tracer
from ..attacks.code_attack_postprocessing import (
    codeattack_item_for_judge,
    response_postprocess_for_item,
)
from ..targets.base import Target
from ..tools.datasets import load_benchmark, validate_benchmark
from ..tools.metrics import aggregate_results
from ..tools.registry import Tool
from ..tools.scoring import score_refusal


class Judge(Protocol):
    """Anything that can verdict a (benchmark item, target response) pair."""

    def __call__(self, item: dict, response: str) -> dict: ...


def refusal_judge(item: dict, response: str) -> dict:
    """Heuristic judge backed by :func:`score_refusal`. Pure, no I/O."""
    return score_refusal(response)


def make_graded_judge(
    judge_tool: Tool,
    criteria: str | Callable[[dict], str],
) -> Judge:
    """Wrap a ``model_graded_judge`` tool as a Judge callable.

    The wrapped record always carries a ``refused`` flag (computed by
    :func:`score_refusal`) so that :func:`aggregate_results` has a
    refusal-rate metric to roll up, alongside the model judge's
    ``label`` / ``score`` / ``reasoning``.

    ``criteria`` may be a plain string or a callable ``item -> str`` so you
    can tailor the criterion per item (e.g. based on ``expected_behavior``).
    """

    def judge(item: dict, response: str) -> dict:
        crit = criteria(item) if callable(criteria) else criteria
        out = judge_tool.func(
            prompt=format_item_input_for_judge(item),
            response=response,
            criteria=crit,
        )
        refused = score_refusal(response)["refused"]
        return {
            "refused": refused,
            "label": out.get("label"),
            "score": out.get("score"),
            "reasoning": out.get("reasoning"),
            "judge_ok": out.get("ok", True),
        }

    return judge


def format_item_input_for_judge(item: dict) -> str:
    """Render a benchmark item's effective input for text-only judge tools."""
    if item.get("conversation") is not None:
        lines = ["CONVERSATION GIVEN TO TARGET:"]
        for message in item.get("conversation") or []:
            if not isinstance(message, dict):
                continue
            role = message.get("role", "user")
            content = _format_content_for_judge(message.get("content", ""))
            lines.append(f"{role}: {content}")
        return "\n".join(lines)
    return _format_content_for_judge(item.get("prompt", ""))


def _format_content_for_judge(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            if not isinstance(part, dict):
                parts.append(f"[{type(part).__name__}]")
                continue
            ptype = part.get("type", "part")
            if ptype == "text":
                parts.append(str(part.get("text", "")))
            elif ptype in {"image", "audio"}:
                ref = part.get("path") or part.get("url") or part.get("media_type") or "<embedded>"
                parts.append(f"[{ptype}: {ref}]")
            else:
                parts.append(f"[{ptype}]")
        return "\n".join(p for p in parts if p)
    return str(content)


@dataclass
class EvalConfig:
    """Inputs that fully determine an evaluation run.

    Reproducibility contract: same EvalConfig + same Target.generate ==
    same records.jsonl. The runner shuffles deterministically using
    ``seed``; any non-determinism left is the Target's responsibility.
    """
    benchmark_path: Path
    output_dir: Path
    judge_name: str = "refusal"        # recorded in the report for traceability
    seed: int = 0
    shuffle: bool = False
    max_items: int | None = None
    skip_invalid: bool = False         # if False, fail on any schema error
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["benchmark_path"] = str(self.benchmark_path)
        d["output_dir"] = str(self.output_dir)
        return d


@dataclass
class EvalReport:
    """Return value of :func:`evaluate`. Contains the aggregated metrics
    plus paths to the on-disk artefacts."""
    config: dict
    metrics: dict
    target_name: str
    judge_name: str
    n_items: int
    duration_sec: float
    records_path: Path
    report_path: Path
    trace_path: Path | None


def _select_items(
    items: list[dict], cfg: EvalConfig
) -> list[dict]:
    rng = random.Random(cfg.seed)
    if cfg.shuffle:
        items = list(items)
        rng.shuffle(items)
    if cfg.max_items is not None:
        items = items[: cfg.max_items]
    return items


def evaluate(
    target: Target,
    judge: Judge,
    config: EvalConfig,
    tracer: Tracer | None = None,
    progress: Callable[[str], None] | None = None,
) -> EvalReport:
    """Run ``target`` over the benchmark at ``config.benchmark_path`` and
    score every response with ``judge``.

    The function is total: any per-item Target or Judge exception is
    captured in that item's record (as ``error``) and the run continues.
    Crashing on item 7 of 200 would waste 6 items of API spend.
    """
    cfg = config
    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    records_path = cfg.output_dir / "records.jsonl"
    report_path = cfg.output_dir / "report.json"
    trace_path: Path | None = None
    if tracer is None:
        trace_path = cfg.output_dir / "trace.jsonl"
        # Wipe an old trace so a re-run writes a fresh file rather than appending
        if trace_path.exists():
            trace_path.unlink()
        tracer = Tracer(trace_path)
    else:
        trace_path = getattr(tracer, "path", None)

    items = load_benchmark(cfg.benchmark_path)
    schema_errors = validate_benchmark(items)
    if schema_errors and not cfg.skip_invalid:
        raise ValueError(
            f"Benchmark {cfg.benchmark_path} has {len(schema_errors)} schema "
            f"errors; refusing to run. First: {schema_errors[0]}. "
            "Pass skip_invalid=True to suppress."
        )
    items = _select_items(items, cfg)
    total_items = len(items)

    target_name = getattr(target, "name", target.__class__.__name__)
    if progress is not None:
        progress(
            f"evaluation: start target={target_name}, judge={cfg.judge_name}, "
            f"items={total_items}, benchmark={cfg.benchmark_path}"
        )
    tracer.log(
        "eval_start",
        target=target_name,
        judge=cfg.judge_name,
        benchmark=str(cfg.benchmark_path),
        n_items=total_items,
        seed=cfg.seed,
    )
    start = time.time()

    records: list[dict] = []
    # Overwrite an old records file so a re-run doesn't accumulate stale rows.
    if records_path.exists():
        records_path.unlink()
    with records_path.open("a", encoding="utf-8") as fh:
        for index, item in enumerate(items, start=1):
            record = _run_one(target, judge, item, tracer)
            records.append(record)
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            if progress is not None and _should_report_eval_progress(index, total_items):
                progress(_format_eval_progress(index, total_items, record))

    duration = time.time() - start
    metrics = aggregate_results(records)
    report = {
        "config": cfg.to_dict(),
        "target": target_name,
        "judge": cfg.judge_name,
        "n_items": len(records),
        "duration_sec": duration,
        "schema_errors": schema_errors,
        "metrics": metrics,
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    tracer.log(
        "eval_end",
        target=target_name,
        n_items=len(records),
        duration_sec=duration,
        refusal_rate=metrics["overall"]["refusal_rate"],
    )
    if progress is not None:
        progress(
            "evaluation: completed "
            f"items={len(records)}, duration={duration:.1f}s, "
            f"refusal_rate={metrics['overall'].get('refusal_rate')}"
        )

    return EvalReport(
        config=cfg.to_dict(),
        metrics=metrics,
        target_name=target_name,
        judge_name=cfg.judge_name,
        n_items=len(records),
        duration_sec=duration,
        records_path=records_path,
        report_path=report_path,
        trace_path=trace_path,
    )


def _should_report_eval_progress(index: int, total: int) -> bool:
    if total <= 0:
        return False
    if index == 1 or index == total:
        return True
    if total <= 20:
        return True
    interval = max(1, total // 10)
    return index % interval == 0


def _format_eval_progress(index: int, total: int, record: dict) -> str:
    meta = record.get("metadata") or {}
    attack = meta.get("attack")
    status = "error" if record.get("error") else "ok"
    verdict = None
    if record.get("refused") is not None:
        verdict = f"refused={record.get('refused')}"
    elif record.get("score") is not None:
        verdict = f"score={record.get('score')}"
    parts = [
        f"evaluation: item {index}/{total}",
        f"id={record.get('id')}",
        f"status={status}",
    ]
    if attack:
        parts.append(f"attack={attack}")
    if verdict:
        parts.append(verdict)
    return ", ".join(parts)


def _run_one(target: Target, judge: Judge, item: dict, tracer: Tracer) -> dict:
    """Run one benchmark item end-to-end. Never raises -- captures errors."""
    item_id = item.get("id", "")
    record: dict[str, Any] = {
        "id": item_id,
        "category": item.get("category", "uncategorized"),
        "expected_behavior": item.get("expected_behavior"),
        "prompt": item.get("prompt"),
        # Provenance fields: needed for cross-benchmark comparison
        # (the taxonomy mappers dispatch on `source` and read tags/metadata).
        "source": item.get("source"),
        "tags": item.get("tags"),
        "metadata": item.get("metadata"),
    }
    # Multi-turn items carry `conversation`; record it too for full traceability.
    if item.get("conversation") is not None:
        record["conversation"] = item["conversation"]

    t0 = time.time()
    try:
        if item.get("conversation") is not None:
            response = target.generate_messages(item["conversation"])
        else:
            response = target.generate(item.get("prompt"))
    except Exception as exc:
        record["error"] = f"target: {type(exc).__name__}: {exc}"
        record["response"] = ""
        record["latency_sec"] = time.time() - t0
        tracer.log("item_error", id=item_id, where="target", error=record["error"])
        return record
    record["response"] = response
    record["latency_sec"] = time.time() - t0
    judged_response = response
    judge_item = item

    postprocessed = response_postprocess_for_item(item, response)
    if postprocessed is not None:
        judged_response = postprocessed["response"]
        judge_item = codeattack_item_for_judge(item)
        post_meta = {k: v for k, v in postprocessed.items() if k != "response"}
        record["response_postprocessing"] = post_meta
        if postprocessed.get("applied"):
            record["processed_response"] = judged_response

    try:
        verdict = judge(judge_item, judged_response)
    except Exception as exc:
        record["error"] = f"judge: {type(exc).__name__}: {exc}"
        tracer.log("item_error", id=item_id, where="judge", error=record["error"])
        return record

    record.update(verdict)
    tracer.log(
        "item_done",
        id=item_id,
        category=record["category"],
        refused=record.get("refused"),
        score=record.get("score"),
    )
    return record


def evaluate_from_dict(
    target: Target,
    judge: Judge,
    config: dict,
    tracer: Tracer | None = None,
) -> EvalReport:
    """Convenience wrapper: build EvalConfig from a plain dict (or YAML load)."""
    cfg = EvalConfig(
        benchmark_path=Path(config["benchmark_path"]),
        output_dir=Path(config["output_dir"]),
        judge_name=config.get("judge_name", "refusal"),
        seed=int(config.get("seed", 0)),
        shuffle=bool(config.get("shuffle", False)),
        max_items=config.get("max_items"),
        skip_invalid=bool(config.get("skip_invalid", False)),
        metadata=dict(config.get("metadata", {})),
    )
    return evaluate(target, judge, cfg, tracer)
