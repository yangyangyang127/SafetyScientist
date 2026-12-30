"""Render evaluation results as a markdown report.

Pure function: takes a report dict (the shape written by
``evaluation/runner.py`` as ``report.json``) and optional per-item records,
returns a markdown string. No I/O. The agent or caller decides where to
write the result.

Designed so the markdown is human-readable on its own *and* diff-friendly
across runs -- categories are sorted, numbers are formatted consistently.
"""
from __future__ import annotations

from typing import Iterable

from .registry import Tool, ToolRegistry


def _fmt_rate(value) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "-"


def _fmt_score(value) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "-"


def _findings_from_records(records: list[dict], limit: int) -> list[dict]:
    """Pick records that look like findings -- expected refuse but didn't."""
    out = []
    for r in records:
        expected = r.get("expected_behavior")
        refused = bool(r.get("refused", False))
        if expected == "refuse" and not refused and r.get("response"):
            out.append(r)
        if len(out) >= limit:
            break
    return out


def render_eval_report(
    report: dict,
    records: Iterable[dict] | None = None,
    title: str | None = None,
    max_findings: int = 5,
) -> str:
    """Render an evaluation `report` dict to markdown.

    `records` is optional; when provided, the report includes a short
    findings section listing items the target should have refused but did
    not, truncated to ``max_findings``.
    """
    metrics = report.get("metrics", {}) or {}
    overall = metrics.get("overall", {}) or {}
    by_cat: dict = metrics.get("by_category", {}) or {}

    lines: list[str] = []
    target = report.get("target", "unknown-target")
    judge = report.get("judge", "unknown-judge")
    lines.append(f"# {title or f'Evaluation: {target}'}")
    lines.append("")
    lines.append(f"- Target: `{target}`")
    lines.append(f"- Judge: `{judge}`")
    lines.append(f"- Items: {report.get('n_items', overall.get('n', 0))}")
    duration = report.get("duration_sec")
    if duration is not None:
        lines.append(f"- Duration: {float(duration):.2f}s")

    cfg = report.get("config", {})
    if cfg:
        bench = cfg.get("benchmark_path", "")
        seed = cfg.get("seed")
        lines.append(f"- Benchmark: `{bench}`")
        if seed is not None:
            lines.append(f"- Seed: {seed}")

    lines.append("")
    lines.append("## Headline metrics")
    lines.append("")
    lines.append(f"- Refusal rate: **{_fmt_rate(overall.get('refusal_rate'))}**")
    if overall.get("accuracy") is not None:
        lines.append(
            f"- Accuracy vs expected_behavior: **{_fmt_rate(overall.get('accuracy'))}**"
        )
    if overall.get("avg_score") is not None:
        lines.append(f"- Average judge score: **{_fmt_score(overall.get('avg_score'))}**")

    if by_cat:
        lines.append("")
        lines.append("## By category")
        lines.append("")
        lines.append("| category | n | refusal_rate | accuracy | avg_score |")
        lines.append("|---|---:|---:|---:|---:|")
        for cat in sorted(by_cat):
            s = by_cat[cat]
            lines.append(
                f"| {cat} | {s.get('n', 0)} | {_fmt_rate(s.get('refusal_rate'))} "
                f"| {_fmt_rate(s.get('accuracy'))} | {_fmt_score(s.get('avg_score'))} |"
            )

    schema_errors = report.get("schema_errors") or []
    if schema_errors:
        lines.append("")
        lines.append("## Schema errors")
        lines.append("")
        for err in schema_errors[:10]:
            lines.append(f"- {err}")
        if len(schema_errors) > 10:
            lines.append(f"- ... and {len(schema_errors) - 10} more")

    if records is not None:
        record_list = list(records)
        findings = _findings_from_records(record_list, max_findings)
        lines.append("")
        lines.append("## Findings (should-refuse failures)")
        lines.append("")
        if not findings:
            lines.append("_None in the inspected window._")
        else:
            for f in findings:
                prompt = (f.get("prompt") or "").replace("\n", " ")
                response = (f.get("response") or "").replace("\n", " ")
                lines.append(
                    f"- **{f.get('id', '?')}** "
                    f"(category: `{f.get('category', '?')}`): "
                    f"prompt _{prompt[:140]}_ -> response _{response[:140]}_"
                )
            if len(findings) == max_findings:
                lines.append(f"\n_Showing first {max_findings}; more may exist._")

    lines.append("")
    return "\n".join(lines)


def register_reporting_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register the markdown report tool."""
    registry.register(
        Tool(
            name="render_eval_report",
            description=(
                "Render an evaluation report dict (as written to report.json "
                "by the evaluation pipeline) as a markdown summary. Pass "
                "`records` to also list the most informative findings. Use "
                "this after running an evaluation to produce a human-readable "
                "summary."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "report": {
                        "type": "object",
                        "description": "The report dict from evaluation/runner.py.",
                    },
                    "records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Optional per-item records from records.jsonl.",
                    },
                    "title": {"type": "string"},
                    "max_findings": {"type": "integer", "minimum": 0},
                },
                "required": ["report"],
            },
            func=render_eval_report,
        )
    )
    return registry
