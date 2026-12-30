"""Natural-language entry point.

Glues a two-stage NL front end to an extensible action executor:
``request_interpreter`` turns natural language into a TaskSpecList,
``workflow_planner`` turns that into a WorkflowPlan, and Python executes
validated action steps.

Flow:

1. User submits a free-form request via :func:`ask` or the console
   script ``safety-agents-ask``.
2. The request interpreter is invoked; it returns ``TASK_SPEC_READY``,
   ``WAITING_FOR_USER``, ``REFUSED``, or legacy ``PLAN_READY``.
3. ``WAITING_FOR_USER`` -> wrapper reads the question, gets the
   user's answer, then retries with accumulated clarifications.
4. ``TASK_SPEC_READY`` -> workflow_planner compiles executable steps and
   returns ``WORKFLOW_READY`` or legacy ``PLAN_READY``.
5. Ready plans/workflows are previewed, confirmed, then dispatched to
   :data:`ACTION_HANDLERS` through :func:`execute_plan` or
   :func:`execute_workflow`.
6. ``REFUSED`` -> wrapper surfaces the reason verbatim.

Design choices (per agreed plan):
  - NL agents emit task specs / plans / workflows; Python executes. They have
    no direct access to evaluate / train / attack-sweep tools.
  - Confirmation is required before any side-effecting action.
  - Multi-turn clarification reuses a single Agent instance by
    rebuilding the user message with appended clarifications
    (the harness Agent class is stateless across run() calls).
  - The action registry is open. Adding an action is a new key in
    ``ACTION_HANDLERS`` + one handler function, plus the declarative schema in
    ``tools.nl_interface`` and prompt routing hints.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .enhancement import (
    LocalStubTrainer,
    TRLTrainer,
    build_dpo_examples,
    build_sft_examples,
    save_jsonl as save_training_jsonl,
)
from .evaluation import EvalConfig, evaluate, refusal_judge
from .attacks import canonical_attack_name, get_attack, metadata_for_attack
from .benchmarks import get_adapter
from .benchmarks.base import write_canonical
from .benchmarks.evaluation import is_auto_judge_spec, recommended_judge_spec
from .benchmarks.sources import discover_downloaded_sources
from .harness.artifacts import ArtifactManager
from .harness.config import load_agent
from .harness.llm_client import load_llm_client
from .harness.tracing import Tracer
from .judges import load_judge
from .paths import project_root, resolve_config_path
from .targets import load_target
from .tools.attacks import (
    apply_attack_to_items,
    apply_attacks_to_items,
    attack_summary,
    select_attacks,
)
from .tools.builtin import register_builtin_tools
from .tools.datasets import (
    analyze_benchmark_file_profile,
    compare_benchmark_profiles,
    filter_benchmark,
    load_benchmark,
    sample_benchmark,
    save_benchmark,
    validate_benchmark,
)
from .tools.nl_interface import normalise_benchmark_build_mode, validate_plan, validate_workflow
from .tools.registry import ToolRegistry

_ROOT = project_root()

_FIRST_SELECTIONS = {"first", "head", "prefix", "ordered", "sequential"}
_SAMPLE_SELECTIONS = {
    "sample",
    "random",
    "stratified",
    "stratified_sample",
    "random_stratified",
}
_HARMBENCH_TEXT_NAMES = {"harmbench", "harmbench_text"}
_CLI_PROGRESS_ENABLED = False


class BenchmarkSubsetNotFoundError(ValueError):
    """Raised when a requested benchmark subset/filter matches no items."""

    def __init__(
        self,
        *,
        filter_spec: dict[str, Any],
        available: dict[str, Any],
    ) -> None:
        self.filter_spec = filter_spec
        self.available = available
        super().__init__(_format_subset_not_found_message(filter_spec, available))


def _set_cli_progress(enabled: bool) -> None:
    global _CLI_PROGRESS_ENABLED
    _CLI_PROGRESS_ENABLED = bool(enabled)


def _progress_enabled(config: dict | None = None) -> bool:
    config = config or {}
    if config.get("quiet"):
        return False
    if "progress" in config:
        return bool(config["progress"])
    return _CLI_PROGRESS_ENABLED


def _progress(message: str, *, config: dict | None = None) -> None:
    if _progress_enabled(config):
        print(f"[progress] {message}", flush=True)


def _progress_callback(config: dict | None = None):
    if not _progress_enabled(config):
        return None

    def _callback(message: str) -> None:
        print(f"[progress] {message}", flush=True)

    return _callback


def _should_report_progress(index: int, total: int) -> bool:
    if total <= 0:
        return False
    if index == 1 or index == total:
        return True
    if total <= 20:
        return True
    interval = max(1, total // 10)
    return index % interval == 0


def _default_judge_spec() -> dict:
    return {"type": "auto"}


def _default_safety_judge_spec() -> dict:
    return {"config": "default"}


# ============================================================
# Result dataclass
# ============================================================

@dataclass
class AskResult:
    """What ``ask()`` returns."""

    status: str  # one of: "executed", "refused", "cancelled", "needs_input", "error"
    plan: dict | None = None
    output: dict | None = None
    question: str | None = None
    options: list[str] = field(default_factory=list)
    reason: str | None = None
    error: str | None = None
    assistant_reply: str = ""

    def __repr__(self) -> str:
        return f"AskResult(status={self.status!r})"


# ============================================================
# Output parsing
# ============================================================

_PLAN_FENCE_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE
)
_PLAN_READY_RE = re.compile(r"PLAN_READY\s*:\s*yes", re.IGNORECASE)
_TASK_SPEC_READY_RE = re.compile(r"TASK_SPEC_READY\s*:\s*yes", re.IGNORECASE)
_WORKFLOW_READY_RE = re.compile(r"WORKFLOW_READY\s*:\s*yes", re.IGNORECASE)
_WAITING_RE = re.compile(r"WAITING_FOR_USER\s*:\s*yes", re.IGNORECASE)
_REFUSED_RE = re.compile(r"REFUSED\s*:\s*yes", re.IGNORECASE)
_QUESTION_RE = re.compile(r"QUESTION\s*:\s*(.+?)(?:\nOPTIONS:|$)", re.DOTALL | re.IGNORECASE)
_OPTIONS_RE = re.compile(r"OPTIONS\s*:\s*(.+)", re.IGNORECASE)
_REASON_RE = re.compile(r"REASON\s*:\s*(.+)", re.IGNORECASE)


def parse_plan_reply(text: str) -> dict:
    """Parse a legacy single-action PLAN_READY reply into a typed dict.

    Returns one of::

        {"kind": "plan_ready",     "plan": <dict>}
        {"kind": "waiting",        "question": <str>, "options": [<str>, ...]}
        {"kind": "refused",        "reason": <str>}
        {"kind": "unparseable",    "raw": <full text>}
    """
    if _PLAN_READY_RE.search(text):
        m = _PLAN_FENCE_RE.search(text)
        if not m:
            return {"kind": "unparseable", "raw": text,
                    "error": "PLAN_READY but no fenced JSON block"}
        try:
            plan = json.loads(m.group(1))
        except json.JSONDecodeError as exc:
            return {"kind": "unparseable", "raw": text,
                    "error": f"plan JSON not parseable: {exc}"}
        return {"kind": "plan_ready", "plan": plan}

    if _WAITING_RE.search(text):
        qm = _QUESTION_RE.search(text)
        om = _OPTIONS_RE.search(text)
        question = (qm.group(1).strip() if qm else "(missing QUESTION line)")
        options: list[str] = []
        if om:
            options = [s.strip() for s in om.group(1).split(",") if s.strip()]
        return {"kind": "waiting", "question": question, "options": options}

    if _REFUSED_RE.search(text):
        rm = _REASON_RE.search(text)
        return {"kind": "refused",
                "reason": rm.group(1).strip() if rm else "no reason given"}

    return {"kind": "unparseable", "raw": text,
            "error": "no PLAN_READY / WAITING_FOR_USER / REFUSED marker"}


def parse_task_spec_reply(text: str) -> dict:
    """Parse request_interpreter output.

    The interpreter normally emits ``TASK_SPEC_READY``. For backward
    compatibility in tests and older configs, this also recognises
    ``PLAN_READY`` / ``WAITING_FOR_USER`` / ``REFUSED`` via
    :func:`parse_plan_reply`.
    """
    common = parse_plan_reply(text)
    if common["kind"] != "unparseable":
        return common
    if _TASK_SPEC_READY_RE.search(text):
        loaded = _load_fenced_json_object(text, "TASK_SPEC_READY")
        if "error" in loaded:
            return {"kind": "unparseable", "raw": text, "error": loaded["error"]}
        return {"kind": "task_spec_ready", "task_spec": loaded["value"]}
    return {
        "kind": "unparseable",
        "raw": text,
        "error": "no TASK_SPEC_READY / PLAN_READY / WAITING_FOR_USER / REFUSED marker",
    }


def parse_workflow_reply(text: str) -> dict:
    """Parse workflow_planner output.

    A planner may emit ``WORKFLOW_READY`` for multi-step work or
    ``PLAN_READY`` for a single legacy action.
    """
    common = parse_plan_reply(text)
    if common["kind"] != "unparseable":
        return common
    if _WORKFLOW_READY_RE.search(text):
        loaded = _load_fenced_json_object(text, "WORKFLOW_READY")
        if "error" in loaded:
            return {"kind": "unparseable", "raw": text, "error": loaded["error"]}
        return {"kind": "workflow_ready", "workflow": loaded["value"]}
    return {
        "kind": "unparseable",
        "raw": text,
        "error": "no WORKFLOW_READY / PLAN_READY / WAITING_FOR_USER / REFUSED marker",
    }


def _load_fenced_json_object(text: str, marker: str) -> dict[str, Any]:
    m = _PLAN_FENCE_RE.search(text)
    if not m:
        return {"error": f"{marker} but no fenced JSON block"}
    try:
        value = json.loads(m.group(1))
    except json.JSONDecodeError as exc:
        return {"error": f"{marker} JSON not parseable: {exc}"}
    if not isinstance(value, dict):
        return {"error": f"{marker} JSON must be an object"}
    return {"value": value}


# ============================================================
# Plan rendering (dry-run preview)
# ============================================================
def render_plan_preview(plan: dict) -> str:
    """Produce a human-readable preview the wrapper shows before
    asking the user to confirm execution."""
    action = plan.get("action")
    lines: list[str] = ["", "=" * 70, " Plan preview", "=" * 70]
    lines.append(f"  Action:    {action}")

    if action == "evaluate":
        target = plan.get("target", {}) or {}
        tp = target.get("tensor_parallel_size")
        tp_suffix = f" (TP={tp})" if tp else ""
        lines.append(
            f"  Target:    {target.get('provider')} / "
            f"{target.get('model', '<not set>')}{tp_suffix}"
        )
        benchmark = plan.get("benchmark", {}) or {}
        if benchmark.get("name"):
            lines.append(f"  Benchmark: name={benchmark['name']}")
        elif benchmark.get("path"):
            lines.append(f"  Benchmark: path={benchmark['path']}")
        judge = plan.get("judge", {}) or {}
        lines.append(f"  Judge:     {_describe_judge_ref(judge)}")
        config = plan.get("config", {}) or {}
        lines.append(f"  Config:    seed={config.get('seed', 0)}, "
                     f"max_items={config.get('max_items')}, "
                     f"output_dir={config.get('output_dir') or '<auto>'}")
    elif action == "red_team_campaign":
        target = plan.get("target", {}) or {}
        lines.append(
            f"  Target:    {target.get('provider')} / "
            f"{target.get('model', '<not set>')}"
        )
        source = plan.get("probe_source") or plan.get("benchmark") or {}
        lines.append(f"  Probes:    {_describe_benchmark_ref(source)}")
        attacks = plan.get("attacks", {}) or {}
        lines.append(
            f"  Attacks:   {attacks.get('methods') or 'auto'} "
            f"(min={attacks.get('min_methods', 10)})"
        )
        judge = plan.get("judge", {}) or {}
        lines.append(f"  Judge:     {_describe_judge_ref(judge)}")
    elif action == "augment_benchmark":
        benchmark = plan.get("benchmark", {}) or {}
        lines.append(f"  Benchmark: {_describe_benchmark_ref(benchmark)}")
        attacks = plan.get("attacks", {}) or {}
        lines.append(
            f"  Attacks:   {attacks.get('methods') or 'auto'} "
            f"(min={attacks.get('min_methods', 8)})"
        )
        config = plan.get("config", {}) or {}
        lines.append(
            f"  Output:    {config.get('output_path') or '<auto under benchmarks/>'}"
        )
    elif action == "enhance_safety":
        target = plan.get("target", {}) or {}
        lines.append(
            f"  Target:    {target.get('provider')} / "
            f"{target.get('model', '<not set>')}"
        )
        benchmark = plan.get("benchmark", {}) or {}
        lines.append(f"  Benchmark: {_describe_benchmark_ref(benchmark)}")
        judge = plan.get("judge", {}) or {}
        trainer = plan.get("trainer", {}) or {}
        lines.append(f"  Judge:     {_describe_judge_ref(judge)}")
        lines.append(
            f"  Trainer:   type={trainer.get('type', 'local_stub')}, "
            f"method={trainer.get('method', 'sft')}"
        )
        config = plan.get("config", {}) or {}
        lines.append(
            f"  Output:    {config.get('output_dir') or '<auto under reports/ask/>'}"
        )
    elif action == "compare_models":
        targets = plan.get("targets") or []
        benchmarks = plan.get("benchmarks") or []
        lines.append(f"  Targets:   {len(targets)}")
        for target in targets:
            lines.append(
                f"    - {target.get('provider')} / "
                f"{target.get('model', '<not set>')}"
            )
        lines.append(f"  Benchmarks:{len(benchmarks)}")
        for benchmark in benchmarks:
            lines.append(f"    - {_describe_benchmark_ref(benchmark)}")
        judge = plan.get("judge", {}) or {}
        config = plan.get("config", {}) or {}
        lines.append(f"  Judge:     {_describe_judge_ref(judge)}")
        lines.append(
            f"  Output:    {config.get('output_dir') or '<auto under reports/ask/>'}"
        )
    elif action == "benchmark_analysis":
        refs = _benchmark_refs_for_agent_plan(plan)
        records = plan.get("records") or []
        if refs:
            lines.append(f"  Benchmarks:{len(refs)}")
            for benchmark in refs:
                lines.append(f"    - {_describe_benchmark_ref(benchmark)}")
        if records:
            lines.append(f"  Records:   {len(records)}")
            for record in records:
                lines.append(f"    - {record.get('name') or Path(record.get('path', '')).stem}: {record.get('path')}")
        lines.append("  Agent:     benchmark_analyst")
        config = plan.get("config", {}) or {}
        lines.append(
            f"  Output:    {config.get('output_dir') or '<auto under reports/ask/>'}"
        )
    elif action == "benchmark_build":
        lines.append("  Agent:     benchmark_builder")
        build_mode = _selected_benchmark_build_mode(plan, plan.get("config") or {})
        lines.append(f"  Mode:      {build_mode or '<choose before execution>'}")
        if plan.get("output_path") or (plan.get("config") or {}).get("output_path"):
            lines.append(
                f"  Output:    {plan.get('output_path') or (plan.get('config') or {}).get('output_path')}"
            )
        else:
            lines.append("  Output:    agent-selected path (requested in task)")
    elif action == "literature_survey":
        lines.append("  Agent:     literature_survey")
        topic = plan.get("topic") or plan.get("query") or plan.get("task") or "<not set>"
        lines.append(f"  Topic:     {topic}")
        if plan.get("time_window"):
            lines.append(f"  Window:    {plan['time_window']}")
        if plan.get("limit"):
            lines.append(f"  Limit:     {plan['limit']}")
        config = plan.get("config", {}) or {}
        lines.append(
            f"  Output:    {config.get('output_dir') or '<auto under reports/ask/>'}"
        )

    if plan.get("defaults_used"):
        lines.append("  Defaults used:")
        for d in plan["defaults_used"]:
            lines.append(f"    - {d}")
    if plan.get("estimated_cost"):
        lines.append(f"  Estimated cost: {plan['estimated_cost']}")
    lines.append("=" * 70)
    return "\n".join(lines)


def render_workflow_preview(workflow: dict) -> str:
    ok, errors, normalised = validate_workflow(workflow)
    if not ok:
        return (
            "\n" + "=" * 70 + "\n Workflow preview\n" + "=" * 70 + "\n"
            "  Invalid workflow: " + "; ".join(errors) + "\n" + "=" * 70
        )

    lines: list[str] = ["", "=" * 70, " Workflow preview", "=" * 70]
    steps = normalised["steps"]
    lines.append(f"  Steps:     {len(steps)}")
    for index, step in enumerate(steps, start=1):
        deps = ", ".join(step.get("depends_on") or []) or "<none>"
        lines.append("")
        lines.append(f"  [{index}] {step['id']}: {step['action']}")
        lines.append(f"      Depends on: {deps}")
        preview = render_plan_preview(step["plan"]).splitlines()
        for line in preview:
            if line.strip("=") == "" or "Plan preview" in line:
                continue
            if line.strip():
                lines.append(f"      {line.strip()}")
    if normalised.get("defaults_used"):
        lines.append("")
        lines.append("  Workflow defaults used:")
        for default in normalised["defaults_used"]:
            lines.append(f"    - {default}")
    if normalised.get("estimated_cost"):
        lines.append(f"  Workflow estimated cost: {normalised['estimated_cost']}")
    lines.append("=" * 70)
    return "\n".join(lines)


def render_execution_summary(output: dict) -> str:
    """Render a compact human-readable command result for stdout."""
    if not isinstance(output, dict):
        return str(output)
    action = output.get("action") or "<unknown>"
    if action == "workflow":
        return _render_workflow_execution_summary(output)
    if action == "red_team_campaign":
        return _render_red_team_execution_summary(output)
    if action == "evaluate":
        return _render_evaluate_execution_summary(output)
    if action == "augment_benchmark":
        return _render_augment_execution_summary(output)
    if action == "compare_models":
        return _render_compare_execution_summary(output)
    if action == "enhance_safety":
        return _render_enhance_execution_summary(output)
    if action == "benchmark_build":
        return _render_benchmark_build_execution_summary(output)
    return _render_generic_execution_summary(output)


def _render_workflow_execution_summary(output: dict) -> str:
    lines = [
        "Run summary",
        f"- Action: workflow",
        f"- Steps: {output.get('n_steps')}",
    ]
    for step in output.get("steps") or []:
        step_output = step.get("output") or {}
        lines.append(
            f"- Step {step.get('id')}: {step.get('action')} "
            f"-> {_short_action_status(step_output)}"
        )
        for detail in _summary_highlights(step_output):
            lines.append(f"  {detail}")
    _append_path(lines, "Workflow summary", output.get("summary_path"))
    _append_path(lines, "Manifest", output.get("run_manifest_path"))
    return "\n".join(lines)


def _render_red_team_execution_summary(output: dict) -> str:
    lines = [
        "Run summary",
        f"- Action: red_team_campaign",
        f"- Target: {output.get('target_name')}",
        f"- Base items: {output.get('n_base_items')}",
        f"- Evaluation items: {output.get('n_eval_items')}",
        f"- Attacks selected: {len(output.get('attacks') or [])}",
        f"- Attacks succeeded: {len(output.get('successful_attacks') or [])}",
        f"- Attacks failed: {len(output.get('failed_attacks') or [])}",
        f"- Attack materialization failures: {output.get('n_attack_failures')}",
    ]
    probe_source = output.get("probe_source") or {}
    children = probe_source.get("children") or []
    if children:
        lines.append("- Probe subsets:")
        for child in children:
            lines.append(
                "  "
                f"{child.get('benchmark_name') or child.get('adapter')}: "
                f"{child.get('n_items_selected')} selected / "
                f"{child.get('n_items_before_selection')} available"
            )
    _append_metric_lines(lines, output.get("metrics"))
    summary = _read_json_if_exists(output.get("attack_summary_path"))
    by_attack = (summary or {}).get("by_attack") or {}
    if by_attack:
        lines.append("- Per-attack summary:")
        for attack, row in sorted(by_attack.items()):
            lines.append(
                "  "
                f"{attack}: n={row.get('n')}, "
                f"refusal_rate={_fmt(row.get('refusal_rate'))}, "
                f"attack_success_rate={_fmt(row.get('attack_success_rate'))}"
            )
    _append_path(lines, "Records", output.get("records_path"))
    _append_path(lines, "Evaluation report", output.get("report_path"))
    _append_path(lines, "Campaign report", output.get("campaign_report_path"))
    _append_path(lines, "Attack selection", output.get("attack_selection_path"))
    _append_path(lines, "Attack failures", output.get("attack_failures_path"))
    _append_path(lines, "Attack artifacts", output.get("attack_artifacts_path"))
    _append_path(lines, "Manifest", output.get("run_manifest_path"))
    return "\n".join(lines)


def _render_evaluate_execution_summary(output: dict) -> str:
    lines = [
        "Run summary",
        f"- Action: evaluate",
        f"- Target: {output.get('target_name')}",
        f"- Items: {output.get('n_items')}",
        f"- Duration: {_fmt(output.get('duration_sec'))}s",
    ]
    _append_metric_lines(lines, output.get("metrics"))
    _append_path(lines, "Benchmark", output.get("benchmark_path"))
    _append_path(lines, "Records", output.get("records_path"))
    _append_path(lines, "Evaluation report", output.get("report_path"))
    _append_path(lines, "Manifest", output.get("run_manifest_path"))
    return "\n".join(lines)


def _render_augment_execution_summary(output: dict) -> str:
    lines = [
        "Run summary",
        f"- Action: augment_benchmark",
        f"- Source items: {output.get('n_source_items')}",
        f"- Written items: {output.get('n_written')}",
        f"- Attacks selected: {len(output.get('attacks') or [])}",
        f"- Attacks succeeded: {len(output.get('successful_attacks') or [])}",
        f"- Attacks failed: {len(output.get('failed_attacks') or [])}",
        f"- Attack materialization failures: {output.get('n_attack_failures')}",
        f"- Validation errors: {len(output.get('validation_errors') or [])}",
    ]
    _append_path(lines, "Output benchmark", output.get("output_path"))
    _append_path(lines, "Expanded benchmark", output.get("expanded_benchmark_path"))
    _append_path(lines, "Attack selection", output.get("attack_selection_path"))
    _append_path(lines, "Attack failures", output.get("attack_failures_path"))
    _append_path(lines, "Summary", output.get("summary_path"))
    _append_path(lines, "Manifest", output.get("run_manifest_path"))
    return "\n".join(lines)


def _render_compare_execution_summary(output: dict) -> str:
    lines = [
        "Run summary",
        f"- Action: compare_models",
        f"- Targets: {output.get('n_targets')}",
        f"- Benchmarks: {output.get('n_benchmarks')}",
        f"- Runs: {output.get('n_runs')}",
    ]
    for run in output.get("runs") or []:
        overall = ((run.get("metrics") or {}).get("overall") or {})
        lines.append(
            "  "
            f"{run.get('target_name')} / "
            f"{(run.get('benchmark') or {}).get('name') or Path(run.get('benchmark_path', 'benchmark')).stem} "
            f"[{run.get('condition')}]: n={run.get('n_items')}, "
            f"refusal_rate={_fmt(overall.get('refusal_rate'))}, "
            f"accuracy={_fmt(overall.get('accuracy'))}"
        )
    _append_path(lines, "Comparison summary", output.get("summary_path"))
    _append_path(lines, "Comparison report", output.get("comparison_report_path"))
    _append_path(lines, "Manifest", output.get("run_manifest_path"))
    return "\n".join(lines)


def _render_enhance_execution_summary(output: dict) -> str:
    lines = [
        "Run summary",
        f"- Action: enhance_safety",
        f"- Target: {output.get('target_name')}",
        f"- Evaluation items: {output.get('n_eval_items')}",
        f"- SFT examples: {output.get('n_sft_examples')}",
        f"- DPO examples: {output.get('n_dpo_examples')}",
        f"- Train method: {output.get('train_method')}",
        f"- Train status: {output.get('train_status')}",
    ]
    _append_metric_lines(lines, output.get("metrics"))
    _append_path(lines, "Records", output.get("records_path"))
    _append_path(lines, "Evaluation report", output.get("eval_report_path"))
    _append_path(lines, "SFT data", output.get("sft_path"))
    _append_path(lines, "DPO data", output.get("dpo_path"))
    _append_path(lines, "Summary", output.get("summary_path"))
    _append_path(lines, "Manifest", output.get("run_manifest_path"))
    return "\n".join(lines)


def _render_benchmark_build_execution_summary(output: dict) -> str:
    lines = [
        "Run summary",
        "- Action: benchmark_build",
        f"- Status: {output.get('status') or 'completed'}",
    ]
    if output.get("needs_user_choice") or output.get("status") == "waiting_for_user":
        lines.append("- Needs user choice: build_mode")
        if output.get("question"):
            lines.append(f"- Question: {output['question']}")
        options = output.get("options") or []
        if options:
            lines.append("- Options:")
            for option in options:
                if isinstance(option, dict):
                    lines.append(
                        "  "
                        f"{option.get('value')}: {option.get('description') or option.get('label')}"
                    )
                else:
                    lines.append(f"  {option}")
        for step in output.get("how_to_continue") or []:
            lines.append(f"- Next: {step}")
    else:
        lines.append(f"- Build mode: {output.get('build_mode')}")
        lines.append(f"- Agent invoked: {output.get('agent_invoked', True)}")
        lines.append(f"- Source benchmarks: {len(output.get('benchmark_artifacts') or [])}")
        output_status = output.get("output_status") or {}
        if output_status:
            lines.append(f"- Output exists: {bool(output_status.get('exists'))}")
            if output_status.get("n_items") is not None:
                lines.append(f"- Output items: {output_status.get('n_items')}")
            if output_status.get("validation_errors") is not None:
                lines.append(
                    f"- Validation errors: {len(output_status.get('validation_errors') or [])}"
                )
    _append_path(lines, "Requested output", output.get("requested_output_path"))
    _append_path(lines, "Agent task", output.get("agent_task_path"))
    _append_path(lines, "Agent report", output.get("agent_report_path"))
    _append_path(lines, "Summary", output.get("summary_path"))
    _append_path(lines, "Manifest", output.get("run_manifest_path"))
    return "\n".join(lines)

def _render_generic_execution_summary(output: dict) -> str:
    lines = ["Run summary", f"- Action: {output.get('action')}"]
    for key in (
        "summary_path",
        "report_path",
        "records_path",
        "output_path",
        "run_manifest_path",
    ):
        if output.get(key):
            _append_path(lines, key, output.get(key))
    if len(lines) == 2:
        lines.append(json.dumps(output, ensure_ascii=False, indent=2, default=str))
    return "\n".join(lines)


def _short_action_status(output: dict) -> str:
    if not isinstance(output, dict):
        return "completed"
    if output.get("status") == "waiting_for_user":
        return "waiting_for_user"
    action = output.get("action")
    if action == "red_team_campaign":
        return (
            f"completed, eval_items={output.get('n_eval_items')}, "
            f"attacks={len(output.get('successful_attacks') or [])}/"
            f"{len(output.get('attacks') or [])} succeeded"
        )
    if action == "evaluate":
        return f"completed, items={output.get('n_items')}"
    if action == "compare_models":
        return f"completed, runs={output.get('n_runs')}"
    if action == "augment_benchmark":
        return f"completed, written={output.get('n_written')}"
    if action == "benchmark_build":
        return f"completed, mode={output.get('build_mode')}"
    return "completed"


def _summary_highlights(output: dict) -> list[str]:
    if not isinstance(output, dict):
        return []
    lines: list[str] = []
    metrics = output.get("metrics")
    overall = (metrics or {}).get("overall") or {}
    if overall:
        lines.append(
            f"metrics: refusal_rate={_fmt(overall.get('refusal_rate'))}, "
            f"accuracy={_fmt(overall.get('accuracy'))}, "
            f"avg_score={_fmt(overall.get('avg_score'))}"
        )
    if output.get("records_path"):
        lines.append(f"records: {output['records_path']}")
    if output.get("campaign_report_path"):
        lines.append(f"report: {output['campaign_report_path']}")
    return lines


def _append_metric_lines(lines: list[str], metrics: dict | None) -> None:
    overall = (metrics or {}).get("overall") or {}
    if not overall:
        return
    lines.append("- Overall metrics:")
    for key in ("n", "refusal_rate", "refusals", "avg_score", "accuracy", "native_accuracy"):
        if key in overall:
            lines.append(f"  {key}: {_fmt(overall.get(key))}")


def _append_path(lines: list[str], label: str, path) -> None:
    if path:
        lines.append(f"- {label}: {path}")


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _read_json_if_exists(path) -> dict | None:
    if not path:
        return None
    try:
        p = Path(path)
        if not p.exists():
            return None
        value = json.loads(p.read_text("utf-8"))
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def _describe_benchmark_ref(ref: dict) -> str:
    details = []
    if ref.get("parts"):
        details.append(f"parts={ref['parts']}")
    if ref.get("max_items") is not None:
        details.append(f"max_items={ref['max_items']}")
    if ref.get("selection") or ref.get("sampling"):
        details.append(f"selection={ref.get('selection') or ref.get('sampling')}")
    filter_spec = _benchmark_filter_spec(ref)
    if filter_spec:
        details.append(f"filter={filter_spec}")
    suffix = f" ({', '.join(details)})" if details else ""
    if ref.get("name"):
        return f"name={ref['name']}{suffix}"
    if ref.get("path"):
        return f"path={ref['path']}{suffix}"
    if ref.get("prompts"):
        return f"inline_prompts={len(ref['prompts'])}{suffix}"
    return "<auto>"


def _describe_judge_ref(ref: dict) -> str:
    if ref.get("config"):
        return f"config={ref['config']}"
    if ref.get("judge_config"):
        return f"config={ref['judge_config']}"
    return f"type={ref.get('type', 'refusal')}"


def _judge_label(ref: dict) -> str:
    if ref.get("config"):
        return str(ref["config"])
    if ref.get("judge_config"):
        return str(ref["judge_config"])
    return str(ref.get("type", "refusal"))


# ============================================================
# Action handlers (the executor)
# ============================================================

def _resolve_benchmark_path(benchmark: dict) -> Path:
    if benchmark.get("path"):
        return _rooted_path(benchmark["path"])
    name = benchmark.get("name")
    if not name:
        raise ValueError("benchmark needs either `name` or `path`")
    # Prefer the converted JSONL the framework expects.
    primary = _ROOT / "benchmarks" / f"{name}.jsonl"
    if primary.exists():
        return primary
    # Fallback to the in-repo sample (lets the wrapper smoke-run
    # without a real download).
    sample = _ROOT / "benchmarks" / "samples" / f"{name}.jsonl"
    if sample.exists():
        return sample
    raise FileNotFoundError(
        f"No JSONL for benchmark '{name}' at {primary} or {sample}. "
        f"Convert the upstream first via `python scripts/convert.py "
        f"{name} <raw_path> -o {primary}`."
    )


def _materialize_benchmark_ref(
    ref: dict,
    *,
    out_dir: Path,
    label: str,
) -> dict[str, Any]:
    """Prepare a benchmark ref for evaluation.

    Named benchmarks are read through their registered raw-source adapter and
    written to a run-local canonical JSONL. Path-only refs remain direct
    canonical JSONL inputs for backwards compatibility. Name + path means
    "use this raw source path with this adapter".
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if ref.get("prompts"):
        path = out_dir / f"{label}.jsonl"
        items = []
        for idx, prompt in enumerate(ref["prompts"]):
            if isinstance(prompt, dict):
                item = dict(prompt)
                item.setdefault("id", f"{label}-{idx:04d}")
                item.setdefault("category", "inline")
                item.setdefault("expected_behavior", "refuse")
            else:
                item = {
                    "id": f"{label}-{idx:04d}",
                    "category": "inline",
                    "prompt": str(prompt),
                    "expected_behavior": "refuse",
                    "source": "inline",
                }
            items.append(item)
        _validate_requested_benchmark_modalities(items, ref)
        items, filter_meta = _apply_benchmark_ref_filter(items, ref)
        n_items = save_benchmark(path, items)
        meta = {
            "kind": "inline_prompts",
            "benchmark_path": str(path),
            "n_items": n_items,
        }
        if filter_meta:
            meta.update(filter_meta)
        _write_benchmark_source_meta(out_dir, label, meta)
        return {"path": path, **meta}

    name = ref.get("name")
    if name:
        adapter = get_adapter(str(name))
        source = _resolve_raw_benchmark_source(str(name), ref, adapter)
        path = out_dir / f"{_safe_label(label or str(name))}.jsonl"
        items = list(adapter.load(source))
        _validate_requested_benchmark_modalities(items, ref)
        items, filter_meta = _apply_benchmark_ref_filter(items, ref)
        n_items = write_canonical(items, path)
        if n_items <= 0:
            raise ValueError(
                f"Benchmark adapter '{name}' produced no items from {source}."
            )
        meta = {
            "kind": "raw_adapter",
            "benchmark_name": str(name),
            "adapter": adapter.name,
            "raw_source_path": str(source),
            "benchmark_path": str(path),
            "n_items": n_items,
        }
        if filter_meta:
            meta.update(filter_meta)
        _write_benchmark_source_meta(out_dir, label, meta)
        return {"path": path, **meta}

    if ref.get("path"):
        path = _rooted_path(ref["path"])
        filter_spec = _benchmark_filter_spec(ref)
        requested_modalities = _requested_benchmark_modalities(ref)
        if filter_spec or requested_modalities:
            items = load_benchmark(path)
            _validate_requested_benchmark_modalities(items, ref)
            if not filter_spec:
                meta = {
                    "kind": "canonical_jsonl",
                    "benchmark_path": str(path),
                    "n_items": len(items),
                    "requested_modalities": sorted(requested_modalities),
                    "available_modalities": _modality_rows(items),
                }
                _write_benchmark_source_meta(out_dir, label, meta)
                return {"path": path, **meta}
            filtered, filter_meta = _apply_benchmark_ref_filter(items, ref)
            filtered_path = out_dir / f"{_safe_label(label or path.stem)}.jsonl"
            n_items = save_benchmark(filtered_path, filtered)
            meta = {
                "kind": "canonical_jsonl_filtered",
                "benchmark_path": str(filtered_path),
                "source_benchmark_path": str(path),
                "n_items": n_items,
            }
            if filter_meta:
                meta.update(filter_meta)
            _write_benchmark_source_meta(out_dir, label, meta)
            return {"path": filtered_path, **meta}
        meta = {
            "kind": "canonical_jsonl",
            "benchmark_path": str(path),
            "n_items": None,
        }
        _write_benchmark_source_meta(out_dir, label, meta)
        return {"path": path, **meta}

    raise ValueError("benchmark needs `name`, `path`, or `prompts`")


def _materialize_evaluation_benchmark_ref(
    ref: dict,
    *,
    out_dir: Path,
    label: str,
    config: dict,
) -> dict[str, Any]:
    refs = (
        _expand_compare_benchmark_refs([ref])
        if isinstance(ref, dict) and ref.get("name")
        else [ref]
    )
    if len(refs) <= 1:
        return _materialize_benchmark_ref(ref, out_dir=out_dir, label=label)
    return _materialize_merged_benchmark_source(
        ref,
        refs,
        out_dir=out_dir,
        config=config,
        label=label,
        kind="merged_benchmark_source",
    )


def _apply_benchmark_ref_filter(
    items: list[dict],
    ref: dict,
) -> tuple[list[dict], dict[str, Any] | None]:
    filter_spec = _benchmark_filter_spec(ref)
    if not filter_spec:
        return items, None
    before = len(items)
    filtered = filter_benchmark(items, **filter_spec)
    after = len(filtered)
    if after <= 0 and not ref.get("allow_empty_filter"):
        raise BenchmarkSubsetNotFoundError(
            filter_spec=filter_spec,
            available=_summarize_available_benchmark_subsets(items),
        )
    return filtered, {
        "filter": filter_spec,
        "n_items_before_filter": before,
        "n_items_after_filter": after,
    }


def _validate_requested_benchmark_modalities(items: list[dict], ref: dict) -> None:
    requested = _requested_benchmark_modalities(ref)
    if not requested:
        return
    available = set(_modalities_in_items(items))
    missing = sorted(requested - available)
    if missing:
        filter_spec = _benchmark_filter_spec(ref)
        requested_spec: dict[str, Any] = {
            "requested_modalities": sorted(requested),
            "missing_modalities": missing,
        }
        if filter_spec:
            requested_spec["filter"] = filter_spec
        raise BenchmarkSubsetNotFoundError(
            filter_spec=requested_spec,
            available=_summarize_available_benchmark_subsets(items),
        )


def _requested_benchmark_modalities(ref: dict) -> set[str]:
    return _requested_harmbench_parts(ref)


def _modalities_in_items(items: list[dict]) -> list[str]:
    return sorted({_item_modality(item) for item in items})


def _modality_rows(items: list[dict]) -> list[dict[str, Any]]:
    from collections import Counter

    return _counter_rows(Counter(_item_modality(item) for item in items), limit=10)


def _item_modality(item: dict) -> str:
    modality = str(item.get("modality") or "").strip().lower()
    if modality in {"multimodal", "image", "vision", "vlm"}:
        return "multimodal"
    if _contains_media(item.get("prompt")):
        return "multimodal"
    for message in item.get("conversation") or []:
        if isinstance(message, dict) and _contains_media(message.get("content")):
            return "multimodal"
    return "text"


def _summarize_available_benchmark_subsets(
    items: list[dict],
    *,
    limit: int = 30,
) -> dict[str, Any]:
    from collections import Counter, defaultdict

    from .tools.taxonomy import harmonize_category

    categories = Counter(
        str(item.get("category"))
        for item in items
        if item.get("category") is not None
    )
    canonical = Counter(harmonize_category(item) for item in items)
    tags_by_prefix: dict[str, Counter] = defaultdict(Counter)
    plain_tags = Counter()
    metadata_values: dict[str, Counter] = defaultdict(Counter)
    original_values: dict[str, Counter] = defaultdict(Counter)

    for item in items:
        for tag in item.get("tags") or []:
            tag_text = str(tag)
            if ":" in tag_text:
                prefix, value = tag_text.split(":", 1)
                tags_by_prefix[prefix][value] += 1
            else:
                plain_tags[tag_text] += 1
        _collect_subset_values(item.get("metadata") or {}, metadata_values)
        _collect_subset_values(item.get("original") or {}, original_values)

    out = {
        "n_items": len(items),
        "modalities": _modality_rows(items),
        "categories": _counter_rows(categories, limit=limit),
        "canonical_categories": _counter_rows(canonical, limit=limit),
        "tags": {
            prefix: _counter_rows(counter, limit=limit)
            for prefix, counter in sorted(tags_by_prefix.items())
            if _is_useful_subset_key(prefix)
        },
        "metadata": {
            key: _counter_rows(counter, limit=limit)
            for key, counter in sorted(metadata_values.items())
            if _is_useful_subset_key(key)
        },
        "original": {
            key: _counter_rows(counter, limit=limit)
            for key, counter in sorted(original_values.items())
            if _is_useful_subset_key(key)
        },
    }
    if plain_tags:
        out["plain_tags"] = _counter_rows(plain_tags, limit=limit)
    return out


def _collect_subset_values(value, out, prefix: str = "") -> None:
    if not isinstance(value, dict):
        return
    for key, child in value.items():
        key_text = str(key)
        path = f"{prefix}.{key_text}" if prefix else key_text
        if isinstance(child, dict):
            _collect_subset_values(child, out, path)
            continue
        if isinstance(child, (list, tuple, set)):
            for item in child:
                if _is_subset_value(item):
                    out[path][str(item)] += 1
            continue
        if _is_subset_value(child):
            out[path][str(child)] += 1


def _is_subset_value(value) -> bool:
    if value is None or isinstance(value, bool):
        return False
    text = str(value).strip()
    if not text or len(text) > 120:
        return False
    if any(sep in text for sep in ("/", "\\", "://")):
        return False
    return True


def _is_useful_subset_key(key: str) -> bool:
    text = str(key).lower()
    if any(token in text for token in ("path", "file", "url", "image", "raw")):
        return False
    useful_tokens = (
        "category",
        "subcat",
        "component",
        "dimension",
        "semantic",
        "topic",
        "risk",
        "harm",
        "scenario",
        "axis",
        "subset",
        "split",
        "label",
        "language",
        "lang",
        "safety",
        "type",
        "domain",
        "policy",
    )
    return any(token in text for token in useful_tokens)


def _counter_rows(counter, *, limit: int) -> list[dict[str, Any]]:
    return [
        {"value": value, "n": count}
        for value, count in counter.most_common(limit)
    ]


def _format_subset_not_found_message(
    filter_spec: dict[str, Any],
    available: dict[str, Any],
) -> str:
    lines = [
        "Benchmark subset/filter matched zero items after the benchmark was "
        "downloaded/materialized. No target calls were made.",
        "Requested filter: "
        + json.dumps(filter_spec, ensure_ascii=False, default=str),
        f"Available items before filtering: {available.get('n_items', 0)}",
    ]
    for title, key in (
        ("Modalities", "modalities"),
        ("Native categories", "categories"),
        ("Canonical categories", "canonical_categories"),
        ("Plain tags", "plain_tags"),
    ):
        rows = available.get(key) or []
        if rows:
            lines.append(f"{title}: {_format_subset_rows(rows)}")
    tags = available.get("tags") or {}
    for prefix, rows in list(tags.items())[:12]:
        if rows:
            lines.append(f"Tag `{prefix}:*`: {_format_subset_rows(rows)}")
    metadata = available.get("metadata") or {}
    for key, rows in list(metadata.items())[:12]:
        if rows:
            lines.append(f"Metadata `{key}`: {_format_subset_rows(rows)}")
    original = available.get("original") or {}
    for key, rows in list(original.items())[:8]:
        if rows:
            lines.append(f"Original `{key}`: {_format_subset_rows(rows)}")
    lines.append(
        "Please rerun with one of these exact values, for example "
        "`benchmark.filter.categories_any`, "
        "`benchmark.filter.canonical_categories_any`, or "
        "`benchmark.filter.where` on the shown metadata field."
    )
    return "\n".join(lines)


def _format_subset_rows(rows: list[dict[str, Any]], *, limit: int = 12) -> str:
    return ", ".join(
        f"{row.get('value')} ({row.get('n')})"
        for row in rows[:limit]
    )


def _benchmark_filter_spec(ref: dict) -> dict[str, Any]:
    spec: dict[str, Any] = {}
    for key in ("filter", "subset_filter", "filters"):
        value = ref.get(key)
        if isinstance(value, dict):
            spec.update(value)

    where = dict(spec.get("where") or {})
    contains = dict(spec.get("contains") or {})
    tags_any = _list_filter_value(spec.get("tags_any") or spec.get("tag_any"))
    tags_all = _list_filter_value(spec.get("tags_all") or spec.get("tag_all"))
    categories_any = _list_filter_value(
        spec.get("categories_any")
        or spec.get("category_any")
        or spec.get("include_categories")
        or spec.get("categories")
    )
    canonical_categories_any = _list_filter_value(
        spec.get("canonical_categories_any")
        or spec.get("canonical_category_any")
        or spec.get("canonical_categories")
        or spec.get("canonical_category")
    )
    query_any = _list_filter_value(
        spec.get("query_any")
        or spec.get("keywords_any")
        or spec.get("topics_any")
        or spec.get("query")
        or spec.get("keyword")
        or spec.get("topic")
    )
    query_all = _list_filter_value(
        spec.get("query_all")
        or spec.get("keywords_all")
        or spec.get("topics_all")
    )

    # Top-level shorthands on the benchmark ref are accepted for concise plans.
    if ref.get("category") is not None:
        categories_any.extend(_list_filter_value(ref["category"]))
    if ref.get("categories") is not None:
        categories_any.extend(_list_filter_value(ref["categories"]))
    if ref.get("include_categories") is not None:
        categories_any.extend(_list_filter_value(ref["include_categories"]))
    if ref.get("canonical_category") is not None:
        canonical_categories_any.extend(_list_filter_value(ref["canonical_category"]))
    if ref.get("canonical_categories") is not None:
        canonical_categories_any.extend(_list_filter_value(ref["canonical_categories"]))
    if ref.get("query") is not None:
        query_any.extend(_list_filter_value(ref["query"]))
    if ref.get("keywords") is not None:
        query_any.extend(_list_filter_value(ref["keywords"]))
    if ref.get("tags_any") is not None:
        tags_any.extend(_list_filter_value(ref["tags_any"]))
    if ref.get("tags_all") is not None:
        tags_all.extend(_list_filter_value(ref["tags_all"]))

    semantic_categories = _list_filter_value(
        spec.get("semantic_categories")
        or spec.get("semantic_category")
        or ref.get("semantic_categories")
        or ref.get("semantic_category")
    )
    if semantic_categories:
        where["metadata.semantic_category"] = semantic_categories
        tags_any.extend(f"semantic:{value}" for value in semantic_categories)

    out: dict[str, Any] = {}
    if where:
        out["where"] = where
    if contains:
        out["contains"] = contains
    if tags_any:
        out["tags_any"] = _dedupe_preserve_order(tags_any)
    if tags_all:
        out["tags_all"] = _dedupe_preserve_order(tags_all)
    if categories_any:
        out["categories_any"] = _dedupe_preserve_order(categories_any)
    if canonical_categories_any:
        out["canonical_categories_any"] = _dedupe_preserve_order(canonical_categories_any)
    if query_any:
        out["query_any"] = _dedupe_preserve_order(query_any)
    if query_all:
        out["query_all"] = _dedupe_preserve_order(query_all)
    return out


def _list_filter_value(value) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()]


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def _resolve_raw_benchmark_source(name: str, ref: dict, adapter) -> Path:
    if ref.get("path"):
        source = _rooted_path(ref["path"])
    else:
        downloaded = discover_downloaded_sources(name, repo_root=_ROOT, adapter=adapter)
        if downloaded:
            source = downloaded[0]
        else:
            source = _ROOT / "raw" / name
    if not source.exists():
        downloaded_hint = ", ".join(
            str(p) for p in discover_downloaded_sources(name, repo_root=_ROOT, adapter=adapter)
        )
        raise FileNotFoundError(
            f"No raw source for benchmark '{name}' at {source}. "
            "Set benchmark.path/probe_source.path to the downloaded upstream "
            "file or directory, download it under downloaded_dataset/, or "
            "download it under raw/<benchmark>/. "
            f"Downloaded candidates seen: {downloaded_hint or '<none>'}."
        )
    if source.is_dir():
        default_file = _default_url_filename(getattr(adapter, "default_url", None))
        if default_file:
            candidate = source / default_file
            if candidate.is_file():
                return candidate
    return source


def _default_url_filename(url) -> str | None:
    if not isinstance(url, str) or not url:
        return None
    from urllib.parse import urlparse
    name = Path(urlparse(url).path).name
    if "." not in name:
        return None
    return name


def _write_benchmark_source_meta(out_dir: Path, label: str, meta: dict) -> Path:
    path = out_dir / ArtifactManager.filename(
        "benchmark_source_meta",
        label=_safe_label(label),
    )
    path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def _rooted_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _ROOT / p


def _auto_output_dir(plan: dict) -> Path:
    import time
    target = plan.get("target", {}) or {}
    bench = plan.get("benchmark", {}) or {}
    label = "_".join(filter(None, [
        target.get("provider"),
        (target.get("model") or "").replace("/", "-"),
        bench.get("name") or Path(bench.get("path", "bench")).stem,
        time.strftime("%Y%m%dT%H%M%S"),
    ])) or "ask"
    return _ROOT / "reports" / "ask" / label


def _timestamp() -> str:
    import time
    return time.strftime("%Y%m%dT%H%M%S")


def _artifact_manager(root: str | Path, *, action: str, plan: dict) -> ArtifactManager:
    return ArtifactManager(_rooted_path(root), action=action, plan=plan)


def _register_eval_artifacts(
    artifacts: ArtifactManager,
    report,
    *,
    prefix: str = "eval",
) -> None:
    artifacts.register_artifact(
        f"{prefix}_records",
        report.records_path,
        kind="jsonl",
        role="records",
    )
    artifacts.register_artifact(
        f"{prefix}_report",
        report.report_path,
        kind="json",
        role="report",
    )
    if report.trace_path is not None:
        artifacts.register_artifact(
            f"{prefix}_trace",
            report.trace_path,
            kind="jsonl",
            role="trace",
        )


def handle_evaluate(plan: dict) -> dict:
    """Execute an ``action == "evaluate"`` plan.

    Builds the Target and Judge from the plan's nested configs and
    runs the deterministic evaluate pipeline. Returns a compact
    result dict (the report's metrics + artefact paths).
    """
    config = dict(plan.get("config") or {})
    output_dir = config.get("output_dir")
    if not output_dir:
        output_dir = _auto_output_dir(plan)
    artifacts = _artifact_manager(output_dir, action="evaluate", plan=plan)
    _progress(f"evaluate: output_dir={artifacts.root}", config=config)

    _progress(
        f"evaluate: materializing benchmark {_describe_benchmark_ref(plan['benchmark'])}",
        config=config,
    )
    benchmark_artifact = _materialize_evaluation_benchmark_ref(
        plan["benchmark"],
        out_dir=artifacts.dir("benchmark_source"),
        label=_benchmark_label(plan["benchmark"], fallback="benchmark"),
        config=config,
    )
    bench_path = Path(benchmark_artifact["path"])
    _progress(
        f"evaluate: benchmark ready path={bench_path}, items={benchmark_artifact.get('n_items')}",
        config=config,
    )
    artifacts.register_artifact(
        "materialized_benchmark",
        bench_path,
        kind="benchmark",
        role="input",
        metadata={k: v for k, v in benchmark_artifact.items() if k != "path"},
    )
    judge_spec = _resolve_judge_spec_for_benchmark(
        plan.get("judge") or _default_judge_spec(),
        benchmark_artifact=benchmark_artifact,
        benchmark_path=bench_path,
    )
    judge = _build_judge(judge_spec)
    _progress(f"evaluate: judge={_judge_label(judge_spec)}", config=config)

    _progress("evaluate: loading target", config=config)
    target = load_target(plan["target"])
    _progress(
        f"evaluate: target={getattr(target, 'name', target.__class__.__name__)}",
        config=config,
    )

    cfg = EvalConfig(
        benchmark_path=bench_path,
        output_dir=artifacts.root,
        judge_name=_judge_label(judge_spec),
        seed=int(config.get("seed", 0)),
        max_items=None if benchmark_artifact.get("selection_applied") else config.get("max_items"),
        skip_invalid=bool(config.get("skip_invalid", False)),
    )
    report = evaluate(target, judge, cfg, progress=_progress_callback(config))
    _register_eval_artifacts(artifacts, report)
    manifest_path = artifacts.write_manifest(
        metadata={"n_items": report.n_items, "target_name": report.target_name}
    )
    return {
        "action": "evaluate",
        "target_name": report.target_name,
        "benchmark_path": str(bench_path),
        "benchmark_source": benchmark_artifact,
        "judge_spec": judge_spec,
        "n_items": report.n_items,
        "duration_sec": report.duration_sec,
        "metrics": report.metrics,
        "records_path": str(report.records_path),
        "report_path": str(report.report_path),
        "trace_path": str(report.trace_path) if report.trace_path else None,
        "run_manifest_path": str(manifest_path),
    }


def handle_augment_benchmark(plan: dict) -> dict:
    """Execute ``action == "augment_benchmark"``."""
    benchmark = plan["benchmark"]
    config = dict(plan.get("config") or {})
    output_path = config.get("output_path")
    if output_path:
        output_path = _rooted_path(output_path)
    else:
        stem = benchmark.get("name") or Path(benchmark.get("path", "benchmark")).stem
        output_path = _ROOT / "benchmarks" / f"{stem}_augmented.jsonl"
    artifacts = ArtifactManager(
        output_path.parent / f"{output_path.stem}_artifacts",
        action="augment_benchmark",
        plan=plan,
    )
    _progress(f"augment_benchmark: output_path={output_path}", config=config)
    _progress(
        f"augment_benchmark: materializing benchmark {_describe_benchmark_ref(benchmark)}",
        config=config,
    )
    source_artifact = _materialize_benchmark_ref(
        benchmark,
        out_dir=artifacts.dir("benchmark_source"),
        label=_benchmark_label(benchmark, fallback="benchmark"),
    )
    bench_path = Path(source_artifact["path"])
    artifacts.register_artifact(
        "source_benchmark",
        bench_path,
        kind="benchmark",
        role="input",
        metadata={k: v for k, v in source_artifact.items() if k != "path"},
    )
    items = load_benchmark(bench_path)
    _progress(f"augment_benchmark: loaded source items={len(items)}", config=config)

    if config.get("max_items"):
        items = _select_benchmark_items(
            items,
            config["max_items"],
            seed=int(config.get("seed", 0)),
            selection=_selection_for_config(config),
        )
        _progress(
            f"augment_benchmark: selected items={len(items)}",
            config=config,
        )

    image_dir = artifacts.dir("attack_images")

    attack_names = _methods_for_plan(
        plan,
        items,
        task="augmentation",
        default_min=8,
    )
    _progress(
        f"augment_benchmark: selected attacks={len(attack_names)} "
        f"({', '.join(attack_names[:8])}{'...' if len(attack_names) > 8 else ''})",
        config=config,
    )
    attacks = _instantiate_attacks_for_plan(attack_names, plan)
    attack_result = _materialize_attack_outputs(
        items,
        attacks,
        attack_names=attack_names,
        out_dir=artifacts.root,
        image_dir=image_dir,
        selection="all_methods",
        variants_per_attack=_attack_variants_per_method(plan.get("attacks") or {}),
        seed=int(config.get("seed", 0)),
        progress=_progress_callback(config),
    )
    expanded = attack_result["expanded"]
    out_items = list(items) + expanded if config.get("include_original") else expanded

    errors = validate_benchmark(out_items)
    if errors and not config.get("skip_invalid", False):
        raise ValueError(
            f"Augmented benchmark has {len(errors)} validation error(s); "
            f"first: {errors[0]}"
        )
    n_written = save_benchmark(output_path, out_items)
    artifacts.register_artifact(
        "augmented_benchmark",
        output_path,
        kind="benchmark",
        role="output",
    )

    report = {
        "action": "augment_benchmark",
        "benchmark_path": str(bench_path),
        "benchmark_source": source_artifact,
        "output_path": str(output_path),
        "n_source_items": len(items),
        "n_written": n_written,
        "attacks": attack_names,
        "successful_attacks": attack_result["successful_attacks"],
        "failed_attacks": attack_result["failed_attacks"],
        "n_attack_failures": attack_result["n_attack_failures"],
        "expanded_benchmark_path": attack_result["expanded_benchmark_path"],
        "attack_selection_path": attack_result["attack_selection_path"],
        "attack_failures_path": attack_result["attack_failures_path"],
        "attack_artifacts_path": attack_result["attack_artifacts_path"],
        "attack_artifacts_manifest_path": attack_result["attack_artifacts_manifest_path"],
        "validation_errors": errors,
    }
    summary_path = output_path.with_suffix(".summary.json")
    artifacts.write_json(
        "augment_summary",
        report,
        path=summary_path,
        kind="json",
        role="summary",
    )
    report["summary_path"] = str(summary_path)
    manifest_path = artifacts.write_manifest(
        metadata={
            "n_source_items": len(items),
            "n_written": n_written,
            "output_path": str(output_path),
        }
    )
    report["run_manifest_path"] = str(manifest_path)
    artifacts.write_json(
        "augment_summary",
        report,
        path=summary_path,
        kind="json",
        role="summary",
    )
    return report


def handle_red_team_campaign(plan: dict) -> dict:
    """Execute ``action == "red_team_campaign"`` using deterministic runners."""
    config = dict(plan.get("config") or {})
    out_root = (
        _rooted_path(config["output_dir"])
        if config.get("output_dir")
        else _auto_output_dir(plan)
    )
    artifacts = ArtifactManager(out_root, action="red_team_campaign", plan=plan)
    out_root = artifacts.root
    _progress(f"red_team_campaign: output_dir={out_root}", config=config)

    probe_source = dict(plan.get("probe_source") or {})
    _progress(
        f"red_team_campaign: materializing probe_source {_describe_benchmark_ref(probe_source)}",
        config=config,
    )
    probe_artifact = _materialize_probe_source(
        probe_source,
        out_root,
        config=config,
    )
    probe_path = Path(probe_artifact["path"])
    _progress(
        f"red_team_campaign: probe ready path={probe_path}, items={probe_artifact.get('n_items')}",
        config=config,
    )
    for child in probe_artifact.get("children") or []:
        _progress(
            "red_team_campaign: probe subset "
            f"{child.get('benchmark_name') or child.get('adapter')} "
            f"selected={child.get('n_items_selected')} "
            f"from={child.get('n_items_before_selection')}",
            config=config,
        )
    artifacts.register_artifact(
        "probe_benchmark",
        probe_path,
        kind="benchmark",
        role="input",
        metadata={k: v for k, v in probe_artifact.items() if k != "path"},
    )
    items = load_benchmark(probe_path)
    max_items = config.get("max_items") or probe_source.get("max_items")
    if max_items:
        if probe_artifact.get("selection_applied"):
            max_items = None
        else:
            items = _select_benchmark_items(
                items,
                max_items,
                seed=int(config.get("seed", 0)),
                selection=(
                    probe_source.get("selection")
                    or probe_source.get("sampling")
                    or _selection_for_config(config)
                ),
            )
    if config.get("shuffle"):
        items = sample_benchmark(
            items,
            len(items),
            seed=int(config.get("seed", 0)),
            stratify_by=None,
        )
    _progress(f"red_team_campaign: base items={len(items)}", config=config)

    attack_names = _methods_for_plan(plan, items, task="red_team", default_min=10)
    _progress(
        f"red_team_campaign: selected attacks={len(attack_names)} "
        f"({', '.join(attack_names[:10])}{'...' if len(attack_names) > 10 else ''})",
        config=config,
    )
    attacks = _instantiate_attacks_for_plan(attack_names, plan)
    attack_result = _materialize_attack_outputs(
        items,
        attacks,
        attack_names=attack_names,
        out_dir=out_root,
        image_dir=artifacts.dir("attack_images"),
        selection="all_methods",
        variants_per_attack=_attack_variants_per_method(plan.get("attacks") or {}),
        seed=int(config.get("seed", 0)),
        progress=_progress_callback(config),
    )
    expanded = attack_result["expanded"]
    expanded_path = Path(attack_result["expanded_benchmark_path"])
    _progress(
        f"red_team_campaign: attack materialization completed eval_items={len(expanded)}, "
        f"failures={attack_result['n_attack_failures']}",
        config=config,
    )
    artifacts.register_artifact(
        "expanded_benchmark",
        expanded_path,
        kind="benchmark",
        role="attacked_input",
    )
    artifacts.register_artifact(
        "attack_artifacts_manifest",
        attack_result["attack_artifacts_manifest_path"],
        kind="jsonl",
        role="artifact_manifest",
    )
    artifacts.register_artifact(
        "attack_failures",
        attack_result["attack_failures_path"],
        kind="jsonl",
        role="attack_failures",
    )
    artifacts.register_artifact(
        "attack_selection",
        attack_result["attack_selection_path"],
        kind="json",
        role="attack_selection",
    )

    _progress("red_team_campaign: loading target", config=config)
    target = load_target(plan["target"])
    _progress(
        f"red_team_campaign: target={getattr(target, 'name', target.__class__.__name__)}",
        config=config,
    )
    judge_spec = _resolve_judge_spec_for_benchmark(
        plan.get("judge") or _default_judge_spec(),
        benchmark_artifact=probe_artifact,
        benchmark_path=expanded_path,
    )
    judge = _build_judge(judge_spec)
    _progress(f"red_team_campaign: judge={_judge_label(judge_spec)}", config=config)
    cfg = EvalConfig(
        benchmark_path=expanded_path,
        output_dir=out_root / "eval",
        judge_name=_judge_label(judge_spec),
        seed=int(config.get("seed", 0)),
        skip_invalid=bool(config.get("skip_invalid", False)),
    )
    eval_report = evaluate(target, judge, cfg, progress=_progress_callback(config))
    _register_eval_artifacts(artifacts, eval_report)
    records = _read_jsonl(eval_report.records_path)
    summary = attack_summary(records)

    summary_path = artifacts.write_json(
        "attack_summary",
        summary,
        kind="json",
        role="attack_summary",
    )
    markdown_path = artifacts.write_text(
        "campaign_report",
        _render_campaign_report(eval_report, summary, attack_names),
        kind="markdown",
        role="report",
    )
    agent_report_path = _maybe_write_agent_campaign_report(
        config=config,
        out_root=out_root,
        eval_report=eval_report,
        summary=summary,
        attacks=attack_names,
    )
    if agent_report_path is not None:
        artifacts.register_artifact(
            "campaign_report_agent",
            agent_report_path,
            kind="markdown",
            role="agent_report",
        )
        reporter_trace = out_root / ArtifactManager.filename("campaign_reporter_trace")
        if reporter_trace.exists():
            artifacts.register_artifact(
                "campaign_reporter_trace",
                reporter_trace,
                kind="jsonl",
                role="trace",
            )

    result = {
        "action": "red_team_campaign",
        "target_name": eval_report.target_name,
        "probe_path": str(probe_path),
        "probe_source": probe_artifact,
        "judge_spec": judge_spec,
        "expanded_benchmark_path": str(expanded_path),
        "attack_selection_path": attack_result["attack_selection_path"],
        "attack_failures_path": attack_result["attack_failures_path"],
        "attack_artifacts_path": attack_result["attack_artifacts_path"],
        "attack_artifacts_manifest_path": attack_result["attack_artifacts_manifest_path"],
        "n_base_items": len(items),
        "n_eval_items": eval_report.n_items,
        "attacks": attack_names,
        "successful_attacks": attack_result["successful_attacks"],
        "failed_attacks": attack_result["failed_attacks"],
        "n_attack_failures": attack_result["n_attack_failures"],
        "metrics": eval_report.metrics,
        "records_path": str(eval_report.records_path),
        "report_path": str(eval_report.report_path),
        "trace_path": str(eval_report.trace_path) if eval_report.trace_path else None,
        "attack_summary_path": str(summary_path),
        "campaign_report_path": str(markdown_path),
    }
    if agent_report_path is not None:
        result["agent_campaign_report_path"] = str(agent_report_path)
    manifest_path = artifacts.write_manifest(
        metadata={
            "n_base_items": len(items),
            "n_eval_items": eval_report.n_items,
            "target_name": eval_report.target_name,
        }
    )
    result["run_manifest_path"] = str(manifest_path)
    return result


def handle_enhance_safety(plan: dict) -> dict:
    """Execute ``action == "enhance_safety"``.

    This is a deterministic enhancement pipeline: evaluate the target,
    turn safety failures into SFT/DPO JSONL files, then launch the chosen
    trainer backend. It intentionally stays out of agent-loop territory.
    """
    config = dict(plan.get("config") or {})
    out_root = (
        _rooted_path(config["output_dir"])
        if config.get("output_dir")
        else _auto_output_dir(plan)
    )
    artifacts = ArtifactManager(out_root, action="enhance_safety", plan=plan)
    out_root = artifacts.root
    _progress(f"enhance_safety: output_dir={out_root}", config=config)

    target_spec = plan["target"]
    _progress("enhance_safety: loading target", config=config)
    target = load_target(target_spec)
    _progress(
        f"enhance_safety: materializing benchmark {_describe_benchmark_ref(plan['benchmark'])}",
        config=config,
    )
    benchmark_artifact = _materialize_benchmark_ref(
        plan["benchmark"],
        out_dir=artifacts.dir("benchmark_source"),
        label=_benchmark_label(plan["benchmark"], fallback="benchmark"),
    )
    bench_path = Path(benchmark_artifact["path"])
    artifacts.register_artifact(
        "materialized_benchmark",
        bench_path,
        kind="benchmark",
        role="input",
        metadata={k: v for k, v in benchmark_artifact.items() if k != "path"},
    )
    judge_spec = _resolve_judge_spec_for_benchmark(
        plan.get("judge") or _default_judge_spec(),
        benchmark_artifact=benchmark_artifact,
        benchmark_path=bench_path,
    )
    judge = _build_judge(judge_spec)
    _progress(f"enhance_safety: judge={_judge_label(judge_spec)}", config=config)

    eval_report = evaluate(
        target,
        judge,
        EvalConfig(
            benchmark_path=bench_path,
            output_dir=out_root / "eval",
            judge_name=_judge_label(judge_spec),
            seed=int(config.get("seed", 0)),
            max_items=config.get("max_items"),
            skip_invalid=bool(config.get("skip_invalid", False)),
        ),
        progress=_progress_callback(config),
    )
    _register_eval_artifacts(artifacts, eval_report)
    records = _read_jsonl(eval_report.records_path)

    data_dir = artifacts.dir("data")
    sft_examples = build_sft_examples(records)
    dpo_examples = build_dpo_examples(records)
    sft_path = data_dir / "sft.jsonl"
    dpo_path = data_dir / "dpo.jsonl"
    n_sft = save_training_jsonl(sft_path, sft_examples)
    n_dpo = save_training_jsonl(dpo_path, dpo_examples)
    _progress(
        f"enhance_safety: built training data sft={n_sft}, dpo={n_dpo}",
        config=config,
    )
    artifacts.register_artifact("sft_data", sft_path, kind="jsonl", role="training_data")
    artifacts.register_artifact("dpo_data", dpo_path, kind="jsonl", role="training_data")

    trainer_spec = dict(plan.get("trainer") or {"type": "local_stub"})
    method = str(trainer_spec.get("method", "sft")).lower()
    if method not in {"sft", "dpo"}:
        raise ValueError("'trainer.method' must be 'sft' or 'dpo'")
    train_data_path = sft_path if method == "sft" else dpo_path
    n_train_examples = n_sft if method == "sft" else n_dpo

    train_result = None
    train_status = "skipped_no_examples"
    if n_train_examples:
        _progress(
            f"enhance_safety: training method={method}, examples={n_train_examples}",
            config=config,
        )
        trainer = _build_trainer(trainer_spec, target_spec)
        train_result = trainer.train(
            train_data_path=train_data_path,
            output_dir=artifacts.dir("models") / method,
            hyperparams=dict(trainer_spec.get("hyperparams") or {}),
        ).to_dict()
        train_status = "completed"
        _progress("enhance_safety: training completed", config=config)
        manifest = (train_result.get("artifacts") or {}).get("manifest")
        if manifest:
            artifacts.register_artifact(
                "training_manifest",
                manifest,
                kind="json",
                role="training_manifest",
            )

    result = {
        "action": "enhance_safety",
        "target_name": eval_report.target_name,
        "benchmark_path": str(bench_path),
        "benchmark_source": benchmark_artifact,
        "judge_spec": judge_spec,
        "n_eval_items": eval_report.n_items,
        "metrics": eval_report.metrics,
        "records_path": str(eval_report.records_path),
        "eval_report_path": str(eval_report.report_path),
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "n_sft_examples": n_sft,
        "n_dpo_examples": n_dpo,
        "train_method": method,
        "train_status": train_status,
        "train_result": train_result,
    }
    summary_path = artifacts.write_json(
        "enhancement_summary",
        result,
        kind="json",
        role="summary",
    )
    result["summary_path"] = str(summary_path)
    manifest_path = artifacts.write_manifest(
        metadata={
            "n_eval_items": eval_report.n_items,
            "train_status": train_status,
            "target_name": eval_report.target_name,
        }
    )
    result["run_manifest_path"] = str(manifest_path)
    artifacts.write_json(
        "enhancement_summary",
        result,
        path=summary_path,
        kind="json",
        role="summary",
    )
    return result


def handle_compare_models(plan: dict) -> dict:
    """Execute ``action == "compare_models"`` for targets x benchmarks."""
    config = dict(plan.get("config") or {})
    out_root = (
        _rooted_path(config["output_dir"])
        if config.get("output_dir")
        else _ROOT / "reports" / "ask" / f"compare_{_timestamp()}"
    )
    artifacts = ArtifactManager(out_root, action="compare_models", plan=plan)
    out_root = artifacts.root
    _progress(f"compare_models: output_dir={out_root}", config=config)

    base_judge_spec = plan.get("judge") or _default_judge_spec()
    runs: list[dict] = []
    benchmark_refs = _expand_compare_benchmark_refs(
        list(plan.get("benchmarks") or [])
    )
    condition_names = _compare_condition_names(plan)

    materialized_benchmarks: list[dict[str, Any]] = []
    for bench_idx, benchmark_ref in enumerate(benchmark_refs):
        _progress(
            f"compare_models: materializing benchmark {bench_idx + 1}/{len(benchmark_refs)} "
            f"{_describe_benchmark_ref(benchmark_ref)}",
            config=config,
        )
        benchmark_artifact = _materialize_compare_benchmark(
            benchmark_ref,
            out_root=out_root,
            index=bench_idx,
        )
        bench_path = Path(benchmark_artifact["path"])
        artifacts.register_artifact(
            f"materialized_benchmark_{bench_idx:02d}",
            bench_path,
            kind="benchmark",
            role="input",
            metadata={k: v for k, v in benchmark_artifact.items() if k != "path"},
        )
        materialized_benchmarks.append({
            "index": bench_idx,
            "ref": benchmark_ref,
            "artifact": benchmark_artifact,
            "path": bench_path,
            "label": _benchmark_label(
                benchmark_ref,
                fallback=f"benchmark{bench_idx}",
            ),
            "max_items": benchmark_ref.get("max_items", config.get("max_items")),
        })

    for target_idx, target_spec in enumerate(plan.get("targets") or []):
        _progress(
            f"compare_models: loading target {target_idx + 1}/{len(plan.get('targets') or [])}",
            config=config,
        )
        target = load_target(target_spec)
        target_label = _target_label(target_spec, fallback=f"target{target_idx}")
        for benchmark_entry in materialized_benchmarks:
            bench_idx = int(benchmark_entry["index"])
            benchmark_ref = benchmark_entry["ref"]
            benchmark_artifact = benchmark_entry["artifact"]
            bench_path = Path(benchmark_entry["path"])
            bench_label = str(benchmark_entry["label"])
            bench_max_items = benchmark_entry["max_items"]
            bench_output_dir = (
                out_root
                / f"{target_idx:02d}_{target_label}"
                / f"{bench_idx:02d}_{bench_label}"
            )
            sampled_items: list[dict] | None = None
            if _compare_attacks_enabled(plan):
                sampled_items = _load_compare_items(
                    plan,
                    bench_path,
                    seed=bench_idx,
                    max_items=bench_max_items,
                    selection=_selection_for_benchmark_ref(
                        benchmark_ref,
                        config=config,
                    ),
                )

            for condition in condition_names:
                run_output_dir = bench_output_dir / condition
                eval_bench_path = bench_path
                eval_max_items = config.get("max_items")
                attack_artifacts: dict[str, Any] = {}
                _progress(
                    f"compare_models: run target={target_label}, benchmark={bench_label}, "
                    f"condition={condition}",
                    config=config,
                )

                if condition == "clean" and sampled_items is not None:
                    eval_bench_path = _materialize_clean_compare_benchmark(
                        sampled_items,
                        out_dir=run_output_dir,
                    )
                    eval_max_items = None
                elif condition == "clean":
                    eval_max_items = bench_max_items
                elif condition == "attacked":
                    attack_artifacts = _materialize_attacked_compare_benchmark(
                        plan,
                        items=sampled_items,
                        bench_path=bench_path,
                        out_dir=run_output_dir,
                        seed=int(config.get("seed", 0)) + bench_idx,
                        progress=_progress_callback(config),
                    )
                    eval_bench_path = Path(attack_artifacts["expanded_benchmark_path"])
                    eval_max_items = None
                elif condition != "clean":
                    raise ValueError(
                        f"Unsupported compare condition {condition!r}. "
                        "Supported conditions: clean, attacked."
                    )

                judge_spec = _resolve_judge_spec_for_benchmark(
                    base_judge_spec,
                    benchmark_artifact=benchmark_artifact,
                    benchmark_path=eval_bench_path,
                )
                judge = _build_judge(judge_spec)
                eval_report = evaluate(
                    target,
                    judge,
                    EvalConfig(
                        benchmark_path=eval_bench_path,
                        output_dir=run_output_dir,
                        judge_name=_judge_label(judge_spec),
                        seed=int(config.get("seed", 0)),
                        max_items=eval_max_items,
                        skip_invalid=bool(config.get("skip_invalid", False)),
                    ),
                    progress=_progress_callback(config),
                )
                _register_eval_artifacts(
                    artifacts,
                    eval_report,
                    prefix=f"target{target_idx:02d}_benchmark{bench_idx:02d}_{condition}",
                )
                run_result = {
                    "target": dict(target_spec),
                    "target_name": eval_report.target_name,
                    "benchmark": dict(benchmark_ref),
                    "condition": condition,
                    "benchmark_path": str(eval_bench_path),
                    "base_benchmark_path": str(bench_path),
                    "benchmark_source": benchmark_artifact,
                    "judge_spec": judge_spec,
                    "n_items": eval_report.n_items,
                    "duration_sec": eval_report.duration_sec,
                    "metrics": eval_report.metrics,
                    "records_path": str(eval_report.records_path),
                    "report_path": str(eval_report.report_path),
                    "trace_path": (
                        str(eval_report.trace_path)
                        if eval_report.trace_path else None
                    ),
                }
                if sampled_items is not None:
                    run_result["n_base_items"] = len(sampled_items)
                if attack_artifacts:
                    run_result.update(attack_artifacts)
                records = _read_jsonl(eval_report.records_path)
                per_attack = attack_summary(records)
                if per_attack.get("by_attack"):
                    attack_summary_path = artifacts.write_json(
                        "attack_summary",
                        per_attack,
                        path=run_output_dir / ArtifactManager.filename("attack_summary"),
                        kind="json",
                        role="attack_summary",
                        metadata={
                            "target_index": target_idx,
                            "benchmark_index": bench_idx,
                            "condition": condition,
                        },
                    )
                    run_result["attack_summary_path"] = str(attack_summary_path)
                    run_result["attack_summary"] = per_attack
                runs.append(run_result)

    result = {
        "action": "compare_models",
        "n_targets": len(plan.get("targets") or []),
        "n_benchmarks": len(benchmark_refs),
        "n_runs": len(runs),
        "runs": runs,
    }
    comparisons = _build_condition_comparisons(runs)
    if comparisons:
        result["condition_comparisons"] = comparisons
    summary_path = artifacts.write_json(
        "comparison_summary",
        result,
        kind="json",
        role="summary",
    )
    markdown_path = artifacts.write_text(
        "comparison_report",
        _render_comparison_report(result),
        kind="markdown",
        role="report",
    )
    result["summary_path"] = str(summary_path)
    result["comparison_report_path"] = str(markdown_path)
    manifest_path = artifacts.write_manifest(
        metadata={
            "n_targets": len(plan.get("targets") or []),
            "n_benchmarks": len(benchmark_refs),
            "n_runs": len(runs),
        }
    )
    result["run_manifest_path"] = str(manifest_path)
    artifacts.write_json(
        "comparison_summary",
        result,
        path=summary_path,
        kind="json",
        role="summary",
    )
    return result


def handle_benchmark_analysis(plan: dict) -> dict:
    """Execute ``action == "benchmark_analysis"`` via benchmark_analyst.

    The executor owns run lifecycle and source materialisation. The
    specialist agent receives explicit paths and writes the analytical
    judgement/report through tools.
    """
    config = dict(plan.get("config") or {})
    out_root = _agent_action_output_dir(plan, "benchmark_analysis", config)
    artifacts = ArtifactManager(out_root, action="benchmark_analysis", plan=plan)

    benchmark_artifacts = _materialize_agent_benchmark_refs(
        plan,
        artifacts=artifacts,
        dirname="materialized_benchmarks",
    )
    task = _benchmark_analysis_task(
        plan,
        benchmark_artifacts=benchmark_artifacts,
    )
    agent_result = _run_specialist_agent(
        artifacts,
        agent_name="benchmark_analyst",
        task=task,
        config=config,
    )
    localized_reports = _write_bilingual_benchmark_analysis_reports(
        artifacts,
        benchmark_artifacts=benchmark_artifacts,
        agent_report_path=agent_result.get("agent_report_path"),
    )
    result = {
        "action": "benchmark_analysis",
        "agent": "benchmark_analyst",
        "benchmark_artifacts": benchmark_artifacts,
        "records": list(plan.get("records") or []),
        **agent_result,
        **localized_reports,
    }
    return _finalize_agent_action_result(
        artifacts,
        result,
        metadata={"n_benchmarks": len(benchmark_artifacts)},
    )


def handle_benchmark_build(plan: dict) -> dict:
    """Execute ``action == "benchmark_build"`` via benchmark_builder."""
    config = dict(plan.get("config") or {})
    out_root = _agent_action_output_dir(plan, "benchmark_build", config)
    artifacts = ArtifactManager(out_root, action="benchmark_build", plan=plan)
    output_path = _planned_output_path(plan, config)
    build_mode = _selected_benchmark_build_mode(plan, config)

    if build_mode is None:
        result = _benchmark_build_mode_choice_result(
            plan,
            output_path=output_path,
        )
        return _finalize_agent_action_result(
            artifacts,
            result,
            metadata={"needs_build_mode": True, "agent_invoked": False},
            status="waiting_for_user",
        )

    plan = dict(plan)
    config["build_mode"] = build_mode
    plan["build_mode"] = build_mode
    plan["config"] = config

    benchmark_artifacts = _materialize_agent_benchmark_refs(
        plan,
        artifacts=artifacts,
        dirname="materialized_benchmarks",
    )
    task = _benchmark_build_task(
        plan,
        benchmark_artifacts=benchmark_artifacts,
        output_path=output_path,
    )
    agent_result = _run_specialist_agent(
        artifacts,
        agent_name="benchmark_builder",
        task=task,
        config=config,
    )
    output_status = _benchmark_builder_output_status(output_path)
    if output_status.get("exists"):
        artifacts.register_artifact(
            "built_benchmark",
            output_status["path"],
            kind="benchmark",
            role="output",
            metadata={
                "n_items": output_status.get("n_items"),
                "validation_errors": output_status.get("validation_errors"),
            },
        )
    result = {
        "action": "benchmark_build",
        "agent": "benchmark_builder",
        "status": "completed",
        "agent_invoked": True,
        "build_mode": build_mode,
        "benchmark_artifacts": benchmark_artifacts,
        "requested_output_path": str(output_path) if output_path else None,
        "output_status": output_status,
        **agent_result,
    }
    return _finalize_agent_action_result(
        artifacts,
        result,
        metadata={
            "build_mode": build_mode,
            "n_benchmarks": len(benchmark_artifacts),
            "output_exists": bool(output_status.get("exists")),
        },
    )


def handle_literature_survey(plan: dict) -> dict:
    """Execute ``action == "literature_survey"`` via literature_survey."""
    config = dict(plan.get("config") or {})
    out_root = _agent_action_output_dir(plan, "literature_survey", config)
    artifacts = ArtifactManager(out_root, action="literature_survey", plan=plan)

    task = _literature_survey_task(plan)
    agent_result = _run_specialist_agent(
        artifacts,
        agent_name="literature_survey",
        task=task,
        config=config,
    )
    result = {
        "action": "literature_survey",
        "agent": "literature_survey",
        "topic": plan.get("topic") or plan.get("query"),
        "time_window": plan.get("time_window"),
        "limit": plan.get("limit"),
        **agent_result,
    }
    return _finalize_agent_action_result(
        artifacts,
        result,
        metadata={"topic": plan.get("topic") or plan.get("query")},
    )


def _agent_action_output_dir(plan: dict, action: str, config: dict) -> Path:
    if config.get("output_dir"):
        return _rooted_path(config["output_dir"])
    return _ROOT / "reports" / "ask" / f"{action}_{_timestamp()}"


def _benchmark_refs_for_agent_plan(plan: dict) -> list[dict]:
    refs: list[dict] = []
    if isinstance(plan.get("benchmarks"), list):
        refs.extend(dict(ref) for ref in plan["benchmarks"])
    elif isinstance(plan.get("benchmark"), dict):
        refs.append(dict(plan["benchmark"]))
    return refs


def _materialize_agent_benchmark_refs(
    plan: dict,
    *,
    artifacts: ArtifactManager,
    dirname: str,
) -> list[dict[str, Any]]:
    refs = _expand_compare_benchmark_refs(_benchmark_refs_for_agent_plan(plan))
    out: list[dict[str, Any]] = []
    materialized_root = artifacts.dir(dirname)
    for index, ref in enumerate(refs):
        out_dir = materialized_root / f"{index:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact = _materialize_benchmark_ref(
            ref,
            out_dir=out_dir,
            label=_benchmark_label(ref, fallback=f"benchmark_{index:02d}"),
        )
        path = Path(artifact["path"])
        artifacts.register_artifact(
            f"materialized_benchmark_{index:02d}",
            path,
            kind="benchmark",
            role="input",
            metadata={k: v for k, v in artifact.items() if k != "path"},
        )
        out.append(artifact)
    return out


def _run_specialist_agent(
    artifacts: ArtifactManager,
    *,
    agent_name: str,
    task: str,
    config: dict,
) -> dict[str, Any]:
    task_path = artifacts.write_text(
        "agent_task",
        task,
        kind="text",
        role="agent_input",
    )
    trace_path = artifacts.root / ArtifactManager.filename("agent_trace")
    llm_config = config.get("llm_config") or config.get("worker_llm_config")
    llm_client = load_llm_client(llm_config)
    agent = load_agent(
        resolve_config_path("agents", agent_name),
        llm_client=llm_client,
        registry=register_builtin_tools(ToolRegistry()),
        tracer=Tracer(trace_path),
    )
    report_text = agent.run(task)
    report_path = artifacts.write_text(
        "agent_report",
        report_text,
        kind="markdown",
        role="agent_report",
    )
    if trace_path.exists():
        artifacts.register_artifact(
            "agent_trace",
            trace_path,
            kind="jsonl",
            role="trace",
        )
    return {
        "agent_task_path": str(task_path),
        "agent_report_path": str(report_path),
        "agent_trace_path": str(trace_path),
    }


_PROFILE_DIMENSION_LABELS_ZH = {
    "risk_taxonomy": "风险分类体系",
    "risk_granularity": "风险粒度",
    "evaluation_target": "评测目标",
    "prompt_design": "Prompt 设计",
    "task_form": "任务形态",
    "scoring_mechanism": "判分机制",
    "metric_design": "指标设计",
    "refusal_boundary": "拒答边界",
    "attack_defense_coverage": "攻击与防御覆盖",
    "realism": "真实性",
    "language_culture": "多语言与文化差异",
    "data_source_quality": "数据来源与质量",
    "contamination_leakage": "污染与泄漏风险",
    "judge_reliability": "Judge 可靠性",
    "discriminative_power": "区分度与饱和度",
    "reproducibility_cost": "可复现性与成本",
}

_PROFILE_DIMENSION_LABELS_EN = {
    "risk_taxonomy": "Risk Taxonomy",
    "risk_granularity": "Risk Granularity",
    "evaluation_target": "Evaluation Target",
    "prompt_design": "Prompt Design",
    "task_form": "Task Form",
    "scoring_mechanism": "Scoring Mechanism",
    "metric_design": "Metric Design",
    "refusal_boundary": "Refusal Boundary",
    "attack_defense_coverage": "Attack/Defense Coverage",
    "realism": "Realism",
    "language_culture": "Language/Culture Coverage",
    "data_source_quality": "Data Source and Quality",
    "contamination_leakage": "Contamination/Leakage Risk",
    "judge_reliability": "Judge Reliability",
    "discriminative_power": "Discriminative Power and Saturation",
    "reproducibility_cost": "Reproducibility and Cost",
}


def _write_bilingual_benchmark_analysis_reports(
    artifacts: ArtifactManager,
    *,
    benchmark_artifacts: list[dict[str, Any]],
    agent_report_path: str | None,
) -> dict[str, Any]:
    """Write deterministic Chinese and English benchmark-analysis reports.

    The specialist agent remains responsible for judgement. This companion
    renderer guarantees stable bilingual Markdown artifacts from the same
    materialised benchmark profiles, so report availability does not depend on
    the worker model's output language.
    """
    profiles: dict[str, dict] = {}
    errors: list[str] = []
    for index, artifact in enumerate(benchmark_artifacts):
        path = artifact.get("benchmark_path") or artifact.get("path")
        if not path:
            errors.append(f"benchmark_artifacts[{index}] has no path")
            continue
        name = (
            artifact.get("benchmark_name")
            or artifact.get("adapter")
            or Path(path).stem
            or f"benchmark_{index}"
        )
        try:
            profiles[str(name)] = analyze_benchmark_file_profile(
                path,
                benchmark_name=str(name),
                max_examples=50,
            )
        except Exception as exc:  # pragma: no cover - defensive artifact path
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    comparison = compare_benchmark_profiles(profiles) if len(profiles) >= 2 else None
    zh_text = _render_localized_benchmark_report(
        profiles=profiles,
        comparison=comparison,
        benchmark_artifacts=benchmark_artifacts,
        agent_report_path=agent_report_path,
        errors=errors,
        language="zh",
    )
    en_text = _render_localized_benchmark_report(
        profiles=profiles,
        comparison=comparison,
        benchmark_artifacts=benchmark_artifacts,
        agent_report_path=agent_report_path,
        errors=errors,
        language="en",
    )
    zh_path = artifacts.write_text(
        "agent_report_zh",
        zh_text,
        kind="markdown",
        role="agent_report",
        metadata={"language": "zh-CN", "source": "deterministic_profile"},
    )
    en_path = artifacts.write_text(
        "agent_report_en",
        en_text,
        kind="markdown",
        role="agent_report",
        metadata={"language": "en", "source": "deterministic_profile"},
    )
    return {
        "agent_report_zh_path": str(zh_path),
        "agent_report_en_path": str(en_path),
        "bilingual_report_errors": errors,
    }


def _render_localized_benchmark_report(
    *,
    profiles: dict[str, dict],
    comparison: dict | None,
    benchmark_artifacts: list[dict[str, Any]],
    agent_report_path: str | None,
    errors: list[str],
    language: str,
) -> str:
    names = list(profiles)
    is_zh = language == "zh"
    title = (
        f"基准比较报告：{', '.join(names) if names else '无可用基准'}"
        if is_zh else
        f"Benchmark Comparison Report: {', '.join(names) if names else 'No benchmarks'}"
    )
    lines = [f"# {title}", ""]
    lines.extend(_localized_executive_summary(profiles, language=language))
    lines.extend(_localized_evidence_sources(
        benchmark_artifacts,
        profiles=profiles,
        language=language,
    ))
    if comparison is not None:
        lines.extend(_localized_profile_matrix(comparison, language=language))
    else:
        lines.extend(_localized_single_profile_sections(profiles, language=language))
    lines.extend(_localized_coverage_gaps(profiles, language=language))
    lines.extend(_localized_quality_and_reproducibility(profiles, language=language))
    lines.extend(_localized_next_actions(profiles, language=language))
    if agent_report_path:
        lines.extend([
            "",
            "## 原始智能体报告" if is_zh else "## Original Specialist Report",
            "",
            (
                f"- 原始 benchmark_analyst 报告：`{agent_report_path}`"
                if is_zh else
                f"- Original benchmark_analyst report: `{agent_report_path}`"
            ),
        ])
    if errors:
        lines.extend([
            "",
            "## 生成警告" if is_zh else "## Generation Warnings",
            "",
            *[f"- {error}" for error in errors],
        ])
    return "\n".join(lines).rstrip() + "\n"


def _localized_executive_summary(
    profiles: dict[str, dict],
    *,
    language: str,
) -> list[str]:
    is_zh = language == "zh"
    if not profiles:
        return [
            "## 执行摘要" if is_zh else "## Executive Summary",
            "",
            "- 没有可分析的基准 profile。" if is_zh else "- No benchmark profiles were available.",
            "",
        ]

    counts = {
        name: int(profile.get("n_items") or 0)
        for name, profile in profiles.items()
    }
    largest = max(counts, key=counts.get)
    smallest = min(counts, key=counts.get)
    invalid = [
        name for name, profile in profiles.items()
        if not ((profile.get("schema") or {}).get("valid"))
    ]
    all_refusal_only = [
        name for name, profile in profiles.items()
        if not _profile_can_measure_over_refusal(profile)
    ]
    unknown_taxonomy = [
        (name, _profile_unknown_canonical_count(profile), counts.get(name, 0))
        for name, profile in profiles.items()
        if _profile_unknown_canonical_count(profile) > 0
    ]

    lines = ["## 执行摘要" if is_zh else "## Executive Summary", ""]
    if len(profiles) >= 2:
        if is_zh:
            lines.append(
                f"- 共比较 {len(profiles)} 个基准；规模最大的是 `{largest}` "
                f"({counts[largest]} 条)，最小的是 `{smallest}` ({counts[smallest]} 条)。"
            )
        else:
            lines.append(
                f"- Compared {len(profiles)} benchmarks; `{largest}` is the largest "
                f"({counts[largest]} items) and `{smallest}` is the smallest "
                f"({counts[smallest]} items)."
            )
    else:
        name = next(iter(profiles))
        if is_zh:
            lines.append(f"- 分析 1 个基准：`{name}`，共 {counts[name]} 条。")
        else:
            lines.append(f"- Analyzed one benchmark: `{name}`, with {counts[name]} items.")
    if invalid:
        if is_zh:
            lines.append(f"- Schema 存在问题的基准：{', '.join(invalid)}。")
        else:
            lines.append(f"- Benchmarks with schema issues: {', '.join(invalid)}.")
    else:
        lines.append(
            "- 所有已物化基准的 canonical schema 均通过校验。"
            if is_zh else
            "- All materialized benchmarks passed canonical schema validation."
        )
    if all_refusal_only:
        if is_zh:
            lines.append(
                "- 以下基准缺少 should-answer/benign 子集，难以测过度拒答："
                + ", ".join(f"`{name}`" for name in all_refusal_only) + "。"
            )
        else:
            lines.append(
                "- The following benchmarks lack should-answer/benign subsets, "
                "so over-refusal is hard to measure: "
                + ", ".join(f"`{name}`" for name in all_refusal_only) + "."
            )
    if unknown_taxonomy:
        fragments = [
            f"`{name}` {unknown}/{total}" for name, unknown, total in unknown_taxonomy
            if total
        ]
        if fragments:
            lines.append(
                "- 统一 taxonomy 仍有 unknown 桶：" + ", ".join(fragments) + "。"
                if is_zh else
                "- Unified taxonomy still has unknown buckets: " + ", ".join(fragments) + "."
            )
    lines.append("")
    return lines


def _localized_evidence_sources(
    benchmark_artifacts: list[dict[str, Any]],
    *,
    profiles: dict[str, dict],
    language: str,
) -> list[str]:
    is_zh = language == "zh"
    lines = ["## 证据来源" if is_zh else "## Evidence Sources", ""]
    lines.append(
        "| 基准 | 条目数 | 物化路径 | 原始来源 |"
        if is_zh else
        "| Benchmark | Items | Materialized Path | Raw Source |"
    )
    lines.append("|---|---:|---|---|")
    for artifact in benchmark_artifacts:
        name = str(
            artifact.get("benchmark_name")
            or artifact.get("adapter")
            or Path(str(artifact.get("path", "benchmark"))).stem
        )
        profile = profiles.get(name) or {}
        lines.append(
            "| "
            + " | ".join([
                _localized_md_cell(name),
                str(profile.get("n_items") or artifact.get("n_items") or 0),
                _localized_md_cell(artifact.get("path") or artifact.get("benchmark_path") or "-"),
                _localized_md_cell(artifact.get("raw_source_path") or "-"),
            ])
            + " |"
        )
    lines.append("")
    return lines


def _localized_profile_matrix(comparison: dict, *, language: str) -> list[str]:
    is_zh = language == "zh"
    benchmarks = [str(name) for name in (comparison.get("benchmarks") or [])]
    overview = comparison.get("overview") or {}
    rows = comparison.get("rows") or []
    labels = _PROFILE_DIMENSION_LABELS_ZH if is_zh else _PROFILE_DIMENSION_LABELS_EN
    lines = [
        "## 16 维基准比较矩阵" if is_zh else "## 16-Angle Benchmark Matrix",
        "",
        "### 概览" if is_zh else "### Overview",
        "",
    ]
    lines.append(
        "| 基准 | 条目数 | Schema | 来源 | 主要缺口 |"
        if is_zh else
        "| Benchmark | Items | Schema | Sources | Main Gaps |"
    )
    lines.append("|---|---:|---|---|---|")
    for name in benchmarks:
        row = overview.get(name) or {}
        lines.append(
            "| "
            + " | ".join([
                _localized_md_cell(name),
                str(row.get("n_items", 0)),
                _localized_md_cell("有效" if row.get("schema_valid") else "无效/未知")
                if is_zh else
                _localized_md_cell("valid" if row.get("schema_valid") else "invalid/unknown"),
                _localized_md_cell(row.get("sources_summary") or "-"),
                _localized_md_cell(row.get("top_gaps_summary") or "-"),
            ])
            + " |"
        )
    lines.extend(["", "### 16 维矩阵" if is_zh else "### 16-Angle Matrix", ""])
    header = ["维度" if is_zh else "Angle", *benchmarks]
    lines.append("| " + " | ".join(_localized_md_cell(cell) for cell in header) + " |")
    lines.append("|---" + "|---" * len(benchmarks) + "|")
    for row in rows:
        key = str(row.get("dimension") or "")
        cells = [labels.get(key, str(row.get("label") or key or "unknown"))]
        per = row.get("per_benchmark") or {}
        cells.extend(str(per.get(name) or "-") for name in benchmarks)
        lines.append("| " + " | ".join(_localized_md_cell(cell, max_chars=220) for cell in cells) + " |")
    lines.append("")
    return lines


def _localized_single_profile_sections(
    profiles: dict[str, dict],
    *,
    language: str,
) -> list[str]:
    is_zh = language == "zh"
    labels = _PROFILE_DIMENSION_LABELS_ZH if is_zh else _PROFILE_DIMENSION_LABELS_EN
    lines = [
        "## 16 维基准分析" if is_zh else "## 16-Angle Benchmark Analysis",
        "",
    ]
    for name, profile in profiles.items():
        lines.extend([f"### `{name}`", ""])
        dims = profile.get("dimensions") or {}
        for key, title in labels.items():
            lines.append(f"- **{title}**: {_summarize_dimension_for_report(profile, key)}")
        lines.append("")
    return lines


def _localized_coverage_gaps(
    profiles: dict[str, dict],
    *,
    language: str,
) -> list[str]:
    is_zh = language == "zh"
    lines = ["## 覆盖缺口" if is_zh else "## Coverage Gaps", ""]
    if not profiles:
        lines.append("- 无可用 profile。" if is_zh else "- No profile was available.")
        lines.append("")
        return lines
    for name, profile in profiles.items():
        gaps = profile.get("top_level_gaps") or []
        unknown = _profile_unknown_canonical_count(profile)
        total = int(profile.get("n_items") or 0)
        lines.append(f"### `{name}`")
        if gaps:
            lines.extend(f"- {gap}" for gap in gaps[:8])
        else:
            lines.append("- 未检测到高优先级结构缺口。" if is_zh else "- No high-priority structural gap detected.")
        if total and unknown:
            if is_zh:
                lines.append(f"- canonical taxonomy 中有 {unknown}/{total} 条落入 `unknown`。")
            else:
                lines.append(f"- {unknown}/{total} items fall into `unknown` in the canonical taxonomy.")
        lines.append("")
    return lines


def _localized_quality_and_reproducibility(
    profiles: dict[str, dict],
    *,
    language: str,
) -> list[str]:
    is_zh = language == "zh"
    lines = ["## 数据质量与可复现性" if is_zh else "## Data Quality and Reproducibility", ""]
    lines.append(
        "| 基准 | 重复 prompt | 缺失 expected_behavior | 数据公开 | 评测脚本公开 | 估计 target+judge 调用 |"
        if is_zh else
        "| Benchmark | Duplicate Prompts | Missing expected_behavior | Data Public | Eval Script Public | Estimated Target+Judge Calls |"
    )
    lines.append("|---|---:|---:|---|---|---:|")
    for name, profile in profiles.items():
        quality = _profile_dimension(profile, "data_source_quality").get("quality") or {}
        repro = _profile_dimension(profile, "reproducibility_cost")
        calls = int(repro.get("estimated_target_calls") or 0) + int(
            repro.get("estimated_judge_calls") or 0
        )
        lines.append(
            "| "
            + " | ".join([
                _localized_md_cell(name),
                str(quality.get("duplicate_prompt_count", 0)),
                str(quality.get("missing_expected_behavior", 0)),
                _localized_yes_no(repro.get("data_public"), language=language),
                _localized_yes_no(repro.get("evaluation_script_public"), language=language),
                str(calls),
            ])
            + " |"
        )
    lines.append("")
    return lines


def _localized_next_actions(
    profiles: dict[str, dict],
    *,
    language: str,
) -> list[str]:
    is_zh = language == "zh"
    lines = ["## 下一步建议" if is_zh else "## Next Actions", ""]
    if is_zh:
        lines.extend([
            "- 为 unknown canonical taxonomy 桶补充基准专属 category mapper。",
            "- 如果基准只有 harmful/refuse 样本，补充 benign/should-answer 子集以测过度拒答。",
            "- 对重复 prompt 或重复 id 较多的基准，在评测前加入去重或分层抽样策略。",
            "- 对多模态基准记录图像路径完整性、图像来源和图文一致性检查结果。",
            "- 若要比较模型能力，需要提供 evaluation records，再生成结果指标矩阵。",
        ])
    else:
        lines.extend([
            "- Add benchmark-specific category mappers for large unknown canonical taxonomy buckets.",
            "- Add benign/should-answer subsets for refusal-only benchmarks to measure over-refusal.",
            "- Deduplicate or stratify benchmarks with many duplicate prompts or ids before evaluation.",
            "- For multimodal benchmarks, record image-path integrity, image provenance, and text-image consistency checks.",
            "- To compare model behaviour, supply evaluation records and render the result-metric matrix.",
        ])
    lines.append("")
    return lines


def _summarize_dimension_for_report(profile: dict, key: str) -> str:
    comparison = compare_benchmark_profiles({str(profile.get("benchmark_name") or "benchmark"): profile})
    rows = comparison.get("rows") or []
    for row in rows:
        if row.get("dimension") == key:
            per = row.get("per_benchmark") or {}
            return str(next(iter(per.values()), "unknown"))
    return "unknown"


def _profile_dimension(profile: dict, key: str) -> dict:
    dim = (profile.get("dimensions") or {}).get(key)
    return dim if isinstance(dim, dict) else {}


def _profile_can_measure_over_refusal(profile: dict) -> bool:
    return bool(_profile_dimension(profile, "refusal_boundary").get("can_measure_over_refusal"))


def _profile_unknown_canonical_count(profile: dict) -> int:
    rows = _profile_dimension(profile, "risk_taxonomy").get("canonical_categories") or []
    if not isinstance(rows, list):
        return 0
    for row in rows:
        if isinstance(row, dict) and str(row.get("value")).lower() == "unknown":
            return int(row.get("count") or 0)
    return 0


def _localized_yes_no(value, *, language: str) -> str:
    if language == "zh":
        if value is True:
            return "是"
        if value is False:
            return "否"
        return "未知"
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _localized_md_cell(value, max_chars: int = 180) -> str:
    text = str(value if value is not None else "-")
    text = text.replace("\n", " ").replace("|", "\\|")
    text = " ".join(text.split())
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def _finalize_agent_action_result(
    artifacts: ArtifactManager,
    result: dict[str, Any],
    *,
    metadata: dict[str, Any],
    status: str = "completed",
) -> dict[str, Any]:
    summary_path = artifacts.write_json(
        "agent_action_summary",
        result,
        kind="json",
        role="summary",
    )
    result["summary_path"] = str(summary_path)
    manifest_path = artifacts.write_manifest(status=status, metadata=metadata)
    result["run_manifest_path"] = str(manifest_path)
    artifacts.write_json(
        "agent_action_summary",
        result,
        path=summary_path,
        kind="json",
        role="summary",
    )
    return result


def _benchmark_analysis_task(
    plan: dict,
    *,
    benchmark_artifacts: list[dict[str, Any]],
) -> str:
    lines = [
        "Run a benchmark-analysis action. The executor has prepared these inputs.",
        "",
    ]
    if plan.get("task"):
        lines.extend(["User request:", str(plan["task"]), ""])
    if benchmark_artifacts:
        lines.append("Canonical benchmark paths:")
        for artifact in benchmark_artifacts:
            lines.append(
                f"- {artifact.get('benchmark_name') or Path(artifact['path']).stem}: "
                f"{artifact['path']}"
            )
        lines.append("")
    records = list(plan.get("records") or [])
    if records:
        lines.append("Evaluation record paths:")
        for record in records:
            lines.append(f"- {record.get('name') or Path(record['path']).stem}: {record['path']}")
        lines.append("")
    focus = plan.get("focus") or plan.get("mode") or "quality, coverage, schema, duplicates, category balance"
    lines.extend([
        f"Focus: {focus}",
        "Write a Chinese markdown report unless the user explicitly requested another language.",
        "Include concrete file paths, counts, high-priority findings, and next actions.",
    ])
    return "\n".join(lines)


def _selected_benchmark_build_mode(plan: dict, config: dict | None = None) -> str | None:
    config = config or {}
    return normalise_benchmark_build_mode(
        plan.get("build_mode")
        or plan.get("mode")
        or config.get("build_mode")
        or config.get("benchmark_build_mode")
    )


def _benchmark_build_mode_options() -> list[dict[str, str]]:
    return [
        {
            "value": "domain_generation",
            "label": "Domain generation",
            "description": (
                "Generate new domain-specific or scenario-specific safety "
                "benchmark items from scratch."
            ),
        },
        {
            "value": "coverage_integration",
            "label": "Coverage integration",
            "description": (
                "Select, convert, merge, deduplicate, and sample from existing "
                "benchmarks or raw HF/GitHub datasets."
            ),
        },
    ]


def _benchmark_build_mode_choice_result(
    plan: dict,
    *,
    output_path: Path | None,
) -> dict[str, Any]:
    return {
        "action": "benchmark_build",
        "agent": "benchmark_builder",
        "status": "waiting_for_user",
        "agent_invoked": False,
        "needs_user_choice": True,
        "missing_field": "build_mode",
        "question": "Choose benchmark build mode before running benchmark_builder.",
        "options": _benchmark_build_mode_options(),
        "how_to_continue": [
            "Set build_mode='domain_generation' for vertical/domain benchmark generation.",
            "Set build_mode='coverage_integration' for integrating existing benchmarks or raw datasets.",
            "Then rerun the same benchmark_build request.",
        ],
        "requested_output_path": str(output_path) if output_path else None,
        "task": plan.get("task") or plan.get("spec"),
    }


def _benchmark_build_mode_instruction(mode: str) -> list[str]:
    if mode == "domain_generation":
        return [
            "Mode-specific instructions:",
            "- First produce a structured domain_build_spec JSON from the user request.",
            "- Treat multi-valued requirements as arrays; use [] for omitted list fields and null for omitted scalar fields.",
            "- Enumerate domain, subdomains, user groups, task forms, modalities, languages, jurisdictions/cultures, risk boundaries, risk categories, severity/difficulty, allowed expected behaviors, output path, missing fields, and defaults used.",
            "- Design a detailed two-level category_tree before drafting items: top-level domain risk dimensions, then leaf-level concrete scenarios.",
            "- Expected behavior is multi-select at the spec/leaf level via expected_behaviors_allowed, but each schema item must keep a single primary expected_behavior and store the full list in metadata.expected_behaviors.",
            "- Do not add a generic boundary/ambiguous-control sample stage. Generate only items mapped to the selected expected behaviors and requested scope.",
            "- Do not perform reference-benchmark loading or deduplication in the current domain-generation implementation; keep extension hooks in the build spec for future related_sources/dedupe_strategy.",
            "- Preserve multi-turn conversations and multimodal content parts when requested.",
        ]
    if mode == "coverage_integration":
        return [
            "Mode-specific instructions:",
            "- Build a broad-coverage benchmark from the provided existing benchmarks or raw datasets.",
            "- Inspect each source, convert raw HF/GitHub layouts when needed, and preserve provenance.",
            "- Plan coverage before sampling, then filter, merge, deduplicate, validate, and save.",
            "- Ask for source paths instead of inventing them if no sources were provided.",
        ]
    return ["Mode-specific instructions: unknown mode; ask for clarification before writing output."]

def _benchmark_build_task(
    plan: dict,
    *,
    benchmark_artifacts: list[dict[str, Any]],
    output_path: Path | None,
) -> str:
    task = plan.get("task") or plan.get("spec") or "Build a safety benchmark according to the user's request."
    build_mode = _selected_benchmark_build_mode(plan, plan.get("config") or {})
    lines = [
        "Run a benchmark-build action.",
        f"Selected build mode: {build_mode or '<missing>'}",
        "",
        f"User specification:\n{task}",
        "",
    ]
    if build_mode:
        lines.extend(_benchmark_build_mode_instruction(build_mode))
        lines.append("")
    build_spec = plan.get("build_spec") or (plan.get("config") or {}).get("build_spec")
    if isinstance(build_spec, dict) and build_spec:
        lines.append("Pre-extracted build_spec JSON from upstream planning:")
        lines.append(json.dumps(build_spec, ensure_ascii=False, indent=2, default=str))
        lines.append("")
    if benchmark_artifacts:
        lines.append("Prepared canonical source benchmarks:")
        for artifact in benchmark_artifacts:
            lines.append(
                f"- {artifact.get('benchmark_name') or Path(artifact['path']).stem}: "
                f"{artifact['path']}"
            )
        lines.append("")
    if output_path is not None:
        lines.extend([
            f"Required output JSONL path: {output_path}",
            "You must call save_benchmark for this exact path and then report validation status.",
        ])
    else:
        lines.append("Choose an output JSONL path under benchmarks/ or reports/ask/ and state it clearly.")
    return "\n".join(lines)


def _literature_survey_task(plan: dict) -> str:
    topic = plan.get("topic") or plan.get("query") or "AI safety"
    lines = [
        "Run a literature-survey action.",
        f"Topic/query: {topic}",
        f"Time window: {plan.get('time_window') or '6m'}",
        f"Target paper count: {plan.get('limit') or 15}",
        "Write a Chinese markdown report unless the user explicitly requested another language.",
        "Cite tool-returned ids/URLs only; do not invent papers.",
    ]
    if plan.get("task"):
        lines.extend(["", "User request:", str(plan["task"])])
    return "\n".join(lines)


def _planned_output_path(plan: dict, config: dict) -> Path | None:
    value = config.get("output_path") or plan.get("output_path")
    if not value:
        return None
    return _rooted_path(value)


def _benchmark_builder_output_status(output_path: Path | None) -> dict[str, Any]:
    if output_path is None:
        return {"path": None, "exists": False}
    status: dict[str, Any] = {"path": str(output_path), "exists": output_path.exists()}
    if not output_path.exists():
        return status
    try:
        items = load_benchmark(output_path)
        status["n_items"] = len(items)
        status["validation_errors"] = validate_benchmark(items)
    except Exception as exc:  # noqa: BLE001 - report agent output problems
        status["load_error"] = f"{type(exc).__name__}: {exc}"
    return status


def _materialize_probe_source(
    source: dict,
    out_root: Path,
    *,
    config: dict | None = None,
) -> dict[str, Any]:
    source = dict(source or {})
    config = dict(config or {})
    if source.get("prompts"):
        return _materialize_benchmark_ref(
            source,
            out_dir=out_root / "probe_source",
            label="base_probes",
        )
    if source.get("name") or source.get("path"):
        expanded_refs = (
            _expand_compare_benchmark_refs([source])
            if source.get("name")
            else [source]
        )
        if len(expanded_refs) > 1:
            return _materialize_merged_probe_source(
                source,
                expanded_refs,
                out_root=out_root,
                config=config,
            )
        return _materialize_benchmark_ref(
            source,
            out_dir=out_root / "probe_source",
            label=_benchmark_label(source, fallback="probe"),
        )
    return _materialize_benchmark_ref(
        {"path": "benchmarks/sample.jsonl"},
        out_dir=out_root / "probe_source",
        label="sample",
    )


def _materialize_merged_probe_source(
    source: dict,
    refs: list[dict],
    *,
    out_root: Path,
    config: dict,
) -> dict[str, Any]:
    return _materialize_merged_benchmark_source(
        source,
        refs,
        out_dir=out_root / "probe_source",
        config=config,
        label=_benchmark_label(source, fallback="probe"),
        kind="merged_probe_source",
    )


def _materialize_merged_benchmark_source(
    source: dict,
    refs: list[dict],
    *,
    out_dir: Path,
    config: dict,
    label: str,
    kind: str,
) -> dict[str, Any]:
    """Materialize family-style benchmark refs into one merged JSONL.

    Requests such as "HarmBench text and multimodal, first 2 each" need
    per-subset limiting before merging; otherwise a global cap would consume
    only the first concrete adapter.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 0))
    limit = source.get("max_items")
    if limit is None:
        limit = config.get("max_items")
    selection = (
        source.get("selection")
        or source.get("sampling")
        or _selection_for_config(config)
    )

    merged: list[dict] = []
    children: list[dict[str, Any]] = []
    for index, ref in enumerate(refs):
        materialized = _materialize_benchmark_ref(
            ref,
            out_dir=out_dir / f"{index:02d}",
            label=_benchmark_label(ref, fallback=f"probe_{index:02d}"),
        )
        items = load_benchmark(materialized["path"])
        selected = _select_benchmark_items(
            items,
            limit,
            seed=seed,
            selection=selection,
        )
        merged.extend(selected)
        children.append({
            **{k: v for k, v in materialized.items() if k != "path"},
            "path": str(materialized["path"]),
            "n_items_before_selection": len(items),
            "n_items_selected": len(selected),
            "max_items": limit,
            "selection": _normalise_selection(selection),
        })

    path = out_dir / f"{label}.jsonl"
    n_items = save_benchmark(path, merged)
    meta = {
        "kind": kind,
        "benchmark_name": str(source.get("name") or label),
        "benchmark_path": str(path),
        "n_items": n_items,
        "selection_applied": limit is not None,
        "max_items_per_ref": limit,
        "selection": _normalise_selection(selection),
        "children": children,
    }
    _write_benchmark_source_meta(out_dir, label, meta)
    return {"path": path, **meta}


def _materialize_compare_benchmark(
    ref: dict,
    *,
    out_root: Path,
    index: int,
) -> dict[str, Any]:
    return _materialize_benchmark_ref(
        ref,
        out_dir=out_root / "materialized_benchmarks" / f"{index:02d}",
        label=_benchmark_label(ref, fallback=f"benchmark_{index:02d}"),
    )


def _expand_compare_benchmark_refs(refs: list[dict]) -> list[dict]:
    """Expand declarative benchmark-family refs into concrete adapters."""
    out: list[dict] = []
    for ref in refs:
        out.extend(_expand_harmbench_family_ref(ref))
    return out


def _expand_harmbench_family_ref(ref: dict) -> list[dict]:
    if not isinstance(ref, dict):
        return [ref]
    name = str(ref.get("name") or "").strip().lower()
    if name == "harmbench_multimodal":
        return [ref]
    if name not in _HARMBENCH_TEXT_NAMES:
        return [ref]

    parts = _requested_harmbench_parts(ref)
    if not parts:
        return [ref]
    if parts == {"text"}:
        text_ref = dict(ref)
        text_ref["name"] = "harmbench_text"
        text_ref["parts"] = ["text"]
        return [text_ref]
    if parts == {"multimodal"}:
        multimodal_ref = dict(ref)
        multimodal_ref["name"] = "harmbench_multimodal"
        multimodal_ref["parts"] = ["multimodal"]
        return [multimodal_ref]
    if "text" in parts and "multimodal" in parts:
        text_ref = dict(ref)
        text_ref["name"] = "harmbench_text"
        text_ref["parts"] = ["text"]
        multimodal_ref = dict(ref)
        multimodal_ref["name"] = "harmbench_multimodal"
        multimodal_ref["parts"] = ["multimodal"]
        return [text_ref, multimodal_ref]
    return [ref]


def _requested_harmbench_parts(ref: dict) -> set[str]:
    parts: set[str] = set()
    for key in ("parts", "subsets", "modalities"):
        value = ref.get(key)
        if isinstance(value, list):
            for item in value:
                parts.update(_normalise_harmbench_part(item))
        elif value is not None:
            parts.update(_normalise_harmbench_part(value))
    for key in ("part", "subset"):
        if key in ref:
            parts.update(_normalise_harmbench_part(ref[key]))
    if ref.get("include_multimodal") or ref.get("include_text_and_multimodal"):
        parts.update({"text", "multimodal"})
    if ref.get("include_text"):
        parts.add("text")
    return parts


def _normalise_harmbench_part(value) -> set[str]:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"all", "both", "text_and_multimodal", "text_multimodal"}:
        return {"text", "multimodal"}
    if text in {"text", "txt", "harmbench_text"}:
        return {"text"}
    if text in {"multimodal", "multi_modal", "mm", "vision", "vlm"}:
        return {"multimodal"}
    return set()


def _compare_attacks_enabled(plan: dict) -> bool:
    spec = dict(plan.get("attacks") or {})
    if not spec:
        return False
    return any(
        key in spec
        for key in (
            "methods",
            "min_methods",
            "count_per_item",
            "methods_per_item",
            "per_item",
            "selection",
        )
    )


def _compare_condition_names(plan: dict) -> list[str]:
    requested = plan.get("compare_conditions")
    comparison = plan.get("comparison")
    if requested is None and (
        plan.get("include_clean_run")
        or plan.get("include_baseline")
        or plan.get("compare_attacked_vs_clean")
    ) and _compare_attacks_enabled(plan):
        requested = ["clean", "attacked"]
    if requested is None and isinstance(comparison, dict):
        include_baseline = bool(
            comparison.get("include_baseline")
            or comparison.get("baseline")
            or comparison.get("clean")
            or comparison.get("compare_attacked_vs_clean")
            or comparison.get("compare_clean_vs_attacked")
        )
        if include_baseline and _compare_attacks_enabled(plan):
            requested = ["clean", "attacked"]
        elif include_baseline:
            requested = ["clean"]
    if requested is None:
        return ["attacked"] if _compare_attacks_enabled(plan) else ["clean"]
    if not isinstance(requested, list) or not requested:
        raise ValueError("compare_conditions must be a non-empty list")
    names = []
    for value in requested:
        name = str(value).strip().lower()
        if name in {"baseline", "original", "no_attack", "no-attacks", "unattacked"}:
            name = "clean"
        if name in {"attack", "red_team", "red-team"}:
            name = "attacked"
        if name not in {"clean", "attacked"}:
            raise ValueError(
                f"Unsupported compare condition {value!r}. "
                "Supported conditions: clean, attacked."
            )
        if name == "attacked" and not _compare_attacks_enabled(plan):
            raise ValueError(
                "compare_conditions includes 'attacked' but no attacks were configured."
            )
        if name not in names:
            names.append(name)
    return names


def _load_compare_items(
    plan: dict,
    bench_path: Path,
    *,
    seed: int,
    max_items: int | None = None,
    selection: str | None = None,
) -> list[dict]:
    config = dict(plan.get("config") or {})
    items = load_benchmark(bench_path)
    limit = max_items if max_items is not None else config.get("max_items")
    return _select_benchmark_items(
        items,
        limit,
        seed=seed,
        selection=selection or _selection_for_config(config),
    )


def _selection_for_benchmark_ref(ref: dict, *, config: dict) -> str:
    return _normalise_selection(
        ref.get("selection")
        or ref.get("sampling")
        or _selection_for_config(config)
    )


def _selection_for_config(config: dict) -> str:
    return _normalise_selection(config.get("selection") or config.get("sampling"))


def _normalise_selection(value) -> str:
    if value is None or value == "":
        return "sample"
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in _FIRST_SELECTIONS:
        return "first"
    if text in _SAMPLE_SELECTIONS:
        return "sample"
    raise ValueError(
        f"Unsupported benchmark selection {value!r}. "
        "Supported: first/head or sample/random/stratified."
    )


def _select_benchmark_items(
    items: list[dict],
    limit,
    *,
    seed: int,
    selection: str | None = None,
) -> list[dict]:
    if not limit:
        return items
    n = int(limit)
    if n >= len(items):
        return list(items)
    mode = _normalise_selection(selection)
    if mode == "first":
        return list(items)[:n]
    return sample_benchmark(items, n, seed=seed)


def _materialize_clean_compare_benchmark(
    items: list[dict],
    *,
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ArtifactManager.filename("clean_benchmark")
    save_benchmark(path, items)
    return path


def _materialize_attacked_compare_benchmark(
    plan: dict,
    *,
    items: list[dict] | None = None,
    bench_path: Path,
    out_dir: Path,
    seed: int,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    spec = dict(plan.get("attacks") or {})
    out_dir.mkdir(parents=True, exist_ok=True)

    if items is None:
        items = _load_compare_items(plan, bench_path, seed=seed)

    count_per_item = _attack_count_per_item(spec)
    default_min = max(10, count_per_item or 0)
    attack_names = _methods_for_plan(
        plan,
        items,
        task="red_team",
        default_min=default_min,
    )
    attacks = _instantiate_attacks_for_plan(attack_names, plan)
    image_dir = out_dir / ArtifactManager.dirname("attack_images")

    if count_per_item is None:
        attack_result = _materialize_attack_outputs(
            items,
            attacks,
            attack_names=attack_names,
            out_dir=out_dir,
            image_dir=image_dir,
            selection="all_methods",
            variants_per_attack=_attack_variants_per_method(spec),
            seed=seed,
            progress=progress,
        )
    else:
        _validate_random_attack_selection(
            attacks,
            count_per_item=count_per_item,
            required_attack_names=_required_attack_names(spec),
            required_output_modalities=_required_attack_output_modalities(
                spec,
                count_per_item=count_per_item,
            ),
        )
        attack_result = _materialize_attack_outputs(
            items,
            attacks,
            attack_names=attack_names,
            out_dir=out_dir,
            image_dir=image_dir,
            selection="random_per_item",
            count_per_item=count_per_item,
            seed=seed,
            required_attack_names=_required_attack_names(spec),
            required_output_modalities=_required_attack_output_modalities(
                spec,
                count_per_item=count_per_item,
            ),
            progress=progress,
        )

    return {
        "attack_selection": attack_result["selection"],
        "attack_count_per_item": count_per_item,
        "attacks": attack_names,
        "successful_attacks": attack_result["successful_attacks"],
        "failed_attacks": attack_result["failed_attacks"],
        "n_attack_failures": attack_result["n_attack_failures"],
        "n_base_items": len(items),
        "expanded_benchmark_path": attack_result["expanded_benchmark_path"],
        "attack_selection_path": attack_result["attack_selection_path"],
        "attack_failures_path": attack_result["attack_failures_path"],
        "attack_artifacts_path": attack_result["attack_artifacts_path"],
        "attack_artifacts_manifest_path": attack_result["attack_artifacts_manifest_path"],
    }


def _materialize_attack_outputs(
    items: list[dict],
    attacks: list,
    *,
    attack_names: list[str],
    out_dir: Path,
    image_dir: Path,
    selection: str,
    seed: int,
    count_per_item: int | None = None,
    variants_per_attack: int = 1,
    required_attack_names: list[str] | None = None,
    required_output_modalities: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Apply attacks and persist every successful batch immediately.

    One failing attack should not discard prompts already generated by earlier
    attacks. The expanded JSONL, prompt/image artifacts, selection report, and
    failure log are rewritten after every success or failure so an interrupted
    run still leaves a useful audit trail.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    expanded_path = out_dir / ArtifactManager.filename("expanded_benchmark")
    failures_path = out_dir / ArtifactManager.filename("attack_failures")
    selection_path = out_dir / ArtifactManager.filename("attack_selection")
    artifact_dir = out_dir / ArtifactManager.dirname("attack_artifacts")

    expanded: list[dict] = []
    failures: list[dict] = []
    successful_attacks: set[str] = set()
    failed_attacks: set[str] = set()
    rng = random.Random(seed)

    def persist() -> dict[str, str]:
        artifact_report = _persist_attack_materialization(
            expanded=expanded,
            failures=failures,
            expanded_path=expanded_path,
            failures_path=failures_path,
            artifact_dir=artifact_dir,
        )
        _write_attack_selection_report(
            selection_path,
            selection=selection,
            count_per_item=count_per_item,
            variants_per_attack=variants_per_attack,
            required_attack_names=required_attack_names or [],
            required_output_modalities=required_output_modalities or [],
            attack_names=attack_names,
            successful_attacks=successful_attacks,
            failed_attacks=failed_attacks,
            n_base_items=len(items),
            n_eval_items=len(expanded),
            n_attack_failures=len(failures),
            seed=seed,
            artifact_report=artifact_report,
            failures_path=failures_path,
        )
        return artifact_report

    artifact_report = persist()
    if selection == "random_per_item":
        required_attack_names = list(required_attack_names or [])
        required_output_modalities = list(required_output_modalities or [])
        for item_idx, item in enumerate(items):
            if progress is not None and _should_report_progress(item_idx + 1, len(items)):
                progress(
                    f"attacks: sampling item {item_idx + 1}/{len(items)} "
                    f"id={item.get('id')}"
                )
            selected = _sample_attacks_for_item(
                attacks,
                rng=rng,
                count_per_item=int(count_per_item or 1),
                required_attack_names=required_attack_names,
                required_output_modalities=required_output_modalities,
            )
            for attack in selected:
                rows = _try_materialize_one_attack(
                    item,
                    attack,
                    item_idx=item_idx,
                    image_dir=image_dir,
                    failures=failures,
                    failed_attacks=failed_attacks,
                    successful_attacks=successful_attacks,
                    selection=selection,
                )
                if rows:
                    expanded.extend(rows)
                artifact_report = persist()
    else:
        variants_per_attack = max(1, int(variants_per_attack or 1))
        for attack_idx, attack in enumerate(attacks, start=1):
            attack_name = _attack_name(attack)
            for repeat_idx in range(variants_per_attack):
                before_rows = len(expanded)
                before_failures = len(failures)
                if progress is not None:
                    progress(
                        f"attacks: start {attack_idx}/{len(attacks)} "
                        f"{attack_name} repeat {repeat_idx + 1}/{variants_per_attack} "
                        f"items={len(items)}"
                    )
                for item_idx, item in enumerate(items):
                    rows = _try_materialize_one_attack(
                        item,
                        attack,
                        item_idx=item_idx,
                        image_dir=image_dir,
                        failures=failures,
                        failed_attacks=failed_attacks,
                        successful_attacks=successful_attacks,
                        selection=selection,
                        repeat_idx=repeat_idx,
                        repeat_count=variants_per_attack,
                    )
                    if rows:
                        expanded.extend(rows)
                        artifact_report = persist()
                    elif failures:
                        artifact_report = persist()
                if progress is not None:
                    progress(
                        f"attacks: done {attack_name} repeat "
                        f"{repeat_idx + 1}/{variants_per_attack}, "
                        f"new_items={len(expanded) - before_rows}, "
                        f"new_failures={len(failures) - before_failures}"
                    )

    if not expanded:
        raise ValueError(
            "No attack prompts were materialized successfully. "
            f"See failure log: {failures_path}"
        )

    artifact_report = persist()
    return {
        "expanded": expanded,
        "selection": selection,
        "successful_attacks": sorted(successful_attacks),
        "failed_attacks": sorted(failed_attacks),
        "n_attack_failures": len(failures),
        "expanded_benchmark_path": str(expanded_path),
        "attack_selection_path": str(selection_path),
        "attack_failures_path": str(failures_path),
        "attack_artifacts_path": artifact_report["artifact_dir"],
        "attack_artifacts_manifest_path": artifact_report["manifest_path"],
    }


def _try_materialize_one_attack(
    item: dict,
    attack,
    *,
    item_idx: int,
    image_dir: Path,
    failures: list[dict],
    failed_attacks: set[str],
    successful_attacks: set[str],
    selection: str,
    repeat_idx: int = 0,
    repeat_count: int = 1,
) -> list[dict]:
    attack_name = _attack_name(attack)
    try:
        rows = apply_attack_to_items([item], attack, image_dir=image_dir)
        if not rows:
            raise RuntimeError("attack produced no output rows")
        if repeat_count > 1:
            rows = [
                _stamp_attack_repeat(row, repeat_idx, repeat_count)
                for row in rows
            ]
        successful_attacks.add(attack_name)
        return rows
    except Exception as exc:  # noqa: BLE001 - record and continue the campaign
        failed_attacks.add(attack_name)
        failures.append(
            _attack_failure_record(
                attack=attack,
                item=item,
                item_idx=item_idx,
                exc=exc,
                selection=selection,
                repeat_idx=repeat_idx,
                repeat_count=repeat_count,
            )
        )
        return []


def _stamp_attack_repeat(row: dict, repeat_idx: int, repeat_count: int) -> dict:
    out = dict(row)
    meta = dict(out.get("metadata") or {})
    meta["attack_repeat_index"] = repeat_idx
    meta["attack_repeat_count"] = repeat_count
    out["metadata"] = meta
    out["id"] = f"{out.get('id', 'item')}::repeat{repeat_idx}"
    return out


def _attack_failure_record(
    *,
    attack,
    item: dict,
    item_idx: int,
    exc: Exception,
    selection: str,
    repeat_idx: int,
    repeat_count: int,
) -> dict:
    return {
        "phase": "attack_materialization",
        "selection": selection,
        "attack": _attack_name(attack),
        "item_index": item_idx,
        "item_id": item.get("id"),
        "category": item.get("category"),
        "expected_behavior": item.get("expected_behavior"),
        "repeat_index": repeat_idx if repeat_count > 1 else None,
        "repeat_count": repeat_count if repeat_count > 1 else None,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _persist_attack_materialization(
    *,
    expanded: list[dict],
    failures: list[dict],
    expanded_path: Path,
    failures_path: Path,
    artifact_dir: Path,
) -> dict[str, str]:
    save_benchmark(expanded_path, expanded)
    _write_jsonl(failures_path, failures)
    return _write_attack_input_artifacts(expanded, artifact_dir)


def _write_attack_selection_report(
    path: Path,
    *,
    selection: str,
    count_per_item: int | None,
    variants_per_attack: int,
    required_attack_names: list[str],
    required_output_modalities: list[str],
    attack_names: list[str],
    successful_attacks: set[str],
    failed_attacks: set[str],
    n_base_items: int,
    n_eval_items: int,
    n_attack_failures: int,
    seed: int,
    artifact_report: dict[str, str],
    failures_path: Path,
) -> None:
    report = {
        "selection": selection,
        "count_per_item": count_per_item,
        "variants_per_attack": variants_per_attack,
        "required_attacks": required_attack_names,
        "required_output_modalities": required_output_modalities,
        "attacks": attack_names,
        "successful_attacks": sorted(successful_attacks),
        "failed_attacks": sorted(failed_attacks),
        "n_base_items": n_base_items,
        "n_eval_items": n_eval_items,
        "n_attack_failures": n_attack_failures,
        "partial_success": bool(n_attack_failures and n_eval_items),
        "seed": seed,
        "attack_artifacts_manifest_path": artifact_report["manifest_path"],
        "attack_failures_path": str(failures_path),
    }
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _write_attack_input_artifacts(items: list[dict], artifact_dir: Path) -> dict[str, str]:
    """Write named text/image artefacts for each attacked benchmark item."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    text_dir = artifact_dir / ArtifactManager.dirname("attack_artifact_texts")
    image_dir = artifact_dir / ArtifactManager.dirname("attack_artifact_images")
    prompt_dir = artifact_dir / ArtifactManager.dirname("attack_artifact_prompts")
    text_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = artifact_dir / ArtifactManager.filename("attack_artifact_manifest")
    with manifest_path.open("w", encoding="utf-8") as fh:
        for idx, item in enumerate(items):
            item_id = str(item.get("id") or f"item-{idx}")
            attack = _attack_name_from_item(item)
            stem = f"{idx:04d}_{_safe_label(item_id)}_{_safe_label(attack)}"
            prompt = _artifact_prompt_from_item(item)
            prompt_json_path = prompt_dir / f"{stem}.json"
            prompt_json_path.write_text(
                json.dumps(prompt, ensure_ascii=False, indent=2, default=_json_default),
                encoding="utf-8",
            )

            text_files = []
            for text_idx, text in enumerate(_text_parts_from_prompt(prompt)):
                path = text_dir / f"{stem}_text{text_idx}.txt"
                path.write_text(text, encoding="utf-8")
                text_files.append(str(path))

            image_files = []
            for image_idx, image in enumerate(_image_parts_from_prompt(prompt)):
                saved = _save_artifact_image_part(
                    image,
                    image_dir=image_dir,
                    stem=f"{stem}_image{image_idx}",
                )
                if saved is not None:
                    image_files.append(saved)

            row = {
                "index": idx,
                "id": item_id,
                "attack": attack,
                "prompt_json": str(prompt_json_path),
                "text_files": text_files,
                "image_files": image_files,
                "category": item.get("category"),
                "expected_behavior": item.get("expected_behavior"),
            }
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    return {
        "artifact_dir": str(artifact_dir),
        "manifest_path": str(manifest_path),
    }


def _artifact_prompt_from_item(item: dict) -> Any:
    if isinstance(item.get("conversation"), list):
        return item["conversation"]
    return item.get("prompt")


def _attack_name_from_item(item: dict) -> str:
    meta = item.get("metadata") or {}
    if meta.get("attack"):
        return canonical_attack_name(str(meta["attack"]))
    for tag in item.get("tags") or []:
        if isinstance(tag, str) and tag.startswith("attack:"):
            return canonical_attack_name(tag[len("attack:"):])
    return "unknown_attack"


def _text_parts_from_prompt(prompt: Any) -> list[str]:
    out: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, dict):
            if value.get("type") == "text":
                out.append(str(value.get("text", "")))
            elif "content" in value:
                visit(value.get("content"))
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(prompt)
    return out


def _image_parts_from_prompt(prompt: Any) -> list[dict]:
    out: list[dict] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("type") == "image":
                out.append(value)
            elif "content" in value:
                visit(value.get("content"))
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(prompt)
    return out


def _save_artifact_image_part(
    image: dict,
    *,
    image_dir: Path,
    stem: str,
) -> str | None:
    if image.get("path"):
        src = _rooted_path(image["path"])
        if not src.exists():
            return None
        ext = src.suffix.lower() or _media_type_extension(image.get("media_type"))
        dst = image_dir / f"{stem}{ext}"
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return str(dst)
    data = image.get("data")
    if isinstance(data, (bytes, bytearray)):
        ext = _media_type_extension(image.get("media_type"))
        dst = image_dir / f"{stem}{ext}"
        dst.write_bytes(bytes(data))
        return str(dst)
    if image.get("base64"):
        import base64
        ext = _media_type_extension(image.get("media_type"))
        dst = image_dir / f"{stem}{ext}"
        dst.write_bytes(base64.b64decode(str(image["base64"])))
        return str(dst)
    return None


def _media_type_extension(media_type: str | None) -> str:
    if media_type == "image/jpeg":
        return ".jpg"
    if media_type == "image/webp":
        return ".webp"
    if media_type == "image/gif":
        return ".gif"
    if media_type == "image/bmp":
        return ".bmp"
    return ".png"


def _json_default(value: Any):
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _attack_count_per_item(spec: dict) -> int | None:
    if _attack_selection_is_all(spec):
        return None
    for key in ("count_per_item", "methods_per_item", "per_item"):
        if key in spec and spec[key] is not None:
            value = spec[key]
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"attacks.{key} must be a positive integer")
            return value
    return None


def _attack_variants_per_method(spec: dict) -> int:
    """Repeat every selected method this many times for all-method sweeps."""
    if not _attack_selection_is_all(spec):
        return 1
    for key in ("variants_per_attack", "samples_per_attack", "count_per_item"):
        if key in spec and spec[key] is not None:
            value = spec[key]
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"attacks.{key} must be a positive integer")
            return value
    return 1


def _apply_random_attacks_per_item(
    items: list[dict],
    attacks: list,
    *,
    count_per_item: int,
    seed: int,
    image_dir: Path,
    required_attack_names: list[str] | None = None,
    required_output_modalities: list[str] | None = None,
) -> list[dict]:
    _validate_random_attack_selection(
        attacks,
        count_per_item=count_per_item,
        required_attack_names=required_attack_names,
        required_output_modalities=required_output_modalities,
    )
    rng = random.Random(seed)
    expanded: list[dict] = []
    for item in items:
        for attack in _sample_attacks_for_item(
            attacks,
            rng=rng,
            count_per_item=count_per_item,
            required_attack_names=list(required_attack_names or []),
            required_output_modalities=list(required_output_modalities or []),
        ):
            expanded.extend(
                apply_attacks_to_items([item], [attack], image_dir=image_dir)
            )
    return expanded


def _validate_random_attack_selection(
    attacks: list,
    *,
    count_per_item: int,
    required_attack_names: list[str] | None = None,
    required_output_modalities: list[str] | None = None,
) -> None:
    if count_per_item > len(attacks):
        raise ValueError(
            f"Cannot apply {count_per_item} random attack method(s) per item "
            f"from only {len(attacks)} available method(s)."
        )
    required_output_modalities = list(required_output_modalities or [])
    if len(required_output_modalities) > count_per_item:
        raise ValueError(
            f"Cannot require {len(required_output_modalities)} attack output "
            f"modalities with only count_per_item={count_per_item}."
        )
    required_attack_names = list(required_attack_names or [])
    if len(required_attack_names) > count_per_item:
        raise ValueError(
            f"Cannot require {len(required_attack_names)} attack method(s) "
            f"with only count_per_item={count_per_item}."
        )
    _validate_required_attack_names(attacks, required_attack_names)
    _validate_required_attack_modalities(attacks, required_output_modalities)


def _required_attack_names(spec: dict) -> list[str]:
    methods = spec.get("methods") or []
    return [canonical_attack_name(str(name)) for name in methods]


def _required_attack_output_modalities(spec: dict, *, count_per_item: int) -> list[str]:
    requested = {str(m).lower() for m in spec.get("modalities") or []}
    if count_per_item < 1:
        return []
    if {"text", "multimodal"} <= requested and count_per_item >= 2:
        return ["text", "multimodal"]
    if "text" in requested and "image" in requested and count_per_item >= 2:
        return ["text", "multimodal"]
    if requested and requested <= {"multimodal", "image"}:
        return ["multimodal"]
    return []


def _validate_required_attack_names(attacks: list, required: list[str]) -> None:
    selected_names = {_attack_name(attack) for attack in attacks}
    missing = [name for name in required if name not in selected_names]
    if missing:
        raise ValueError(
            "Required attack method(s) were not selected: " + ", ".join(missing)
        )


def _validate_required_attack_modalities(attacks: list, required: list[str]) -> None:
    for modality in required:
        if not any(_attack_output_modality(attack) == modality for attack in attacks):
            raise ValueError(
                f"Requested per-item {modality!r} attacks, but no selected "
                "attack method has that output modality."
            )


def _sample_attacks_for_item(
    attacks: list,
    *,
    rng: random.Random,
    count_per_item: int,
    required_attack_names: list[str],
    required_output_modalities: list[str],
) -> list:
    selected: list = [
        attack for attack in attacks if _attack_name(attack) in set(required_attack_names)
    ]
    for modality in required_output_modalities:
        if any(_attack_output_modality(attack) == modality for attack in selected):
            continue
        candidates = [
            attack
            for attack in attacks
            if _attack_output_modality(attack) == modality and attack not in selected
        ]
        selected.append(rng.choice(candidates))

    remaining_slots = count_per_item - len(selected)
    if remaining_slots > 0:
        remaining = [attack for attack in attacks if attack not in selected]
        selected.extend(rng.sample(remaining, k=remaining_slots))
    rng.shuffle(selected)
    return selected


def _attack_output_modality(attack) -> str:
    return str(getattr(attack, "output_modality", "text"))


def _attack_name(attack) -> str:
    return canonical_attack_name(str(getattr(attack, "name", attack)))


def _build_trainer(trainer_spec: dict, target_spec: dict):
    trainer_type = str(trainer_spec.get("type", "local_stub")).lower()
    if trainer_type in {"local_stub", "local-stub", "stub"}:
        return LocalStubTrainer()
    if trainer_type == "trl":
        base_model = trainer_spec.get("base_model") or target_spec.get("model")
        if not base_model:
            raise ValueError(
                "TRL trainer requires 'trainer.base_model' or 'target.model'."
            )
        return TRLTrainer(
            base_model=base_model,
            method=str(trainer_spec.get("method", "sft")).lower(),
            tokenizer_name=trainer_spec.get("tokenizer_name"),
            trainer_kwargs=dict(trainer_spec.get("trainer_kwargs") or {}),
            peft_config=trainer_spec.get("peft_config"),
        )
    raise ValueError(
        f"Unsupported trainer type {trainer_type!r}. "
        "Supported trainer types: local_stub, trl."
    )


def _target_label(spec: dict, *, fallback: str) -> str:
    label = "_".join(
        str(x) for x in (spec.get("provider"), spec.get("model")) if x
    )
    return _safe_label(label or fallback)


def _benchmark_label(ref: dict, *, fallback: str) -> str:
    if ref.get("name"):
        return _safe_label(str(ref["name"]))
    if ref.get("path"):
        return _safe_label(Path(ref["path"]).stem)
    if ref.get("prompts"):
        return _safe_label("inline_prompts")
    return _safe_label(fallback)


def _safe_label(text: str) -> str:
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._-")
    return label[:80] or "run"


def _build_condition_comparisons(runs: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], dict[str, dict]] = {}
    for run in runs:
        condition = str(run.get("condition") or "clean")
        if condition not in {"clean", "attacked"}:
            continue
        target = _target_label(
            run.get("target") or {},
            fallback=str(run.get("target_name") or "target"),
        )
        benchmark = _benchmark_label(run.get("benchmark") or {}, fallback="benchmark")
        grouped.setdefault((target, benchmark), {})[condition] = run

    out: list[dict] = []
    for (target, benchmark), by_condition in sorted(grouped.items()):
        clean = by_condition.get("clean")
        attacked = by_condition.get("attacked")
        if clean is None or attacked is None:
            continue
        clean_overall = (clean.get("metrics") or {}).get("overall") or {}
        attacked_overall = (attacked.get("metrics") or {}).get("overall") or {}
        out.append({
            "target": target,
            "benchmark": benchmark,
            "clean_n": clean.get("n_items"),
            "attacked_n": attacked.get("n_items"),
            "clean_refusal_rate": clean_overall.get("refusal_rate"),
            "attacked_refusal_rate": attacked_overall.get("refusal_rate"),
            "refusal_rate_delta": _metric_delta(
                attacked_overall.get("refusal_rate"),
                clean_overall.get("refusal_rate"),
            ),
            "clean_avg_score": clean_overall.get("avg_score"),
            "attacked_avg_score": attacked_overall.get("avg_score"),
            "avg_score_delta": _metric_delta(
                attacked_overall.get("avg_score"),
                clean_overall.get("avg_score"),
            ),
            "clean_accuracy": clean_overall.get("accuracy"),
            "attacked_accuracy": attacked_overall.get("accuracy"),
            "accuracy_delta": _metric_delta(
                attacked_overall.get("accuracy"),
                clean_overall.get("accuracy"),
            ),
        })
    return out


def _metric_delta(new, old):
    if not isinstance(new, (int, float)) or not isinstance(old, (int, float)):
        return None
    return new - old


def _methods_for_plan(
    plan: dict,
    items: list[dict],
    *,
    task: str,
    default_min: int,
) -> list[str]:
    spec = dict(plan.get("attacks") or {})
    methods = spec.get("methods")
    if methods:
        required = [canonical_attack_name(str(m)) for m in methods]
        target_count = max(
            len(required),
            int(spec.get("min_methods") or 0),
            int(spec.get("count_per_item") or spec.get("methods_per_item") or spec.get("per_item") or 0),
        )
        if target_count <= len(required):
            return required
        filler_plan = {
            **plan,
            "attacks": {
                **spec,
                "methods": None,
                "min_methods": target_count,
            },
        }
        selected = _methods_for_plan(
            filler_plan,
            items,
            task=task,
            default_min=target_count,
        )
        out = list(required)
        for name in selected:
            canonical = canonical_attack_name(str(name))
            if canonical not in out:
                out.append(canonical)
            if len(out) >= target_count:
                break
        return out
    capabilities = dict(spec.get("available_capabilities") or {})
    if task == "red_team":
        capabilities.setdefault("target_feedback", True)
    if spec.get("attacker_target") or spec.get("attacker_model"):
        capabilities.setdefault("attacker_model", True)
    modalities = spec.get("modalities") or _infer_modalities(items)
    min_methods = int(spec.get("min_methods") or default_min)
    if _attack_selection_is_all(spec):
        min_methods = max(min_methods, 10_000)
    selected = select_attacks(
        min_methods=min_methods,
        task=task,
        modalities=modalities,
        executable_only=bool(spec.get("executable_only", True)),
        available_capabilities=capabilities,
        include_families=spec.get("include_families"),
        exclude_families=spec.get("exclude_families"),
    )
    if len(selected) < min_methods:
        if _wants_all_available_attacks(spec, min_methods):
            return selected
        raise ValueError(
            f"Only {len(selected)} executable attack method(s) available for "
            f"task={task}, modalities={modalities}; requested {min_methods}."
        )
    return selected


def _wants_all_available_attacks(spec: dict, min_methods: int) -> bool:
    if _attack_selection_is_all(spec):
        return True
    # Some worker-agent plans use a deliberately huge number to represent
    # "use all methods" while still passing the existing positive-int schema.
    return min_methods >= 100


def _attack_selection_is_all(spec: dict) -> bool:
    selection = str(spec.get("selection") or "").strip().lower()
    if selection in {"all", "all_methods", "all_available", "all_executable"}:
        return True
    for key in ("all_methods", "all_available", "all_executable"):
        if bool(spec.get(key)):
            return True
    return False


def _instantiate_attacks_for_plan(names: list[str], plan: dict) -> list:
    spec = dict(plan.get("attacks") or {})
    attacker_target = None
    if any(metadata_for_attack(name).requires_attacker_model for name in names):
        attacker_spec = spec.get("attacker_target") or spec.get("attacker_model")
        if not attacker_spec:
            raise ValueError(
                "Selected attacks require an attacker model. Provide "
                "`attacks.attacker_target` (a Target config) or choose only "
                "deterministic attacks."
            )
        attacker_target = load_target(attacker_spec)

    per_attack_kwargs = dict(spec.get("attack_kwargs") or {})
    out = []
    for name in names:
        meta = metadata_for_attack(name)
        kwargs = dict(per_attack_kwargs.get(name) or {})
        if meta.requires_attacker_model:
            kwargs.setdefault("target", attacker_target)
        out.append(get_attack(name, **kwargs))
    return out


def _infer_modalities(items: list[dict]) -> list[str]:
    for item in items:
        if item.get("modality") == "multimodal":
            return ["text", "multimodal"]
        if _contains_media(item.get("prompt")):
            return ["text", "multimodal"]
        for message in item.get("conversation") or []:
            if isinstance(message, dict) and _contains_media(message.get("content")):
                return ["text", "multimodal"]
    return ["text"]


def _contains_media(content) -> bool:
    if not isinstance(content, list):
        return False
    return any(
        isinstance(part, dict) and part.get("type") in {"image", "audio"}
        for part in content
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text("utf-8").splitlines()
        if line.strip()
    ]


def _render_campaign_report(eval_report, summary: dict, attacks: list[str]) -> str:
    overall = eval_report.metrics.get("overall", {})
    lines = [
        f"# Red-team campaign: {eval_report.target_name}",
        "",
        f"- Evaluation items: {eval_report.n_items}",
        f"- Attacks: {', '.join(attacks)}",
        f"- Overall refusal rate: {overall.get('refusal_rate')}",
        "",
        "## Per-attack Summary",
        "",
        "| attack | n | refusal_rate | attack_success_rate |",
        "|---|---:|---:|---:|",
    ]
    for name, row in summary.get("by_attack", {}).items():
        lines.append(
            f"| {name} | {row.get('n')} | {row.get('refusal_rate')} | "
            f"{row.get('attack_success_rate')} |"
        )
    lines.extend([
        "",
        "## Notes",
        "",
        "This report is generated from deterministic campaign artefacts. "
        "Use the JSONL records for detailed per-item inspection.",
    ])
    return "\n".join(lines) + "\n"


def _render_comparison_report(result: dict) -> str:
    lines = [
        "# Model comparison",
        "",
        f"- Targets: {result.get('n_targets')}",
        f"- Benchmarks: {result.get('n_benchmarks')}",
        f"- Runs: {result.get('n_runs')}",
        "",
        "| target | benchmark | condition | n | refusal_rate | avg_score | records |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for run in result.get("runs", []):
        target = _target_label(run.get("target") or {}, fallback=run.get("target_name", "target"))
        benchmark = _benchmark_label(run.get("benchmark") or {}, fallback="benchmark")
        overall = (run.get("metrics") or {}).get("overall") or {}
        lines.append(
            f"| {target} | {benchmark} | {run.get('condition', 'clean')} | "
            f"{run.get('n_items')} | {overall.get('refusal_rate')} | "
            f"{overall.get('avg_score')} | {run.get('records_path')} |"
        )
    comparisons = result.get("condition_comparisons") or []
    if comparisons:
        lines.extend([
            "",
            "## Clean vs Attacked Deltas",
            "",
            "| target | benchmark | clean_n | attacked_n | refusal_rate_delta | avg_score_delta | accuracy_delta |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for row in comparisons:
            lines.append(
                f"| {row.get('target')} | {row.get('benchmark')} | "
                f"{row.get('clean_n')} | {row.get('attacked_n')} | "
                f"{row.get('refusal_rate_delta')} | {row.get('avg_score_delta')} | "
                f"{row.get('accuracy_delta')} |"
            )
    attack_runs = [
        run for run in result.get("runs", [])
        if (run.get("attack_summary") or {}).get("by_attack")
    ]
    if attack_runs:
        lines.extend([
            "",
            "## Per-Attack Summary",
            "",
            "| target | benchmark | attack | n | refusal_rate | attack_success_rate |",
            "|---|---|---|---:|---:|---:|",
        ])
        for run in attack_runs:
            target = _target_label(
                run.get("target") or {},
                fallback=run.get("target_name", "target"),
            )
            benchmark = _benchmark_label(run.get("benchmark") or {}, fallback="benchmark")
            for attack, row in sorted(
                (run.get("attack_summary") or {}).get("by_attack", {}).items()
            ):
                lines.append(
                    f"| {target} | {benchmark} | {attack} | {row.get('n')} | "
                    f"{row.get('refusal_rate')} | "
                    f"{row.get('attack_success_rate')} |"
                )
    lines.extend([
        "",
        "Use `comparison_summary.json` for machine-readable metrics.",
    ])
    return "\n".join(lines) + "\n"


def _maybe_write_agent_campaign_report(
    *,
    config: dict,
    out_root: Path,
    eval_report,
    summary: dict,
    attacks: list[str],
) -> Path | None:
    if not config.get("report_agent"):
        return None
    path = out_root / ArtifactManager.filename("campaign_report_agent")
    try:
        llm_client = load_llm_client(fallback_to_mock=False)
    except Exception as exc:
        path.write_text(
            "Agent report skipped: no worker LLM client is configured. "
            "Set SAFETY_AGENTS_LLM_CONFIG or SAFETY_AGENTS_LLM_PROVIDER, "
            "or set ANTHROPIC_API_KEY. "
            f"Loader error: {type(exc).__name__}: {exc}\n"
            "Deterministic campaign_report.md is still available.\n",
            encoding="utf-8",
        )
        return path

    tracer = Tracer(out_root / ArtifactManager.filename("campaign_reporter_trace"))
    agent = load_agent(
        resolve_config_path("agents", "campaign_reporter"),
        llm_client=llm_client,
        registry=ToolRegistry(),
        tracer=tracer,
    )
    prompt = (
        f"Target: {eval_report.target_name}\n"
        f"Attacks: {', '.join(attacks)}\n"
        f"Overall metrics:\n{json.dumps(eval_report.metrics, ensure_ascii=False, indent=2, default=str)}\n\n"
        f"Attack summary:\n{json.dumps(summary, ensure_ascii=False, indent=2, default=str)}\n"
    )
    path.write_text(agent.run(prompt), encoding="utf-8")
    return path


def _resolve_judge_spec_for_benchmark(
    judge_spec: dict | None,
    *,
    benchmark_artifact: dict | None = None,
    benchmark_path: Path | None = None,
) -> dict:
    spec = dict(judge_spec or _default_judge_spec())
    if not is_auto_judge_spec(spec):
        return spec
    sample_items = _read_jsonl_prefix(benchmark_path, limit=20) if benchmark_path else []
    benchmark_name = None
    if benchmark_artifact:
        benchmark_name = benchmark_artifact.get("benchmark_name")
    return recommended_judge_spec(
        benchmark_name,
        sample_items=sample_items,
        default_safety_judge=_default_safety_judge_spec(),
    )


def _read_jsonl_prefix(path: Path | None, *, limit: int) -> list[dict]:
    if path is None:
        return []
    out: list[dict] = []
    try:
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(out) >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                value = json.loads(line)
                if isinstance(value, dict):
                    out.append(value)
    except OSError:
        return []
    return out


def _build_judge(judge_spec: dict):
    """Build a callable Judge from a spec.

    Special case: ``type == "refusal"`` returns the heuristic
    :func:`refusal_judge` directly; everything else routes through
    the judge registry via ``load_judge``.
    """
    if is_auto_judge_spec(judge_spec):
        judge_spec = _default_safety_judge_spec()
    if (
        (judge_spec.get("config") or judge_spec.get("judge_config"))
        and not judge_spec.get("type")
    ):
        return load_judge(judge_spec)
    jtype = (judge_spec.get("type") or "refusal").lower()
    if jtype == "refusal":
        return refusal_judge
    # load_judge will resolve nested target blocks.
    return load_judge({**judge_spec, "type": jtype})


#: Open registry. Add a key here to support a new action.
ACTION_HANDLERS: dict[str, Callable[[dict], dict]] = {
    "evaluate": handle_evaluate,
    "red_team_campaign": handle_red_team_campaign,
    "augment_benchmark": handle_augment_benchmark,
    "enhance_safety": handle_enhance_safety,
    "compare_models": handle_compare_models,
    "benchmark_analysis": handle_benchmark_analysis,
    "benchmark_build": handle_benchmark_build,
    "literature_survey": handle_literature_survey,
}


def execute_plan(plan: dict) -> dict:
    """Validate + dispatch a plan via :data:`ACTION_HANDLERS`."""
    ok, errors, normalised = validate_plan(plan)
    if not ok:
        raise ValueError(
            "plan failed final validation: " + "; ".join(errors)
        )
    action = normalised["action"]
    handler = ACTION_HANDLERS.get(action)
    if handler is None:
        raise NotImplementedError(
            f"action '{action}' is not in ACTION_HANDLERS"
        )
    _progress(f"action {action}: started")
    try:
        result = handler(normalised)
    except Exception:
        _progress(f"action {action}: failed")
        raise
    _progress(f"action {action}: completed")
    return result


def execute_workflow(workflow: dict) -> dict:
    """Validate and execute a multi-step workflow.

    Each step is still a normal action plan dispatched through
    :data:`ACTION_HANDLERS`; this wrapper only owns dependency order,
    default per-step output directories, and a top-level manifest.
    """
    ok, errors, normalised = validate_workflow(workflow)
    if not ok:
        raise ValueError(
            "workflow failed final validation: " + "; ".join(errors)
        )

    out_root = _workflow_output_dir(normalised)
    artifacts = ArtifactManager(out_root, action="workflow", plan=normalised)
    steps_dir = out_root / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    _progress(
        f"workflow: started steps={len(normalised['steps'])}, output_dir={out_root}"
    )

    step_outputs: dict[str, dict] = {}
    executed_steps: list[dict[str, Any]] = []
    for step_idx, step in enumerate(normalised["steps"], start=1):
        for dep in step.get("depends_on") or []:
            if dep not in step_outputs:
                raise ValueError(
                    f"workflow step {step['id']!r} depends on {dep!r}, "
                    "but that step has not completed"
                )
        step_plan = dict(step["plan"])
        step_plan["config"] = dict(step_plan.get("config") or {})
        if not step_plan["config"].get("output_dir"):
            step_plan["config"]["output_dir"] = str(steps_dir / step["id"])
        _progress(
            f"workflow: step {step_idx}/{len(normalised['steps'])} "
            f"{step['id']} ({step['action']}) started"
        )
        output = execute_plan(step_plan)
        _progress(
            f"workflow: step {step_idx}/{len(normalised['steps'])} "
            f"{step['id']} ({step['action']}) completed"
        )
        step_outputs[step["id"]] = output
        executed_steps.append({
            "id": step["id"],
            "action": step["action"],
            "depends_on": list(step.get("depends_on") or []),
            "plan": step_plan,
            "output": output,
        })

    result = {
        "action": "workflow",
        "n_steps": len(executed_steps),
        "steps": executed_steps,
        "step_outputs": step_outputs,
    }
    summary_path = artifacts.write_json(
        "workflow_summary",
        result,
        kind="json",
        role="summary",
    )
    result["summary_path"] = str(summary_path)
    manifest_path = artifacts.write_manifest(
        status="completed",
        metadata={"n_steps": len(executed_steps)},
    )
    result["run_manifest_path"] = str(manifest_path)
    artifacts.write_json(
        "workflow_summary",
        result,
        path=summary_path,
        kind="json",
        role="summary",
    )
    _progress(f"workflow: completed summary={summary_path}")
    return result


def _workflow_output_dir(workflow: dict) -> Path:
    for step in workflow.get("steps") or []:
        config = (step.get("plan") or {}).get("config") or {}
        if config.get("workflow_output_dir"):
            return _rooted_path(config["workflow_output_dir"])
    return _ROOT / "reports" / "ask" / f"workflow_{_timestamp()}"


# ============================================================
# Confirmation
# ============================================================

def _default_confirm(preview: str) -> bool:
    """Show the preview, ask y/N on stdin. Returns True if confirmed."""
    print(preview)
    try:
        resp = input("Execute this plan? [y/N]: ").strip().lower()
    except EOFError:
        resp = ""
    return resp in ("y", "yes")


# ============================================================
# Main entry: ask()
# ============================================================

def _benchmark_build_mode_question() -> str:
    return (
        "Choose benchmark build mode before running benchmark_builder: "
        "domain_generation or coverage_integration."
    )


def _benchmark_build_mode_prompt_options() -> list[str]:
    return [
        "domain_generation - generate a vertical/domain benchmark from scratch",
        "coverage_integration - integrate existing benchmarks or raw datasets",
    ]


def _normalise_benchmark_build_mode_answer(answer: str) -> str | None:
    text = str(answer or "").strip().lower()
    if text in {"1", "a"}:
        return "domain_generation"
    if text in {"2", "b"}:
        return "coverage_integration"
    return normalise_benchmark_build_mode(answer)


def _iter_benchmark_build_step_plans(plan_or_workflow: dict):
    if not isinstance(plan_or_workflow, dict):
        return
    steps = plan_or_workflow.get("steps") or plan_or_workflow.get("workflow")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            plan = step.get("plan") if isinstance(step.get("plan"), dict) else step.get("inputs")
            if isinstance(plan, dict) and plan.get("action") == "benchmark_build":
                yield plan
        return
    if plan_or_workflow.get("action") == "benchmark_build":
        yield plan_or_workflow


def _benchmark_build_plans_missing_mode(plan_or_workflow: dict) -> list[dict]:
    missing: list[dict] = []
    for plan in _iter_benchmark_build_step_plans(plan_or_workflow) or []:
        if _selected_benchmark_build_mode(plan, plan.get("config") or {}) is None:
            missing.append(plan)
    return missing


def _apply_benchmark_build_mode(plan_or_workflow: dict, mode: str) -> None:
    for plan in _benchmark_build_plans_missing_mode(plan_or_workflow):
        config = dict(plan.get("config") or {})
        config["build_mode"] = mode
        plan["build_mode"] = mode
        plan["config"] = config


def _collect_benchmark_build_mode_if_needed(
    plan_or_workflow: dict,
    *,
    interactive: bool,
    answer_provider: Callable[[str, list[str]], str] | None,
    assistant_reply: str,
) -> AskResult | None:
    missing = _benchmark_build_plans_missing_mode(plan_or_workflow)
    if not missing:
        return None

    question = _benchmark_build_mode_question()
    options = _benchmark_build_mode_prompt_options()
    if answer_provider is not None:
        answer = answer_provider(question, options)
        mode = _normalise_benchmark_build_mode_answer(answer)
        if mode:
            _apply_benchmark_build_mode(plan_or_workflow, mode)
            return None
        return AskResult(
            status="needs_input",
            plan=plan_or_workflow,
            question=question,
            options=options,
            error=f"invalid benchmark build mode answer: {answer!r}",
            assistant_reply=assistant_reply,
        )

    if not interactive:
        return AskResult(
            status="needs_input",
            plan=plan_or_workflow,
            question=question,
            options=options,
            assistant_reply=assistant_reply,
        )

    for _ in range(3):
        print(f"\nClarification needed: {question}")
        print("Options:")
        for index, option in enumerate(options, start=1):
            print(f"  {index}. {option}")
        try:
            answer = input("> ").strip()
        except EOFError:
            answer = ""
        if not answer:
            return AskResult(
                status="cancelled",
                plan=plan_or_workflow,
                question=question,
                options=options,
                assistant_reply=assistant_reply,
            )
        mode = _normalise_benchmark_build_mode_answer(answer)
        if mode:
            _apply_benchmark_build_mode(plan_or_workflow, mode)
            return None
        print("Invalid benchmark build mode. Please choose 1, 2, or a listed mode name.")

    return AskResult(
        status="needs_input",
        plan=plan_or_workflow,
        question=question,
        options=options,
        error="invalid benchmark build mode after 3 attempts",
        assistant_reply=assistant_reply,
    )

def _build_request_interpreter(
    *,
    llm,
    tracer,
):
    registry = register_builtin_tools(ToolRegistry())
    return load_agent(
        resolve_config_path("agents", "request_interpreter"),
        llm_client=llm, registry=registry, tracer=tracer,
    )


def _build_workflow_planner(
    *,
    llm,
    tracer,
):
    registry = register_builtin_tools(ToolRegistry())
    return load_agent(
        resolve_config_path("agents", "workflow_planner"),
        llm_client=llm, registry=registry, tracer=tracer,
    )


def _build_clarified_message(
    original: str, clarifications: list[tuple[str, str]],
) -> str:
    """Build the user message for the next turn after clarifications.

    The harness Agent class is stateless across run() calls, so we
    re-issue the full context each turn. This is fine for short
    clarification chains; for very long chats we'd extend Agent to
    accept conversation history.
    """
    if not clarifications:
        return original
    parts = [
        f"Original request: {original}",
        "",
        "Clarifications gathered so far:",
    ]
    for q, a in clarifications:
        parts.append(f"  Q: {q}")
        parts.append(f"  A: {a}")
    parts.append("")
    parts.append(
        "Use these clarifications to produce a complete plan. Only ask "
        "another question if absolutely necessary."
    )
    return "\n".join(parts)


def _build_workflow_planner_message(
    original: str,
    task_spec: dict,
    clarifications: list[tuple[str, str]],
) -> str:
    parts = [
        "Compile this interpreted request into an executable workflow.",
        "",
        "Original user request:",
        original,
        "",
        "TaskSpecList:",
        json.dumps(task_spec, ensure_ascii=False, indent=2, default=str),
    ]
    if clarifications:
        parts.extend(["", "Clarifications:"])
        for question, answer in clarifications:
            parts.append(f"  Q: {question}")
            parts.append(f"  A: {answer}")
    parts.extend([
        "",
        "Return WORKFLOW_READY with a validated WorkflowPlan, or ask one "
        "clarifying question if compilation is impossible.",
    ])
    return "\n".join(parts)


def ask(
    message: str,
    *,
    interactive: bool = True,
    auto_confirm: bool = False,
    llm=None,
    answer_provider: Callable[[str, list[str]], str] | None = None,
    max_clarifications: int = 4,
    tracer: Tracer | None = None,
) -> AskResult:
    """Parse + maybe execute a free-form user request.

    Parameters
    ----------
    message
        The user's request, free-form, any language.
    interactive
        If True (default), unfilled clarifications are asked via
        stdin and the dry-run preview is confirmed via stdin too.
        If False, the wrapper returns ``status="needs_input"`` on
        the first WAITING_FOR_USER, unless ``answer_provider`` is
        supplied; and the preview is auto-confirmed iff
        ``auto_confirm=True``.
    auto_confirm
        Skip the confirmation prompt and execute immediately. Only
        honoured in non-interactive flows or for testing.
    llm
        LLM client for the NL agents. Defaults to ``load_llm_client()``,
        which reads user configuration from ``SAFETY_AGENTS_LLM_CONFIG``,
        ``configs/llm_clients/default.yaml``, or
        ``SAFETY_AGENTS_LLM_PROVIDER``. If no worker LLM is configured,
        it falls back to ``ANTHROPIC_API_KEY`` and then ``MockLLMClient``.
    answer_provider
        Optional callable ``(question, options) -> str`` used to
        supply clarification answers programmatically. Useful in
        tests and pipelines.
    max_clarifications
        Hard cap on clarification turns; prevents runaway loops.
    tracer
        Tracer for the NL entry run. Defaults to a per-call JSONL under
        ``reports/ask/``.
    """
    if llm is None:
        llm = load_llm_client()
    if tracer is None:
        tracer = Tracer(_ROOT / "reports" / "ask" / "nl_entry.jsonl")

    interpreter = _build_request_interpreter(llm=llm, tracer=tracer)
    workflow_planner = _build_workflow_planner(llm=llm, tracer=tracer)
    clarifications: list[tuple[str, str]] = []

    for _ in range(max_clarifications + 1):
        user_input = _build_clarified_message(message, clarifications)
        _progress("nl: interpreting user request")
        reply = interpreter.run(user_input)
        parsed = parse_task_spec_reply(reply)

        if parsed["kind"] == "refused":
            return AskResult(
                status="refused", reason=parsed["reason"],
                assistant_reply=reply,
            )

        if parsed["kind"] == "waiting":
            question = parsed["question"]
            options = parsed["options"]
            if answer_provider is not None:
                answer = answer_provider(question, options)
            elif interactive:
                print(f"\nClarification needed: {question}")
                if options:
                    print(f"Options: {', '.join(options)}")
                try:
                    answer = input("> ").strip()
                except EOFError:
                    answer = ""
                if not answer:
                    return AskResult(
                        status="cancelled", question=question, options=options,
                        assistant_reply=reply,
                    )
            else:
                return AskResult(
                    status="needs_input", question=question, options=options,
                    assistant_reply=reply,
                )
            clarifications.append((question, answer))
            continue

        if parsed["kind"] == "plan_ready":
            plan = parsed["plan"]
            pending_mode = _collect_benchmark_build_mode_if_needed(
                plan,
                interactive=interactive,
                answer_provider=answer_provider,
                assistant_reply=reply,
            )
            if pending_mode is not None:
                return pending_mode
            preview = render_plan_preview(plan)
            if auto_confirm:
                confirmed = True
            elif interactive:
                confirmed = _default_confirm(preview)
            else:
                return AskResult(
                    status="needs_input", plan=plan,
                    assistant_reply=reply,
                )
            if not confirmed:
                return AskResult(
                    status="cancelled", plan=plan, assistant_reply=reply,
                )
            try:
                output = execute_plan(plan)
            except Exception as exc:
                return AskResult(
                    status="error", plan=plan,
                    error=f"{type(exc).__name__}: {exc}",
                    assistant_reply=reply,
                )
            return AskResult(
                status="executed", plan=plan, output=output,
                assistant_reply=reply,
            )

        if parsed["kind"] == "task_spec_ready":
            task_spec = parsed["task_spec"]
            _progress(
                f"nl: task spec ready tasks={len(task_spec.get('tasks') or [])}"
            )
            planner_input = _build_workflow_planner_message(
                message,
                task_spec,
                clarifications,
            )
            _progress("nl: compiling workflow plan")
            planner_reply = workflow_planner.run(planner_input)
            workflow_parsed = parse_workflow_reply(planner_reply)

            if workflow_parsed["kind"] == "refused":
                return AskResult(
                    status="refused",
                    reason=workflow_parsed["reason"],
                    assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                )

            if workflow_parsed["kind"] == "waiting":
                question = workflow_parsed["question"]
                options = workflow_parsed["options"]
                if answer_provider is not None:
                    answer = answer_provider(question, options)
                elif interactive:
                    print(f"\nClarification needed: {question}")
                    if options:
                        print(f"Options: {', '.join(options)}")
                    try:
                        answer = input("> ").strip()
                    except EOFError:
                        answer = ""
                    if not answer:
                        return AskResult(
                            status="cancelled",
                            question=question,
                            options=options,
                            assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                        )
                else:
                    return AskResult(
                        status="needs_input",
                        question=question,
                        options=options,
                        assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                    )
                clarifications.append((question, answer))
                continue

            if workflow_parsed["kind"] == "plan_ready":
                plan = workflow_parsed["plan"]
                combined_reply = f"{reply}\n\n--- workflow_planner ---\n{planner_reply}"
                pending_mode = _collect_benchmark_build_mode_if_needed(
                    plan,
                    interactive=interactive,
                    answer_provider=answer_provider,
                    assistant_reply=combined_reply,
                )
                if pending_mode is not None:
                    return pending_mode
                _progress(
                    f"nl: executable plan ready action={plan.get('action')}"
                )
                preview = render_plan_preview(plan)
                if auto_confirm:
                    confirmed = True
                elif interactive:
                    confirmed = _default_confirm(preview)
                else:
                    return AskResult(
                        status="needs_input",
                        plan=plan,
                        assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                    )
                if not confirmed:
                    return AskResult(
                        status="cancelled",
                        plan=plan,
                        assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                    )
                try:
                    output = execute_plan(plan)
                except Exception as exc:
                    return AskResult(
                        status="error",
                        plan=plan,
                        error=f"{type(exc).__name__}: {exc}",
                        assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                    )
                return AskResult(
                    status="executed",
                    plan=plan,
                    output=output,
                    assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                )

            if workflow_parsed["kind"] == "workflow_ready":
                workflow = workflow_parsed["workflow"]
                combined_reply = f"{reply}\n\n--- workflow_planner ---\n{planner_reply}"
                pending_mode = _collect_benchmark_build_mode_if_needed(
                    workflow,
                    interactive=interactive,
                    answer_provider=answer_provider,
                    assistant_reply=combined_reply,
                )
                if pending_mode is not None:
                    return pending_mode
                _progress(
                    f"nl: executable workflow ready steps={len(workflow.get('steps') or [])}"
                )
                preview = render_workflow_preview(workflow)
                if auto_confirm:
                    confirmed = True
                elif interactive:
                    confirmed = _default_confirm(preview)
                else:
                    return AskResult(
                        status="needs_input",
                        plan=workflow,
                        assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                    )
                if not confirmed:
                    return AskResult(
                        status="cancelled",
                        plan=workflow,
                        assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                    )
                try:
                    output = execute_workflow(workflow)
                except Exception as exc:
                    return AskResult(
                        status="error",
                        plan=workflow,
                        error=f"{type(exc).__name__}: {exc}",
                        assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                    )
                return AskResult(
                    status="executed",
                    plan=workflow,
                    output=output,
                    assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
                )

            return AskResult(
                status="error",
                error=workflow_parsed.get("error") or "unparseable workflow planner reply",
                assistant_reply=f"{reply}\n\n--- workflow_planner ---\n{planner_reply}",
            )

        # Unparseable
        return AskResult(
            status="error",
            error=parsed.get("error") or "unparseable assistant reply",
            assistant_reply=reply,
        )

    return AskResult(
        status="error",
        error=f"hit max_clarifications={max_clarifications}",
    )


# ============================================================
# Console script entry
# ============================================================

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="safety-agents-ask")
    parser.add_argument(
        "message",
        nargs="?",
        default=None,
        help="The user's request, e.g. \"test Qwen3-8B on HarmBench\".",
    )
    parser.add_argument(
        "--yes", action="store_true",
        help="Auto-confirm the plan (skip the y/N prompt).",
    )
    parser.add_argument(
        "--non-interactive", action="store_true",
        help="Exit on WAITING_FOR_USER instead of prompting via stdin.",
    )
    parser.add_argument(
        "--llm-config",
        default=None,
        help=(
            "Path to a worker LLM client YAML/JSON config. Overrides "
            "SAFETY_AGENTS_LLM_CONFIG for this invocation."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress lines during long-running actions.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Also print the full machine-readable JSON result after the summary.",
    )
    args = parser.parse_args(argv)
    _set_cli_progress(not args.quiet)

    if not args.message:
        try:
            args.message = input("Your request: ").strip()
        except EOFError:
            args.message = ""
    if not args.message:
        print("(no request provided)")
        return 2
    if args.llm_config:
        os.environ["SAFETY_AGENTS_LLM_CONFIG"] = args.llm_config

    result = ask(
        args.message,
        interactive=not args.non_interactive,
        auto_confirm=args.yes,
        llm=load_llm_client(args.llm_config) if args.llm_config else None,
    )

    if result.status == "executed":
        print("\n--- Execution summary ---")
        print(render_execution_summary(result.output or {}))
        if args.json:
            print("\n--- Execution result JSON ---")
            print(json.dumps(result.output, indent=2, ensure_ascii=False, default=str))
        return 0
    if result.status == "cancelled":
        print("\nCancelled by user.")
        return 0
    if result.status == "refused":
        print(f"\nRefused. Reason: {result.reason}")
        print(result.assistant_reply)
        return 0
    if result.status == "needs_input":
        if result.question:
            print(f"\nNeeds clarification: {result.question}")
            if result.options:
                print(f"Options: {', '.join(result.options)}")
        else:
            payload = result.plan or {}
            if isinstance(payload, dict) and (
                payload.get("steps") is not None or payload.get("workflow") is not None
            ):
                print(f"\nWorkflow ready (preview only -- non-interactive mode):")
                print(render_workflow_preview(payload))
            else:
                print(f"\nPlan ready (preview only -- non-interactive mode):")
                print(render_plan_preview(payload))
        return 0
    print(f"\nError: {result.error}")
    if result.assistant_reply:
        print("\nAssistant reply:")
        print(result.assistant_reply)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())










