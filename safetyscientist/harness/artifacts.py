"""Run artifact naming and manifest helpers.

This module is intentionally generic harness code. It does not know how to
evaluate, red-team, or train; it only centralises run directory conventions
and records which files a run produced.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


STANDARD_DIRS: dict[str, str] = {
    "benchmark_source": "benchmark_source",
    "probe_source": "probe_source",
    "materialized_benchmarks": "materialized_benchmarks",
    "eval": "eval",
    "data": "data",
    "models": "models",
    "clean": "clean",
    "attacked": "attacked",
    "attack_images": "attack_images",
    "attack_artifacts": "attack_artifacts",
    "attack_artifact_texts": "texts",
    "attack_artifact_images": "images",
    "attack_artifact_prompts": "prompts",
}


STANDARD_FILES: dict[str, str] = {
    "run_manifest": "run_manifest.json",
    "records": "records.jsonl",
    "eval_report": "report.json",
    "trace": "trace.jsonl",
    "benchmark_source_meta": "{label}.source.json",
    "clean_benchmark": "clean_benchmark.jsonl",
    "expanded_benchmark": "expanded_benchmark.jsonl",
    "attack_selection": "attack_selection.json",
    "attack_failures": "attack_failures.jsonl",
    "attack_summary": "attack_summary.json",
    "attack_artifact_manifest": "manifest.jsonl",
    "campaign_report": "campaign_report.md",
    "campaign_report_agent": "campaign_report_agent.md",
    "campaign_reporter_trace": "campaign_reporter_trace.jsonl",
    "comparison_summary": "comparison_summary.json",
    "comparison_report": "comparison_report.md",
    "workflow_summary": "workflow_summary.json",
    "agent_task": "agent_task.txt",
    "agent_report": "agent_report.md",
    "agent_report_zh": "agent_report.zh.md",
    "agent_report_en": "agent_report.en.md",
    "agent_trace": "agent_trace.jsonl",
    "agent_action_summary": "agent_action_summary.json",
    "enhancement_summary": "enhancement_summary.json",
}


@dataclass
class RunManifest:
    """Serializable metadata for one side-effecting run."""

    action: str
    run_id: str
    root: str
    created_at: str
    status: str = "running"
    plan: dict | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": 1,
            "action": self.action,
            "run_id": self.run_id,
            "root": self.root,
            "created_at": self.created_at,
            "status": self.status,
            "plan": self.plan,
            "metadata": self.metadata,
            "artifacts": self.artifacts,
        }


class ArtifactManager:
    """Own run-root naming and `run_manifest.json` emission."""

    def __init__(
        self,
        root: str | Path,
        *,
        action: str,
        plan: dict | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest = RunManifest(
            action=action,
            run_id=run_id or self.root.name,
            root=str(self.root),
            created_at=_utc_timestamp(),
            plan=plan,
            metadata=dict(metadata or {}),
        )
        self.register_artifact(
            "run_manifest",
            self.file("run_manifest"),
            kind="manifest",
            role="run_index",
        )

    @staticmethod
    def dirname(name: str) -> str:
        return STANDARD_DIRS.get(name, name)

    @staticmethod
    def filename(name: str, **kwargs) -> str:
        template = STANDARD_FILES.get(name, name)
        return template.format(**kwargs) if kwargs else template

    def dir(self, name: str, *parts: str | Path) -> Path:
        path = self.root.joinpath(*(str(p) for p in parts), self.dirname(name))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def file(self, name: str, *parts: str | Path, **kwargs) -> Path:
        filename = self.filename(name, **kwargs)
        path = self.root.joinpath(*(str(p) for p in parts), filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def register_artifact(
        self,
        name: str,
        path: str | Path,
        *,
        kind: str = "artifact",
        role: str | None = None,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        path = Path(path)
        record = {
            "name": name,
            "kind": kind,
            "path": str(path),
            "relative_path": _relative_to(path, self.root),
        }
        if role:
            record["role"] = role
        if description:
            record["description"] = description
        if metadata:
            record["metadata"] = metadata

        for idx, existing in enumerate(self.manifest.artifacts):
            if existing.get("name") == name and existing.get("path") == str(path):
                self.manifest.artifacts[idx] = record
                return record
        self.manifest.artifacts.append(record)
        return record

    def write_json(
        self,
        name: str,
        data: Any,
        *,
        path: str | Path | None = None,
        kind: str = "json",
        role: str | None = None,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        target = Path(path) if path is not None else self.file(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        self.register_artifact(
            name,
            target,
            kind=kind,
            role=role,
            description=description,
            metadata=metadata,
        )
        return target

    def write_text(
        self,
        name: str,
        text: str,
        *,
        path: str | Path | None = None,
        kind: str = "text",
        role: str | None = None,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        target = Path(path) if path is not None else self.file(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        self.register_artifact(
            name,
            target,
            kind=kind,
            role=role,
            description=description,
            metadata=metadata,
        )
        return target

    def write_manifest(
        self,
        *,
        status: str = "completed",
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        self.manifest.status = status
        if metadata:
            self.manifest.metadata.update(metadata)
        path = self.file("run_manifest")
        path.write_text(
            json.dumps(self.manifest.to_dict(), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return path


def _utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _relative_to(path: Path, root: Path) -> str | None:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None
