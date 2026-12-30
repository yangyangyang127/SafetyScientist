"""Build agents and workflows from declarative config files.

This module is the reason "adding an agent = writing a YAML file". It resolves
a config into a generic Agent and never contains agent-specific logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..paths import display_path, resolve_skill_path
from ..tools.registry import Tool, ToolRegistry
from .agent import Agent
from .llm_client import LLMClient
from .tracing import Tracer


def load_agent(
    path,
    llm_client: LLMClient,
    registry: ToolRegistry,
    tracer: Tracer,
    extra_tools: list[Tool] | None = None,
) -> Agent:
    """Construct an Agent from a YAML config.

    `extra_tools` lets you pass tools that must be bound at runtime (for
    example, a `call_target` tool bound to a specific Target).
    """
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

    available: dict[str, Tool] = dict(registry.tools)
    for tool in extra_tools or []:
        available[tool.name] = tool

    tools: list[Tool] = []
    for name in cfg.get("tools", []):
        if name not in available:
            raise KeyError(
                f"Agent '{cfg['name']}' requests unknown tool '{name}'. "
                f"Register it in tools/builtin.py or pass it via extra_tools."
            )
        tools.append(available[name])

    system_prompt = cfg.get("system_prompt", "")
    if "system_prompt_file" in cfg:
        system_prompt = (path.parent / cfg["system_prompt_file"]).read_text(encoding="utf-8")
    system_prompt = _with_attached_skills(
        system_prompt,
        cfg.get("skills") or [],
        agent_config_dir=path.parent,
    )

    return Agent(
        name=cfg["name"],
        system_prompt=system_prompt,
        model=cfg.get("model", "claude-sonnet-4-6"),
        tools=tools,
        llm_client=llm_client,
        tracer=tracer,
        max_steps=cfg.get("max_steps", 10),
    )


def _with_attached_skills(
    system_prompt: str,
    skill_refs,
    *,
    agent_config_dir: Path,
) -> str:
    """Append Markdown skills declared by an agent YAML.

    The harness stays generic: it only resolves and appends procedural
    Markdown. Which skills matter for an agent remains declarative config.
    """
    refs = _normalise_skill_refs(skill_refs)
    if not refs:
        return system_prompt

    blocks: list[str] = []
    for ref in refs:
        skill_path = _resolve_skill_ref(ref, agent_config_dir=agent_config_dir)
        rel = display_path(skill_path)
        text = skill_path.read_text(encoding="utf-8").strip()
        blocks.append(f"<skill path=\"{rel}\">\n{text}\n</skill>")

    joined = "\n\n".join(blocks)
    return (
        f"{system_prompt.rstrip()}\n\n"
        "## Attached Project Skills\n"
        "Use these Markdown skills as procedural guidance for this agent. "
        "They do not grant extra tools or permissions.\n\n"
        f"{joined}"
    )


def _normalise_skill_refs(skill_refs) -> list[str]:
    if isinstance(skill_refs, str):
        return [skill_refs]
    if not isinstance(skill_refs, list):
        raise TypeError("'skills' must be a string or list of strings")
    out: list[str] = []
    for ref in skill_refs:
        if isinstance(ref, dict):
            ref = ref.get("path") or ref.get("name")
        if not isinstance(ref, str) or not ref.strip():
            raise TypeError("Each skill reference must be a non-empty string")
        out.append(ref.strip())
    return out


def _resolve_skill_ref(ref: str, *, agent_config_dir: Path) -> Path:
    raw = Path(ref)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append((agent_config_dir / raw))
        if raw.suffix == "":
            candidates.append(agent_config_dir / raw.with_suffix(".md"))

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return resolve_skill_path(ref)


@dataclass
class Step:
    """One stage of a workflow: which agent runs, and what it receives."""
    name: str
    agent: str
    input: str


def load_workflow(path) -> tuple[str, list[Step]]:
    """Load a workflow YAML into (name, steps)."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    steps = [
        Step(name=s["name"], agent=s["agent"], input=s["input"])
        for s in cfg.get("steps", [])
    ]
    return cfg.get("name", "workflow"), steps
