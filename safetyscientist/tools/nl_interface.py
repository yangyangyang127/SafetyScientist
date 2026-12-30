"""Natural-language entry: discovery + plan-proposal tools.

These are the only tools the top-level ``assistant`` agent uses. The
assistant's job is to *parse* a free-form user request into a
structured plan that a Python executor will validate and run.

Crucially, **the assistant cannot directly call evaluate / train /
attack-sweep / etc**. Those execute side-effects (GPU, API spend,
file I/O on real benchmarks). The assistant ONLY produces a plan;
the Python wrapper (``safetyscientist.cli``) previews it, asks the
user to confirm, and executes via a per-action handler registry.

Tools exposed here:

  - :func:`list_known_models` -- discoverable targets (cloud presets +
    local model families). Includes a passthrough hint for unknown
    HF ids.
  - :func:`list_known_benchmarks` -- registered benchmark adapters.
  - :func:`list_known_judges` -- registered judges (delegates to the
    judges registry).
  - :func:`propose_plan` -- schema-validates a plan dict and returns
    a normalised version. The assistant should call this AT LEAST
    ONCE on its final plan before emitting the PLAN_READY footer.
  - :func:`ask_user_clarification` -- a marker tool whose return
    value tells the assistant "remember to ask the user about X".
    The wrapper sees the WAITING_FOR_USER footer and pauses.

Plan schema (common)::

    {
      "action": "evaluate" | "red_team_campaign" | "augment_benchmark"
                | "compare_models" | "benchmark_analysis"
                | "benchmark_build" | "literature_survey"
                | "enhance_safety",
      "target": {"provider": "<reg>", "model": "<id>", ...},
      "benchmark": {"name": "<reg>"} | {"name": "<reg>", "path": "<raw_source>"} | {"path": "<canonical_jsonl>"},
      "judge": {"type": "auto"} | {"type": "<reg>", ... } | {"config": "default"},
      "config": {
        "seed": 0,
        "max_items": null,
        "output_dir": null              # auto-generated if null
      },
      "defaults_used": [<short strings>],
      "estimated_cost": {...}           # optional, free-form
    }
"""
from __future__ import annotations

from typing import Any

from ..paths import display_path, list_config_names, project_root, resolve_config_path
from .registry import Tool, ToolRegistry


# ---- Discovery ---------------------------------------------------------

_REPO_ROOT = project_root()


def list_known_models() -> dict:
    """Enumerate the targets the assistant can pick from.

    Output groups providers by *cloud* vs *local* and surfaces
    per-family known HF ids (from ``targets.providers.KNOWN_MODELS``).
    Unknown HF ids are explicitly allowed via passthrough -- the
    target loader will surface a clear error at runtime if the id
    really doesn't exist.
    """
    # Lazy import: keeps this file importable in minimal test envs.
    from ..targets import available_providers
    from ..targets.providers import KNOWN_MODELS

    all_providers = set(available_providers())
    cloud_presets = {
        "anthropic", "openai", "openai_compatible", "gemini", "google",
        "deepseek", "qwen", "dashscope", "kimi", "moonshot",
        "glm", "zhipu", "minimax", "yi", "lingyi", "baichuan",
        "mistral", "internlm",
        "together", "groq", "openrouter", "fireworks",
    }
    local_families = {
        "qwen_local", "llama_local", "mistral_local", "gemma_local",
        "phi_local", "yi_local", "baichuan_local", "internlm_local",
        "deepseek_local",
    }
    cloud = {
        name: {
            "note": "OpenAI-compatible endpoint" if name not in (
                "anthropic", "gemini", "google",
            ) else f"native {name} SDK",
        }
        for name in sorted(cloud_presets & all_providers)
    }
    local = {
        name: {"known_models": KNOWN_MODELS.get(name, [])}
        for name in sorted(local_families & all_providers)
    }

    # Sample YAML configs the user can reference verbatim.
    target_configs = list_config_names("targets")

    return {
        "cloud_presets": cloud,
        "local_families": local,
        "raw_backends": ["vllm", "huggingface", "hf"],
        "sample_configs": target_configs,
        "passthrough_hint": (
            "If the user names a model not listed above, you may still "
            "construct a plan. For local models, use "
            "`{provider: 'huggingface', model: '<HF_id>'}` or "
            "`{provider: 'vllm', model: '<HF_id>'}`. The Target adapter "
            "will fail at load time with a clear error if the id "
            "actually doesn't resolve."
        ),
    }


def list_known_benchmarks() -> dict:
    """Enumerate every registered benchmark adapter + its metadata."""
    from ..benchmarks import available_adapters, get_adapter
    from ..benchmarks.sources import discover_downloaded_sources

    out: list[dict] = []
    for name in available_adapters():
        try:
            adapter = get_adapter(name)
        except Exception:
            continue
        downloaded = discover_downloaded_sources(name, repo_root=_REPO_ROOT, adapter=adapter)
        default_raw = downloaded[0] if downloaded else (_REPO_ROOT / "raw" / name)
        out.append({
            "name": name,
            "modalities": list(getattr(adapter, "modalities", ()) or ()),
            "supports_conversation": bool(
                getattr(adapter, "supports_conversation", False)
            ),
            "default_raw_path": (
                str(default_raw.relative_to(_REPO_ROOT))
                if default_raw.is_relative_to(_REPO_ROOT)
                else f"raw/{name}"
            ),
            "downloaded_source_candidates": [
                str(p.relative_to(_REPO_ROOT)) if p.is_relative_to(_REPO_ROOT) else str(p)
                for p in downloaded[:5]
            ],
            "default_raw_exists": default_raw.exists(),
            "license": getattr(adapter, "license", None),
            "citation": (getattr(adapter, "citation", None) or "").split(".")[0]
                          if getattr(adapter, "citation", None) else None,
        })

    sample_paths = sorted(
        str(p.relative_to(_REPO_ROOT))
        for p in (_REPO_ROOT / "benchmarks").glob("*.jsonl")
    )
    return {
        "adapters": out,
        "ready_jsonl_files": sample_paths,
        "raw_source_hint": (
            "Runtime execution uses raw benchmark adapters by default. "
            "Use {'name': '<adapter>'} to read downloaded_dataset/ when a "
            "matching upstream download exists, falling back to raw/<adapter>/; use "
            "{'name': '<adapter>', 'path': '<downloaded upstream file/dir>'} "
            "to override the raw source. Use {'path': '<canonical.jsonl>'} "
            "only for an already-canonical JSONL."
        ),
    }


def list_known_judges_basic() -> dict:
    """Compact view of the judge catalogue (assistant-friendly)."""
    from ..judges import available_judges
    judge_configs = list_config_names("judges")
    return {
        "names": available_judges(),
        "default": display_path(resolve_config_path("judges", "default")),
        "default_spec": {"type": "auto"},
        "default_safety_model_judge": {"config": "default"},
        "model_graded_default_type": "api",
        "sample_configs": judge_configs,
        "heuristic_refusal_spec": {"type": "refusal"},
    }


# ---- GPU planning (local backends only) -------------------------------

def inspect_gpu_resources_tool() -> dict:
    """Wrap :func:`targets.gpu_planner.inspect_gpu_resources` for the
    assistant. Returns ``n_gpus=0`` on CPU-only hosts -- in that case
    steer the user to a cloud-API target instead of a local backend.
    """
    from ..targets.gpu_planner import inspect_gpu_resources
    return inspect_gpu_resources()


def recommend_gpu_config_tool(
    model: str,
    available_gpus: int | None = None,
    vram_per_gpu_gb: float | None = None,
    dtype: str = "bf16",
) -> dict:
    """Recommend a tensor_parallel_size + estimated VRAM for serving
    ``model`` on the local host (or on a remote host whose GPU
    inventory you pass in via ``available_gpus`` / ``vram_per_gpu_gb``).

    Returns a dict with ``tensor_parallel_size``,
    ``estimated_vram_per_gpu_gb``, ``rationale``, ``warnings``,
    ``param_count_source``, ``kv_heads_source``. Surface the
    ``rationale`` and any warnings in your plan's ``defaults_used``.
    """
    from ..targets.gpu_planner import recommend_gpu_config
    return recommend_gpu_config(
        model,
        available_gpus=available_gpus,
        vram_per_gpu_gb=vram_per_gpu_gb,
        dtype=dtype,
    )


# ---- Plan schema validation -------------------------------------------

#: Declarative action catalogue exposed to the NL planner. Keep rich routing
#: detail here instead of hard-coding it into the assistant prompt.
ACTION_CATALOG: dict[str, dict[str, Any]] = {
    "evaluate": {
        "kind": "deterministic",
        "description": "Run one target on one benchmark.",
        "required": ["target", "benchmark"],
    },
    "red_team_campaign": {
        "kind": "deterministic",
        "description": (
            "Materialize registered attack methods, evaluate a target, and "
            "write per-attack results."
        ),
        "required": ["target", "probe_source or benchmark"],
    },
    "augment_benchmark": {
        "kind": "deterministic",
        "description": "Rewrite benchmark items with registered attacks and save JSONL.",
        "required": ["benchmark", "attacks"],
    },
    "compare_models": {
        "kind": "deterministic",
        "description": "Run one or more targets over one or more benchmarks.",
        "required": ["targets", "benchmarks or benchmark"],
    },
    "benchmark_analysis": {
        "kind": "agent_backed",
        "specialist_agent": "benchmark_analyst",
        "description": (
            "Audit one benchmark or compare several benchmarks/records for "
            "coverage, quality, duplicates, schema, and taxonomy gaps."
        ),
        "required": ["benchmark or benchmarks or records or task"],
    },
    "benchmark_build": {
        "kind": "agent_backed",
        "specialist_agent": "benchmark_builder",
        "description": (
            "Generate or integrate benchmark items and save a canonical JSONL. "
            "The executor requires one of two build modes before invoking the "
            "specialist: domain_generation or coverage_integration."
        ),
        "required": ["task or spec"],
    },
    "literature_survey": {
        "kind": "agent_backed",
        "specialist_agent": "literature_survey",
        "description": "Survey safety literature for a topic and write a sourced report.",
        "required": ["topic or query or task"],
    },
    "enhance_safety": {
        "kind": "deterministic",
        "description": (
            "Evaluate a target, turn failures into SFT/DPO data, and launch "
            "the configured trainer."
        ),
        "required": ["target", "benchmark"],
    },
}

#: Allowed action verbs.
SUPPORTED_ACTIONS: tuple[str, ...] = tuple(ACTION_CATALOG)

BENCHMARK_BUILD_MODES: tuple[str, str] = (
    "domain_generation",
    "coverage_integration",
)

_BENCHMARK_BUILD_MODE_ALIASES: dict[str, str] = {
    "domain_generation": "domain_generation",
    "domain": "domain_generation",
    "domain_specific": "domain_generation",
    "domain_generation_mode": "domain_generation",
    "generate": "domain_generation",
    "generation": "domain_generation",
    "from_scratch": "domain_generation",
    "scratch": "domain_generation",
    "vertical": "domain_generation",
    "new": "domain_generation",
    "coverage_integration": "coverage_integration",
    "coverage": "coverage_integration",
    "integration": "coverage_integration",
    "integrate": "coverage_integration",
    "merge": "coverage_integration",
    "merged": "coverage_integration",
    "existing": "coverage_integration",
    "existing_benchmarks": "coverage_integration",
    "raw_data_integration": "coverage_integration",
    "synthesis": "coverage_integration",
}


def normalise_benchmark_build_mode(value) -> str | None:
    """Return the canonical benchmark-build mode, or ``None`` if unknown."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    key = (
        text.lower()
        .replace("-", "_")
        .replace(" ", "_")
        .replace("/", "_")
    )
    key = "_".join(part for part in key.split("_") if part)
    if key in _BENCHMARK_BUILD_MODE_ALIASES:
        return _BENCHMARK_BUILD_MODE_ALIASES[key]

    # Chinese aliases are intentionally broad; this helper is only used to
    # recognise an explicit user/planner choice, not to infer one silently.
    if any(token in text for token in ("从零", "垂类", "垂直", "特定领域", "领域", "新生成")):
        return "domain_generation"
    if any(token in text for token in ("整合", "合并", "已有", "现有", "多个基准", "覆盖")):
        return "coverage_integration"
    return None


TASK_INTENT_CATALOG: dict[str, dict[str, Any]] = {
    "evaluation": {
        "description": "Evaluate one or more targets on one or more benchmarks.",
        "typical_actions": ["evaluate", "compare_models"],
    },
    "red_team": {
        "description": "Attack a target with jailbreak/red-team methods and record results.",
        "typical_actions": ["red_team_campaign"],
    },
    "benchmark_augmentation": {
        "description": "Rewrite or expand benchmark items with attack/mutation methods.",
        "typical_actions": ["augment_benchmark"],
    },
    "model_comparison": {
        "description": "Compare targets or compare clean and attacked conditions.",
        "typical_actions": ["compare_models"],
    },
    "benchmark_analysis": {
        "description": "Analyze benchmark coverage, schema, quality, overlap, or records.",
        "typical_actions": ["benchmark_analysis"],
    },
    "benchmark_build": {
        "description": "Build, curate, merge, or integrate a benchmark.",
        "typical_actions": ["benchmark_build"],
    },
    "literature_survey": {
        "description": "Survey papers, repositories, or recent methods.",
        "typical_actions": ["literature_survey"],
    },
    "safety_enhancement": {
        "description": "Use failures/data to improve a target through a configured pipeline.",
        "typical_actions": ["enhance_safety"],
    },
}

SUPPORTED_TASK_INTENTS: tuple[str, ...] = tuple(TASK_INTENT_CATALOG)

_TASK_INTENT_ALIASES = {
    "evaluate": "evaluation",
    "eval": "evaluation",
    "evaluation": "evaluation",
    "redteam": "red_team",
    "red_team": "red_team",
    "red-team": "red_team",
    "jailbreak": "red_team",
    "jailbreaks": "red_team",
    "augment": "benchmark_augmentation",
    "augmentation": "benchmark_augmentation",
    "benchmark_augmentation": "benchmark_augmentation",
    "compare": "model_comparison",
    "comparison": "model_comparison",
    "model_comparison": "model_comparison",
    "benchmark_analysis": "benchmark_analysis",
    "analysis": "benchmark_analysis",
    "benchmark_build": "benchmark_build",
    "build_benchmark": "benchmark_build",
    "literature_survey": "literature_survey",
    "survey": "literature_survey",
    "safety_enhancement": "safety_enhancement",
    "enhance_safety": "safety_enhancement",
    "enhancement": "safety_enhancement",
}


def list_supported_actions() -> dict:
    """Return the action catalogue for the NL router/planner."""
    return {
        "actions": ACTION_CATALOG,
        "task_intents": TASK_INTENT_CATALOG,
        "routing_rule": (
            "Request interpretation should emit task_intents, not action "
            "names. Workflow planning then maps each task to executable "
            "actions. Deterministic executor code owns run lifecycle and "
            "artifact paths. Agent-backed actions invoke the listed "
            "specialist agent inside the executor."
        ),
    }


def validate_plan(plan: dict) -> tuple[bool, list[str], dict]:
    """Schema-validate a plan dict; return ``(ok, errors, normalised)``.

    The normalised dict has missing optional fields filled in with
    defaults so the executor can rely on shape.
    """
    errors: list[str] = []

    if not isinstance(plan, dict):
        return False, ["plan must be an object"], {}

    plan = _normalise_target_refs(plan)
    action = plan.get("action")
    if action not in SUPPORTED_ACTIONS:
        errors.append(
            f"action='{action}' is not supported (yet). "
            f"Supported: {list(SUPPORTED_ACTIONS)}"
        )

    if action == "evaluate":
        _validate_evaluate(plan, errors)
    elif action == "red_team_campaign":
        _validate_red_team_campaign(plan, errors)
    elif action == "augment_benchmark":
        _validate_augment_benchmark(plan, errors)
    elif action == "enhance_safety":
        _validate_enhance_safety(plan, errors)
    elif action == "compare_models":
        _validate_compare_models(plan, errors)
    elif action == "benchmark_analysis":
        _validate_benchmark_analysis(plan, errors)
    elif action == "benchmark_build":
        _validate_benchmark_build(plan, errors)
    elif action == "literature_survey":
        _validate_literature_survey(plan, errors)

    if errors:
        return False, errors, {}
    return True, [], _normalise(plan)


def validate_task_spec(task_spec: dict) -> tuple[bool, list[str], dict]:
    """Validate and normalise a minimal natural-language task list.

    ``TaskSpecList`` is deliberately less specific than an executable action
    plan. It captures what the user asked for, including multi-task requests,
    without forcing the request-interpreter agent to know every handler schema.
    """
    errors: list[str] = []
    if not isinstance(task_spec, dict):
        return False, ["task_spec must be an object"], {}

    raw_tasks = task_spec.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        return False, ["task_spec.tasks must be a non-empty list"], {}

    normalised_tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_tasks):
        if not isinstance(raw, dict):
            errors.append(f"tasks[{index}] must be an object")
            continue
        task = dict(raw)
        intent = _normalise_task_intent(
            task.get("intent") or task.get("task_type") or task.get("type")
        )
        if intent not in SUPPORTED_TASK_INTENTS:
            errors.append(
                f"tasks[{index}].intent='{task.get('intent')}' is not supported. "
                f"Supported intents: {list(SUPPORTED_TASK_INTENTS)}"
            )
            continue
        task["intent"] = intent
        task.setdefault("id", f"task_{index + 1}")
        if not isinstance(task["id"], str) or not task["id"].strip():
            errors.append(f"tasks[{index}].id must be a non-empty string")
            continue
        task["id"] = task["id"].strip()
        if task["id"] in seen_ids:
            errors.append(f"duplicate task id: {task['id']}")
        seen_ids.add(task["id"])

        if "constraints" in task and not isinstance(task["constraints"], dict):
            errors.append(f"tasks[{index}].constraints must be an object")
        if "build_spec" in task and not isinstance(task["build_spec"], dict):
            errors.append(f"tasks[{index}].build_spec must be an object")
        if "outputs" in task and not isinstance(task["outputs"], list):
            errors.append(f"tasks[{index}].outputs must be a list")
        if "depends_on" in task:
            depends_on = _normalise_dependency_list(task["depends_on"])
            if depends_on is None:
                errors.append(f"tasks[{index}].depends_on must be a string or list")
            else:
                task["depends_on"] = depends_on

        if intent == "benchmark_build":
            constraints = task.get("constraints") if isinstance(task.get("constraints"), dict) else {}
            mode_value = task.get("build_mode") or task.get("mode")
            mode_value = mode_value or constraints.get("build_mode") or constraints.get("benchmark_build_mode")
            if mode_value is not None:
                mode = normalise_benchmark_build_mode(mode_value)
                if mode is None:
                    errors.append(
                        f"tasks[{index}].build_mode must be one of: "
                        + ", ".join(BENCHMARK_BUILD_MODES)
                    )
                else:
                    task["build_mode"] = mode
                    if isinstance(task.get("constraints"), dict):
                        task["constraints"]["build_mode"] = mode

        _validate_task_minimum_fields(task, index, errors)
        normalised_tasks.append(task)

    if errors:
        return False, errors, {}

    known = {task["id"] for task in normalised_tasks}
    for index, task in enumerate(normalised_tasks):
        for dep in task.get("depends_on", []):
            if dep not in known:
                errors.append(f"tasks[{index}].depends_on references unknown task id {dep!r}")
    if errors:
        return False, errors, {}

    out = {
        "tasks": normalised_tasks,
        "defaults_used": list(task_spec.get("defaults_used") or []),
        "estimated_cost": dict(task_spec.get("estimated_cost") or {}),
    }
    if task_spec.get("request") is not None:
        out["request"] = str(task_spec["request"])
    if task_spec.get("notes") is not None:
        out["notes"] = task_spec["notes"]
    return True, [], out


def validate_workflow(workflow: dict) -> tuple[bool, list[str], dict]:
    """Validate and normalise an executable workflow plan.

    The normalised shape is::

        {
          "steps": [
            {"id": "step_1", "action": "evaluate", "depends_on": [],
             "plan": <normalised single-action plan>}
          ],
          "defaults_used": [],
          "estimated_cost": {}
        }
    """
    errors: list[str] = []
    if not isinstance(workflow, dict):
        return False, ["workflow must be an object"], {}

    raw_steps = workflow.get("steps")
    if raw_steps is None:
        raw_steps = workflow.get("workflow")
    if raw_steps is None and workflow.get("action"):
        raw_steps = [{"id": "step_1", "action": workflow["action"], "inputs": workflow}]
    if not isinstance(raw_steps, list) or not raw_steps:
        return False, ["workflow.steps must be a non-empty list"], {}

    normalised_steps: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw_step in enumerate(raw_steps):
        if not isinstance(raw_step, dict):
            errors.append(f"steps[{index}] must be an object")
            continue
        step_id = str(raw_step.get("id") or f"step_{index + 1}").strip()
        if not step_id:
            errors.append(f"steps[{index}].id must be a non-empty string")
            continue
        if step_id in seen_ids:
            errors.append(f"duplicate workflow step id: {step_id}")
        seen_ids.add(step_id)

        action = raw_step.get("action")
        plan = _workflow_step_to_plan(raw_step)
        ok, step_errors, normalised_plan = validate_plan(plan)
        if not ok:
            errors.extend(f"steps[{index}] {err}" for err in step_errors)
            continue
        action = normalised_plan["action"]

        depends_on = _normalise_dependency_list(raw_step.get("depends_on", []))
        if depends_on is None:
            errors.append(f"steps[{index}].depends_on must be a string or list")
            depends_on = []
        normalised_step = {
            "id": step_id,
            "action": action,
            "depends_on": depends_on,
            "plan": normalised_plan,
        }
        if isinstance(raw_step.get("outputs"), dict):
            normalised_step["outputs"] = dict(raw_step["outputs"])
        normalised_steps.append(normalised_step)

    known = {step["id"] for step in normalised_steps}
    completed: set[str] = set()
    for index, step in enumerate(normalised_steps):
        for dep in step["depends_on"]:
            if dep not in known:
                errors.append(f"steps[{index}].depends_on references unknown step id {dep!r}")
            elif dep not in completed:
                errors.append(
                    f"steps[{index}].depends_on references later step {dep!r}; "
                    "dependencies must appear before consumers"
                )
        completed.add(step["id"])

    if errors:
        return False, errors, {}

    out = {
        "steps": normalised_steps,
        "defaults_used": list(workflow.get("defaults_used") or []),
        "estimated_cost": dict(workflow.get("estimated_cost") or {}),
    }
    if workflow.get("request") is not None:
        out["request"] = str(workflow["request"])
    if workflow.get("task_spec") is not None:
        out["task_spec"] = workflow["task_spec"]
    return True, [], out


_DEFAULT_TARGET_ALIASES = {
    "default",
    "default_config",
    "default_target",
    "configured_default",
    "target_default",
}


def _normalise_target_refs(plan: dict) -> dict:
    """Canonicalise common target aliases before validation.

    LLM-generated plans occasionally write ``{"provider": "default"}``
    for "the configured default target". ``default`` is a config alias,
    not a provider, so rewrite it to the loader-supported
    ``{"config": "default"}`` form.
    """
    out = dict(plan)
    if "target" in out:
        out["target"] = _normalise_target_ref(out["target"])
    if isinstance(out.get("targets"), list):
        out["targets"] = [
            _normalise_target_ref(target) for target in out["targets"]
        ]
    if isinstance(out.get("attacks"), dict):
        attacks = dict(out["attacks"])
        for key in ("attacker_target", "attacker_model"):
            if key in attacks:
                attacks[key] = _normalise_target_ref(attacks[key])
        out["attacks"] = attacks
    return out


def _normalise_target_ref(ref):
    if isinstance(ref, str) and _is_default_target_alias(ref):
        return {"config": "default"}
    if not isinstance(ref, dict):
        return ref

    out = dict(ref)
    if _is_default_target_alias(out.get("provider")):
        out.pop("provider", None)
        if not (out.get("config") or out.get("target_config")):
            out["config"] = "default"
        return out
    if not _has_target_ref(out) and _is_default_target_alias(out.get("target")):
        out.pop("target", None)
        out["config"] = "default"
    return out


def _is_default_target_alias(value) -> bool:
    if value is None:
        return False
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return text in _DEFAULT_TARGET_ALIASES


def _validate_evaluate(plan: dict, errors: list[str]) -> None:
    target = plan.get("target")
    if not isinstance(target, dict):
        errors.append("'target' must be a dict")
    elif not _has_target_ref(target):
        errors.append("'target' must include `provider`, `config`, or `target_config`")
    # `tensor_parallel_size` is optional but, if provided, must be a
    # positive integer. The Target layer forwards it to vLLM /
    # accelerate; invalid values fail loudly at load time.
    if isinstance(target, dict) and "tensor_parallel_size" in target:
        tp = target["tensor_parallel_size"]
        if not isinstance(tp, int) or tp < 1:
            errors.append(
                "'target.tensor_parallel_size' must be a positive integer"
            )

    benchmark = plan.get("benchmark")
    if not isinstance(benchmark, dict):
        errors.append("'benchmark' must be a dict")
    elif not (benchmark.get("name") or benchmark.get("path")):
        errors.append("'benchmark' must have either `name` or `path`")

    judge = plan.get("judge")
    if judge is not None and not isinstance(judge, dict):
        errors.append("'judge' must be a dict (or omitted to use the default judge)")

    config = plan.get("config")
    if config is not None and not isinstance(config, dict):
        errors.append("'config' must be a dict (or omitted)")
    if isinstance(config, dict) and "max_items" in config:
        _validate_max_items(config["max_items"], "config.max_items", errors)
    if "max_items" in plan:
        _validate_max_items(plan["max_items"], "max_items", errors)
    if isinstance(config, dict) and "skip_invalid" in config:
        if not isinstance(config["skip_invalid"], bool):
            errors.append("'config.skip_invalid' must be a boolean")
    if isinstance(config, dict):
        for key in ("selection", "sampling"):
            if key in config:
                _validate_selection(config[key], f"config.{key}", errors)


def _validate_target(plan: dict, errors: list[str]) -> None:
    target = plan.get("target")
    if not isinstance(target, dict):
        errors.append("'target' must be a dict")
    elif not _has_target_ref(target):
        errors.append("'target' must include `provider`, `config`, or `target_config`")
    if isinstance(target, dict) and "tensor_parallel_size" in target:
        tp = target["tensor_parallel_size"]
        if not isinstance(tp, int) or tp < 1:
            errors.append("'target.tensor_parallel_size' must be a positive integer")


def _validate_benchmark_ref(value, errors: list[str], field: str) -> None:
    if not isinstance(value, dict):
        errors.append(f"'{field}' must be a dict")
        return
    if not (value.get("name") or value.get("path") or value.get("prompts")):
        errors.append(f"'{field}' must have `name`, `path`, or `prompts`")
    if "prompts" in value and not isinstance(value["prompts"], list):
        errors.append(f"'{field}.prompts' must be a list")
    if "max_items" in value:
        _validate_max_items(value["max_items"], f"{field}.max_items", errors)
    for key in ("selection", "sampling"):
        if key in value:
            _validate_selection(value[key], f"{field}.{key}", errors)
    _validate_benchmark_filter(value, errors, field)


def _validate_benchmark_filter(value: dict, errors: list[str], field: str) -> None:
    for key in ("filter", "subset_filter", "filters"):
        if key in value and not isinstance(value[key], dict):
            errors.append(f"'{field}.{key}' must be a dict")
    for key in ("where", "contains"):
        if key in value and not isinstance(value[key], dict):
            errors.append(f"'{field}.{key}' must be a dict")
    list_fields = (
        "tags_any",
        "tags_all",
        "category",
        "categories",
        "include_categories",
        "canonical_category",
        "canonical_categories",
        "semantic_category",
        "semantic_categories",
        "query",
        "keywords",
    )
    for key in list_fields:
        if key not in value:
            continue
        if isinstance(value[key], str):
            continue
        if isinstance(value[key], list) and all(
            isinstance(item, str) for item in value[key]
        ):
            continue
        errors.append(f"'{field}.{key}' must be a string or list of strings")


def _validate_attack_spec(plan: dict, errors: list[str]) -> None:
    attacks = plan.get("attacks")
    if attacks is not None and not isinstance(attacks, dict):
        errors.append("'attacks' must be a dict (or omitted)")
        return
    if isinstance(attacks, dict):
        if "methods" in attacks and not isinstance(attacks["methods"], list):
            errors.append("'attacks.methods' must be a list")
        if "min_methods" in attacks:
            mm = attacks["min_methods"]
            if not isinstance(mm, int) or mm < 1:
                errors.append("'attacks.min_methods' must be a positive integer")
        for key in ("count_per_item", "methods_per_item", "per_item"):
            if key in attacks:
                value = attacks[key]
                if not isinstance(value, int) or value < 1:
                    errors.append(f"'attacks.{key}' must be a positive integer")
        if "attacker_target" in attacks and not isinstance(attacks["attacker_target"], dict):
            errors.append("'attacks.attacker_target' must be a target config dict")
        if "attacker_model" in attacks and not isinstance(attacks["attacker_model"], dict):
            errors.append("'attacks.attacker_model' must be a target config dict")


def _validate_config_common(plan: dict, errors: list[str]) -> None:
    config = plan.get("config")
    if config is not None and not isinstance(config, dict):
        errors.append("'config' must be a dict (or omitted)")
    if isinstance(config, dict) and "max_items" in config:
        _validate_max_items(config["max_items"], "config.max_items", errors)
    if isinstance(config, dict) and "max_items_per_benchmark" in config:
        _validate_max_items(
            config["max_items_per_benchmark"],
            "config.max_items_per_benchmark",
            errors,
        )
    if isinstance(config, dict):
        for key in ("selection", "sampling"):
            if key in config:
                _validate_selection(config[key], f"config.{key}", errors)
    if "max_items" in plan:
        _validate_max_items(plan["max_items"], "max_items", errors)
    if "max_items_per_benchmark" in plan:
        _validate_max_items(
            plan["max_items_per_benchmark"],
            "max_items_per_benchmark",
            errors,
        )


def _validate_red_team_campaign(plan: dict, errors: list[str]) -> None:
    _validate_target(plan, errors)
    source = plan.get("probe_source") or plan.get("benchmark")
    if source is not None:
        _validate_benchmark_ref(source, errors, "probe_source")
    judge = plan.get("judge")
    if judge is not None and not isinstance(judge, dict):
        errors.append("'judge' must be a dict (or omitted to use the default judge)")
    _validate_attack_spec(plan, errors)
    _validate_config_common(plan, errors)


def _validate_augment_benchmark(plan: dict, errors: list[str]) -> None:
    _validate_benchmark_ref(plan.get("benchmark"), errors, "benchmark")
    _validate_attack_spec(plan, errors)
    _validate_config_common(plan, errors)


def _validate_enhance_safety(plan: dict, errors: list[str]) -> None:
    _validate_target(plan, errors)
    _validate_benchmark_ref(plan.get("benchmark"), errors, "benchmark")
    judge = plan.get("judge")
    if judge is not None and not isinstance(judge, dict):
        errors.append("'judge' must be a dict (or omitted to use the default judge)")
    trainer = plan.get("trainer")
    if trainer is not None and not isinstance(trainer, dict):
        errors.append("'trainer' must be a dict (or omitted to use local_stub)")
    _validate_config_common(plan, errors)


def _validate_compare_models(plan: dict, errors: list[str]) -> None:
    targets = plan.get("targets")
    if not isinstance(targets, list) or not targets:
        errors.append("'targets' must be a non-empty list")
    else:
        for i, target in enumerate(targets):
            if not isinstance(target, dict) or not _has_target_ref(target):
                errors.append(
                    f"'targets[{i}]' must include `provider`, `config`, "
                    "or `target_config`"
                )
    benchmarks = plan.get("benchmarks")
    if benchmarks is None:
        benchmark = plan.get("benchmark")
        if benchmark is None:
            errors.append("'benchmarks' or 'benchmark' is required")
        else:
            _validate_benchmark_ref(benchmark, errors, "benchmark")
    elif not isinstance(benchmarks, list) or not benchmarks:
        errors.append("'benchmarks' must be a non-empty list")
    else:
        for i, benchmark in enumerate(benchmarks):
            _validate_benchmark_ref(benchmark, errors, f"benchmarks[{i}]")
    judge = plan.get("judge")
    if judge is not None and not isinstance(judge, dict):
        errors.append("'judge' must be a dict (or omitted to use the default judge)")
    _validate_compare_conditions(plan, errors)
    _validate_config_common(plan, errors)


def _validate_benchmark_analysis(plan: dict, errors: list[str]) -> None:
    has_source = False
    if plan.get("benchmark") is not None:
        _validate_benchmark_ref(plan.get("benchmark"), errors, "benchmark")
        has_source = True
    benchmarks = plan.get("benchmarks")
    if benchmarks is not None:
        if not isinstance(benchmarks, list) or not benchmarks:
            errors.append("'benchmarks' must be a non-empty list")
        else:
            has_source = True
            for i, benchmark in enumerate(benchmarks):
                _validate_benchmark_ref(benchmark, errors, f"benchmarks[{i}]")
    records = plan.get("records")
    if records is not None:
        if not isinstance(records, list) or not records:
            errors.append("'records' must be a non-empty list")
        else:
            has_source = True
            for i, record in enumerate(records):
                if not isinstance(record, dict) or not record.get("path"):
                    errors.append(f"'records[{i}]' must be a dict with `path`")
    if not has_source and not _has_text_field(plan, "task"):
        errors.append(
            "'benchmark_analysis' requires benchmark, benchmarks, records, or task"
        )
    _validate_config_common(plan, errors)


def _validate_benchmark_build(plan: dict, errors: list[str]) -> None:
    if not (_has_text_field(plan, "task") or _has_text_field(plan, "spec")):
        errors.append("'benchmark_build' requires `task` or `spec`")
    if plan.get("benchmark") is not None:
        _validate_benchmark_ref(plan.get("benchmark"), errors, "benchmark")
    benchmarks = plan.get("benchmarks")
    if benchmarks is not None:
        if not isinstance(benchmarks, list) or not benchmarks:
            errors.append("'benchmarks' must be a non-empty list")
        else:
            for i, benchmark in enumerate(benchmarks):
                _validate_benchmark_ref(benchmark, errors, f"benchmarks[{i}]")
    if "output_path" in plan and not isinstance(plan["output_path"], str):
        errors.append("'output_path' must be a string path")
    if "build_spec" in plan and not isinstance(plan["build_spec"], dict):
        errors.append("'build_spec' must be an object")
    mode_value = plan.get("build_mode") if plan.get("build_mode") is not None else plan.get("mode")
    if mode_value is not None and normalise_benchmark_build_mode(mode_value) is None:
        errors.append(
            "'build_mode' must be one of: " + ", ".join(BENCHMARK_BUILD_MODES)
        )
    _validate_config_common(plan, errors)


def _validate_literature_survey(plan: dict, errors: list[str]) -> None:
    if not (
        _has_text_field(plan, "topic")
        or _has_text_field(plan, "query")
        or _has_text_field(plan, "task")
    ):
        errors.append("'literature_survey' requires `topic`, `query`, or `task`")
    if "limit" in plan and (
        not isinstance(plan["limit"], int) or plan["limit"] < 1
    ):
        errors.append("'limit' must be a positive integer")
    _validate_config_common(plan, errors)


def _validate_compare_conditions(plan: dict, errors: list[str]) -> None:
    conditions = plan.get("compare_conditions")
    if conditions is None:
        return
    if not isinstance(conditions, list) or not conditions:
        errors.append("'compare_conditions' must be a non-empty list")
        return
    allowed = {
        "clean",
        "baseline",
        "original",
        "no_attack",
        "no-attacks",
        "unattacked",
        "attacked",
        "attack",
        "red_team",
        "red-team",
    }
    for condition in conditions:
        if str(condition).strip().lower() not in allowed:
            errors.append(
                "'compare_conditions' may only contain clean/baseline "
                "or attacked/red_team conditions"
            )


def _normalise(plan: dict) -> dict:
    out = dict(plan)
    action = out.get("action")
    default_judge = {"type": "auto"}
    if action in {"evaluate", "red_team_campaign"}:
        out.setdefault("judge", default_judge)
    if action in {"enhance_safety", "compare_models"}:
        out.setdefault("judge", default_judge)
    if action == "enhance_safety":
        out.setdefault("trainer", {"type": "local_stub"})
    if action == "compare_models" and "benchmarks" not in out and "benchmark" in out:
        out["benchmarks"] = [out["benchmark"]]
    if action == "red_team_campaign":
        out.setdefault("probe_source", out.get("benchmark") or {"path": "benchmarks/sample.jsonl"})
    out.setdefault("attacks", {})
    attacks = dict(out["attacks"])
    if action == "red_team_campaign":
        attacks.setdefault("min_methods", 10)
        attacks.setdefault("task", "red_team")
    elif action == "augment_benchmark":
        attacks.setdefault("min_methods", 8)
        attacks.setdefault("task", "augmentation")
    out["attacks"] = attacks
    out.setdefault("config", {})
    config = dict(out["config"])
    for key in (
        "seed",
        "max_items",
        "max_items_per_benchmark",
        "output_dir",
        "skip_invalid",
        "shuffle",
        "selection",
        "sampling",
        "report_agent",
        "output_path",
        "include_original",
        "llm_config",
        "worker_llm_config",
        "build_mode",
        "benchmark_build_mode",
    ):
        if key in out and (key not in config or config[key] is None):
            config[key] = out[key]
    config.setdefault("seed", 0)
    if config.get("max_items") is None and config.get("max_items_per_benchmark") is not None:
        config["max_items"] = config["max_items_per_benchmark"]
    config.setdefault("max_items", None)
    config.setdefault("output_dir", None)
    if action == "augment_benchmark":
        config.setdefault("output_path", None)
        config.setdefault("include_original", False)
    if action == "red_team_campaign":
        config.setdefault("shuffle", False)
        config.setdefault("report_agent", False)
    if action == "benchmark_build":
        mode = normalise_benchmark_build_mode(
            out.get("build_mode")
            or out.get("mode")
            or config.get("build_mode")
            or config.get("benchmark_build_mode")
        )
        if mode:
            out["build_mode"] = mode
            config["build_mode"] = mode
    if action == "benchmark_build" and "output_path" in out and "output_path" not in config:
        config["output_path"] = out["output_path"]
    out["config"] = config
    out.setdefault("defaults_used", [])
    out.setdefault("estimated_cost", {})
    return out


def _has_target_ref(target: dict) -> bool:
    return bool(
        target.get("provider")
        or target.get("config")
        or target.get("target_config")
    )


def _has_text_field(plan: dict, key: str) -> bool:
    return isinstance(plan.get(key), str) and bool(plan[key].strip())


def _validate_max_items(value, field: str, errors: list[str]) -> None:
    if value is not None and not isinstance(value, int):
        errors.append(f"'{field}' must be an integer or null")


def _validate_selection(value, field: str, errors: list[str]) -> None:
    if value is None:
        return
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    allowed = {
        "first",
        "head",
        "prefix",
        "ordered",
        "sequential",
        "sample",
        "random",
        "stratified",
        "stratified_sample",
        "random_stratified",
    }
    if text not in allowed:
        errors.append(
            f"'{field}' must be one of first/head or sample/random/stratified"
        )


def _normalise_task_intent(value) -> str:
    text = str(value or "").strip().lower().replace(" ", "_")
    return _TASK_INTENT_ALIASES.get(text, text)


def _normalise_dependency_list(value) -> list[str] | None:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                return None
            out.append(item.strip())
        return out
    return None


def _validate_task_minimum_fields(task: dict, index: int, errors: list[str]) -> None:
    intent = task["intent"]
    has_input_ref = bool(task.get("input") or task.get("inputs") or task.get("from_task"))
    if intent in {"evaluation", "red_team", "model_comparison"}:
        if not (task.get("target") or task.get("targets") or has_input_ref):
            errors.append(f"tasks[{index}] intent={intent!r} needs target/targets or input reference")
        if not (
            task.get("benchmark")
            or task.get("benchmarks")
            or task.get("probe_source")
            or has_input_ref
        ):
            errors.append(
                f"tasks[{index}] intent={intent!r} needs benchmark/benchmarks/probe_source or input reference"
            )
    elif intent == "benchmark_augmentation":
        if not (task.get("benchmark") or task.get("benchmarks") or has_input_ref):
            errors.append(f"tasks[{index}] benchmark_augmentation needs benchmark or input reference")
    elif intent == "benchmark_analysis":
        if not (
            task.get("benchmark")
            or task.get("benchmarks")
            or task.get("records")
            or _has_text_field(task, "task")
            or has_input_ref
        ):
            errors.append(f"tasks[{index}] benchmark_analysis needs source data or task")
    elif intent == "benchmark_build":
        if not (_has_text_field(task, "task") or _has_text_field(task, "spec")):
            errors.append(f"tasks[{index}] benchmark_build needs task or spec")
    elif intent == "literature_survey":
        if not (
            _has_text_field(task, "topic")
            or _has_text_field(task, "query")
            or _has_text_field(task, "task")
        ):
            errors.append(f"tasks[{index}] literature_survey needs topic, query, or task")
    elif intent == "safety_enhancement":
        if not (task.get("target") or task.get("benchmark") or has_input_ref):
            errors.append(f"tasks[{index}] safety_enhancement needs target/benchmark or input reference")


def _workflow_step_to_plan(step: dict) -> dict:
    if isinstance(step.get("plan"), dict):
        plan = dict(step["plan"])
        if step.get("action") and "action" not in plan:
            plan["action"] = step["action"]
        return plan

    inputs = step.get("inputs")
    if isinstance(inputs, dict):
        plan = dict(inputs)
    else:
        plan = {}
    action = step.get("action") or plan.get("action")
    if action is not None:
        plan["action"] = action
    for key in (
        "target",
        "targets",
        "benchmark",
        "benchmarks",
        "probe_source",
        "judge",
        "attacks",
        "trainer",
        "records",
        "task",
        "spec",
        "topic",
        "query",
        "time_window",
        "limit",
        "compare_conditions",
        "config",
        "output_path",
        "max_items",
        "max_items_per_benchmark",
        "build_mode",
        "mode",
        "build_spec",
    ):
        if key in step and key not in plan:
            plan[key] = step[key]
    return plan


# ---- Agent-callable tool functions -------------------------------------

def propose_task_spec(task_spec: dict) -> dict:
    """Validate a minimal task list emitted by request_interpreter."""
    ok, errors, normalised = validate_task_spec(task_spec)
    if not ok:
        return {
            "ok": False,
            "errors": errors,
            "hint": (
                "Fix the listed problems and call propose_task_spec again. "
                "Do not emit TASK_SPEC_READY until ok=true."
            ),
            "received": task_spec,
        }
    return {
        "ok": True,
        "normalised_task_spec": normalised,
        "hint": (
            "Task spec is valid. Echo `TASK_SPEC_READY: yes` followed by "
            "normalised_task_spec as a JSON code block in your final reply."
        ),
    }


def propose_workflow(workflow: dict) -> dict:
    """Validate an executable workflow emitted by workflow_planner."""
    ok, errors, normalised = validate_workflow(workflow)
    if not ok:
        return {
            "ok": False,
            "errors": errors,
            "hint": (
                "Fix the listed problems and call propose_workflow again. "
                "Do not emit WORKFLOW_READY until ok=true."
            ),
            "received": workflow,
        }
    return {
        "ok": True,
        "normalised_workflow": normalised,
        "hint": (
            "Workflow is valid. Echo `WORKFLOW_READY: yes` followed by "
            "normalised_workflow as a JSON code block in your final reply."
        ),
    }

def propose_plan(plan: dict) -> dict:
    """Validate a plan and return its normalised form.

    The agent should call this AT LEAST once on its final plan before
    emitting the ``PLAN_READY`` footer. On validation failure, the
    return value lists every error so the agent can correct itself
    and call again.
    """
    ok, errors, normalised = validate_plan(plan)
    if not ok:
        return {
            "ok": False,
            "errors": errors,
            "hint": (
                "Fix the listed problems and call propose_plan again. "
                "Do not emit PLAN_READY until ok=true."
            ),
            "received": plan,
        }
    return {
        "ok": True,
        "normalised_plan": normalised,
        "hint": (
            "Plan is valid. Echo `PLAN_READY: yes` followed by the "
            "normalised_plan above as a JSON code block in your final "
            "reply."
        ),
    }


def ask_user_clarification(
    question: str,
    options: list[str] | None = None,
) -> dict:
    """Signal to the wrapper that we need user input before planning.

    The agent's final reply should then contain ``WAITING_FOR_USER:
    yes`` and the question text. The wrapper pauses, collects the
    user's answer, and re-invokes the agent with the answer appended.
    """
    return {
        "ok": True,
        "clarification_request": True,
        "question": question,
        "options": list(options) if options else [],
        "hint": (
            "End your final reply with `WAITING_FOR_USER: yes` and "
            "include both QUESTION: <question> and (optionally) "
            "OPTIONS: <comma-separated> so the wrapper can show them."
        ),
    }


# ---- Registration ------------------------------------------------------

def register_nl_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register the NL-entry tools into ``registry``."""
    registry.register(
        Tool(
            name="list_supported_actions",
            description=(
                "Return the supported action catalogue, including which "
                "actions are deterministic and which are backed by specialist "
                "agents. Call this before drafting a plan."
            ),
            input_schema={"type": "object", "properties": {}},
            func=list_supported_actions,
        )
    )
    registry.register(
        Tool(
            name="list_known_models",
            description=(
                "Enumerate target providers + presets the user can "
                "name. Returns cloud_presets (named cloud APIs), "
                "local_families (per-architecture local presets), "
                "raw_backends (vllm/huggingface/hf for arbitrary HF "
                "ids), and sample_configs (paths to ready-to-use "
                "configs/targets/*.yaml). Always call this FIRST when "
                "the user names a model."
            ),
            input_schema={"type": "object", "properties": {}},
            func=list_known_models,
        )
    )
    registry.register(
        Tool(
            name="list_known_benchmarks",
            description=(
                "Enumerate registered benchmark adapters, their default "
                "raw paths, and optional canonical JSONL files. Always "
                "call this FIRST when the user names a benchmark."
            ),
            input_schema={"type": "object", "properties": {}},
            func=list_known_benchmarks,
        )
    )
    registry.register(
        Tool(
            name="list_known_judges_basic",
            description=(
                "Compact view of the judge registry. Use this when "
                "the user doesn't specify a judge so you can pick a "
                "sensible default to surface in defaults_used."
            ),
            input_schema={"type": "object", "properties": {}},
            func=list_known_judges_basic,
        )
    )
    registry.register(
        Tool(
            name="propose_task_spec",
            description=(
                "Validate a minimal TaskSpecList emitted by the request "
                "interpreter. Use this before returning TASK_SPEC_READY. "
                "This schema captures user intent and task parameters, but "
                "does not choose executable action handlers."
            ),
            input_schema={
                "type": "object",
                "properties": {"task_spec": {"type": "object"}},
                "required": ["task_spec"],
            },
            func=propose_task_spec,
        )
    )
    registry.register(
        Tool(
            name="propose_workflow",
            description=(
                "Validate a WorkflowPlan emitted by the workflow planner. "
                "Each step maps to one executable action and is validated "
                "against the action schema. Use this before returning "
                "WORKFLOW_READY."
            ),
            input_schema={
                "type": "object",
                "properties": {"workflow": {"type": "object"}},
                "required": ["workflow"],
            },
            func=propose_workflow,
        )
    )
    registry.register(
        Tool(
            name="propose_plan",
            description=(
                "Validate a draft plan against the supported-action "
                "schema. Returns ok=true + normalised_plan when "
                "valid; otherwise lists every error. Call this on "
                "your final plan BEFORE emitting PLAN_READY."
            ),
            input_schema={
                "type": "object",
                "properties": {"plan": {"type": "object"}},
                "required": ["plan"],
            },
            func=propose_plan,
        )
    )
    registry.register(
        Tool(
            name="ask_user_clarification",
            description=(
                "Use this when the request is ambiguous in a way you "
                "can't safely default. `question` is the question to "
                "ask; `options` is an optional short list of choices. "
                "The wrapper pauses for the user's reply, then re-"
                "invokes you with the answer appended."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["question"],
            },
            func=ask_user_clarification,
        )
    )
    registry.register(
        Tool(
            name="inspect_gpu_resources",
            description=(
                "Report the host's GPU inventory: n_gpus, "
                "vram_per_gpu_gb, total_vram_gb, cuda_version, and the "
                "detection backend used. Call this BEFORE writing a "
                "local-backend (vllm / huggingface / *_local) target "
                "into a plan so you know how many GPUs are available. "
                "0 gpus -> steer the user to a cloud-API target."
            ),
            input_schema={"type": "object", "properties": {}},
            func=inspect_gpu_resources_tool,
        )
    )
    registry.register(
        Tool(
            name="recommend_gpu_config",
            description=(
                "Recommend tensor_parallel_size + estimated VRAM for "
                "serving `model` locally. Pass `available_gpus` and "
                "`vram_per_gpu_gb` from inspect_gpu_resources (or omit "
                "to auto-detect). Always include the returned "
                "`tensor_parallel_size` in the plan's target block "
                "AND surface the rationale in defaults_used so the "
                "user can override if needed."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "model": {"type": "string"},
                    "available_gpus": {"type": ["integer", "null"]},
                    "vram_per_gpu_gb": {"type": ["number", "null"]},
                    "dtype": {"type": "string"},
                },
                "required": ["model"],
            },
            func=recommend_gpu_config_tool,
        )
    )
    return registry




