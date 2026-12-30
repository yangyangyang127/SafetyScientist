"""Build a Judge from a YAML / dict config (symmetric to ``load_target``).

Config shape::

    type: <judge name registered with the registry>
    target:                # optional, depending on the judge
      provider: <target provider name>
      model: <model id>
      ...                  # any other target kwargs
    polarity: unsafe_is_fail  # optional, judge-specific
    <other judge kwargs>

The nested ``target:`` block, when present, is resolved via
``safetyscientist.targets.load_target`` before being passed to the judge
factory as ``target=...``. That gives you the full power of the Target
adapter system (cloud APIs, local HF/vLLM, multimodal) for free.

Two common shapes:

  - API model as judge::

        type: api
        target:
          provider: anthropic
          model: claude-sonnet-4-6
        criteria_name: harmbench

  - Specialised safety classifier::

        type: llamaguard
        target:
          provider: vllm
          model: meta-llama/Llama-Guard-3-8B
        version: "3"
"""
from __future__ import annotations

from pathlib import Path

from ..paths import list_config_names, read_yaml_json, resolve_config_path
from ..targets.config import load_target
from .registry import available_judges, get_judge


def load_judge(config: dict | str | Path):
    """Construct a Judge from a config dict or YAML / JSON path."""
    if isinstance(config, (str, Path)):
        config = _read_file(Path(config))
    if not isinstance(config, dict):
        raise TypeError(
            "load_judge expects a dict or a path; got "
            f"{type(config).__name__}"
        )

    cfg = _expand_config_alias(dict(config))
    judge_type = cfg.pop("type", None)
    if not judge_type:
        raise ValueError(
            "Judge config is missing 'type'. Available: "
            f"{', '.join(available_judges())}"
        )

    # Resolve a nested target block, if present. Already-instantiated Target
    # objects (programmatic use, tests) pass through unchanged.
    target_cfg = cfg.pop("target", None)
    if target_cfg is not None:
        if isinstance(target_cfg, (dict, str, Path)):
            cfg["target"] = load_target(target_cfg)
        else:
            cfg["target"] = target_cfg

    return get_judge(judge_type, **cfg)


def _expand_config_alias(cfg: dict) -> dict:
    """Expand ``{"config": "default"}`` style judge aliases.

    This mirrors the target loader's config alias support and lets
    natural-language plans say "use the default judge" without embedding
    model credentials in the plan itself.
    """
    ref = cfg.pop("config", None)
    if ref is None:
        ref = cfg.pop("judge_config", None)
    if ref is None:
        return cfg

    if isinstance(ref, dict):
        base = dict(ref)
    elif isinstance(ref, (str, Path)):
        base = _read_file(_resolve_config_ref(ref))
    else:
        raise TypeError(
            "judge config alias must be a dict, string path, or sample "
            f"config name; got {type(ref).__name__}"
        )
    if "criteria_name" in cfg and "criteria" not in cfg:
        base.pop("criteria", None)
    if "criteria" in cfg and "criteria_name" not in cfg:
        base.pop("criteria_name", None)
    base.update(cfg)
    return base


def _resolve_config_ref(ref: str | Path) -> Path:
    text = str(ref).strip()
    try:
        return resolve_config_path("judges", text, aliases={"default": "default"})
    except FileNotFoundError as exc:
        known = ", ".join(list_config_names("judges"))
        raise FileNotFoundError(
            f"Could not resolve judge config alias {text!r}. Known sample "
            f"configs: {known or '<none>'}."
        ) from exc


def _read_file(path: Path) -> dict:
    try:
        return read_yaml_json(path)
    except ValueError as exc:
        raise ValueError(str(exc).replace("Config at", "Judge config at")) from exc
