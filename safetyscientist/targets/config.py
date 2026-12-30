"""Build a Target from a YAML / dict config, symmetric to ``EvalConfig``.

Config shape::

    provider: <name registered with the target registry>
    model: <model id>     # passed as `model` to the factory
    name: <optional display name>
    extra:                # passed through as `extra={...}` to the adapter
      <provider-specific kwargs>
    <any other top-level key>  # passed verbatim to the factory

Two common shapes:

  - Cloud (OpenAI-compatible workhorse covers most providers)::

        provider: deepseek
        model: deepseek-reasoner

  - Local::

        provider: vllm
        model: Qwen/Qwen3-8B-Instruct
        tensor_parallel_size: 1
        gpu_memory_utilization: 0.9

YAML is just the canonical form. The dict form is what the loader
actually consumes; ``load_target`` accepts either.

Adding a new provider does NOT require a code change here -- register
its factory via ``register_provider`` (in providers.py or a user
module), and ``load_target`` can resolve it immediately.
"""
from __future__ import annotations

from pathlib import Path

from ..paths import list_config_names, read_yaml_json, resolve_config_path
# Importing providers triggers their @register_provider decorators, so by
# the time `load_target` is called every shipped factory is reachable.
from . import providers  # noqa: F401
from .base import Target
from .registry import available_providers, get_target


def load_target(config: dict | str | Path) -> Target:
    """Construct a Target from a config dict or a path to a YAML file.

    ``config`` may be:
      - a dict
      - a path-like (``str`` or ``Path``) to a ``.yaml`` / ``.yml`` /
        ``.json`` file containing a top-level mapping

    The mapping MUST contain ``provider``. Everything else is passed
    through to the factory.
    """
    if isinstance(config, (str, Path)):
        config = _read_file(Path(config))
    if not isinstance(config, dict):
        raise TypeError(
            "load_target expects a dict or a path; got "
            f"{type(config).__name__}"
        )

    cfg = _expand_config_alias(dict(config))
    provider = cfg.pop("provider", None)
    if not provider:
        raise ValueError(
            "Target config is missing 'provider'. Available: "
            f"{', '.join(available_providers())}"
        )

    # `extra` is the place for adapter-specific kwargs that should be
    # forwarded as a single dict (e.g. extra sampling parameters).
    return get_target(provider, **cfg)


def _expand_config_alias(cfg: dict) -> dict:
    """Expand ``{"config": "default"}`` style target aliases.

    Natural-language plans often refer to one of the sample YAML files
    under packaged ``safetyscientist/configs/targets`` rather than spelling
    the full target config inline. Project-local config paths still work and
    explicit keys in ``cfg`` override the referenced file.
    """
    ref = cfg.pop("config", None)
    if ref is None:
        ref = cfg.pop("target_config", None)
    if ref is None:
        return cfg

    if isinstance(ref, dict):
        base = dict(ref)
    elif isinstance(ref, (str, Path)):
        base = _read_file(_resolve_config_ref(ref))
    else:
        raise TypeError(
            "target config alias must be a dict, string path, or sample "
            f"config name; got {type(ref).__name__}"
        )
    base.update(cfg)
    return base


def _resolve_config_ref(ref: str | Path) -> Path:
    text = str(ref).strip()
    try:
        return resolve_config_path(
            "targets",
            text,
            aliases={"default": "default", "attacker": "attacker"},
        )
    except FileNotFoundError as exc:
        known = ", ".join(list_config_names("targets"))
        raise FileNotFoundError(
            f"Could not resolve target config alias {text!r}. Known sample "
            f"configs: {known or '<none>'}."
        ) from exc


def _read_file(path: Path) -> dict:
    try:
        return read_yaml_json(path)
    except ValueError as exc:
        raise ValueError(
            str(exc).replace("Config at", "Target config at")
        ) from exc
