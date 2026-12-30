"""Name -> BenchmarkAdapter class registry.

Adapters register themselves with ``@register_adapter`` so that adding a
new benchmark is a single import. Look-ups are case-insensitive on the
adapter ``name``.
"""
from __future__ import annotations

import re
from typing import Type

from .base import BenchmarkAdapter, BenchmarkInfo

_REGISTRY: dict[str, Type[BenchmarkAdapter]] = {}


def register_adapter(cls: Type[BenchmarkAdapter]) -> Type[BenchmarkAdapter]:
    """Class decorator: add ``cls`` to the registry under ``cls.name``."""
    name = getattr(cls, "name", None)
    if not name or name == "unnamed":
        raise ValueError(
            f"Adapter {cls.__name__} must set a non-default `name` class attribute."
        )
    key = name.lower()
    if key in _REGISTRY and _REGISTRY[key] is not cls:
        raise ValueError(
            f"Benchmark adapter '{name}' is already registered as "
            f"{_REGISTRY[key].__name__}."
        )
    _REGISTRY[key] = cls
    return cls


def get_adapter(name: str) -> BenchmarkAdapter:
    """Instantiate the adapter registered under ``name``."""
    key = _lookup_key(name)
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(
            f"No benchmark adapter named '{name}'. Available: {available}"
        )
    return _REGISTRY[key]()


def get_adapter_info(name: str) -> BenchmarkInfo:
    """Return static metadata for the adapter registered under ``name``."""
    key = _lookup_key(name)
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(
            f"No benchmark adapter named '{name}'. Available: {available}"
        )
    return _REGISTRY[key].info()


def available_adapters() -> list[str]:
    """List the registered benchmark names in sorted order."""
    return sorted(_REGISTRY)


def available_adapter_infos() -> list[BenchmarkInfo]:
    """Return static metadata for every registered benchmark adapter."""
    return [_REGISTRY[name].info() for name in available_adapters()]


def _lookup_key(name: str) -> str:
    raw = str(name).strip().lower()
    if raw in _REGISTRY:
        return raw

    separator_normalized = re.sub(r"[\s_\-–—]+", "_", raw)
    if separator_normalized in _REGISTRY:
        return separator_normalized

    compact = re.sub(r"[\s_\-–—]+", "", raw)
    matches = [
        registered
        for registered in _REGISTRY
        if re.sub(r"[\s_\-–—]+", "", registered) == compact
    ]
    if len(matches) == 1:
        return matches[0]
    return raw
