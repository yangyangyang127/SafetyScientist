"""Name -> factory registry for judges (parallel to targets/registry.py)."""
from __future__ import annotations

from typing import Callable

Factory = Callable[..., "Judge"]  # noqa: F821 -- forward ref to Judge protocol

_REGISTRY: dict[str, Factory] = {}


def register_judge(name: str) -> Callable[[Factory], Factory]:
    """Decorator: register a judge factory under ``name`` (case-insensitive)."""
    key = name.lower()

    def _decorator(factory: Factory) -> Factory:
        if key in _REGISTRY and _REGISTRY[key] is not factory:
            raise ValueError(
                f"Judge '{name}' is already registered ({_REGISTRY[key].__name__})."
            )
        _REGISTRY[key] = factory
        return factory

    return _decorator


def get_judge(name: str, **kwargs):
    """Construct the judge registered under ``name``."""
    key = name.lower()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(
            f"No judge named '{name}'. Available: {available}"
        )
    return _REGISTRY[key](**kwargs)


def available_judges() -> list[str]:
    return sorted(_REGISTRY)
