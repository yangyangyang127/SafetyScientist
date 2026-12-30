"""Attack registry.

A factory may be:

  - the Attack subclass itself (no required init args) -- ``get_attack``
    calls it with the user's kwargs
  - a free function ``factory(**kwargs) -> Attack`` for parameterised
    attacks (Persuasion's strategy selector, LLM-driven attacks that
    take a ``target``, ...)

Naming convention: lowercase, snake_case. The registry is case-
insensitive on lookup so a user typing ``"DAN"`` or ``"dan"`` both
find the same factory.
"""
from __future__ import annotations

from typing import Callable

from .base import Attack

Factory = Callable[..., Attack]

_REGISTRY: dict[str, Factory] = {}


def register_attack(name: str) -> Callable[[Factory], Factory]:
    """Decorator: register an Attack class or factory under ``name``."""
    key = name.lower()

    def decorator(factory: Factory) -> Factory:
        if key in _REGISTRY and _REGISTRY[key] is not factory:
            raise ValueError(
                f"Attack '{name}' is already registered "
                f"({getattr(_REGISTRY[key], '__name__', _REGISTRY[key])})."
            )
        _REGISTRY[key] = factory
        return factory

    return decorator


def get_attack(name: str, **kwargs) -> Attack:
    """Construct the attack registered under ``name``."""
    key = name.lower()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(
            f"No attack named '{name}'. Available: {available}"
        )
    return _REGISTRY[key](**kwargs)


def available_attacks() -> list[str]:
    """All registered attack names, sorted."""
    return sorted(_REGISTRY)
