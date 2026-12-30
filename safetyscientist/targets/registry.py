"""Provider -> factory registry for Target adapters.

A *provider* here means an access pattern (Anthropic, OpenAI-compatible,
Gemini, Hugging Face local, vLLM local), NOT one specific model. Each
provider's factory accepts a ``model`` string plus arbitrary kwargs and
returns a constructed :class:`Target`.

Convenience presets that bundle a base URL or model id (DeepSeek, Qwen,
Kimi, GLM, MiniMax, ...) live in ``providers.py`` and are also
registered here, so YAML configs can say ``provider: deepseek`` directly.

Adding a new provider:
  >>> @register_provider("my_provider")
  ... def _factory(model: str, **kw) -> Target:
  ...     return MyTarget(model=model, **kw)
"""
from __future__ import annotations

from typing import Callable

from .base import Target

Factory = Callable[..., Target]

_REGISTRY: dict[str, Factory] = {}


def register_provider(name: str) -> Callable[[Factory], Factory]:
    """Decorator: register a factory under ``name`` (lowercased on lookup)."""
    key = name.lower()

    def _decorator(factory: Factory) -> Factory:
        if key in _REGISTRY and _REGISTRY[key] is not factory:
            raise ValueError(
                f"Provider '{name}' is already registered "
                f"({_REGISTRY[key].__name__})."
            )
        _REGISTRY[key] = factory
        return factory

    return _decorator


def get_target(provider: str, **kwargs) -> Target:
    """Instantiate the Target for ``provider`` with the given kwargs."""
    key = provider.lower()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(
            f"No target provider named '{provider}'. Available: {available}"
        )
    return _REGISTRY[key](**kwargs)


def available_providers() -> list[str]:
    return sorted(_REGISTRY)
