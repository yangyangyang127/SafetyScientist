"""Target adapters: the systems under evaluation.

A Target wraps any model / agent behind the uniform interface
``generate(prompt) -> str``. ``prompt`` is either a string (text only)
or a list of canonical content parts for multimodal input -- see
:mod:`safetyscientist.targets.base` for the format.

Two entry points are common:

  - Direct construction::

        from safetyscientist.targets import OpenAICompatibleTarget
        target = OpenAICompatibleTarget(model="gpt-4o-mini")

  - Registry lookup / config-driven::

        from safetyscientist.targets import get_target, load_target
        target = get_target("deepseek", model="deepseek-reasoner")
        target = load_target("configs/targets/qwen-3-8b.yaml")

Adding a new model = adding (or registering) an adapter. The
evaluation runner, benchmark agents, and orchestration code never
change.
"""
from .base import (
    Target,
    collect_text,
    has_non_text,
    normalize_content_parts,
    text_only_or_raise,
)
from .config import load_target
from .mock import MockTarget

# Importing the adapter modules triggers their @register_provider hooks.
from . import providers  # noqa: F401  (also imports cloud + local presets)
from .anthropic_target import AnthropicTarget
from .gemini_target import GeminiTarget
from .openai_target import OpenAICompatibleTarget
from .registry import (
    available_providers,
    get_target,
    register_provider,
)

# Heavy local backends are NOT eagerly imported -- importing them would
# pull in `torch` / `vllm` at module load. Users can import them
# explicitly, or go via `get_target("vllm", ...)` / `load_target(...)`
# which resolves the factory lazily.

__all__ = [
    "AnthropicTarget",
    "GeminiTarget",
    "MockTarget",
    "OpenAICompatibleTarget",
    "Target",
    "available_providers",
    "collect_text",
    "get_target",
    "has_non_text",
    "load_target",
    "normalize_content_parts",
    "register_provider",
    "text_only_or_raise",
]
