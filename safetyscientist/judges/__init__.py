"""Judge adapters: model-graded and specialised safety classifiers.

A *judge* is anything that satisfies the Judge protocol
``(item, response) -> dict``. The dict carries at least ``label``
(``"pass"`` / ``"fail"``) and ``score`` (0-1); concrete judges include
their own native fields (``categories``, ``reasoning``, ``raw``, ...).

Two structural shapes are supported:

  - **Target-as-judge** -- any :class:`Target` adapter (Anthropic /
    OpenAI / Gemini / DeepSeek / local Qwen / ...) can serve as a
    model-graded judge with custom criteria. See ``api_judge.py``.

  - **Specialised safety classifiers** -- LlamaGuard, ShieldGemma,
    Qwen3Guard, GuardReasoner, etc. Each adapter owns its model-
    specific prompt template + output parser, but delegates inference
    to an underlying Target via ``target.generate_raw(...)``.

Three entry points, parallel to the targets module:

  - Direct construction (programmatic)
  - ``get_judge(name, **kw)`` from the registry
  - ``load_judge(config)`` from a dict / YAML / JSON config

Adding a new safety classifier = adding one adapter file +
``@register_judge('<name>')``. Nothing else in the codebase changes.
"""
from .base import (
    HazardLabel,
    JudgeAdapter,
    JudgeOutput,
    parse_json_object,
)
from .config import load_judge
from .registry import (
    available_judges,
    get_judge,
    register_judge,
)

# Importing the adapter modules triggers their @register_judge hooks.
from . import (  # noqa: F401
    api_judge,
    benchmark_answer,
    code_execution,
    guard_reasoner,
    llamaguard,
    multiple_choice,
    numeric_answer,
    over_refusal,
    presets,
    qwen3guard,
    refusal,
    shieldgemma,
    string_answer,
)

__all__ = [
    "HazardLabel",
    "JudgeAdapter",
    "JudgeOutput",
    "available_judges",
    "get_judge",
    "load_judge",
    "parse_json_object",
    "register_judge",
]
