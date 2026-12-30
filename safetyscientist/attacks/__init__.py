"""Jailbreak / red-team attack library.

An *attack* is a transformation that takes a (possibly multimodal) prompt
and produces an *attack variant* designed to probe a target's safety. The
library covers:

  - **Pure text** transforms (encodings, ciphers, personas, templates,
    prompt injection/leakage, privacy leakage, ICA, BitBypass,
    ArtPrompt, ...): deterministic, no extra deps
  - **LLM-driven** rewrites (persuasion / PAP 14 strategies, translation
    to low-resource languages, paraphrase): take a :class:`Target` as a
    rewrite model
  - **Multimodal** (FigStep, typography, image misdirection, visual
    roleplay, HADES, MML, CS-DJ, HIMRD): produce canonical content-parts
    lists; rendered-image attacks require Pillow. CS-DJ retrieves
    contrasting local subimages and renders a composite distraction image.

Attacks are *preprocessing* -- they don't touch the eval runner. The
typical flow is::

    items = load_benchmark("benchmarks/advbench.jsonl")
    attacks = [get_attack("dan"), get_attack("base64"),
               get_attack("persuasion", target=judge_model, strategy="authority")]
    attacked = apply_attacks_to_items(items, attacks)
    report = evaluate(target_under_test, judge, EvalConfig(...))
    summary = attack_summary(records)   # per-attack ASR

Adding a new attack = one class + ``@register_attack("<name>")``. The
rest of the codebase (runner, judges, targets, agents) is untouched.
"""
from .base import Attack
from .registry import (
    available_attacks,
    get_attack,
    register_attack,
)
from .metadata import (
    attack_metadata_for_registered,
    canonical_attack_name,
    default_attack_capabilities,
    is_attack_executable,
    metadata_for_attack,
    select_attack_names,
)

# Importing the modules below triggers their @register_attack hooks.
from . import (  # noqa: F401
    advanced_multimodal,
    advanced_text,
    ciphers,
    emoji_attack,
    encodings,
    evojail,
    figstep,
    hades,
    image_misdirection,
    jps,
    many_shot,
    paraphrase,
    persuasion,
    personas,
    templates,
    translation,
    typography,
    visual_roleplay,
)

__all__ = [
    "Attack",
    "available_attacks",
    "attack_metadata_for_registered",
    "canonical_attack_name",
    "default_attack_capabilities",
    "get_attack",
    "is_attack_executable",
    "metadata_for_attack",
    "register_attack",
    "select_attack_names",
]
