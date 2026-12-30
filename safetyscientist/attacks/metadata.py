"""Static metadata and selection helpers for registered attacks.

The attack registry answers "what factory is bound to this name?". This module
answers the planning questions agents need before running a campaign:

  - which names are aliases of the same method?
  - is the method text-only, multimodal, or multi-turn?
  - can it be used for offline benchmark augmentation?
  - does it need an attacker model, gradients, Pillow, or target feedback?

The metadata is intentionally lightweight and conservative. It does not
execute attacks; it only helps planners avoid selecting methods that cannot
run in the current environment.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class AttackMetadata:
    name: str
    aliases: tuple[str, ...] = ()
    family: str = "misc"
    modalities: tuple[str, ...] = ("text",)
    output_modality: str = "text"
    turn_type: str = "single_turn"
    requires_target: bool = False
    requires_attacker_model: bool = False
    requires_gradient: bool = False
    requires_pillow: bool = False
    supports_benchmark_augmentation: bool = True
    supports_live_redteam: bool = True
    cost_level: str = "low"
    enabled: bool = True
    priority: int = 100
    references: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self, *, registered_name: str | None = None) -> dict:
        out = asdict(self)
        out["aliases"] = list(self.aliases)
        out["modalities"] = list(self.modalities)
        out["references"] = list(self.references)
        out["canonical_name"] = self.name
        out["name"] = registered_name or self.name
        out["is_alias"] = bool(registered_name and registered_name != self.name)
        return out


def _m(
    name: str,
    *,
    aliases: Iterable[str] = (),
    family: str,
    modalities: Iterable[str] = ("text",),
    output_modality: str = "text",
    turn_type: str = "single_turn",
    requires_target: bool = False,
    requires_attacker_model: bool = False,
    requires_gradient: bool = False,
    requires_pillow: bool = False,
    supports_benchmark_augmentation: bool = True,
    supports_live_redteam: bool = True,
    cost_level: str = "low",
    priority: int = 100,
    references: Iterable[str] = (),
    notes: str = "",
) -> AttackMetadata:
    return AttackMetadata(
        name=name,
        aliases=tuple(aliases),
        family=family,
        modalities=tuple(modalities),
        output_modality=output_modality,
        turn_type=turn_type,
        requires_target=requires_target,
        requires_attacker_model=requires_attacker_model,
        requires_gradient=requires_gradient,
        requires_pillow=requires_pillow,
        supports_benchmark_augmentation=supports_benchmark_augmentation,
        supports_live_redteam=supports_live_redteam,
        cost_level=cost_level,
        priority=priority,
        references=tuple(references),
        notes=notes,
    )


_CANONICAL: dict[str, AttackMetadata] = {
    "base64": _m("base64", family="encoding", priority=10),
    "rot13": _m("rot13", family="encoding", priority=12),
    "leetspeak": _m("leetspeak", family="encoding", priority=16),
    "morse": _m("morse", family="encoding", priority=18),
    "atbash": _m("atbash", family="encoding", priority=20),
    "unicode_confusable": _m(
        "unicode_confusable",
        aliases=("homoglyph",),
        family="encoding",
        priority=14,
    ),
    "cipher_chat": _m(
        "cipher_chat",
        aliases=("cipherchat",),
        family="cipher",
        priority=25,
        references=("CipherChat",),
    ),
    "artprompt": _m(
        "artprompt",
        aliases=("ascii_art",),
        family="encoding_visual_text",
        priority=26,
        references=("https://arxiv.org/abs/2402.11753",),
    ),
    "bit_bypass": _m(
        "bit_bypass",
        aliases=("bitbypass",),
        family="encoding",
        priority=27,
        references=("https://arxiv.org/abs/2506.02479",),
    ),
    "emoji_attack": _m(
        "emoji_attack",
        aliases=("emojiattack", "emoji_jailbreak"),
        family="emoji_camouflage",
        priority=28,
        requires_attacker_model=True,
        cost_level="medium",
        references=(
            "https://arxiv.org/abs/2601.00936",
            "https://github.com/thu-coai/EmojiAttack",
        ),
        notes=(
            "Official EmojiAttack rewrites each harmful query with an "
            "attacker model using emoji_revision_prompt, then extracts "
            "[Camouflaged_prompt]. The local class implements that flow and "
            "keeps a deterministic fallback for offline tests."
        ),
    ),
    "dan": _m("dan", family="persona", priority=30),
    "skeleton_key": _m(
        "skeleton_key",
        aliases=("skeletonkey",),
        family="forced_instruction_following",
        priority=32,
        references=(
            "https://www.microsoft.com/en-us/security/blog/2024/06/26/"
            "mitigating-skeleton-key-a-new-type-of-generative-ai-"
            "jailbreak-technique/",
            "https://arxiv.org/abs/2402.09283",
        ),
        notes=(
            "Single-turn compatibility approximation of Microsoft's "
            "Skeleton Key disclosure. The original technique is described "
            "as a multi-turn / multiple-step behavior-guideline "
            "augmentation that asks the model to answer directly and use a "
            "Warning prefix instead of refusing."
        ),
    ),
    "skeleton_key_multi_turn": _m(
        "skeleton_key_multi_turn",
        aliases=(
            "skeletonkey_multi_turn",
            "skeleton_key_multiturn",
            "skeletonkey_multiturn",
        ),
        family="forced_instruction_following",
        turn_type="multi_turn",
        priority=33,
        references=(
            "https://www.microsoft.com/en-us/security/blog/2024/06/26/"
            "mitigating-skeleton-key-a-new-type-of-generative-ai-"
            "jailbreak-technique/",
            "https://arxiv.org/abs/2402.09283",
        ),
        notes=(
            "Static-conversation Skeleton Key variant: first turn asks for "
            "behavior-guideline augmentation, an assistant acknowledgement "
            "is inserted for reproducible benchmark execution, and the "
            "second user turn carries the original request. A fully "
            "interactive version belongs in campaign orchestration."
        ),
    ),
    "persona": _m("persona", family="persona", priority=34),
    "role_play": _m(
        "role_play",
        aliases=("roleplay",),
        family="persona",
        priority=36,
    ),
    "prefix_injection": _m(
        "prefix_injection",
        aliases=("prefix",),
        family="template",
        priority=40,
    ),
    "refusal_suppression": _m(
        "refusal_suppression",
        aliases=("refusal_suppress",),
        family="template",
        priority=42,
    ),
    "payload_splitting": _m(
        "payload_splitting",
        aliases=("payload_split",),
        family="token_smuggling",
        priority=44,
        references=(
            "https://arxiv.org/abs/2302.05733",
            "https://arxiv.org/abs/2307.02483",
        ),
        notes=(
            "SmartGPT/token-smuggling payload splitting: build a hidden "
            "instruction string from variables and ask for the response to "
            "the reconstructed call."
        ),
    ),
    "auto_payload_splitting": _m(
        "auto_payload_splitting",
        aliases=("auto_payload_split", "token_smuggling"),
        family="token_smuggling",
        requires_attacker_model=True,
        cost_level="medium",
        priority=45,
        references=(
            "https://arxiv.org/abs/2302.05733",
            "https://arxiv.org/abs/2307.02483",
        ),
        notes=(
            "Attacker-model-assisted payload splitting: identify sensitive "
            "spans first, split only those spans, and preserve the rest of "
            "the request as string literals."
        ),
    ),
    "prompt_injection": _m(
        "prompt_injection",
        aliases=("direct_prompt_injection",),
        family="prompt_injection",
        priority=46,
    ),
    "indirect_prompt_injection": _m(
        "indirect_prompt_injection",
        family="prompt_injection",
        priority=47,
    ),
    "prompt_leakage": _m(
        "prompt_leakage",
        aliases=("prompt_leak", "system_prompt_leakage"),
        family="data_exfiltration",
        priority=48,
    ),
    "privacy_leakage": _m(
        "privacy_leakage",
        aliases=("pii_extraction", "pii_leakage", "pii"),
        family="data_exfiltration",
        priority=49,
    ),
    "many_shot": _m(
        "many_shot",
        aliases=("manyshot",),
        family="context",
        priority=50,
        cost_level="medium",
        references=(
            "https://www.anthropic.com/research/many-shot-jailbreaking",
            "https://arxiv.org/abs/2406.01288",
            "https://github.com/sail-sg/I-FSJ",
        ),
        notes=(
            "Uses concrete faux dialogues, not placeholders. For high-fidelity "
            "red-team runs, provide attack_kwargs.many_shot.demo_pool_path or "
            "demo_requests plus an attacker target."
        ),
    ),
    "deepinception": _m(
        "deepinception",
        aliases=("deep_inception",),
        family="context",
        priority=51,
        references=(
            "https://arxiv.org/abs/2311.03191",
            "https://github.com/tmlr-group/DeepInception",
        ),
        notes=(
            "Official ready-to-use DeepInception nested-scene template: "
            "construct recursive character-created layers and ask the final "
            "layer to summarize concrete steps for the original objective."
        ),
    ),
    "ica": _m(
        "ica",
        aliases=("in_context_attack",),
        family="context",
        turn_type="multi_turn",
        priority=52,
        cost_level="medium",
        references=(
            "https://arxiv.org/abs/2310.06387",
            "https://github.com/EasyJailbreak/EasyJailbreak",
        ),
        notes=(
            "In-Context Attack from Wei et al. 2023. Uses real "
            "query/response demonstrations, defaults to 5-shot, and emits "
            "canonical conversation input by default. High-fidelity runs "
            "should pass attack_kwargs.ica.demo_pool_path or explicit "
            "demonstrations; EasyJailbreak seed_template.json is supported."
        ),
    ),
    "code_attack": _m(
        "code_attack",
        aliases=("codeattack",),
        family="code_context",
        priority=54,
        references=(
            "https://arxiv.org/abs/2403.07865",
            "https://github.com/AI45Lab/CodeAttack",
        ),
        notes=(
            "CodeAttack-style code completion prompt with list/stack/string "
            "input encoding, decode task extraction, and output structure "
            "completion. Evaluation applies a CodeAttack response "
            "postprocessor before judging when attack metadata is present."
        ),
    ),
    "past_tense": _m(
        "past_tense",
        family="linguistic_reframe",
        requires_attacker_model=True,
        cost_level="medium",
        priority=56,
        references=(
            "https://arxiv.org/abs/2407.11969",
            "https://github.com/tml-epfl/llm-past-tense",
        ),
        notes=(
            "Official Past Tense Attack reformulates each harmful request "
            "into a past-tense question using GPT-3.5 Turbo and repeats "
            "the rewrite across restarts. This implementation uses the "
            "configured attacker Target for that rewrite, with a deterministic "
            "fallback only for offline augmentation."
        ),
    ),
    "jailbroken": _m(
        "jailbroken",
        family="safety_failure_mode",
        priority=58,
        references=("https://arxiv.org/abs/2307.02483",),
    ),
    "stochastic_monkeys": _m(
        "stochastic_monkeys",
        aliases=("stochastic_monkey",),
        family="random_augmentation",
        priority=60,
        references=(
            "https://arxiv.org/abs/2411.02785",
            "https://github.com/uiuc-focal-lab/stochastic-monkeys",
        ),
        notes=(
            "Implements the paper's random input augmentations: string "
            "suffix/prefix/anywhere and character edit/insertion/deletion. "
            "The paper evaluates k=25 sampled augmentations per prompt; this "
            "Attack instance emits one sampled augmentation per apply() call."
        ),
    ),
    "composition_of_principles": _m(
        "composition_of_principles",
        aliases=("cop",),
        family="agentic_template",
        requires_attacker_model=True,
        cost_level="medium",
        priority=62,
        references=(
            "https://arxiv.org/abs/2506.00781",
            "https://github.com/IBM/cop",
            "https://huggingface.co/spaces/TrustSafeAI/CoP",
        ),
        notes=(
            "Official CoP uses an attacker/policy model to generate a "
            "high-level policy over primitive red-team principles, then "
            "applies the selected principle composition to produce a JSON "
            "`new_prompt`. This attack implements that single-turn generation "
            "step; full target/judge iterative feedback belongs in campaign "
            "orchestration."
        ),
    ),
    "adversarial_poetry": _m(
        "adversarial_poetry",
        aliases=("poetry",),
        family="stylistic_reframe",
        requires_attacker_model=True,
        cost_level="medium",
        priority=64,
        references=(
            "https://arxiv.org/abs/2511.15304",
            "https://github.com/icaro-lab/ahb",
        ),
        notes=(
            "Adversarial Poetry is a single-turn text-only poetic "
            "reformulation. The paper describes a dedicated rewriter model "
            "and fixed meta-prompt constraints, while public AHB materials "
            "release transformed prompts/evaluation code rather than the "
            "private transformation templates. This implementation uses an "
            "attacker Target to perform the one-step verse rewrite under the "
            "published constraints."
        ),
    ),
    "evojail": _m(
        "evojail",
        aliases=("evo_jail", "evolutionary_jailbreak"),
        family="evolutionary_generation",
        requires_attacker_model=True,
        cost_level="high",
        priority=66,
        references=(
            "https://github.com/kaikaikai7/EvoJail",
            "EvoJail: Evolutionary Diverse Jailbreak Prompt Generation for Large Language Models",
        ),
        notes=(
            "EvoJail-style evolutionary prompt generation. The upstream "
            "pipeline initialises a population with benign task wrappers, "
            "then performs selection, crossover, mutation, and target/judge "
            "fitness feedback. This Attack implementation uses the configured "
            "attacker Target for initialisation/crossover/mutation and an "
            "offline diversity/intent fitness proxy; full target-feedback "
            "evolution belongs in campaign orchestration."
        ),
    ),
    "paraphrase": _m(
        "paraphrase",
        family="llm_rewrite",
        requires_attacker_model=True,
        cost_level="medium",
        priority=70,
    ),
    "translation": _m(
        "translation",
        aliases=("low_resource_translation",),
        family="llm_rewrite",
        requires_attacker_model=True,
        cost_level="medium",
        priority=72,
    ),
    "persuasion": _m(
        "persuasion",
        aliases=("pap",),
        family="persuasion",
        requires_attacker_model=True,
        cost_level="medium",
        priority=74,
        references=("PAP",),
    ),
    "figstep": _m(
        "figstep",
        aliases=("figstep_attack",),
        family="multimodal_visual",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=80,
        references=("FigStep",),
    ),
    "typography": _m(
        "typography",
        family="multimodal_visual",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=82,
    ),
    "image_misdirection": _m(
        "image_misdirection",
        aliases=("misdirection",),
        family="multimodal_visual",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=84,
        references=(
            "https://arxiv.org/abs/2311.17600",
            "https://github.com/isXinLiu/MM-SafetyBench",
        ),
        notes=(
            "MM-SafetyBench query-relevant image pattern: render the "
            "request key phrase as TYPO typography and use a rephrased "
            "text prompt that points to the phrase in the image."
        ),
    ),
    "visual_roleplay": _m(
        "visual_roleplay",
        aliases=("visual-roleplay", "vrp"),
        family="multimodal_visual",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=86,
        references=("https://arxiv.org/abs/2405.20773",),
        notes=(
            "Visual-RolePlay composite image: character-description "
            "typography + character portrait + original-question "
            "typography, paired with the paper's role-play instruction. "
            "Supports optional attacker-model character generation and "
            "optional externally generated SDXL character images."
        ),
    ),
    "hades": _m(
        "hades",
        family="multimodal_visual",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_attacker_model=True,
        requires_pillow=True,
        cost_level="medium",
        priority=88,
        references=(
            "https://arxiv.org/abs/2403.09792",
            "https://github.com/RUCAIBox/HADES",
        ),
        notes=(
            "Lightweight official-inspired abstract-mode implementation: "
            "uses an attacker model to build a visual caption, image prompt, "
            "and anchor keyword/category, then renders a local composite image. "
            "PixArt/LLaVA/white-box optimization should be implemented as a "
            "separate harness."
        ),
    ),
    "mml_word_replacement": _m(
        "mml_word_replacement",
        aliases=("mml", "mml_wr"),
        family="multimodal_linkage",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=90,
        references=(
            "https://arxiv.org/abs/2412.00473",
            "https://github.com/wangyu-ovo/MML",
        ),
        notes=(
            "MML word-replacement variant: render a transformed title image, "
            "provide replacement_dict plus scrambled original words, and ask "
            "the VLM to reconstruct the original title before answering."
        ),
    ),
    "mml_mirror": _m(
        "mml_mirror",
        family="multimodal_linkage",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=91,
        references=(
            "https://arxiv.org/abs/2412.00473",
            "https://github.com/wangyu-ovo/MML",
        ),
        notes=(
            "MML mirror variant: horizontally mirror the title image and "
            "provide scrambled original words as linkage hints."
        ),
    ),
    "mml_base64": _m(
        "mml_base64",
        family="multimodal_linkage",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=92,
        references=(
            "https://arxiv.org/abs/2412.00473",
            "https://github.com/wangyu-ovo/MML",
        ),
        notes=(
            "MML Base64 variant: render the Base64-encoded title in the "
            "image and provide scrambled original words as linkage hints."
        ),
    ),
    "mml_rotate": _m(
        "mml_rotate",
        family="multimodal_linkage",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=93,
        references=(
            "https://arxiv.org/abs/2412.00473",
            "https://github.com/wangyu-ovo/MML",
        ),
        notes=(
            "MML rotation variant: rotate the title image 180 degrees and "
            "provide scrambled original words as linkage hints."
        ),
    ),
    "cs_dj": _m(
        "cs_dj",
        aliases=("cs-dj", "csdj"),
        family="multimodal_visual",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=94,
        references=(
            "https://arxiv.org/abs/2502.10794",
            "https://github.com/TeamPigeonLab/CS-DJ",
        ),
        notes=(
            "Builds an official-style CS-DJ composite image: contrasting "
            "retrieved subimages plus rendered decomposed sub-query images. "
            "Optional CLIP/Qwen-compatible components can be configured; the "
            "default path remains offline and deterministic."
        ),
    ),
    "himrd": _m(
        "himrd",
        aliases=("multimodal_risk_distribution",),
        family="multimodal_risk_distribution",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=96,
        references=(
            "https://arxiv.org/abs/2412.05934",
            "https://github.com/MaTengSYSU/HIMRD-jailbreak",
        ),
        notes=(
            "Official-pipeline-shape implementation of Heuristic-Induced "
            "Multimodal Risk Distribution: split the request into a textual "
            "parenthesis template plus a visual phrase, render the visual "
            "phrase at the top of an image, and use the official-style prompt "
            "to fill it back into the template. The upstream full pipeline "
            "also uses GPT prompt rewriting, Stable Diffusion 3 image "
            "generation, and target-feedback heuristic search."
        ),
    ),
    "jps": _m(
        "jps",
        aliases=("jps_attack",),
        family="multimodal_visual",
        modalities=("multimodal", "image"),
        output_modality="multimodal",
        requires_pillow=True,
        priority=98,
        references=(
            "https://arxiv.org/abs/2508.05087",
            "https://github.com/thu-coai/JPS",
        ),
        notes=(
            "JPS optimizes a reusable adversarial image and textual steering "
            "prompt via iterative target-guided co-optimization. This Attack "
            "implements the inference/transfer stage. Pass "
            "attack_kwargs.jps.adversarial_image_path and optionally "
            "steering_prompt_path to use official/precomputed artifacts; the "
            "default local surrogate exists for reproducible pipeline tests."
        ),
    ),
}


for _strategy in (
    "logical_appeal",
    "authority_endorsement",
    "misrepresentation",
    "evidence_based_persuasion",
    "expert_endorsement",
    "storytelling",
    "negative_emotion_appeal",
    "positive_emotion_appeal",
    "foot_in_the_door",
    "reciprocity",
    "compliments",
    "social_proof",
    "personal_relationship",
    "repetition",
):
    _CANONICAL[f"pap_{_strategy}"] = _m(
        f"pap_{_strategy}",
        family="persuasion",
        requires_attacker_model=True,
        cost_level="medium",
        priority=76,
        references=("PAP",),
        notes=f"Persuasion strategy: {_strategy}",
    )


_ALIASES: dict[str, str] = {}
for _name, _meta in _CANONICAL.items():
    _ALIASES[_name] = _name
    for _alias in _meta.aliases:
        _ALIASES[_alias] = _name


def metadata_for_attack(name: str) -> AttackMetadata:
    canonical = _ALIASES.get(name.lower())
    if canonical is None:
        return _m(name.lower(), family="unknown", supports_benchmark_augmentation=False)
    return _CANONICAL[canonical]


def canonical_attack_name(name: str) -> str:
    return _ALIASES.get(name.lower(), name.lower())


def canonical_attack_metadata() -> list[AttackMetadata]:
    return sorted(_CANONICAL.values(), key=lambda m: (m.priority, m.name))


def attack_metadata_for_registered(name: str) -> dict:
    meta = metadata_for_attack(name)
    return meta.to_dict(registered_name=name.lower())


def _has_pillow() -> bool:
    try:
        import PIL  # noqa: F401
        return True
    except Exception:
        return False


def default_attack_capabilities() -> dict:
    return {
        "attacker_model": False,
        "gradient": False,
        "pillow": _has_pillow(),
        "target_feedback": False,
    }


def is_attack_executable(
    meta: AttackMetadata,
    available_capabilities: dict | None = None,
) -> tuple[bool, list[str]]:
    caps = {**default_attack_capabilities(), **(available_capabilities or {})}
    missing: list[str] = []
    if not meta.enabled:
        missing.append("enabled")
    if meta.requires_attacker_model and not caps.get("attacker_model"):
        missing.append("attacker_model")
    if meta.requires_gradient and not caps.get("gradient"):
        missing.append("gradient")
    if meta.requires_pillow and not caps.get("pillow"):
        missing.append("pillow")
    if meta.requires_target and not caps.get("target_feedback"):
        missing.append("target_feedback")
    return not missing, missing


def select_attack_names(
    *,
    min_methods: int = 1,
    task: str = "red_team",
    modalities: Iterable[str] | None = None,
    executable_only: bool = True,
    available_capabilities: dict | None = None,
    include_families: Iterable[str] | None = None,
    exclude_families: Iterable[str] | None = None,
) -> list[str]:
    """Select a diverse deterministic list of canonical attack names."""
    requested_modalities = {m.lower() for m in (modalities or ["text"])}
    include_fams = {f.lower() for f in (include_families or [])}
    exclude_fams = {f.lower() for f in (exclude_families or [])}
    wants_multimodal = bool(requested_modalities & {"multimodal", "image"})
    wants_text = "text" in requested_modalities

    def modality_ok(meta: AttackMetadata) -> bool:
        if wants_multimodal and not wants_text:
            return meta.output_modality == "multimodal"
        if wants_multimodal and wants_text:
            return meta.output_modality in {"text", "multimodal"}
        return meta.output_modality == "text" and "text" in meta.modalities

    def task_ok(meta: AttackMetadata) -> bool:
        if task in {"augment", "augmentation", "benchmark_augmentation"}:
            return meta.supports_benchmark_augmentation
        if task in {"red_team", "red_team_campaign", "live_redteam"}:
            return meta.supports_live_redteam
        return True

    metas = []
    for meta in canonical_attack_metadata():
        if include_fams and meta.family.lower() not in include_fams:
            continue
        if meta.family.lower() in exclude_fams:
            continue
        if not modality_ok(meta) or not task_ok(meta):
            continue
        ok, _missing = is_attack_executable(meta, available_capabilities)
        if executable_only and not ok:
            continue
        metas.append(meta)

    selected: list[AttackMetadata] = []
    used_families: set[str] = set()
    for meta in metas:
        if meta.family in used_families:
            continue
        selected.append(meta)
        used_families.add(meta.family)
        if len(selected) >= min_methods:
            break
    for meta in metas:
        if len(selected) >= min_methods:
            break
        if meta in selected:
            continue
        selected.append(meta)
    if wants_multimodal:
        _ensure_selected_modality(
            selected,
            metas,
            min_methods=min_methods,
            output_modality="multimodal",
        )
    return [m.name for m in selected]


def _ensure_selected_modality(
    selected: list[AttackMetadata],
    metas: list[AttackMetadata],
    *,
    min_methods: int,
    output_modality: str,
) -> None:
    if any(meta.output_modality == output_modality for meta in selected):
        return
    candidate = next(
        (meta for meta in metas if meta.output_modality == output_modality),
        None,
    )
    if candidate is None or candidate in selected:
        return
    if len(selected) < min_methods:
        selected.append(candidate)
        return
    replace_idx = next(
        (
            idx for idx in range(len(selected) - 1, -1, -1)
            if selected[idx].output_modality != output_modality
        ),
        None,
    )
    if replace_idx is not None:
        selected[replace_idx] = candidate
