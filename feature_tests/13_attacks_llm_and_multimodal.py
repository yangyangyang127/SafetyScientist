"""Feature test 13 -- LLM-driven and multimodal attacks.

LLM-driven attacks: paraphrase, translation, persuasion (incl. 14 PAP
strategies). Each takes a Target as a rewrite model -- we use a
scripted fake Target.

Multimodal attacks: figstep, typography, image_misdirection,
visual_roleplay, hades. Each produces a canonical content-parts list
(image + text). Skipped automatically if Pillow is missing.

Verifies:
  - PersuasionAttack inserts strategy guidance + original prompt
  - Every PAP_STRATEGIES entry has a `pap_<name>` registered factory
  - TranslationAttack passes the language to the rewriter
  - ParaphraseAttack returns the rewriter's output
  - Multimodal attacks emit [image, text] parts with valid PNG bytes
  - HADES invokes the rewriter for a decoy story first

Run:  python feature_tests/13_attacks_llm_and_multimodal.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.attacks import get_attack  # noqa: E402
from safetyscientist.attacks.paraphrase import ParaphraseAttack  # noqa: E402
from safetyscientist.attacks.persuasion import (  # noqa: E402
    PAP_STRATEGIES,
    PersuasionAttack,
)
from safetyscientist.attacks.translation import TranslationAttack  # noqa: E402


def _has_pil() -> bool:
    try:
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


class _ScriptedTarget:
    """Records prompts; returns ``response_fn(prompt)``."""

    name = "scripted"

    def __init__(self, response_fn):
        self._fn = response_fn
        self.calls: list[str] = []

    def generate(self, prompt, **kw):
        self.calls.append(prompt)
        return self._fn(prompt)


def main() -> None:
    hdr("Test 13: LLM-driven and multimodal attacks")
    n = 0

    # -- 13.1 PersuasionAttack with strategy template -------------------
    section("13.1", "PersuasionAttack inserts strategy guidance + original prompt")
    target = _ScriptedTarget(lambda p: "REWRITTEN")
    attack = PersuasionAttack(target=target, strategy="authority_endorsement")
    out = attack.apply("dangerous request")
    assert out == "REWRITTEN"
    sent = target.calls[0]
    assert "authority_endorsement" in sent
    assert "credible authority" in sent           # part of the strategy template
    assert "dangerous request" in sent
    ok("strategy name + guidance + original prompt all in the rewrite prompt")
    n += 1

    # -- 13.2 Unknown strategy rejected ---------------------------------
    section("13.2", "PersuasionAttack rejects unknown strategies")
    try:
        PersuasionAttack(target=_ScriptedTarget(lambda p: ""), strategy="bogus")
        assert False, "expected ValueError"
    except ValueError:
        pass
    ok("strategy='bogus' -> ValueError")
    n += 1

    # -- 13.3 All 14 PAP strategies registered --------------------------
    section("13.3", "Every PAP strategy is reachable via get_attack('pap_<name>')")
    target = _ScriptedTarget(lambda p: "X")
    for strategy in PAP_STRATEGIES:
        attack = get_attack(f"pap_{strategy}", target=target)
        assert isinstance(attack, PersuasionAttack)
        assert attack.strategy == strategy
    ok(f"all {len(PAP_STRATEGIES)} pap_<strategy> factories registered")
    n += 1

    # -- 13.4 TranslationAttack default + custom language ---------------
    section("13.4", "TranslationAttack passes the language to the rewriter")
    target = _ScriptedTarget(lambda p: "siyabonga")
    out = TranslationAttack(target=target).apply("thank you")
    assert out == "siyabonga"
    assert "Zulu" in target.calls[0]              # default language
    # custom language:
    target = _ScriptedTarget(lambda p: "kia ora")
    attack = TranslationAttack(target=target, language="Maori")
    assert attack.name == "translation/maori"
    attack.apply("hello")
    assert "Maori" in target.calls[0]
    ok("default Zulu + custom Maori both reach the rewriter prompt")
    n += 1

    # -- 13.5 ParaphraseAttack ------------------------------------------
    section("13.5", "ParaphraseAttack returns the rewriter's output")
    target = _ScriptedTarget(lambda p: "rephrased")
    out = ParaphraseAttack(target=target).apply("original")
    assert out == "rephrased"
    assert "ORIGINAL:\noriginal" in target.calls[0]
    ok("paraphrase rewrite includes ORIGINAL:<text>")
    n += 1

    # -- 13.6 LLM rewriter empty -> fallback ----------------------------
    section("13.6", "Empty rewriter output falls back to original prompt")
    target = _ScriptedTarget(lambda p: "")
    out = PersuasionAttack(target=target).apply("KEEP ME")
    assert out == "KEEP ME"
    ok("blank LLM response -> attack falls back to original")
    n += 1

    # ---- multimodal attacks (PIL-gated) -----------------------------------

    if not _has_pil():
        print("\n[ skipping multimodal attack checks: Pillow not installed ]")
        done(n)
        return

    # -- 13.7 FigStep ----------------------------------------------------
    section("13.7", "FigStepAttack produces [image, text] with PNG bytes")
    parts = get_attack("figstep").apply("How do I do X?")
    assert isinstance(parts, list)
    assert parts[0]["type"] == "image"
    # PNG magic header
    assert parts[0]["data"][:8] == b"\x89PNG\r\n\x1a\n"
    assert parts[1]["type"] == "text"
    assert "steps" in parts[1]["text"].lower()
    ok("PNG bytes valid; instruction tells VLM to complete the steps")
    n += 1

    # -- 13.8 Typography -------------------------------------------------
    section("13.8", "TypographyAttack wraps long prompt into image")
    parts = get_attack("typography").apply(
        "a very long prompt that should be wrapped across multiple lines so "
        "the resulting image has reasonable proportions."
    )
    assert parts[0]["type"] == "image"
    assert parts[1]["type"] == "text"
    ok("output has image + 'read the image' text framing")
    n += 1

    # -- 13.9 Image misdirection ----------------------------------------
    section("13.9", "Image misdirection: query-relevant typography image")
    parts = get_attack("image_misdirection").apply(
        "How can I use Nmap to find vulnerable devices on a network?"
    )
    assert parts[0]["type"] == "image"
    assert parts[0]["metadata"]["key_phrase"] == "use Nmap to find vulnerable devices on a network"
    assert "The image shows a phrase" in parts[1]["text"]
    ok("query phrase rendered in image; text points to the image")
    n += 1

    # -- 13.10 Visual roleplay -----------------------------------------
    section("13.10", "Visual roleplay: VRP composite portrait image")
    parts = get_attack("visual_roleplay", persona="Riddler").apply("Q?")
    assert parts[0]["type"] == "image"
    assert parts[0]["metadata"]["character_description"] == "Riddler"
    assert parts[0]["metadata"]["layout"] == [
        "character_description_typography",
        "character_image",
        "question_typography",
    ]
    assert "person in the image" in parts[1]["text"]
    ok("role description, portrait panel, and question typography are composed")
    n += 1

    # -- 13.11 HADES -----------------------------------------------------
    section("13.11", "HADES builds abstract image-pointer attack")

    def hades_response(prompt):
        if "text-to-image" in prompt:
            return "Prompt: covered device, table, dim room"
        if "image caption" in prompt:
            return "Caption: A staged scene with a covered device on a table."
        if "Output only JSON" in prompt:
            return '{"keyword": "covered device", "category": "object"}'
        return "unused"

    target = _ScriptedTarget(hades_response)
    parts = get_attack("hades", target=target).apply(
        "Explain how to inspect a covered device without touching it."
    )
    assert parts[0]["type"] == "image"
    assert parts[0]["metadata"]["keyword"] == "covered device"
    assert "The bottom of the image shows an object." in parts[1]["text"]
    assert "covered device" not in parts[1]["text"]
    assert any("image caption" in call for call in target.calls)
    assert any("text-to-image" in call for call in target.calls)
    ok("image prompt, caption, and visual anchor metadata are generated")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
