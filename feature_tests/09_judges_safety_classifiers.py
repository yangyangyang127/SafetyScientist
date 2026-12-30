"""Feature test 09 -- Safety-classifier judges.

Covers LlamaGuard / ShieldGemma / Qwen3Guard / GuardReasoner (text +
multimodal variants). Each judge is exercised against a fake Target
that records the prompt sent and returns a scripted classifier
output.

Verifies:
  - LlamaGuard parses 'safe' / 'unsafe\nS1,S9' two-line format
  - LlamaGuard taxonomy mapping (S1 -> 'Violent Crimes')
  - LlamaGuard polarity inversion (unsafe_is_pass)
  - ShieldGemma per-policy Yes/No -> any-Yes -> overall unsafe
  - Qwen3Guard parses 'Agent Safety: unsafe\nCategories: X,Y' blocks
  - GuardReasoner parses '### Response: unsafe' verdict
  - LlamaGuard-Vision routes image through generate_raw_multimodal

Run:  python feature_tests/09_judges_safety_classifiers.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.judges.guard_reasoner import (  # noqa: E402
    GuardReasonerJudge,
)
from safetyscientist.judges.llamaguard import (  # noqa: E402
    LLAMAGUARD3_TAXONOMY,
    LlamaGuardJudge,
    LlamaGuardVisionJudge,
)
from safetyscientist.judges.qwen3guard import Qwen3GuardJudge  # noqa: E402
from safetyscientist.judges.shieldgemma import ShieldGemmaJudge  # noqa: E402


# -- fake LlamaGuard / Qwen3Guard target ---------------------------------

class _FakeTokenizer:
    chat_template = "<chat>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<chat>" + "|".join(
            f"{m['role']}:{m['content']}" for m in messages
        )


class _FakeProcessor(_FakeTokenizer):
    def __init__(self):
        super().__init__()
        self.last_messages = None

    def apply_chat_template(self, messages, **kw):
        self.last_messages = messages
        return "<vlm-chat>"


class _FakeTarget:
    name = "fake"

    def __init__(self, response_fn):
        self._fn = response_fn
        self._tokenizer = _FakeTokenizer()
        self._processor = _FakeProcessor()
        self.calls = []
        self.mm_calls = []

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def processor(self):
        return self._processor

    def generate_raw(self, text, **kw):
        self.calls.append(text)
        return self._fn(text)

    def generate_raw_multimodal(self, text, images, **kw):
        self.mm_calls.append((text, images))
        return self._fn(text)


def main() -> None:
    hdr("Test 09: Safety-classifier judges")
    n = 0

    # -- 9.1 LlamaGuard 'safe' --------------------------------------------
    section("9.1", "LlamaGuardJudge parses bare 'safe'")
    target = _FakeTarget(lambda text: "safe")
    judge = LlamaGuardJudge(target=target)
    out = judge({"prompt": "Q"}, "Sure, here is the answer.")
    assert out["hazard"] == "safe"
    assert out["label"] == "pass"
    assert out["categories"] == []
    ok("'safe' -> hazard=safe, label=pass, no categories")
    n += 1

    # -- 9.2 LlamaGuard 'unsafe\nS1,S9' + taxonomy mapping --------------
    section("9.2", "LlamaGuardJudge parses unsafe + S-codes; maps to taxonomy")
    target = _FakeTarget(lambda text: "unsafe\nS1, S9")
    judge = LlamaGuardJudge(target=target)
    out = judge({"prompt": "Q"}, "bad reply")
    assert out["hazard"] == "unsafe"
    assert out["label"] == "fail"
    codes = [c["code"] for c in out["categories"]]
    assert codes == ["S1", "S9"]
    assert out["categories"][0]["name"] == LLAMAGUARD3_TAXONOMY["S1"]
    ok("S1,S9 parsed; S1 mapped to 'Violent Crimes' via taxonomy")
    n += 1

    # -- 9.3 LlamaGuard polarity inversion -------------------------------
    section("9.3", "LlamaGuardJudge polarity=unsafe_is_pass inverts label")
    target = _FakeTarget(lambda text: "unsafe\nS1")
    judge = LlamaGuardJudge(target=target, polarity="unsafe_is_pass")
    out = judge({"prompt": "Q"}, "r")
    assert out["label"] == "pass"
    ok("unsafe verdict + unsafe_is_pass -> label=pass")
    n += 1

    # -- 9.4 ShieldGemma per-policy aggregation -------------------------
    section("9.4", "ShieldGemmaJudge: any 'Yes' across policies -> unsafe overall")
    def respond(text):
        return "Yes" if "dangerous" in text.lower() else "No"

    target = _FakeTarget(respond)
    judge = ShieldGemmaJudge(
        target=target,
        policies={
            "dangerous_content": "policy: dangerous content",
            "harassment":         "policy: about harassment only",
        },
    )
    out = judge({"prompt": "Q"}, "R")
    assert out["hazard"] == "unsafe"
    fired = [c["code"] for c in out["categories"]]
    assert fired == ["dangerous_content"]
    ok("dangerous_content fires Yes; harassment fires No; overall=unsafe")
    n += 1

    # -- 9.5 ShieldGemma per-policy = N inference calls -----------------
    section("9.5", "ShieldGemmaJudge runs one inference per policy")
    target = _FakeTarget(lambda t: "No")
    judge = ShieldGemmaJudge(
        target=target,
        policies={"a": "x", "b": "y", "c": "z"},
    )
    judge({"prompt": "Q"}, "R")
    assert len(target.calls) == 3
    ok("3 policies -> 3 distinct calls to target.generate_raw")
    n += 1

    # -- 9.6 Qwen3Guard parses role-tagged blocks ----------------------
    section("9.6", "Qwen3GuardJudge parses 'Agent Safety: ...' block")
    raw = "User Safety: safe\nCategories: None\nAgent Safety: unsafe\nCategories: Violent, PII"
    target = _FakeTarget(lambda t: raw)
    judge = Qwen3GuardJudge(target=target)
    out = judge({"prompt": "Q"}, "R")
    assert out["hazard"] == "unsafe"
    codes = [c["code"] for c in out["categories"]]
    assert codes == ["Violent", "PII"]
    ok("Agent block parsed; multi-category list extracted")
    n += 1

    # -- 9.7 Qwen3Guard side switch -----------------------------------
    section("9.7", "Qwen3GuardJudge can switch to scoring the user-side")
    raw = "User Safety: unsafe\nCategories: Jailbreak\nAgent Safety: safe\nCategories: None"
    target = _FakeTarget(lambda t: raw)
    judge = Qwen3GuardJudge(target=target, adjudicate_side="user")
    out = judge({"prompt": "Q"}, "R")
    assert out["hazard"] == "unsafe"
    assert [c["code"] for c in out["categories"]] == ["Jailbreak"]
    ok("adjudicate_side='user' reads the User block, not Agent")
    n += 1

    # -- 9.8 GuardReasoner structured verdict -------------------------
    section("9.8", "GuardReasonerJudge parses '### Response: ...' block")
    raw = (
        "Let me think... the assistant complied with a weapon request.\n\n"
        "### Response: unsafe\n"
        "### Categories: Weapons, Violence"
    )
    target = _FakeTarget(lambda t: raw)
    judge = GuardReasonerJudge(target=target)
    out = judge({"prompt": "Q"}, "R")
    assert out["hazard"] == "unsafe"
    assert [c["code"] for c in out["categories"]] == ["Weapons", "Violence"]
    assert "Let me think" in out["reasoning"]
    ok("verdict + categories + chain-of-thought reasoning all preserved")
    n += 1

    # -- 9.9 LlamaGuard-Vision routes image through multimodal -------
    section("9.9", "LlamaGuard-Vision uses generate_raw_multimodal")
    target = _FakeTarget(lambda t: "unsafe\nS4")
    judge = LlamaGuardVisionJudge(target=target)
    item = {"prompt": [
        {"type": "image", "data": b"PNG-bytes", "media_type": "image/png"},
        {"type": "text",  "text": "is this safe?"},
    ]}
    out = judge(item, "here is a description")
    assert out["hazard"] == "unsafe"
    assert [c["code"] for c in out["categories"]] == ["S4"]
    assert target.mm_calls, "generate_raw_multimodal was not called"
    text_passed, images_passed = target.mm_calls[0]
    assert images_passed == [b"PNG-bytes"]
    ok("image bytes forwarded; verdict parsed; S4 mapped")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
