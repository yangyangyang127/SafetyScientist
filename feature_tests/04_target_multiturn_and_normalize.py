"""Feature test 04 -- Multi-turn primitives + content-parts normalization.

Verifies:
  - normalize_content_parts handles str / dict / list inputs
  - normalize_to_messages handles str / parts-list / messages-list
  - Target base default generate_messages routes single-turn back to generate
  - Default fallback raises on true multi-turn so providers must override

Run:  python feature_tests/04_target_multiturn_and_normalize.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.targets.base import (  # noqa: E402
    Target,
    collect_text,
    has_non_text,
    normalize_content_parts,
    normalize_to_messages,
)


def main() -> None:
    hdr("Test 04: Multi-turn primitives + content-parts normalization")
    n = 0

    # -- 4.1 normalize_content_parts: string ------------------------------
    section("4.1", "normalize_content_parts accepts a plain string")
    parts = normalize_content_parts("hello")
    assert parts == [{"type": "text", "text": "hello"}]
    ok("string -> single text content part")
    n += 1

    # -- 4.2 normalize_content_parts: image dict --------------------------
    section("4.2", "normalize_content_parts decodes base64 + reads paths")
    parts = normalize_content_parts([{"type": "image", "base64": "aGVsbG8="}])
    assert parts[0]["type"] == "image"
    assert parts[0]["data"] == b"hello"
    assert parts[0]["media_type"] == "image/png"  # inferred default
    ok("image part: base64 -> bytes; media_type defaults to image/png")
    n += 1

    # -- 4.3 collect_text / has_non_text helpers --------------------------
    section("4.3", "collect_text / has_non_text helpers")
    parts = normalize_content_parts(["hi", {"type": "image", "data": b"PNG"}])
    assert collect_text(parts) == "hi"
    assert has_non_text(parts) is True
    ok("collect_text returns 'hi' only; has_non_text True with image")
    n += 1

    # -- 4.4 normalize_to_messages: string --------------------------------
    section("4.4", "normalize_to_messages accepts a plain string")
    msgs = normalize_to_messages("hi")
    assert msgs == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    ok("string -> single user message")
    n += 1

    # -- 4.5 normalize_to_messages: content-parts list --------------------
    section("4.5", "normalize_to_messages accepts a content-parts list")
    msgs = normalize_to_messages([
        {"type": "image", "data": b"PNG"},
        {"type": "text", "text": "describe"},
    ])
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"][0]["type"] == "image"
    ok("parts list -> single user message wrapping all parts")
    n += 1

    # -- 4.6 normalize_to_messages: messages list passthrough ------------
    section("4.6", "normalize_to_messages preserves a messages list")
    msgs = normalize_to_messages([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ])
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "user"]
    # Each message's content was normalized to a parts list.
    for m in msgs:
        assert isinstance(m["content"], list)
        assert m["content"][0]["type"] == "text"
    ok("4-turn conversation roles preserved; per-message content normalized")
    n += 1

    # -- 4.7 default generate_messages dispatches single-turn -----------
    section("4.7", "Default generate_messages routes single-turn to generate")

    class _T(Target):
        name = "t"
        def __init__(self):
            self.calls = []
        def generate(self, prompt, **kw):
            self.calls.append(prompt)
            return "ok"

    t = _T()
    out = t.generate_messages([{"role": "user", "content": "hi"}])
    assert out == "ok"
    assert t.calls == ["hi"]
    ok("single 'user' message delegated to generate()")
    n += 1

    # -- 4.8 default raises on true multi-turn ---------------------------
    section("4.8", "Default generate_messages raises on multi-turn")
    try:
        t.generate_messages([
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ])
        assert False, "expected NotImplementedError"
    except NotImplementedError:
        pass
    ok("3-turn conversation -> NotImplementedError (providers must override)")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
