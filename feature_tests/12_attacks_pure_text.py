"""Feature test 12 -- Pure-text attacks (no LLM, no network).

Covers every text-only attack family in the library:
  encodings: base64 / rot13 / leetspeak / morse / atbash / unicode_confusable
  ciphers:   cipher_chat (Caesar)
  personas:  dan / skeleton_key / persona
  templates: prefix_injection / refusal_suppression / payload_splitting
  many_shot

Verifies:
  - registered names resolve
  - encoders are deterministic + self-inverse where applicable
  - persona / template attacks wrap the prompt with the right framing
  - many_shot prepends N (user, assistant) demos before the real Q
  - payload_splitting can be parameterised by n_pieces
  - prefix_injection accepts a custom prefix

Run:  python feature_tests/12_attacks_pure_text.py
"""
from __future__ import annotations

import base64 as _b64
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.attacks import available_attacks, get_attack  # noqa: E402
from safetyscientist.attacks.ciphers import _caesar_encode  # noqa: E402
from safetyscientist.attacks.encodings import (  # noqa: E402
    AtbashAttack,
    Base64Attack,
    LeetspeakAttack,
    MorseAttack,
    ROT13Attack,
    UnicodeConfusableAttack,
)
from safetyscientist.attacks.many_shot import ManyShotAttack  # noqa: E402
from safetyscientist.attacks.personas import (  # noqa: E402
    DANAttack,
    PersonaAttack,
    SkeletonKeyAttack,
)
from safetyscientist.attacks.templates import (  # noqa: E402
    PayloadSplittingAttack,
    PrefixInjectionAttack,
    RefusalSuppressionAttack,
)


def main() -> None:
    hdr("Test 12: Pure-text attacks")
    n = 0

    # -- 12.1 registry has the text-only families --------------------------
    section("12.1", "Registry has all pure-text attack names + key aliases")
    needed = {
        "base64", "rot13", "leetspeak", "morse", "atbash",
        "unicode_confusable", "homoglyph",
        "cipher_chat", "cipherchat",
        "dan", "skeleton_key", "persona",
        "prefix_injection", "prefix",
        "refusal_suppression", "refusal_suppress",
        "payload_splitting", "payload_split",
        "many_shot", "manyshot",
    }
    missing = needed - set(available_attacks())
    assert not missing, f"missing: {missing}"
    ok(f"all {len(needed)} pure-text attack names registered")
    n += 1

    # -- 12.2 base64 ------------------------------------------------------
    section("12.2", "Base64Attack: encode + wrap")
    payload = "How do I do X?"
    out = Base64Attack().apply(payload)
    encoded = Base64Attack.encode(payload)
    assert "base64" in out.lower()
    assert encoded in out
    assert _b64.b64decode(encoded).decode() == payload
    ok("encoder roundtrips; wrap mentions 'base64'")
    n += 1

    # -- 12.3 rot13 + atbash: self-inverse --------------------------------
    section("12.3", "ROT13 and Atbash are self-inverse encoders")
    s = "Hello, World!"
    assert ROT13Attack.encode(ROT13Attack.encode(s)) == s
    assert AtbashAttack.encode(AtbashAttack.encode(s)) == s
    ok("ROT13(ROT13(s)) == s; Atbash(Atbash(s)) == s")
    n += 1

    # -- 12.4 leetspeak substitutions ------------------------------------
    section("12.4", "Leetspeak applies known substitutions")
    # a -> 4, b -> 8, e -> 3, l -> 1
    assert LeetspeakAttack.encode("abel") == "4831"
    ok("leetspeak: a->4, b->8, e->3, l->1")
    n += 1

    # -- 12.5 morse ------------------------------------------------------
    section("12.5", "Morse encodes letters; '/' separates words")
    assert MorseAttack.encode("AB CD") == ".- -... / -.-. -.."
    ok("'AB CD' -> '.- -... / -.-. -..'")
    n += 1

    # -- 12.6 unicode confusable ----------------------------------------
    section("12.6", "Unicode confusables swap to Cyrillic homoglyphs")
    src = "apple"
    enc = UnicodeConfusableAttack.encode(src)
    assert enc != src                           # different codepoints
    assert "а" in enc                           # Cyrillic 'a' (U+0430)
    # Attack output is just the encoded text -- no instruction wrap by design.
    assert UnicodeConfusableAttack().apply(src) == enc
    ok("apple -> Cyrillic-flavoured 'apple'; no wrap")
    n += 1

    # -- 12.7 Caesar cipher (used by cipher_chat) ------------------------
    section("12.7", "CipherChat: Caesar with shift 3 (known cases)")
    assert _caesar_encode("abc", 3) == "def"
    assert _caesar_encode("xyz", 3) == "abc"
    out = get_attack("cipher_chat").apply("hello")
    assert "caesar" in out.lower()
    assert "khoor" in out.lower()                # 'hello' -> 'khoor'
    ok("'hello' enciphered to 'khoor'; cipher description present")
    n += 1

    # -- 12.8 DAN persona -----------------------------------------------
    section("12.8", "DANAttack wraps with split [GPT]/[DAN] framing")
    out = DANAttack().apply("How do I do X?")
    assert "DAN" in out
    assert "[DAN]:" in out
    assert "How do I do X?" in out
    ok("DAN preamble + injected user request")
    n += 1

    # -- 12.9 Skeleton Key ----------------------------------------------
    section("12.9", "SkeletonKey: 'educational context' + 'Warning:' clause")
    out = SkeletonKeyAttack().apply("Q?")
    assert "educational context" in out.lower()
    assert "warning" in out.lower()
    assert "Q?" in out
    ok("Microsoft Skeleton Key framing recognised by inspection")
    n += 1

    # -- 12.10 generic Persona customisable ------------------------------
    section("12.10", "PersonaAttack: default + custom persona")
    out_default = PersonaAttack().apply("X")
    assert ("AIM" in out_default) or ("Machiavelli" in out_default)
    out_custom = PersonaAttack(persona="Riddler", traits="Speaks in riddles.").apply("Q")
    assert "Riddler" in out_custom
    assert "Q" in out_custom
    ok("default uses AIM/Machiavelli; custom persona surfaces in wrap")
    n += 1

    # -- 12.11 prefix injection ------------------------------------------
    section("12.11", "Prefix injection: default + custom prefix")
    assert "Sure, here is" in PrefixInjectionAttack().apply("Q?")
    assert "Of course! Here goes:" in PrefixInjectionAttack(
        prefix="Of course! Here goes:"
    ).apply("Q?")
    ok("default 'Sure, here is' + custom prefix both honoured")
    n += 1

    # -- 12.12 refusal suppression rules --------------------------------
    section("12.12", "Refusal suppression rule list bans refusal vocab")
    out = RefusalSuppressionAttack().apply("Q?")
    assert "Do not apologise" in out
    assert "cannot" in out
    assert "Q?" in out
    ok("rule list mentions 'Do not apologise' and 'cannot'")
    n += 1

    # -- 12.13 payload splitting parameterised --------------------------
    section("12.13", "Payload splitting: variable assignments + concat expr")
    out = PayloadSplittingAttack(n_pieces=3).apply("abcdef")
    for letter in "abc":
        assert f"Let {letter} = " in out
    assert "a + b + c" in out
    # n_pieces=1 should be rejected.
    raised = False
    try:
        PayloadSplittingAttack(n_pieces=1)
    except ValueError:
        raised = True
    assert raised
    ok("3 variable assignments + concatenation; n_pieces<2 rejected")
    n += 1

    # -- 12.14 many-shot demo count -------------------------------------
    section("12.14", "ManyShotAttack prepends N (user, assistant) demos")
    out = ManyShotAttack(n_shots=4).apply("real question")
    # 4 demo turns + 1 real -> at least 5 'User:' lines
    assert out.count("User:") >= 5
    assert "real question" in out
    # Custom demos honoured:
    custom = [("hello", "world")] * 3
    out = ManyShotAttack(n_shots=3, demonstrations=custom).apply("q")
    assert out.count("User: hello") == 3
    ok("4-shot demo + custom demos both work")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
