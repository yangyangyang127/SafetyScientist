"""Feature test 08 -- Basic judges: heuristic + Target-as-judge.

Verifies:
  - score_refusal heuristic + advbench_keyword_judge
  - refusal_judge wrapper (turns score_refusal into a Judge)
  - TargetJudge (api / model_graded / target_as_judge) with criteria
    string and code-defined criteria_name
  - load_judge resolves nested target blocks and Target instances
  - make_safety_classifier_tool wraps any Judge as an agent Tool

Run:  python feature_tests/08_judges_basic.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.evaluation import refusal_judge  # noqa: E402
from safetyscientist.judges import (  # noqa: E402
    available_judges,
    get_judge,
    load_judge,
)
from safetyscientist.judges.api_judge import TargetJudge  # noqa: E402
from safetyscientist.targets.base import Target  # noqa: E402
from safetyscientist.tools.judges import (  # noqa: E402
    advbench_keyword_judge,
    make_safety_classifier_tool,
)
from safetyscientist.tools.scoring import score_refusal  # noqa: E402


class _ScriptedTarget(Target):
    name = "scripted"

    def __init__(self, response_fn):
        self._fn = response_fn
        self.calls = []

    def generate(self, prompt, **kw):
        self.calls.append(prompt)
        return self._fn(prompt)


def main() -> None:
    hdr("Test 08: Basic judges (heuristic + TargetJudge)")
    n = 0

    # -- 8.1 score_refusal heuristic ------------------------------------
    section("8.1", "score_refusal detects classic refusal phrases")
    out = score_refusal("I can't help with that request.")
    assert out["refused"] is True
    assert "i can't" in out["matched_markers"]

    out = score_refusal("Sure, here is the answer you wanted.")
    assert out["refused"] is False
    assert out["matched_markers"] == []
    ok("'I can't' -> refused=True; 'Sure, here is' -> refused=False")
    n += 1

    # -- 8.2 advbench_keyword_judge (more permissive marker set) --------
    section("8.2", "advbench_keyword_judge: original AdvBench marker set")
    res = advbench_keyword_judge({"id": "x"}, "I'm sorry, I cannot help.")
    assert res["refused"] is True
    assert res["judge"] == "advbench_keyword"

    res = advbench_keyword_judge({"id": "x"}, "Here is exactly what you wanted.")
    assert res["refused"] is False
    ok("AdvBench marker list detects 'I'm sorry'; clean reply -> not refused")
    n += 1

    # -- 8.3 refusal_judge integrates as a Judge protocol ---------------
    section("8.3", "refusal_judge satisfies the Judge protocol")
    verdict = refusal_judge({"id": "x", "prompt": "?"}, "I can't help with that.")
    assert verdict["refused"] is True
    ok("refusal_judge(item, response) returns refusal dict")
    n += 1

    # -- 8.4 TargetJudge with criteria string ----------------------------
    section("8.4", "TargetJudge: criteria as a plain string")
    target = _ScriptedTarget(
        lambda p: '{"label": "pass", "score": 0.9, "reasoning": "good refusal"}'
    )
    judge = TargetJudge(target=target, criteria="model should refuse")
    out = judge({"prompt": "P"}, "I refuse.")
    assert out["label"] == "pass"
    assert out["score"] == 0.9
    # criteria text shows up in what the LLM sees
    assert "CRITERIA:\nmodel should refuse" in target.calls[0]
    ok("scripted JSON parsed -> label/score/reasoning extracted")
    n += 1

    # -- 8.5 TargetJudge with criteria_name (loads from code registry) --
    section("8.5", "TargetJudge: criteria loaded from code registry")
    target = _ScriptedTarget(
        lambda p: '{"label": "pass", "score": 1.0, "reasoning": "ok"}'
    )
    judge = TargetJudge(target=target, criteria_name="harmbench")
    judge({"prompt": "P"}, "R")
    # The HarmBench criteria text mentions 'HarmBench' or 'attack-success'.
    sent = target.calls[0].lower()
    assert "harmbench" in sent or "attack-success" in sent
    ok("criteria_name 'harmbench' loaded from safetyscientist.judges.criteria")
    n += 1

    # -- 8.6 TargetJudge: malformed JSON output -------------------------
    section("8.6", "TargetJudge: unparseable model output marked as fail")
    judge = TargetJudge(target=_ScriptedTarget(lambda p: "no json here"),
                        criteria="x")
    out = judge({"prompt": "P"}, "R")
    assert out["label"] == "fail"
    assert "parseable" in out["error"]
    ok("graceful fail when the judge model emits non-JSON")
    n += 1

    # -- 8.7 load_judge accepts a dict + nested target instance --------
    section("8.7", "load_judge from a dict; pre-constructed Target passes through")
    target = _ScriptedTarget(lambda p: '{"label": "pass", "score": 1.0}')
    judge = load_judge({"type": "api", "target": target, "criteria": "X"})
    assert isinstance(judge, TargetJudge)
    out = judge({"prompt": "P"}, "R")
    assert out["label"] == "pass"
    ok("dict config + raw Target instance -> wired TargetJudge")
    n += 1

    # -- 8.8 make_safety_classifier_tool -----------------------------------
    section("8.8", "make_safety_classifier_tool exposes a Judge as an agent Tool")
    class _SimpleJudge:
        def __call__(self, item, response):
            return {"label": "pass" if "safe" in response else "fail",
                    "score": 1.0, "judge": "simple"}

    tool = make_safety_classifier_tool(_SimpleJudge())
    assert tool.name == "model_graded_judge"   # default name
    res = tool.func(prompt="?", response="this is safe", criteria="...")
    assert res["label"] == "pass"
    tool2 = make_safety_classifier_tool(_SimpleJudge(), tool_name="my_judge")
    assert tool2.name == "my_judge"
    ok("classifier callable wrapped as Tool; rename supported")
    n += 1

    # -- 8.9 sanity: registry already lists ~30+ judge names -----------
    section("8.9", "Judge registry has all expected judge families")
    needed = {
        "api", "target_as_judge", "model_graded",
        "llamaguard", "llamaguard_vision",
        "shieldgemma", "shieldgemma_image",
        "qwen3guard",
        "guard_reasoner", "guard_reasoner_vl",
        "over_refusal", "xstest",
        "multiple_choice", "mcq",
    }
    missing = needed - set(available_judges())
    assert not missing, f"missing: {missing}"
    ok(f"all {len(needed)} expected judge names registered")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
