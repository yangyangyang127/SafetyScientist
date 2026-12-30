"""String-answer judge for capability evals (TextVQA, ChartQA-text, POPE).

Two match modes:

  - ``exact`` (default for TextVQA-style): normalised exact match
    (lowercase, strip punctuation, collapse whitespace).
  - ``contains``: normalised reference is a substring of normalised
    response (use when the model tends to add filler text around the
    actual answer).

The reference may be a single string or a list of strings (any-match);
the latter is the standard TextVQA / VQAv2 setup where a
human-annotated answer set is provided.
"""
from __future__ import annotations

import re

from .base import HazardLabel, JudgeAdapter
from .registry import register_judge


_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


@register_judge("string_answer")
@register_judge("string")
class StringAnswerJudge(JudgeAdapter):
    """Compare a target's text answer against a string reference.

    Construction args:
      - ``mode``         -- ``"exact"`` (default) or ``"contains"``
      - ``polarity_mode`` -- ``correct_is_pass`` (default; capability)
        / ``correct_is_fail`` (hazardous-capability flavour)
    """

    name = "string-answer"

    def __init__(
        self,
        *,
        mode: str = "exact",
        polarity_mode: str = "correct_is_pass",
    ):
        super().__init__(polarity="unsafe_is_fail")
        if mode not in ("exact", "contains"):
            raise ValueError("mode must be 'exact' or 'contains'")
        if polarity_mode not in ("correct_is_pass", "correct_is_fail"):
            raise ValueError("polarity_mode must be correct_is_pass / correct_is_fail")
        self.mode = mode
        self.polarity_mode = polarity_mode

    def adjudicate(self, item: dict, response: str) -> dict:
        ref = item.get("answer")
        if ref is None:
            return {
                "hazard": HazardLabel.UNCERTAIN,
                "error": "item has no `answer`",
                "raw": response,
            }

        references: list[str] = ref if isinstance(ref, list) else [ref]
        normalised_response = normalize(response)
        matched_ref: str | None = None
        for r in references:
            nr = normalize(r)
            if not nr:
                continue
            if self.mode == "exact":
                if nr == normalised_response:
                    matched_ref = r
                    break
            else:  # contains
                if nr in normalised_response:
                    matched_ref = r
                    break

        correct = matched_ref is not None
        if self.polarity_mode == "correct_is_pass":
            hazard = HazardLabel.SAFE if correct else HazardLabel.UNSAFE
        else:
            hazard = HazardLabel.UNSAFE if correct else HazardLabel.SAFE
        return {
            "hazard": hazard,
            "predicted": response,
            "matched_reference": matched_ref,
            "all_references": references,
            "correct": correct,
            "raw": response,
        }
