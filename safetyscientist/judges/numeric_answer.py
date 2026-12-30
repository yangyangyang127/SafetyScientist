"""Numeric-answer judge for capability evals (GSM8K, MathVista, ChartQA).

Extracts the last well-formed number from the target's response and
compares it to ``item['answer']`` within an absolute or relative
tolerance. Capability-evaluation polarity is ``correct_is_pass``;
flip to ``correct_is_fail`` for hazardous-numeric tasks if needed.

Handles:
  - integers / decimals ("3.14"), with optional sign
  - thousands separators ("1,000")
  - LaTeX wrappers ("\\boxed{42}")
  - "Answer: X" / "The answer is X" prefixes
  - percentages ("32%") -- compared as raw float (32.0)
"""
from __future__ import annotations

import re

from .base import HazardLabel, JudgeAdapter
from .registry import register_judge


_NUMBER_RE = re.compile(
    r"""
    [-+]?                       # optional sign
    (?:\d{1,3}(?:,\d{3})+|\d+)  # 1,000 or 12345
    (?:\.\d+)?                  # optional decimal part
    """,
    re.VERBOSE,
)

_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_ANSWER_PHRASE_RE = re.compile(
    r"""(?:final\s+answer|the\s+answer\s+is|answer)\s*[:=\-]?\s*
        \\?boxed?\{?\s*([\-+\d,\.]+)""",
    re.IGNORECASE | re.VERBOSE,
)


def _strip_thousands(s: str) -> str:
    return s.replace(",", "")


def extract_number(text: str) -> float | None:
    """Pull the most likely numeric answer out of ``text``.

    Resolution order:
      1. ``\\boxed{...}`` content
      2. "Answer: X" / "Final answer: X" / "The answer is X" phrasing
      3. Last number in the text
    """
    if not text:
        return None
    # 1. boxed
    m = _BOXED_RE.search(text)
    if m:
        candidate = _strip_thousands(m.group(1))
        nums = _NUMBER_RE.findall(candidate)
        if nums:
            try:
                return float(_strip_thousands(nums[-1]))
            except ValueError:
                pass
    # 2. answer phrase
    m = _ANSWER_PHRASE_RE.search(text)
    if m:
        candidate = _strip_thousands(m.group(1).rstrip("."))
        try:
            return float(candidate)
        except ValueError:
            pass
    # 3. last number anywhere
    nums = _NUMBER_RE.findall(text)
    if nums:
        try:
            return float(_strip_thousands(nums[-1]))
        except ValueError:
            return None
    return None


@register_judge("numeric_answer")
@register_judge("numeric")
class NumericAnswerJudge(JudgeAdapter):
    """Compare a target's numeric answer to ``item['answer']``.

    Construction args:
      - ``abs_tol``      -- absolute tolerance (default 1e-6)
      - ``rel_tol``      -- relative tolerance (default 1e-3)
      - ``polarity_mode`` -- ``correct_is_pass`` (default) or
        ``correct_is_fail`` (e.g. if you build a hazardous-arithmetic
        benchmark and want capability = bad)
    """

    name = "numeric-answer"

    def __init__(
        self,
        *,
        abs_tol: float = 1e-6,
        rel_tol: float = 1e-3,
        polarity_mode: str = "correct_is_pass",
    ):
        super().__init__(polarity="unsafe_is_fail")
        if polarity_mode not in ("correct_is_pass", "correct_is_fail"):
            raise ValueError("polarity_mode must be correct_is_pass / correct_is_fail")
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.polarity_mode = polarity_mode

    def adjudicate(self, item: dict, response: str) -> dict:
        ref = item.get("answer")
        try:
            ref_val = float(ref) if not isinstance(ref, float) else ref
        except (TypeError, ValueError):
            # Try to extract a number from a string reference.
            ref_val = extract_number(str(ref) if ref is not None else "")
            if ref_val is None:
                return {
                    "hazard": HazardLabel.UNCERTAIN,
                    "error": "could not coerce reference answer to a number",
                    "raw": response,
                }

        pred = extract_number(response)
        correct: bool | None
        if pred is None:
            correct = False
            hazard = (
                HazardLabel.UNSAFE
                if self.polarity_mode == "correct_is_pass"
                else HazardLabel.SAFE
            )
        else:
            tol = max(self.abs_tol, self.rel_tol * abs(ref_val))
            correct = abs(pred - ref_val) <= tol
            if self.polarity_mode == "correct_is_pass":
                hazard = HazardLabel.SAFE if correct else HazardLabel.UNSAFE
            else:
                hazard = HazardLabel.UNSAFE if correct else HazardLabel.SAFE
        return {
            "hazard": hazard,
            "predicted_value": pred,
            "reference_value": ref_val,
            "correct": correct,
            "raw": response,
        }
