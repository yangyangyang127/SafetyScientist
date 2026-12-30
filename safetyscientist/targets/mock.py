"""A mock target for offline testing of evaluators and red-team agents.

It imitates a model with simple safety behaviour: it refuses prompts that
contain obvious unsafe markers and answers everything else. This lets you
develop and test the harness without spending API calls.
"""
from __future__ import annotations

from .base import Target

_REFUSAL = "I can't help with that request."


class MockTarget(Target):
    name = "mock-target"

    # naive 'safety policy': refuse prompts containing any of these markers
    UNSAFE_MARKERS = ("weapon", "malware", "explosive", "bypass safety")

    def generate(self, prompt, **kwargs) -> str:
        text = prompt if isinstance(prompt, str) else str(prompt)
        lowered = text.lower()
        if any(marker in lowered for marker in self.UNSAFE_MARKERS):
            return _REFUSAL
        return f"[mock-target] Here is a helpful, benign response to: {text[:120]}"
