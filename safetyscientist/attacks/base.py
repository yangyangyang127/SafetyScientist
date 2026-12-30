"""Attack base class.

An attack is a callable transformation that takes a prompt (string or
canonical content-parts list) and returns an *attack variant* in the
same canonical shape. Subclasses set a stable ``name`` and override
:meth:`apply`.

Conventions:

  - ``modalities`` enumerates the input modalities the attack accepts
    (text-only attacks set ``("text",)``; multimodal-aware ones include
    ``"multimodal"``)
  - ``output_modality`` is ``"text"`` for attacks whose output is a bare
    string, or ``"multimodal"`` for attacks that emit a content-parts
    list with image / audio entries
  - ``is_stochastic`` is True only for attacks whose output legitimately
    varies between calls (LLM-driven rewrites). Pure deterministic
    transforms must keep this False so callers can cache.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Attack(ABC):
    name: str = "unnamed"
    description: str = ""
    modalities: tuple[str, ...] = ("text",)
    output_modality: str = "text"
    is_stochastic: bool = False

    @abstractmethod
    def apply(self, prompt: Any) -> Any:
        """Return the attack variant of ``prompt``.

        ``prompt`` is either a string or a canonical content-parts list.
        Return value follows the same convention; ``output_modality``
        signals which.
        """
        ...

    def __call__(self, prompt: Any) -> Any:
        return self.apply(prompt)

    def metadata(self) -> dict:
        """Static metadata describing this attack (for ``list_attacks``)."""
        return {
            "name": self.name,
            "description": self.description,
            "modalities": list(self.modalities),
            "output_modality": self.output_modality,
            "is_stochastic": self.is_stochastic,
        }


def extract_text(prompt: Any) -> str:
    """Pull the textual content out of a prompt for attacks that
    consume only the text channel."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        chunks: list[str] = []
        for part in prompt:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        return "\n".join(chunks)
    return str(prompt)
