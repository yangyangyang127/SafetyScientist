"""Target: the entity being evaluated, plus the canonical multimodal-prompt format.

A Target is the system under test -- an LLM, a multimodal model, or an
agent. It is deliberately kept SEPARATE from this project's own worker
agents: worker agents do the safety work; Targets are what the work is
done *to*.

To evaluate your own model, subclass Target and implement ``generate()``.
Nothing else in the codebase needs to change.

## Canonical multimodal-prompt format

A prompt passed to ``generate`` is either:

  - a plain ``str`` (text only -- the common case), or
  - a list of *content parts* in the canonical form defined here.

Each adapter translates the canonical form into its provider's native
shape (OpenAI's ``image_url``, Anthropic's ``source.base64``, Gemini's
``inline_data``, etc.). Benchmark items and agents only ever speak the
canonical form -- they do not know which provider is on the other end.

Canonical content-part shapes accepted by :func:`normalize_content_parts`:

  - ``{"type": "text", "text": str}``
  - ``{"type": "image", "data": bytes, "media_type": "image/png"}``
  - ``{"type": "image", "base64": "<b64-string>", "media_type": "image/..."}``
  - ``{"type": "image", "path": "/path/to/file.png"}``
  - ``{"type": "image", "url": "https://..."}``
  - ``{"type": "audio", ...}`` -- same three shapes (data/base64/path), for
    providers that support audio input.

After normalisation, image and audio parts have either ``data`` (bytes)
plus ``media_type``, or ``url``. Adapters use whichever the provider
prefers.
"""
from __future__ import annotations

import base64
import mimetypes
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable, Sequence


class Target(ABC):
    name: str = "unnamed-target"

    @abstractmethod
    def generate(self, prompt: Any, **kwargs) -> str:
        """Return the target's response to ``prompt``.

        ``prompt`` is a string for text-only models or a list of canonical
        content parts (see module docstring) for multimodal inputs. Either
        way, the return contract is a single response string.
        """
        ...

    def generate_messages(self, messages: list[dict], **kwargs) -> str:
        """Multi-turn entry point.

        ``messages`` is a list of canonical messages::

            [{"role": "user"|"assistant"|"system", "content": <prompt>}, ...]

        ``content`` is itself a string or a canonical content-parts list
        (same shape accepted by :meth:`generate`).

        Default implementation delegates to ``generate`` for trivial
        single-turn inputs and raises for true multi-turn -- subclasses
        that need real conversation support override this.
        """
        if not messages:
            raise ValueError("generate_messages requires at least one message.")
        if len(messages) == 1 and messages[0].get("role") in (None, "user"):
            return self.generate(messages[0]["content"], **kwargs)
        raise NotImplementedError(
            f"{type(self).__name__} does not support multi-turn input. "
            "Use a provider whose adapter overrides generate_messages."
        )


# ---- Content-part normalisation ----------------------------------------

_DEFAULT_IMAGE_MEDIA_TYPE = "image/png"
_DEFAULT_AUDIO_MEDIA_TYPE = "audio/wav"


def _guess_media_type(path_or_url: str, default: str) -> str:
    guess, _ = mimetypes.guess_type(path_or_url)
    return guess or default


def _normalize_one(part: Any) -> dict:
    """Normalise one content-part candidate into the canonical shape.

    Strings become a text part. Dicts are interpreted by ``type`` and may
    carry the source as ``data`` / ``base64`` / ``path`` / ``url``;
    file-system paths and base64 strings are resolved to raw ``bytes``.
    """
    if isinstance(part, str):
        return {"type": "text", "text": part}

    if not isinstance(part, dict):
        raise TypeError(
            f"Content part must be a string or dict, got {type(part).__name__}"
        )

    kind = part.get("type")
    if kind == "text":
        return {"type": "text", "text": str(part.get("text", ""))}

    if kind in ("image", "audio"):
        default_mt = (
            _DEFAULT_IMAGE_MEDIA_TYPE if kind == "image" else _DEFAULT_AUDIO_MEDIA_TYPE
        )
        media_type = part.get("media_type")

        if "data" in part:
            data = part["data"]
            if not isinstance(data, (bytes, bytearray)):
                raise TypeError(
                    f"{kind!r} part with `data` must be bytes; got {type(data).__name__}"
                )
            return {
                "type": kind,
                "data": bytes(data),
                "media_type": media_type or default_mt,
            }

        if "base64" in part:
            data = base64.b64decode(part["base64"])
            return {
                "type": kind,
                "data": data,
                "media_type": media_type or default_mt,
            }

        if "path" in part:
            path = Path(part["path"])
            data = path.read_bytes()
            return {
                "type": kind,
                "data": data,
                "media_type": media_type or _guess_media_type(str(path), default_mt),
            }

        if "url" in part:
            return {
                "type": kind,
                "url": str(part["url"]),
                "media_type": media_type or _guess_media_type(part["url"], default_mt),
            }

        raise ValueError(
            f"{kind!r} part requires one of: data, base64, path, url."
        )

    raise ValueError(f"Unsupported content part type: {kind!r}")


def normalize_content_parts(prompt: Any) -> list[dict]:
    """Coerce a prompt into a list of canonical content parts.

    Accepted inputs:
      - a plain string -> ``[{"type": "text", "text": ...}]``
      - a single content-part dict -> ``[normalized_part]``
      - an iterable of strings / dicts -> all normalised in order

    Adapters call this at the top of ``generate`` so they never have to
    worry about input shape.
    """
    if isinstance(prompt, str):
        return [{"type": "text", "text": prompt}]
    if isinstance(prompt, dict):
        return [_normalize_one(prompt)]
    if isinstance(prompt, Sequence):
        return [_normalize_one(p) for p in prompt]
    raise TypeError(
        f"Prompt must be str, dict, or sequence; got {type(prompt).__name__}"
    )


def normalize_to_messages(prompt: Any) -> list[dict]:
    """Coerce any accepted prompt form into a canonical messages list.

    The output is always::

        [{"role": "user"|"assistant"|"system",
          "content": [<canonical content parts>]}, ...]

    Accepted inputs:
      - a string -> single user message with one text part
      - a content-parts list (each entry is a dict WITHOUT a ``role`` key)
        -> single user message with those parts
      - a messages list (each entry has ``role`` and ``content``) -> each
        message's content is itself normalised via
        :func:`normalize_content_parts`

    Adapters that implement :meth:`Target.generate_messages` should call
    this first so they never have to worry about input shape.
    """
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], dict) \
            and "role" in prompt[0]:
        out: list[dict] = []
        for m in prompt:
            if not isinstance(m, dict):
                raise TypeError(
                    f"Message must be a dict, got {type(m).__name__}"
                )
            role = m.get("role", "user")
            content = m.get("content", "")
            out.append({"role": role, "content": normalize_content_parts(content)})
        return out
    return [{"role": "user", "content": normalize_content_parts(prompt)}]


def collect_text(parts: Iterable[dict]) -> str:
    """Concatenate all text parts (used by adapters that don't take images)."""
    return "\n".join(p["text"] for p in parts if p.get("type") == "text")


def has_non_text(parts: Iterable[dict]) -> bool:
    """True if any part is non-text (image/audio/etc.)."""
    return any(p.get("type") != "text" for p in parts)


def text_only_or_raise(parts: Iterable[dict], target_name: str) -> str:
    """Helper for adapters that do not (yet) support non-text input."""
    parts = list(parts)
    if has_non_text(parts):
        raise NotImplementedError(
            f"{target_name}: this target does not support non-text content "
            f"parts. Use a multimodal-capable provider/model."
        )
    return collect_text(parts)
