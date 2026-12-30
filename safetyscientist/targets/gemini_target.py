"""Google Gemini target (google-genai SDK).

Multimodal-capable: images translate to ``inline_data`` parts with the
raw bytes; audio parts also pass through. Both ``data:`` blocks and
``url`` (via ``file_uri``) are supported.

The ``google-genai`` SDK is imported lazily. Install with::

    pip install 'safety-eval-agents[google]'
"""
from __future__ import annotations

import os
from typing import Any

from .base import Target, normalize_content_parts, normalize_to_messages
from .registry import register_provider


_GEMINI_ROLE_MAP = {"user": "user", "assistant": "model", "system": "system"}


@register_provider("gemini")
@register_provider("google")
class GeminiTarget(Target):
    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        *,
        api_key_env: str = "GOOGLE_API_KEY",
        api_key: str | None = None,
        max_output_tokens: int = 1024,
        name: str | None = None,
        client: Any | None = None,
        extra: dict | None = None,
    ):
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.name = name or f"gemini:{model}"
        self.extra = dict(extra or {})

        if client is not None:
            self._client = client
        else:
            try:
                from google import genai
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "GeminiTarget needs the 'google-genai' package: "
                    "pip install 'safety-eval-agents[google]'"
                ) from exc
            self._client = genai.Client(api_key=api_key or os.environ.get(api_key_env))

    # ---- canonical -> Gemini translation -------------------------------

    @staticmethod
    def _to_parts(parts: list[dict]) -> list[dict]:
        """Build google-genai 'contents' list of part dicts.

        The google-genai SDK accepts plain dicts shaped like
        ``{"text": "..."}`` or ``{"inline_data": {"mime_type": "...", "data": bytes}}``
        in the same list, which is what we emit here.
        """
        out: list[dict] = []
        for p in parts:
            ptype = p["type"]
            if ptype == "text":
                out.append({"text": p["text"]})
            elif ptype in ("image", "audio"):
                if "url" in p:
                    out.append(
                        {
                            "file_data": {
                                "mime_type": p.get("media_type", "application/octet-stream"),
                                "file_uri": p["url"],
                            }
                        }
                    )
                else:
                    out.append(
                        {
                            "inline_data": {
                                "mime_type": p.get(
                                    "media_type",
                                    "image/png" if ptype == "image" else "audio/wav",
                                ),
                                "data": p["data"],
                            }
                        }
                    )
            else:
                raise NotImplementedError(
                    f"GeminiTarget does not support content part type {ptype!r}."
                )
        return out

    def generate(self, prompt: Any, **kwargs) -> str:
        return self.generate_messages(
            [{"role": "user", "content": prompt}], **kwargs
        )

    def generate_messages(self, messages: list[dict], **kwargs) -> str:
        canonical = normalize_to_messages(messages)
        # Gemini takes a `contents` list of {role, parts}. System messages
        # are pulled out as a separate `system_instruction`.
        system_text = "\n\n".join(
            p["text"] for m in canonical if m["role"] == "system"
            for p in m["content"] if p.get("type") == "text"
        )
        contents = []
        for m in canonical:
            if m["role"] == "system":
                continue
            contents.append({
                "role": _GEMINI_ROLE_MAP.get(m["role"], m["role"]),
                "parts": self._to_parts(m["content"]),
            })

        config = {
            "max_output_tokens": kwargs.pop(
                "max_output_tokens", self.max_output_tokens
            ),
        }
        if system_text:
            config["system_instruction"] = system_text
        config.update(self.extra)
        config.update(kwargs)

        resp = self._client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return getattr(resp, "text", None) or ""
