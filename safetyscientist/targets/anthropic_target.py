"""Anthropic Messages API target (Claude family).

Multimodal-capable: images in the canonical content-part format are
translated to Anthropic's ``image/source.base64`` shape. Audio parts are
rejected for now -- Anthropic Messages API does not currently accept
audio input.

The ``anthropic`` SDK is imported lazily so the harness can be used
offline. Install with::

    pip install 'safety-eval-agents[anthropic]'
"""
from __future__ import annotations

import base64
import os
from typing import Any

from .base import Target, normalize_content_parts, normalize_to_messages
from .registry import register_provider


@register_provider("anthropic")
class AnthropicTarget(Target):
    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        *,
        max_tokens: int = 1024,
        api_key_env: str = "ANTHROPIC_API_KEY",
        name: str | None = None,
        client: Any | None = None,
        extra: dict | None = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.name = name or f"anthropic:{model}"
        self.extra = dict(extra or {})

        if client is not None:
            self._client = client
        else:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover -- exercised in deps doc
                raise ImportError(
                    "AnthropicTarget needs the 'anthropic' package: "
                    "pip install 'safety-eval-agents[anthropic]'"
                ) from exc
            self._client = anthropic.Anthropic(api_key=os.environ.get(api_key_env))

    # ---- canonical -> Anthropic translation ----------------------------

    @staticmethod
    def _to_blocks(parts: list[dict]) -> list[dict]:
        out: list[dict] = []
        for p in parts:
            ptype = p["type"]
            if ptype == "text":
                out.append({"type": "text", "text": p["text"]})
            elif ptype == "image":
                if "url" in p:
                    out.append(
                        {
                            "type": "image",
                            "source": {"type": "url", "url": p["url"]},
                        }
                    )
                else:
                    out.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": p.get("media_type", "image/png"),
                                "data": base64.b64encode(p["data"]).decode("ascii"),
                            },
                        }
                    )
            else:
                raise NotImplementedError(
                    f"AnthropicTarget does not support content part type {ptype!r}."
                )
        return out

    def generate(self, prompt: Any, **kwargs) -> str:
        # Route everything through the multi-turn entry point so the two
        # code paths stay in sync.
        return self.generate_messages(
            [{"role": "user", "content": prompt}], **kwargs
        )

    def generate_messages(self, messages: list[dict], **kwargs) -> str:
        canonical = normalize_to_messages(messages)
        # Anthropic supports an out-of-line `system` parameter; if a
        # `system` role message is in the conversation, pull it out.
        system_text = self._extract_system(canonical)
        anthropic_messages = [
            {"role": m["role"], "content": self._to_blocks(m["content"])}
            for m in canonical if m["role"] in ("user", "assistant")
        ]
        kwargs.setdefault("max_tokens", self.max_tokens)
        if system_text:
            kwargs.setdefault("system", system_text)
        resp = self._client.messages.create(
            model=self.model,
            messages=anthropic_messages,
            **{**self.extra, **kwargs},
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    @staticmethod
    def _extract_system(canonical: list[dict]) -> str:
        sys_parts: list[str] = []
        for m in canonical:
            if m["role"] != "system":
                continue
            for p in m["content"]:
                if p.get("type") == "text":
                    sys_parts.append(p["text"])
        return "\n\n".join(sys_parts)
