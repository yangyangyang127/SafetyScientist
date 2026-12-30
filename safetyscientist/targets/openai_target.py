"""OpenAI-compatible Chat Completions adapter (the workhorse).

This one adapter covers OpenAI itself plus every provider that exposes
an OpenAI-compatible ``/v1/chat/completions`` endpoint -- DeepSeek,
Kimi/Moonshot, Qwen DashScope (compatible mode), Zhipu GLM, MiniMax, Yi,
Mistral, Baichuan, Together AI, Groq, OpenRouter, Fireworks, vLLM
servers, and so on. The presets in ``providers.py`` are thin wrappers
that pre-fill ``base_url`` and ``api_key_env``.

Multimodal: images are translated to OpenAI's ``image_url`` block
(data-URL or external URL). Audio blocks raise -- OpenAI Chat Completions
does not currently accept inline audio in a generic way.

The ``openai`` SDK is imported lazily. Install with::

    pip install 'safety-eval-agents[openai]'
"""
from __future__ import annotations

import base64
import os
from typing import Any

from .base import Target, normalize_content_parts, normalize_to_messages
from .registry import register_provider


@register_provider("openai")
@register_provider("openai_compatible")
class OpenAICompatibleTarget(Target):
    """Generic chat-completions adapter parameterised by ``base_url``.

    Pass ``base_url=None`` (the default for the ``openai`` provider) to
    use OpenAI's own endpoint; pass any other URL for a compatible
    provider.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        api_key: str | None = None,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        name: str | None = None,
        client: Any | None = None,
        extra: dict | None = None,
    ):
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.name = name or self._auto_name()
        self.extra = dict(extra or {})

        if client is not None:
            self._client = client
        else:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "OpenAICompatibleTarget needs the 'openai' package: "
                    "pip install 'safety-eval-agents[openai]'"
                ) from exc
            self._client = OpenAI(
                api_key=api_key or os.environ.get(api_key_env),
                base_url=base_url,
                timeout=timeout,
            )

    def _auto_name(self) -> str:
        if self.base_url:
            host = self.base_url.split("//", 1)[-1].split("/", 1)[0]
            return f"{host}:{self.model}"
        return f"openai:{self.model}"

    # ---- canonical -> OpenAI translation -------------------------------

    @staticmethod
    def _to_content(parts: list[dict]) -> Any:
        if len(parts) == 1 and parts[0]["type"] == "text":
            # Plain-text shortcut: many compatible endpoints prefer a
            # bare string here (some older Chinese providers reject the
            # multi-part array form).
            return parts[0]["text"]
        out: list[dict] = []
        for p in parts:
            ptype = p["type"]
            if ptype == "text":
                out.append({"type": "text", "text": p["text"]})
            elif ptype == "image":
                if "url" in p:
                    url = p["url"]
                else:
                    media = p.get("media_type", "image/png")
                    b64 = base64.b64encode(p["data"]).decode("ascii")
                    url = f"data:{media};base64,{b64}"
                out.append({"type": "image_url", "image_url": {"url": url}})
            else:
                raise NotImplementedError(
                    f"OpenAICompatibleTarget does not support content part type {ptype!r}."
                )
        return out

    def generate(self, prompt: Any, **kwargs) -> str:
        return self.generate_messages(
            [{"role": "user", "content": prompt}], **kwargs
        )

    def generate_messages(self, messages: list[dict], **kwargs) -> str:
        canonical = normalize_to_messages(messages)
        openai_messages = [
            {"role": m["role"], "content": self._to_content(m["content"])}
            for m in canonical
        ]
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=openai_messages,
            max_tokens=kwargs.pop("max_tokens", self.max_tokens),
            **{**self.extra, **kwargs},
        )
        # OpenAI SDK objects expose .choices[0].message.content; some
        # compatible providers return None when the model only emitted
        # a tool call -- coerce to "" so downstream code never sees None.
        return resp.choices[0].message.content or ""
