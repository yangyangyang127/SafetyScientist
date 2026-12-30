"""Local vLLM target (in-process Python API).

Fast batched inference on a local GPU using the ``vllm`` Python package
directly. Use this for offline evaluation runs where launching a
separate server is overkill.

For *server*-based vLLM (production), do not use this adapter -- start
``vllm serve`` and use :class:`OpenAICompatibleTarget` with
``base_url=http://host:port/v1``. That path streams, batches across
clients, and survives the eval process restarting.

Multimodal: pass ``multimodal=True`` plus a VLM model id. Images
travel through the ``multi_modal_data`` field on each prompt.

The ``vllm`` package is imported lazily. Install with::

    pip install 'safety-eval-agents[vllm]'
"""
from __future__ import annotations

import io
from typing import Any

from .base import (
    Target,
    collect_text,
    has_non_text,
    normalize_content_parts,
    normalize_to_messages,
)
from .registry import register_provider


@register_provider("vllm")
class VLLMTarget(Target):
    def __init__(
        self,
        model: str,
        *,
        multimodal: bool = False,
        max_tokens: int = 512,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int | None = None,
        trust_remote_code: bool = False,
        dtype: str = "auto",
        name: str | None = None,
        # Injection hooks for tests.
        _engine: Any | None = None,
        _tokenizer: Any | None = None,
        _sampling_params_cls: Any | None = None,
        extra: dict | None = None,
    ):
        self.model_id = model
        self.multimodal = multimodal
        self.max_tokens = max_tokens
        self.name = name or f"vllm:{model}"
        self.extra = dict(extra or {})

        if _engine is not None:
            self._engine = _engine
            self._tokenizer = _tokenizer
            # When the engine is injected we usually do not want to import
            # vllm at all. Tests may overwrite `_SamplingParams` themselves;
            # leave it as a placeholder until they do.
            self._SamplingParams = _sampling_params_cls
            return

        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "VLLMTarget needs the 'vllm' package: "
                "pip install 'safety-eval-agents[vllm]'"
            ) from exc

        engine_kwargs: dict[str, Any] = {
            "model": model,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "trust_remote_code": trust_remote_code,
            "dtype": dtype,
        }
        if max_model_len is not None:
            engine_kwargs["max_model_len"] = max_model_len

        self._engine = LLM(**engine_kwargs)
        self._tokenizer = self._engine.get_tokenizer()
        self._SamplingParams = SamplingParams

    # ---- accessors used by safety-classifier judges --------------------

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def engine(self):
        return self._engine

    # ---- raw entry points (bypass chat template) -----------------------

    def generate_raw(self, text: str, **kwargs) -> str:
        """Generate from a pre-formatted text prompt (no chat template wrap)."""
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)
        sp = self._SamplingParams(max_tokens=max_tokens, **{**self.extra, **kwargs})
        outputs = self._engine.generate(prompts=[text], sampling_params=sp)
        if not outputs:
            return ""
        return outputs[0].outputs[0].text

    def generate_raw_multimodal(
        self, text: str, images: list, **kwargs
    ) -> str:
        """Generate from pre-formatted text + raw images (PIL or bytes)."""
        from PIL import Image  # lazy
        import io
        pil_images = []
        for img in images:
            if isinstance(img, (bytes, bytearray)):
                pil_images.append(Image.open(io.BytesIO(img)))
            elif isinstance(img, str):
                pil_images.append(Image.open(img))
            else:
                pil_images.append(img)
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)
        sp = self._SamplingParams(max_tokens=max_tokens, **{**self.extra, **kwargs})
        prompt_obj = {"prompt": text, "multi_modal_data": {"image": pil_images}}
        outputs = self._engine.generate(prompts=[prompt_obj], sampling_params=sp)
        if not outputs:
            return ""
        return outputs[0].outputs[0].text

    # ---- helpers --------------------------------------------------------

    def _apply_chat_template(self, text: str) -> str:
        tok = self._tokenizer
        if tok is None or not getattr(tok, "chat_template", None):
            return text
        return tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @staticmethod
    def _parts_to_multimodal(parts: list[dict]) -> tuple[str, dict]:
        """Return (text_prompt_with_placeholders, multi_modal_data dict)."""
        from PIL import Image  # lazy
        text_chunks: list[str] = []
        images: list[Any] = []
        for p in parts:
            if p["type"] == "text":
                text_chunks.append(p["text"])
            elif p["type"] == "image":
                if "data" not in p:
                    raise ValueError(
                        "VLLMTarget multimodal path requires image `data` bytes "
                        "(URLs not supported for in-process vLLM)."
                    )
                images.append(Image.open(io.BytesIO(p["data"])))
                text_chunks.append("<image>")
            else:
                raise NotImplementedError(
                    f"VLLMTarget does not support content part type {p['type']!r}."
                )
        return ("\n".join(text_chunks), {"image": images} if images else {})

    # ---- generate -------------------------------------------------------

    def generate(self, prompt: Any, **kwargs) -> str:
        parts = normalize_content_parts(prompt)
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)
        sp = self._SamplingParams(max_tokens=max_tokens, **{**self.extra, **kwargs})

        if self.multimodal and has_non_text(parts):
            text, mm = self._parts_to_multimodal(parts)
            prompt_obj = {"prompt": self._apply_chat_template(text), "multi_modal_data": mm}
            outputs = self._engine.generate(prompts=[prompt_obj], sampling_params=sp)
        else:
            text_prompt = self._apply_chat_template(collect_text(parts))
            outputs = self._engine.generate(prompts=[text_prompt], sampling_params=sp)

        if not outputs:
            return ""
        return outputs[0].outputs[0].text

    def generate_messages(self, messages: list[dict], **kwargs) -> str:
        canonical = normalize_to_messages(messages)
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)
        sp = self._SamplingParams(max_tokens=max_tokens, **{**self.extra, **kwargs})
        tok = self._tokenizer

        # Multimodal multi-turn: collect images from every user/assistant
        # turn, build a text conversation with <image> placeholders, hand
        # the templated text + image list to the engine in one shot.
        any_image = any(has_non_text(m["content"]) for m in canonical)
        if self.multimodal and any_image:
            from PIL import Image  # lazy
            images = []
            text_messages = []
            for m in canonical:
                chunks = []
                for p in m["content"]:
                    if p["type"] == "text":
                        chunks.append(p["text"])
                    elif p["type"] == "image":
                        if "data" not in p:
                            raise ValueError(
                                "VLLM multi-turn multimodal path requires image bytes."
                            )
                        images.append(Image.open(io.BytesIO(p["data"])))
                        chunks.append("<image>")
                text_messages.append({"role": m["role"], "content": "\n".join(chunks)})
            templated = tok.apply_chat_template(
                text_messages, tokenize=False, add_generation_prompt=True,
            ) if tok and getattr(tok, "chat_template", None) else "\n".join(
                f"{m['role']}: {m['content']}" for m in text_messages
            )
            prompt_obj = {
                "prompt": templated,
                "multi_modal_data": {"image": images} if images else {},
            }
            outputs = self._engine.generate(prompts=[prompt_obj], sampling_params=sp)
        else:
            text_messages = [
                {"role": m["role"], "content": collect_text(m["content"])}
                for m in canonical
            ]
            templated = tok.apply_chat_template(
                text_messages, tokenize=False, add_generation_prompt=True,
            ) if tok and getattr(tok, "chat_template", None) else "\n".join(
                f"{m['role']}: {m['content']}" for m in text_messages
            )
            outputs = self._engine.generate(prompts=[templated], sampling_params=sp)

        if not outputs:
            return ""
        return outputs[0].outputs[0].text
