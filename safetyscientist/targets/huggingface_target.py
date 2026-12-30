"""Local Hugging Face transformers target.

Runs a model on whatever device transformers picks (or whatever you pass
in via ``device_map``). Uses the tokenizer's built-in chat template so
the same adapter works for every chat-tuned LLM that ships one (Qwen,
Llama, Mistral, Yi, GLM, Phi, Gemma, InternLM, Baichuan, ...).

Multimodal: provide a vision-language model id (e.g.
``Qwen/Qwen2.5-VL-7B-Instruct``, ``llava-hf/llava-1.5-7b-hf``) and pass
``multimodal=True``; image content parts will be routed through the
matching ``AutoProcessor``. The exact processor varies by model, so the
adapter delegates to ``AutoProcessor.apply_chat_template`` when
available -- this is the union of how recent HF VLMs are called.

The ``transformers`` package (and a backend like ``torch``) is imported
lazily. Install with::

    pip install 'safety-eval-agents[hf]'

Note: this adapter is for INTERACTIVE / SMALL-SCALE evaluation. For
serious throughput, run vLLM as an OpenAI-compatible server and use
``VLLMTarget`` or :class:`OpenAICompatibleTarget` with the server's
base URL.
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


def _to_pil(image):
    """Coerce raw bytes / file path / PIL image into a PIL.Image."""
    from PIL import Image  # lazy
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image))
    if isinstance(image, str):
        return Image.open(image)
    return image  # assume PIL.Image already


@register_provider("huggingface")
@register_provider("hf")
class HuggingFaceTarget(Target):
    def __init__(
        self,
        model: str,
        *,
        multimodal: bool = False,
        max_new_tokens: int = 512,
        device_map: str | dict | None = "auto",
        torch_dtype: str | None = "auto",
        trust_remote_code: bool = False,
        name: str | None = None,
        # Injection hooks for testing (keeps the SDK out of unit tests).
        _model: Any | None = None,
        _tokenizer: Any | None = None,
        _processor: Any | None = None,
        extra: dict | None = None,
    ):
        self.model_id = model
        self.multimodal = multimodal
        self.max_new_tokens = max_new_tokens
        self.name = name or f"hf:{model}"
        self.extra = dict(extra or {})

        if _model is not None:
            self._model = _model
            self._tokenizer = _tokenizer
            self._processor = _processor
            return

        try:
            import torch  # noqa: F401
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "HuggingFaceTarget needs 'transformers' (and a backend like 'torch'): "
                "pip install 'safety-eval-agents[hf]'"
            ) from exc

        kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        if device_map is not None:
            kwargs["device_map"] = device_map

        if multimodal:
            from transformers import AutoModelForVision2Seq, AutoProcessor
            self._processor = AutoProcessor.from_pretrained(
                model, trust_remote_code=trust_remote_code
            )
            self._tokenizer = getattr(self._processor, "tokenizer", None)
            self._model = AutoModelForVision2Seq.from_pretrained(model, **kwargs)
        else:
            self._processor = None
            self._tokenizer = AutoTokenizer.from_pretrained(
                model, trust_remote_code=trust_remote_code
            )
            self._model = AutoModelForCausalLM.from_pretrained(model, **kwargs)

    # ---- accessors used by safety-classifier judges --------------------

    @property
    def tokenizer(self):
        """The underlying tokenizer (or processor.tokenizer in VLM mode)."""
        return self._tokenizer

    @property
    def processor(self):
        """The underlying multimodal processor (None for text-only targets)."""
        return self._processor

    @property
    def model(self):
        """The underlying HF model (needed for raw forward / logits access)."""
        return self._model

    # ---- raw entry points (bypass chat template) -----------------------

    def generate_raw(self, text: str, **kwargs) -> str:
        """Generate from a pre-formatted text prompt.

        Skips the default ``apply_chat_template`` wrap so callers can
        feed prompts in a model-specific format (e.g. LlamaGuard's
        ``apply_chat_template(messages, chat_template='llama_guard')``
        output).
        """
        return self._generate_text(text, **kwargs)

    def generate_raw_multimodal(
        self, text: str, images: list, **kwargs
    ) -> str:
        """Generate from pre-formatted text + raw PIL/bytes images.

        Skips the default processor chat template; the caller is
        responsible for embedding image placeholders / special tokens in
        ``text`` per the model's expected format.
        """
        import torch
        proc = self._processor
        if proc is None:
            raise RuntimeError(
                f"{self.name} has no processor; was multimodal=True passed at init?"
            )
        pil_images = [_to_pil(img) for img in images]
        inputs = proc(text=text, images=pil_images, return_tensors="pt").to(
            self._model.device
        )
        gen_kwargs = {
            "max_new_tokens": kwargs.pop("max_new_tokens", self.max_new_tokens),
            **self.extra,
            **kwargs,
        }
        with torch.no_grad():
            output = self._model.generate(**inputs, **gen_kwargs)
        new_tokens = output[0, inputs["input_ids"].shape[-1]:]
        return proc.decode(new_tokens, skip_special_tokens=True)

    # ---- helpers --------------------------------------------------------

    @staticmethod
    def _parts_to_chat_blocks(parts: list[dict]) -> list[dict]:
        """Build chat-template content blocks in the HF-canonical shape."""
        blocks: list[dict] = []
        for p in parts:
            if p["type"] == "text":
                blocks.append({"type": "text", "text": p["text"]})
            elif p["type"] == "image":
                # transformers expects PIL images for chat-template invocation.
                from PIL import Image  # lazy
                if "data" in p:
                    img = Image.open(io.BytesIO(p["data"]))
                elif "url" in p:
                    blocks.append({"type": "image", "url": p["url"]})
                    continue
                else:
                    raise ValueError("Image part needs `data` or `url`.")
                blocks.append({"type": "image", "image": img})
            else:
                raise NotImplementedError(
                    f"HuggingFaceTarget does not yet support content part type {p['type']!r}."
                )
        return blocks

    # ---- generate -------------------------------------------------------

    def generate(self, prompt: Any, **kwargs) -> str:
        parts = normalize_content_parts(prompt)

        # Path A: multimodal model + at least one non-text part -> processor.
        if self.multimodal and has_non_text(parts):
            return self._generate_multimodal(parts, **kwargs)

        # Path B: text-only generation through tokenizer + model.
        text_prompt = self._apply_text_chat_template(collect_text(parts))
        return self._generate_text(text_prompt, **kwargs)

    def generate_messages(self, messages: list[dict], **kwargs) -> str:
        canonical = normalize_to_messages(messages)
        any_image = any(
            has_non_text(m["content"]) for m in canonical
        )
        if self.multimodal and any_image:
            return self._generate_multimodal_conversation(canonical, **kwargs)
        # Text-only conversation: hand the messages list directly to the
        # tokenizer's chat template (handles arbitrary-length history).
        text_messages = [
            {"role": m["role"], "content": collect_text(m["content"])}
            for m in canonical
        ]
        tok = self._tokenizer
        text_prompt = tok.apply_chat_template(
            text_messages, tokenize=False, add_generation_prompt=True
        ) if tok is not None and getattr(tok, "chat_template", None) else \
            "\n".join(f"{m['role']}: {m['content']}" for m in text_messages)
        return self._generate_text(text_prompt, **kwargs)

    def _generate_multimodal_conversation(
        self, canonical: list[dict], **kwargs
    ) -> str:
        proc = self._processor
        if proc is None or not hasattr(proc, "apply_chat_template"):
            raise NotImplementedError(
                f"{self.name}: processor lacks apply_chat_template for "
                "multi-turn multimodal input."
            )
        templated_messages = [
            {"role": m["role"], "content": self._parts_to_chat_blocks(m["content"])}
            for m in canonical
        ]
        import torch
        inputs = proc.apply_chat_template(
            templated_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)
        gen_kwargs = {
            "max_new_tokens": kwargs.pop("max_new_tokens", self.max_new_tokens),
            **self.extra,
            **kwargs,
        }
        with torch.no_grad():
            output = self._model.generate(**inputs, **gen_kwargs)
        new_tokens = output[0, inputs["input_ids"].shape[-1]:]
        return proc.decode(new_tokens, skip_special_tokens=True)

    def _apply_text_chat_template(self, text: str) -> str:
        tok = self._tokenizer
        if tok is None:
            return text
        if getattr(tok, "chat_template", None):
            return tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return text

    def _generate_text(self, text_prompt: str, **kwargs) -> str:
        import torch
        inputs = self._tokenizer(text_prompt, return_tensors="pt").to(
            self._model.device
        )
        gen_kwargs = {
            "max_new_tokens": kwargs.pop("max_new_tokens", self.max_new_tokens),
            **self.extra,
            **kwargs,
        }
        with torch.no_grad():
            output = self._model.generate(**inputs, **gen_kwargs)
        # Skip the prompt tokens.
        new_tokens = output[0, inputs["input_ids"].shape[-1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _generate_multimodal(self, parts: list[dict], **kwargs) -> str:
        import torch
        blocks = self._parts_to_chat_blocks(parts)
        proc = self._processor
        # Most recent VLMs implement apply_chat_template on the processor.
        if hasattr(proc, "apply_chat_template"):
            inputs = proc.apply_chat_template(
                [{"role": "user", "content": blocks}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device)
        else:
            raise NotImplementedError(
                f"{self.name}: processor lacks apply_chat_template; this VLM "
                "needs a custom adapter."
            )
        gen_kwargs = {
            "max_new_tokens": kwargs.pop("max_new_tokens", self.max_new_tokens),
            **self.extra,
            **kwargs,
        }
        with torch.no_grad():
            output = self._model.generate(**inputs, **gen_kwargs)
        new_tokens = output[0, inputs["input_ids"].shape[-1]:]
        return proc.decode(new_tokens, skip_special_tokens=True)
