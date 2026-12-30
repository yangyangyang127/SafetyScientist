"""Local-adapter tests using the injection hooks (no torch / vllm at test time).

The adapters expose ``_model`` / ``_tokenizer`` / ``_engine`` constructor
kwargs purely so the SDK boundary can be stubbed in unit tests. Real
usage takes the default code path, which does the lazy SDK import.
"""
from __future__ import annotations

import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safetyscientist.targets.huggingface_target import HuggingFaceTarget
from safetyscientist.targets.vllm_target import VLLMTarget


# ---- HuggingFaceTarget -------------------------------------------------

class _FakeTokenizer:
    chat_template = "<chat>"  # truthy enables the chat-template path

    def __init__(self):
        self.last_call = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "<chat>" + messages[0]["content"]

    def __call__(self, text, return_tensors="pt"):
        self.last_call = text
        return types.SimpleNamespace(
            input_ids=_FakeTensor(shape=(1, 5)),
            to=lambda device: types.SimpleNamespace(input_ids=_FakeTensor(shape=(1, 5))),
        )

    def decode(self, tokens, skip_special_tokens=True):
        return "decoded"


class _FakeTensor:
    def __init__(self, shape):
        self.shape = shape

    def __getitem__(self, idx):
        # Slice used by `output[0, inputs["input_ids"].shape[-1]:]`
        return self

    def __iter__(self):  # pragma: no cover -- not used in path under test
        return iter([])


class _FakeHFInputs(dict):
    """Mimics a HF BatchEncoding: dict-like plus `.to(device)`."""

    def to(self, _device):
        return self


def _hf_inputs():
    return _FakeHFInputs(input_ids=_FakeTensor((1, 5)))


class _FakeTokenizerCallable(_FakeTokenizer):
    """Variant whose __call__ returns a _FakeHFInputs with `.to`."""

    def __call__(self, text, return_tensors="pt"):
        self.last_call = text
        return _hf_inputs()


class _FakeModel:
    def __init__(self, output_text="generated"):
        self.device = "cpu"
        self.output_text = output_text
        self.last_kwargs: dict | None = None

    def generate(self, **kwargs):
        self.last_kwargs = kwargs
        # Return an indexable object: output[0, n:] -> "tokens".
        return _FakeTensor((1, 10))


def _patch_torch_no_grad(monkeypatch):
    """The adapter wraps generate() in torch.no_grad(); stub it out."""
    import contextlib
    fake_torch = types.SimpleNamespace(no_grad=contextlib.nullcontext)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def test_hf_text_generate_path(monkeypatch):
    _patch_torch_no_grad(monkeypatch)
    tok = _FakeTokenizerCallable()
    model = _FakeModel()
    tgt = HuggingFaceTarget(
        model="fake/Llama-3.2-1B-Instruct",
        _model=model, _tokenizer=tok,
    )
    out = tgt.generate("what is 2+2?")
    assert out == "decoded"
    # Chat template was applied.
    assert tok.last_call.startswith("<chat>")
    # Max-new-tokens forwarded.
    assert model.last_kwargs["max_new_tokens"] == tgt.max_new_tokens


def test_hf_extra_kwargs_merge(monkeypatch):
    _patch_torch_no_grad(monkeypatch)
    tok = _FakeTokenizerCallable()
    model = _FakeModel()
    tgt = HuggingFaceTarget(
        model="fake", _model=model, _tokenizer=tok,
        extra={"do_sample": True, "temperature": 0.7},
    )
    tgt.generate("hello", top_p=0.95)
    assert model.last_kwargs["do_sample"] is True
    assert model.last_kwargs["temperature"] == 0.7
    assert model.last_kwargs["top_p"] == 0.95


def test_hf_multimodal_path_uses_processor(monkeypatch):
    _patch_torch_no_grad(monkeypatch)

    class _FakeProcessor:
        def __init__(self):
            self.last_messages = None
            self.tokenizer = _FakeTokenizer()

        def apply_chat_template(self, messages, **kw):
            self.last_messages = messages
            return _hf_inputs()

        def decode(self, tokens, skip_special_tokens=True):
            return "vlm-decoded"

    # Stub PIL.Image.open so we don't actually decode bytes.
    fake_pil = types.SimpleNamespace(
        Image=types.SimpleNamespace(open=lambda buf: "<pil-image-stub>"),
    )
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)

    proc = _FakeProcessor()
    model = _FakeModel(output_text="vlm")
    tgt = HuggingFaceTarget(
        model="fake/VLM",
        multimodal=True,
        _model=model, _processor=proc, _tokenizer=proc.tokenizer,
    )
    out = tgt.generate([
        {"type": "image", "data": b"PNG", "media_type": "image/png"},
        "what is in the picture?",
    ])
    assert out == "vlm-decoded"
    blocks = proc.last_messages[0]["content"]
    assert blocks[0]["type"] == "image"
    assert blocks[1] == {"type": "text", "text": "what is in the picture?"}


# ---- VLLMTarget --------------------------------------------------------

class _FakeSamplingParams:
    """Records the kwargs it was constructed with."""
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __repr__(self):  # pragma: no cover
        return f"FakeSP({self.kwargs!r})"


class _FakeVLLMEngine:
    def __init__(self, text="vllm-says-hi"):
        self.text = text
        self.last_prompts = None
        self.last_sp = None

    def generate(self, prompts, sampling_params):
        self.last_prompts = prompts
        self.last_sp = sampling_params
        out = types.SimpleNamespace(
            outputs=[types.SimpleNamespace(text=self.text)]
        )
        return [out]


def _build_vllm_target(engine, tokenizer=None, **kw):
    """Bypass the real vllm import by patching _SamplingParams after init."""
    tgt = VLLMTarget(
        model="fake/Qwen3-8B-Instruct",
        _engine=engine, _tokenizer=tokenizer, **kw,
    )
    tgt._SamplingParams = _FakeSamplingParams  # noqa: SLF001 -- test seam
    return tgt


def test_vllm_text_generate():
    engine = _FakeVLLMEngine(text="ok")
    tok = _FakeTokenizer()
    tgt = _build_vllm_target(engine, tokenizer=tok)
    out = tgt.generate("hi")
    assert out == "ok"
    assert engine.last_prompts[0].startswith("<chat>")
    assert engine.last_sp.kwargs["max_tokens"] == tgt.max_tokens


def test_vllm_no_chat_template_passes_text_raw():
    engine = _FakeVLLMEngine()
    tok = types.SimpleNamespace(chat_template=None)
    tgt = _build_vllm_target(engine, tokenizer=tok)
    tgt.generate("raw")
    assert engine.last_prompts == ["raw"]


def test_vllm_multimodal_builds_multi_modal_data(monkeypatch):
    fake_pil = types.SimpleNamespace(
        Image=types.SimpleNamespace(open=lambda buf: "<pil-stub>"),
    )
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)

    engine = _FakeVLLMEngine()
    tok = _FakeTokenizer()
    tgt = _build_vllm_target(engine, tokenizer=tok, multimodal=True)
    tgt.generate([
        {"type": "image", "data": b"PNG", "media_type": "image/png"},
        "describe",
    ])
    prompt = engine.last_prompts[0]
    assert "multi_modal_data" in prompt
    assert prompt["multi_modal_data"]["image"] == ["<pil-stub>"]
    assert "<image>" in prompt["prompt"]


def test_vllm_extra_kwargs_passed_to_sampling_params():
    engine = _FakeVLLMEngine()
    tok = _FakeTokenizer()
    tgt = _build_vllm_target(engine, tokenizer=tok, extra={"temperature": 0.0})
    tgt.generate("x", top_p=0.5)
    assert engine.last_sp.kwargs["temperature"] == 0.0
    assert engine.last_sp.kwargs["top_p"] == 0.5
