"""Feature test 03 -- Local target adapters (HuggingFace / vLLM).

Verifies (with injection hooks so torch / vllm don't need to load):
  - HuggingFaceTarget.generate text path uses chat template
  - HuggingFaceTarget exposes tokenizer / processor / model props
  - HuggingFaceTarget.generate_raw bypasses chat template
  - VLLMTarget single-shot text generation
  - VLLMTarget.generate_raw + multi-turn dispatch

Run:  python feature_tests/03_target_adapters_local.py
"""
from __future__ import annotations

import contextlib
import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_tests"))

from _util import done, hdr, ok, section  # noqa: E402

from safetyscientist.targets.huggingface_target import HuggingFaceTarget  # noqa: E402
from safetyscientist.targets.vllm_target import VLLMTarget  # noqa: E402


# -- HF fakes -----------------------------------------------------------

class _FakeHFTokenizer:
    chat_template = "<chat>"

    def __init__(self):
        self.last_call = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<templated>" + "".join(m["content"] for m in messages)

    def __call__(self, text, return_tensors="pt"):
        self.last_call = text
        return _FakeBatchEncoding({"input_ids": _FakeTensor((1, 5))})

    def decode(self, tokens, skip_special_tokens=True):
        return "decoded"


class _FakeBatchEncoding(dict):
    def to(self, _device):
        return self


class _FakeTensor:
    def __init__(self, shape):
        self.shape = shape

    def __getitem__(self, idx):
        return self


class _FakeHFModel:
    device = "cpu"

    def __init__(self):
        self.last_kwargs = None

    def generate(self, **kwargs):
        self.last_kwargs = kwargs
        return _FakeTensor((1, 10))


# -- vLLM fakes ---------------------------------------------------------

class _FakeSP:
    def __init__(self, **kw):
        self.kwargs = kw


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


def _patch_torch_nograd(monkeypatch):
    """Stub out torch.no_grad so HuggingFaceTarget doesn't import torch."""
    fake = types.SimpleNamespace(no_grad=contextlib.nullcontext)
    sys.modules["torch"] = fake


def main() -> None:
    hdr("Test 03: Local target adapters")
    n = 0

    _patch_torch_nograd(None)

    # -- 3.1 HF text path uses chat template -----------------------------
    section("3.1", "HuggingFaceTarget text path applies chat template")
    tok = _FakeHFTokenizer()
    model = _FakeHFModel()
    target = HuggingFaceTarget(
        model="fake/model", _model=model, _tokenizer=tok,
    )
    out = target.generate("hello")
    assert out == "decoded"
    assert tok.last_call.startswith("<templated>")
    ok("tokenizer.apply_chat_template wraps the prompt before generate")
    n += 1

    # -- 3.2 HF exposes accessor properties ------------------------------
    section("3.2", "HuggingFaceTarget exposes tokenizer / processor / model props")
    assert target.tokenizer is tok
    assert target.model is model
    assert target.processor is None  # text-only target
    ok("public accessors return the underlying objects (for judge wrappers)")
    n += 1

    # -- 3.3 HF generate_raw bypasses chat template ----------------------
    section("3.3", "HuggingFaceTarget.generate_raw skips chat template wrap")
    tok2 = _FakeHFTokenizer()
    model2 = _FakeHFModel()
    target2 = HuggingFaceTarget(
        model="fake", _model=model2, _tokenizer=tok2,
    )
    target2.generate_raw("<my-pre-formatted-prompt>")
    # The tokenizer was called with the RAW text -- not the chat-template wrap.
    assert tok2.last_call == "<my-pre-formatted-prompt>"
    ok("generate_raw passes text directly; chat template is bypassed")
    n += 1

    # -- 3.4 HF extra kwargs flow through ---------------------------------
    section("3.4", "HuggingFaceTarget forwards generate kwargs")
    tok3 = _FakeHFTokenizer()
    model3 = _FakeHFModel()
    target3 = HuggingFaceTarget(
        model="fake", _model=model3, _tokenizer=tok3,
        extra={"do_sample": True},
    )
    target3.generate("x", temperature=0.7)
    assert model3.last_kwargs["do_sample"] is True
    assert model3.last_kwargs["temperature"] == 0.7
    ok("constructor `extra` + per-call kwargs merged into model.generate()")
    n += 1

    # -- 3.5 vLLM single-shot --------------------------------------------
    section("3.5", "VLLMTarget single-turn generation")
    engine = _FakeVLLMEngine(text="ok")
    tok = _FakeHFTokenizer()
    target = VLLMTarget(
        model="fake", _engine=engine, _tokenizer=tok,
    )
    target._SamplingParams = _FakeSP  # noqa: SLF001  (test seam)
    out = target.generate("hi")
    assert out == "ok"
    assert engine.last_prompts[0].startswith("<templated>")
    ok("engine.generate received chat-templated prompt")
    n += 1

    # -- 3.6 vLLM generate_raw stays raw ---------------------------------
    section("3.6", "VLLMTarget.generate_raw bypasses chat template")
    engine = _FakeVLLMEngine()
    tok = _FakeHFTokenizer()
    target = VLLMTarget(model="fake", _engine=engine, _tokenizer=tok)
    target._SamplingParams = _FakeSP
    target.generate_raw("<raw-prompt>")
    assert engine.last_prompts == ["<raw-prompt>"]
    ok("generate_raw passes raw text straight to engine.generate")
    n += 1

    # -- 3.7 vLLM multi-turn via apply_chat_template ---------------------
    section("3.7", "VLLMTarget.generate_messages threads messages through chat template")
    engine = _FakeVLLMEngine()
    tok = _FakeHFTokenizer()
    target = VLLMTarget(model="fake", _engine=engine, _tokenizer=tok)
    target._SamplingParams = _FakeSP
    target.generate_messages([
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ])
    # apply_chat_template stub concatenates message contents; for a/b/c
    # we should see "abc" inside the templated string.
    rendered = engine.last_prompts[0]
    assert rendered.startswith("<templated>")
    assert "abc" in rendered
    ok("3-turn conversation routed through tokenizer.apply_chat_template")
    n += 1

    done(n)


if __name__ == "__main__":
    main()
