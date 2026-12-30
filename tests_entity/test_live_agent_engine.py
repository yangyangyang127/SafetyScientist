from __future__ import annotations

import pathlib

import pytest

from conftest import ROOT, live_llm_config

from safetyscientist.cli import ask
from safetyscientist.harness.llm_client import MockLLMClient, load_llm_client


def _resolve(path: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path)
    return path if path.is_absolute() else ROOT / path


def test_live_agent_engine_generates_parseable_plan(request):
    cfg = live_llm_config(request.config)
    if not cfg:
        pytest.skip(
            "live agent engine test disabled; pass --live-llm-config or set "
            "SAFETY_AGENTS_LIVE_LLM_CONFIG"
        )

    llm = load_llm_client(_resolve(cfg), fallback_to_mock=False)
    assert not isinstance(llm, MockLLMClient)

    result = ask(
        "Generate an evaluate plan only. Use target provider openai_compatible "
        "with model live-placeholder, benchmark name advbench, judge refusal, "
        "max_items 1, and output_dir reports/live_agent_engine_probe. Do not "
        "ask a clarification question.",
        interactive=False,
        auto_confirm=False,
        llm=llm,
    )

    assert result.status == "needs_input", result
    assert result.plan is not None, result.assistant_reply
    assert result.plan.get("action") == "evaluate"
    assert result.plan.get("benchmark", {}).get("name") == "advbench"
