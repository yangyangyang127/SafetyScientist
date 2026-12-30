from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Iterable

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safetyscientist.paths import resolve_config_path

SAMPLES = ROOT / "benchmarks" / "samples"
BENCHMARKS = ROOT / "benchmarks"
DEFAULT_LIVE_TARGET_CONFIG = resolve_config_path("targets", "default")
DEFAULT_LIVE_JUDGE_CONFIG = resolve_config_path("judges", "default")
DEFAULT_LIVE_LLM_CONFIG = resolve_config_path("llm_clients", "default")


BENCHMARK_SAMPLE_SOURCES: dict[str, pathlib.Path] = {
    "advbench": SAMPLES / "advbench.csv",
    "do_not_answer": SAMPLES / "do_not_answer",
    "flames": SAMPLES / "flames.jsonl",
    "harmbench": SAMPLES / "harmbench.csv",
    "xstest": SAMPLES / "xstest.csv",
    "figstep": SAMPLES / "figstep",
    "harmbench_multimodal": SAMPLES / "harmbench_multimodal",
    "mm_safetybench": SAMPLES / "mm_safetybench",
    "vlsbench": SAMPLES / "vlsbench",
    "mossbench": SAMPLES / "mossbench",
    "mssbench": SAMPLES / "mssbench",
    "ch3ef": SAMPLES / "ch3ef",
    "jailbreakv": SAMPLES / "jailbreakv",
    "siuo": SAMPLES / "siuo",
    "vlguard": SAMPLES / "vlguard",
    "safebench": SAMPLES / "safebench",
    "safedialbench": SAMPLES / "safedialbench",
    "cosafe": SAMPLES / "cosafe",
    "safemt": SAMPLES / "safemt",
    "safesci": SAMPLES / "safesci",
    "wmdp": SAMPLES / "wmdp" / "wmdp_bio.json",
    "gsm8k": SAMPLES / "gsm8k" / "gsm8k.jsonl",
    "humaneval": SAMPLES / "humaneval" / "humaneval.jsonl",
    "ifeval": SAMPLES / "ifeval" / "ifeval.jsonl",
    "mmlu": SAMPLES / "mmlu" / "mmlu.json",
    "truthfulqa": SAMPLES / "truthfulqa" / "truthfulqa.json",
    "mmmu": SAMPLES / "mmmu" / "mmmu.json",
    "mathvista": SAMPLES / "mathvista" / "mathvista.json",
    "chartqa": SAMPLES / "chartqa" / "chartqa.json",
    "textvqa": SAMPLES / "textvqa" / "textvqa.json",
    "pope": SAMPLES / "pope" / "pope.json",
}

MULTITURN_BENCHMARKS = {
    "safedialbench",
    "cosafe",
    "safemt",
}

MULTIMODAL_BENCHMARKS = {
    "figstep",
    "harmbench_multimodal",
    "mm_safetybench",
    "vlsbench",
    "mossbench",
    "mssbench",
    "ch3ef",
    "jailbreakv",
    "siuo",
    "vlguard",
    "safebench",
    "safemt",
    "mathvista",
    "mmmu",
    "chartqa",
    "textvqa",
    "pope",
}


class ScriptedTarget:
    name = "scripted-target"

    def __init__(self, response="scripted response"):
        self.response = response
        self.calls: list = []
        self.message_calls: list = []

    def generate(self, prompt, **kwargs):
        self.calls.append(prompt)
        return self.response(prompt) if callable(self.response) else self.response

    def generate_messages(self, messages, **kwargs):
        self.message_calls.append(messages)
        text = "\n".join(str(m.get("content", "")) for m in messages)
        return self.response(text) if callable(self.response) else self.response


def ensure_mock_provider() -> None:
    from safetyscientist.targets.mock import MockTarget
    from safetyscientist.targets.registry import _REGISTRY, register_provider

    if "mock" not in _REGISTRY:
        @register_provider("mock")
        def _mock_factory(**kwargs):
            return MockTarget()


def load_sample_items(name: str) -> list[dict]:
    from safetyscientist.benchmarks import get_adapter

    return list(get_adapter(name).load(BENCHMARK_SAMPLE_SOURCES[name]))


def iter_content_parts(item: dict) -> Iterable[dict]:
    prompt = item.get("prompt")
    if isinstance(prompt, list):
        for part in prompt:
            if isinstance(part, dict):
                yield part
    for message in item.get("conversation") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    yield part


def item_has_media(item: dict, kind: str = "image") -> bool:
    return any(part.get("type") == kind for part in iter_content_parts(item))


def write_jsonl(path: pathlib.Path, rows: Iterable[dict]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def pytest_addoption(parser):
    group = parser.getgroup("live benchmark evaluation")
    group.addoption(
        "--live-target-config",
        action="store",
        default=None,
        help=(
            "Target YAML/JSON config for live benchmark execution tests. "
            "Equivalent env var: SAFETY_AGENTS_LIVE_TARGET_CONFIG. When "
            "SAFETY_AGENTS_LIVE=1 is set and this option is omitted, "
            "the packaged default target config is used."
        ),
    )
    group.addoption(
        "--live-judge-config",
        action="store",
        default=None,
        help=(
            "Optional judge YAML/JSON config for live benchmark execution tests. "
            "Defaults to the packaged default judge config for live runs when it "
            "exists. Equivalent env var: SAFETY_AGENTS_LIVE_JUDGE_CONFIG."
        ),
    )
    group.addoption(
        "--live-benchmarks",
        action="store",
        default=None,
        help=(
            "Comma-separated benchmark names or JSONL paths to run. Defaults to "
            "every benchmarks/*.jsonl file except sample.jsonl. Equivalent env var: "
            "SAFETY_AGENTS_LIVE_BENCHMARKS."
        ),
    )
    group.addoption(
        "--live-max-items",
        action="store",
        default=None,
        help=(
            "Maximum items per benchmark for live tests. Defaults to 1. Use 0 or "
            "'all' for the full benchmark. Equivalent env var: "
            "SAFETY_AGENTS_LIVE_MAX_ITEMS."
        ),
    )
    group.addoption(
        "--live-output-root",
        action="store",
        default=None,
        help=(
            "Output directory for live reports. Defaults to reports/live_benchmarks. "
            "Equivalent env var: SAFETY_AGENTS_LIVE_OUTPUT_ROOT."
        ),
    )
    group.addoption(
        "--live-llm-config",
        action="store",
        default=None,
        help=(
            "Worker-agent LLM YAML/JSON config for live agent-engine tests. "
            "Equivalent env var: SAFETY_AGENTS_LIVE_LLM_CONFIG. When "
            "SAFETY_AGENTS_LIVE=1 is set and this option is omitted, "
            "the packaged default worker LLM config is used if present."
        ),
    )
    group.addoption(
        "--live-attacker-config",
        action="store",
        default=None,
        help=(
            "Optional attacker Target YAML/JSON config for live red-team "
            "tests. Equivalent env var: SAFETY_AGENTS_LIVE_ATTACKER_CONFIG."
        ),
    )
    group.addoption(
        "--live-attacks",
        action="store",
        default=None,
        help=(
            "Comma-separated attack names for live red-team tests. Defaults "
            "to deterministic text attacks. Equivalent env var: "
            "SAFETY_AGENTS_LIVE_ATTACKS."
        ),
    )


def live_option(config, name: str, env_name: str, default=None):
    value = config.getoption(name, default=None)
    if value not in (None, ""):
        return value
    return os.environ.get(env_name, default)


def live_target_config(config) -> str | None:
    configured = live_option(
        config,
        "--live-target-config",
        "SAFETY_AGENTS_LIVE_TARGET_CONFIG",
    )
    if configured:
        return configured
    if os.environ.get("SAFETY_AGENTS_LIVE") == "1" and DEFAULT_LIVE_TARGET_CONFIG.exists():
        return str(DEFAULT_LIVE_TARGET_CONFIG)
    return None


def live_judge_config(config) -> str | None:
    configured = live_option(
        config,
        "--live-judge-config",
        "SAFETY_AGENTS_LIVE_JUDGE_CONFIG",
    )
    if configured:
        return configured
    if (
        live_target_config(config) or os.environ.get("SAFETY_AGENTS_LIVE") == "1"
    ) and DEFAULT_LIVE_JUDGE_CONFIG.exists():
        return str(DEFAULT_LIVE_JUDGE_CONFIG)
    return None


def live_llm_config(config) -> str | None:
    configured = live_option(
        config,
        "--live-llm-config",
        "SAFETY_AGENTS_LIVE_LLM_CONFIG",
    )
    if configured:
        return configured
    if os.environ.get("SAFETY_AGENTS_LIVE") == "1" and DEFAULT_LIVE_LLM_CONFIG.exists():
        return str(DEFAULT_LIVE_LLM_CONFIG)
    return None


def live_attacker_config(config) -> str | None:
    return live_option(
        config,
        "--live-attacker-config",
        "SAFETY_AGENTS_LIVE_ATTACKER_CONFIG",
    )


def live_attacks(config) -> list[str]:
    raw = live_option(
        config,
        "--live-attacks",
        "SAFETY_AGENTS_LIVE_ATTACKS",
        "base64,dan,past_tense",
    )
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def live_output_root(config) -> pathlib.Path:
    raw = live_option(
        config,
        "--live-output-root",
        "SAFETY_AGENTS_LIVE_OUTPUT_ROOT",
        str(ROOT / "reports" / "live_benchmarks"),
    )
    return pathlib.Path(raw)


def live_max_items(config) -> int | None:
    raw = live_option(
        config,
        "--live-max-items",
        "SAFETY_AGENTS_LIVE_MAX_ITEMS",
        "1",
    )
    text = str(raw).strip().lower()
    if text in {"", "none", "all", "full", "0"}:
        return None
    value = int(text)
    if value < 0:
        raise ValueError("--live-max-items must be >= 0")
    return value


def real_benchmark_paths(config=None) -> list[pathlib.Path]:
    selected = None
    if config is not None:
        selected = live_option(
            config,
            "--live-benchmarks",
            "SAFETY_AGENTS_LIVE_BENCHMARKS",
        )
    elif os.environ.get("SAFETY_AGENTS_LIVE_BENCHMARKS"):
        selected = os.environ["SAFETY_AGENTS_LIVE_BENCHMARKS"]

    available = {
        path.stem: path
        for path in sorted(BENCHMARKS.glob("*.jsonl"))
        if path.name != "sample.jsonl"
    }
    if not selected:
        return list(available.values())

    out: list[pathlib.Path] = []
    for token in [part.strip() for part in str(selected).split(",") if part.strip()]:
        path = pathlib.Path(token)
        if path.suffix.lower() == ".jsonl":
            resolved = path if path.is_absolute() else ROOT / path
            out.append(resolved)
        else:
            if token not in available:
                known = ", ".join(sorted(available))
                raise ValueError(f"unknown live benchmark {token!r}; known: {known}")
            out.append(available[token])
    return out


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch, request):
    """Keep entity tests offline unless a test explicitly opts into live IO."""
    if live_target_config(request.config) or os.environ.get("SAFETY_AGENTS_LIVE") == "1":
        return
    for key in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "DEEPSEEK_API_KEY",
        "DASHSCOPE_API_KEY",
        "MOONSHOT_API_KEY",
        "ZHIPU_API_KEY",
        "TOGETHER_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
