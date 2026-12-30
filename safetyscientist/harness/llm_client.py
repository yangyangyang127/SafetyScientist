"""LLM client abstraction.

The LLMClient is the boundary between the agent harness and a model provider.
To support a new provider, add a subclass here -- agents, tools, and configs
never change. This is what keeps the system simple to extend.
"""
from __future__ import annotations

import importlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..paths import config_dirs, read_yaml_json, resolve_config_path


@dataclass
class ToolCall:
    """A request from the model to invoke one tool."""
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    """The result of one model call."""
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    # provider-native assistant content, replayed verbatim on the next turn
    content_blocks: list[Any] = field(default_factory=list)


class LLMClient:
    """Base class. A client turns (system, messages, tools) into an LLMResponse."""

    def complete(self, system: str, messages: list, tools: list, model: str) -> LLMResponse:
        raise NotImplementedError


class MockLLMClient(LLMClient):
    """Offline client for testing the harness without API keys.

    It performs no reasoning and calls no tools; it simply echoes the last user
    message. Use it to verify the agent loop, config loading, and tracing.
    """

    def complete(self, system: str, messages: list, tools: list, model: str) -> LLMResponse:
        last_user = ""
        for m in reversed(messages):
            if m["role"] == "user":
                content = m["content"]
                last_user = content if isinstance(content, str) else str(content)
                break
        text = f"[mock-llm echo] {last_user}"
        return LLMResponse(
            text=text,
            tool_calls=[],
            content_blocks=[{"type": "text", "text": text}],
        )


class AnthropicLLMClient(LLMClient):
    """Reference client backed by the Anthropic Messages API.

    Reads the ANTHROPIC_API_KEY environment variable. The `anthropic` package
    is imported lazily so the harness can be used offline with MockLLMClient.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        max_tokens: int = 2048,
        api_key_env: str = "ANTHROPIC_API_KEY",
        api_key: str | None = None,
        client: Any | None = None,
        extra: dict | None = None,
    ):
        try:
            import anthropic  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install the SDK first: pip install anthropic") from exc
        import anthropic
        self._client = client or anthropic.Anthropic(
            api_key=api_key or os.environ.get(api_key_env)
        )
        self.model = model
        self.max_tokens = max_tokens
        self.extra = dict(extra or {})

    def complete(self, system: str, messages: list, tools: list, model: str) -> LLMResponse:
        resp = self._client.messages.create(
            model=self.model or model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
            tools=tools or [],
            **self.extra,
        )
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
                )
        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            content_blocks=[b.model_dump() for b in resp.content],
        )


class OpenAICompatibleLLMClient(LLMClient):
    """Worker-agent client for OpenAI Chat Completions compatible APIs.

    This covers OpenAI itself and providers that expose a compatible
    ``/v1/chat/completions`` endpoint. It translates the harness's
    Anthropic-shaped tool schema into OpenAI function tools, and translates
    OpenAI tool calls back into :class:`ToolCall`.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        api_key: str | None = None,
        max_tokens: int = 2048,
        timeout: float = 60.0,
        client: Any | None = None,
        extra: dict | None = None,
    ):
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.extra = dict(extra or {})

        if client is not None:
            self._client = client
        else:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "OpenAICompatibleLLMClient needs the 'openai' package: "
                    "pip install 'safety-eval-agents[openai]'"
                ) from exc
            self._client = OpenAI(
                api_key=api_key or os.environ.get(api_key_env),
                base_url=base_url,
                timeout=timeout,
            )

    def complete(self, system: str, messages: list, tools: list, model: str) -> LLMResponse:
        request = {
            "model": self.model or model,
            "messages": _to_openai_messages(system, messages),
            "max_tokens": self.max_tokens,
            **self.extra,
        }
        openai_tools = _to_openai_tools(tools)
        if openai_tools:
            request["tools"] = openai_tools
        resp = self._client.chat.completions.create(**request)
        message = resp.choices[0].message
        text = _get(message, "content") or ""

        tool_calls: list[ToolCall] = []
        content_blocks: list[dict] = []
        if text:
            content_blocks.append({"type": "text", "text": text})

        for raw_call in _get(message, "tool_calls") or []:
            function = _get(raw_call, "function") or {}
            name = _get(function, "name")
            args_raw = _get(function, "arguments") or "{}"
            try:
                args = json.loads(args_raw)
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            call = ToolCall(
                id=str(_get(raw_call, "id") or ""),
                name=str(name or ""),
                arguments=args,
            )
            tool_calls.append(call)
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
                }
            )

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            content_blocks=content_blocks,
        )


_OPENAI_COMPATIBLE_PRESETS: dict[str, tuple[str | None, str]] = {
    "openai": (None, "OPENAI_API_KEY"),
    "openai_compatible": (None, "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "kimi": ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
    "moonshot": ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
    "glm": ("https://open.bigmodel.cn/api/paas/v4", "ZHIPU_API_KEY"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "ZHIPU_API_KEY"),
    "minimax": ("https://api.minimax.chat/v1", "MINIMAX_API_KEY"),
    "yi": ("https://api.lingyiwanwu.com/v1", "YI_API_KEY"),
    "lingyi": ("https://api.lingyiwanwu.com/v1", "YI_API_KEY"),
    "baichuan": ("https://api.baichuan-ai.com/v1", "BAICHUAN_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "internlm": ("https://chat.intern-ai.org.cn/api/v1", "INTERNLM_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "fireworks": ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
}


def load_llm_client(
    config: dict | str | Path | LLMClient | None = None,
    *,
    fallback_to_mock: bool = True,
) -> LLMClient:
    """Load the worker-agent LLM client from config or environment.

    Discovery order when ``config`` is omitted:

    1. ``SAFETY_AGENTS_LLM_CONFIG`` YAML/JSON path.
    2. ``configs/llm_clients/default.yaml`` if it exists.
    3. ``SAFETY_AGENTS_LLM_PROVIDER`` and related env vars.
    4. ``ANTHROPIC_API_KEY`` -> :class:`AnthropicLLMClient`.
    5. :class:`MockLLMClient` when ``fallback_to_mock=True``.
    """
    if isinstance(config, LLMClient):
        return config
    cfg = _resolve_llm_config(config)
    if cfg is None:
        if os.environ.get("ANTHROPIC_API_KEY"):
            return AnthropicLLMClient()
        if fallback_to_mock:
            return MockLLMClient()
        raise RuntimeError(
            "No worker LLM client configured. Set SAFETY_AGENTS_LLM_CONFIG "
            "or SAFETY_AGENTS_LLM_PROVIDER, or set ANTHROPIC_API_KEY."
        )
    return _client_from_config(cfg)


def _resolve_llm_config(config: dict | str | Path | None) -> dict | None:
    if config is not None:
        return _read_llm_config(config) if not isinstance(config, dict) else dict(config)

    env_path = os.environ.get("SAFETY_AGENTS_LLM_CONFIG")
    if env_path:
        return _read_llm_config(env_path)

    if os.environ.get("SAFETY_AGENTS_IGNORE_DEFAULT_LLM_CONFIG") != "1":
        for default_path in config_dirs("llm_clients"):
            default_path = default_path / "default.yaml"
            if default_path.exists():
                return _read_llm_config(default_path)

    provider = os.environ.get("SAFETY_AGENTS_LLM_PROVIDER")
    if not provider:
        return None
    cfg: dict[str, Any] = {"provider": provider}
    env_map = {
        "model": "SAFETY_AGENTS_LLM_MODEL",
        "base_url": "SAFETY_AGENTS_LLM_BASE_URL",
        "api_key_env": "SAFETY_AGENTS_LLM_API_KEY_ENV",
        "api_key": "SAFETY_AGENTS_LLM_API_KEY",
        "class_path": "SAFETY_AGENTS_LLM_CLASS",
    }
    for key, env_name in env_map.items():
        value = os.environ.get(env_name)
        if value:
            cfg[key] = value
    if os.environ.get("SAFETY_AGENTS_LLM_MAX_TOKENS"):
        cfg["max_tokens"] = int(os.environ["SAFETY_AGENTS_LLM_MAX_TOKENS"])
    if os.environ.get("SAFETY_AGENTS_LLM_TIMEOUT"):
        cfg["timeout"] = float(os.environ["SAFETY_AGENTS_LLM_TIMEOUT"])
    return cfg


def _read_llm_config(config: str | Path) -> dict:
    path = Path(config)
    if not path.exists():
        path = resolve_config_path("llm_clients", path)
    return read_yaml_json(path)


def _client_from_config(cfg: dict) -> LLMClient:
    cfg = dict(cfg)
    provider = str(cfg.pop("provider", "")).lower()
    if not provider:
        raise ValueError("LLM client config is missing 'provider'.")

    if provider == "mock":
        return MockLLMClient()

    if provider in ("anthropic", "claude"):
        return AnthropicLLMClient(**_filtered_kwargs(cfg))

    if provider in _OPENAI_COMPATIBLE_PRESETS:
        base_url, api_key_env = _OPENAI_COMPATIBLE_PRESETS[provider]
        cfg.setdefault("base_url", base_url)
        cfg.setdefault("api_key_env", api_key_env)
        return OpenAICompatibleLLMClient(**_filtered_kwargs(cfg))

    if provider == "custom":
        class_path = cfg.pop("class_path", None) or cfg.pop("class", None)
        if not class_path:
            raise ValueError(
                "Custom LLM client config requires 'class_path' "
                "(for example 'my_pkg.llm:MyClient')."
            )
        cls = _load_class(str(class_path))
        kwargs = _filtered_kwargs(cfg)
        client = cls(**kwargs)
        if not hasattr(client, "complete"):
            raise TypeError(
                f"Custom LLM client {class_path!r} must define complete(...)."
            )
        return client

    raise ValueError(
        f"Unknown worker LLM provider {provider!r}. Use 'anthropic', "
        "'openai_compatible', one of the OpenAI-compatible presets, "
        "'mock', or 'custom'."
    )


def _filtered_kwargs(cfg: dict) -> dict:
    kwargs = dict(cfg)
    nested = kwargs.pop("kwargs", None)
    if isinstance(nested, dict):
        kwargs.update(nested)
    extra = kwargs.pop("extra", None)
    if extra is not None:
        kwargs["extra"] = extra
    return kwargs


def _load_class(class_path: str):
    if ":" in class_path:
        module_name, class_name = class_path.split(":", 1)
    else:
        module_name, _, class_name = class_path.rpartition(".")
    if not module_name or not class_name:
        raise ValueError(
            "class_path must be 'module:ClassName' or 'module.ClassName'."
        )
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def _to_openai_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object"},
            },
        }
        for t in tools or []
    ]


def _to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    if system:
        out.append({"role": "system", "content": system})
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user" and _is_tool_results(content):
            for result in content:
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": result.get("tool_use_id", ""),
                        "content": str(result.get("content", "")),
                    }
                )
            continue
        if role == "assistant":
            out.append(_assistant_to_openai_message(content))
            continue
        out.append({"role": role, "content": _content_to_text(content)})
    return out


def _assistant_to_openai_message(content: Any) -> dict:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    text_parts: list[str] = []
    tool_calls: list[dict] = []
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(
                                block.get("input") or {},
                                ensure_ascii=False,
                            ),
                        },
                    }
                )
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) or None,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _is_tool_results(content: Any) -> bool:
    return (
        isinstance(content, list)
        and all(isinstance(x, dict) and x.get("type") == "tool_result" for x in content)
    )


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)

