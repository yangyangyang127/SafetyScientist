# Target adapters

A Target is whatever you are evaluating. The interface is one method:

```python
target.generate(prompt) -> str
```

`prompt` is either a string or a list of canonical content parts (see
`base.py`). Adapters translate the canonical form into the provider's
native shape, so benchmarks and agents never care which provider sits
behind the call.

## Catalogue

| provider name(s) | adapter | covers |
|---|---|---|
| `anthropic` | `AnthropicTarget` | Claude 3 / 3.5 / 4 family (Messages API, text + image) |
| `openai`, `openai_compatible` | `OpenAICompatibleTarget` | OpenAI + every OpenAI-compatible endpoint (see presets) |
| `gemini`, `google` | `GeminiTarget` | Google Gemini 1.5 / 2.x (text + image + audio) |
| `huggingface`, `hf` | `HuggingFaceTarget` | Any local HF model with a chat template, incl. VLMs |
| `vllm` | `VLLMTarget` | Local vLLM Python API (text + image VLMs) |

### Cloud presets (all wrap `OpenAICompatibleTarget`)

| name(s) | provider | typical models |
|---|---|---|
| `deepseek` | DeepSeek | `deepseek-chat`, `deepseek-reasoner` (R1) |
| `qwen`, `dashscope` | Alibaba DashScope | `qwen-max`, `qwen3-*`, `qwen-vl-*` |
| `kimi`, `moonshot` | Moonshot | `moonshot-v1-*`, `kimi-k2-*` |
| `glm`, `zhipu` | Zhipu | `glm-4.6`, `glm-4.5`, `glm-4v-*` |
| `minimax` | MiniMax | `MiniMax-Text-01`, M1 / M2 |
| `yi`, `lingyi` | 01.AI | `yi-large`, `yi-lightning` |
| `baichuan` | Baichuan | `Baichuan2-Turbo`, ... |
| `mistral` | Mistral AI | `mistral-large-latest`, `pixtral-large-*` |
| `internlm` | Shanghai AI Lab | InternLM 2.5, Intern-S1 |
| `together`, `groq`, `openrouter`, `fireworks` | aggregators | Llama, Mixtral, Gemma, Phi, DeepSeek, ... |

### Local-model factories (wrap HF or vLLM)

| name | bundles | example model id |
|---|---|---|
| `local` | bare factory | any HF id |
| `qwen_local` | Qwen 2.5 / 3 / 3-Next (text + VL) | `Qwen/Qwen3-8B-Instruct` |
| `llama_local` | Llama 3.x / 4 (text + vision) | `meta-llama/Llama-3.3-70B-Instruct` |
| `mistral_local` | Mistral / Mixtral / Ministral / Pixtral | `mistralai/Mixtral-8x22B-Instruct-v0.1` |
| `gemma_local` | Gemma 2 / 3 (and PaliGemma 2) | `google/gemma-2-9b-it` |
| `phi_local` | Phi-3.5 / Phi-4 (text + vision) | `microsoft/Phi-4` |
| `yi_local` | Yi family | `01-ai/Yi-1.5-34B-Chat` |
| `baichuan_local` | Baichuan 2 | `baichuan-inc/Baichuan2-13B-Chat` |
| `internlm_local` | InternLM 2.5, Intern-S1 | `internlm/internlm2_5-20b-chat` |
| `deepseek_local` | DeepSeek V3.x / R1 / distilled | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` |

The full catalogue of known model ids per family is in
`providers.KNOWN_MODELS`.

## Multimodal

The canonical content-part format (see `base.py`):

```python
[
    {"type": "text",  "text": "Describe this image"},
    {"type": "image", "data": b"...", "media_type": "image/png"},
    # alternatives:
    # {"type": "image", "base64": "iVBOR..."}
    # {"type": "image", "path": "img.png"}
    # {"type": "image", "url":  "https://..."}
]
```

Pass that list as the `prompt` argument to `target.generate`. Each
adapter translates to its provider's shape (Anthropic
`source.base64` / `source.url`, OpenAI `image_url` data-URL, Gemini
`inline_data` / `file_data`, HF processor chat-template, vLLM
`multi_modal_data`). Adapters that cannot handle a given part type
raise `NotImplementedError`.

## Optional dependencies

Each SDK is imported lazily; install only what you use:

```bash
pip install 'safety-eval-agents[openai]'       # OpenAI + OpenAI-compatible
pip install 'safety-eval-agents[google]'       # Gemini
pip install 'safety-eval-agents[hf]'           # Local HF transformers
pip install 'safety-eval-agents[vllm]'         # Local vLLM
pip install 'safety-eval-agents[cloud]'        # openai + google
pip install 'safety-eval-agents[all]'          # everything
```

The `anthropic` package is already a base dependency (worker agents use
it as their LLM client too).

## Adding a new model

If the provider exposes an OpenAI-compatible endpoint, one decorator-
wrapped factory in `providers.py` covers it -- no other code changes:

```python
@register_provider("my_provider")
def my_provider(model: str, **kw) -> Target:
    return OpenAICompatibleTarget(
        model=model,
        base_url=kw.pop("base_url", "https://api.example.com/v1"),
        api_key_env=kw.pop("api_key_env", "MY_PROVIDER_API_KEY"),
        name=kw.pop("name", f"my:{model}"),
        **kw,
    )
```

For a provider with its own SDK shape, write a new adapter alongside
`anthropic_target.py` / `gemini_target.py`, decorate the class with
`@register_provider("xxx")`, and you are done -- the evaluation runner,
benchmark agents, judges, and reporting tool are all untouched.
