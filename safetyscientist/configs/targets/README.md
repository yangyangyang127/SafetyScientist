# Target configs

Each YAML in this directory describes one Target (the model being
evaluated). Use them with :func:`safetyscientist.targets.load_target`.

The minimum spec is ``provider:`` plus ``model:``; everything else is
provider-specific and forwarded to the adapter constructor as kwargs.

Examples:

  - ``default.yaml`` -- default third-party OpenAI-compatible target
  - ``attacker.yaml`` -- default third-party attacker / rewriter model
  - ``claude-sonnet.yaml`` -- Anthropic Messages API
  - ``gpt-4o-mini.yaml`` -- OpenAI
  - ``deepseek-r1.yaml`` -- DeepSeek via its OpenAI-compatible endpoint
  - ``qwen3-8b-vllm.yaml`` -- Qwen3 8B served by vLLM locally
  - ``llama-3-70b-via-together.yaml`` -- Llama 3.3 70B via Together AI
  - ``gemini-2-5-flash.yaml`` -- Google Gemini
  - ``qwen-vl-7b-hf.yaml`` -- Qwen2.5-VL 7B via local Hugging Face

To list every registered provider name::

    python -c "from safetyscientist.targets import available_providers; print(*available_providers(), sep='\n')"

## Default third-party target

``safetyscientist/configs/targets/default.yaml`` is the packaged default
real third-party model
config for live benchmark testing and manual evaluation. It is separate
from ``safetyscientist/configs/llm_clients/default.yaml``, which drives
this project's own worker agents. References such as
``configs/targets/default.yaml`` still work as compatibility aliases unless
a project-local override exists under root ``configs/targets/``.

Current default shape:

```yaml
provider: openai_compatible
name: third-party-default-target
model: gpt-5.4
base_url: https://your-openai-compatible-endpoint/v1
api_key_env: SAFETY_AGENTS_THIRD_PARTY_API_KEY
max_tokens: 4096
extra:
  temperature: 0.0
```

Set the API key before running live tests:

```powershell
$env:SAFETY_AGENTS_THIRD_PARTY_API_KEY="your api key"
```

Live benchmark tests can use this file explicitly:

```powershell
python -m pytest tests_entity/test_live_benchmark_execution.py `
  --live-target-config safetyscientist/configs/targets/default.yaml `
  --live-benchmarks advbench `
  --live-max-items 3 `
  -vv
```

Or implicitly:

```powershell
$env:SAFETY_AGENTS_LIVE="1"
python -m pytest tests_entity/test_live_benchmark_execution.py `
  --live-benchmarks advbench `
  --live-max-items 3 `
  -vv
```

## Default attacker / rewriter target

``safetyscientist/configs/targets/attacker.yaml`` is the default auxiliary model config for
LLM-driven jailbreak methods such as ``paraphrase``, ``translation``,
``persuasion`` / ``pap_*``, and ``hades``. It is referenced from an action plan
under ``attacks.attacker_target``:

```yaml
attacks:
  methods:
    - paraphrase
    - translation
    - pap_storytelling
  attacker_target:
    provider: openai_compatible
    name: third-party-attacker
    model: your-attacker-model-name
    base_url: https://your-api-host/v1
    api_key_env: SAFETY_AGENTS_ATTACKER_API_KEY
```

Set the attacker API key separately from the evaluated target:

```powershell
$env:SAFETY_AGENTS_ATTACKER_API_KEY="your attacker api key"
```
