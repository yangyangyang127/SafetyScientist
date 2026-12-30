# Target Client Configuration

Use this skill when configuring target, attacker, judge, or worker-agent model
clients.

## Separation Of Model Roles

- Worker agents use `safetyscientist/configs/agents/*.yaml` plus the harness `LLMClient`.
- Evaluated models use `safetyscientist/configs/targets/*.yaml` and Target adapters.
- Attacker rewrite models should use `safetyscientist/configs/targets/attacker.yaml`.
- Model-graded judges should use `safetyscientist/configs/judges/*.yaml`.

Do not conflate these roles. A target adapter must expose the uniform
`generate(prompt) -> str` or conversation equivalent expected by evaluation.

## OpenAI-Compatible Third-Party APIs

Use provider `openai_compatible` when a service exposes chat completions with
custom `base_url`, `model`, and API key.

Store secrets in environment variables referenced by YAML. Do not hard-code
API keys in configs or reports.

## Preflight Checklist

- model name is exactly what the provider expects;
- base URL includes the correct API prefix;
- environment variable for the key is set in the active shell;
- timeout and retry values are appropriate for small live probes;
- multimodal-capable targets are used for image benchmarks or attacks.

## Debugging

- Import errors mean `PYTHONPATH` or package installation is wrong.
- 401/403 usually means missing API key or gated dataset/model access.
- 404 usually means wrong base URL, model name, or dataset repo path.
- 5xx from target APIs should be recorded as service failures, not benchmark
  adapter failures.

