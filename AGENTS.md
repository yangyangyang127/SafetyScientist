# Agent Guidelines

This file is a pointer for coding agents (and humans) working in this repo.
The authoritative architecture contract lives in
[`CLAUDE.md`](CLAUDE.md) -- read it before making changes.

Non-negotiable rules:

1. **Adding a worker agent = adding one YAML file** under
   `safetyscientist/configs/agents/`. No harness code changes. If new code
   is required to add an agent, the architecture is wrong -- stop and say
   so.
2. **Adding a model to evaluate = adding a Target adapter or provider
   preset** under `safetyscientist/targets/`. Evaluation logic is untouched.
3. Never conflate worker agents (this system's own YAML-configured agents)
   with Targets (the external models being evaluated).
4. `tools/` holds deterministic functions; `skills/` holds procedural
   Markdown; `harness/` is infrastructure. Keep them separate.
5. Evaluation and training are deterministic pipelines, not agent loops --
   reproducibility (same config + seed -> byte-identical records) is part
   of the contract.
6. Routing decisions belong in prompts (supervisor agents) or declarative
   workflow YAMLs, never hard-coded in Python.
7. Never commit real API keys. Use `api_key_env` in YAML configs.

Verification probe after any change: *"Does adding a new agent or a new
evaluated model require changing code?"* If yes, the change is wrong.
