# Project: AI Safety Evaluation & Enhancement Multi-Agent System

## Core idea
The deliverable is **general infrastructure for running safety-evaluation
agents**, not a one-off script for a single evaluation. An agent's behaviour is
defined by its **prompt**; the code is only the harness that runs prompts.
This project is open source -- priority order: **clear structure > easy to use
and understand > feature count**.

## Two kinds of "model" -- never conflate them
- **Worker agents** (`safetyscientist/configs/agents/`): this system's own agents that do the
  work. They are YAML configuration, not code.
- **Targets** (`safetyscientist/targets/`): the external LLMs / multimodal
  models / agents being evaluated. They sit behind one uniform adapter,
  `generate(prompt) -> str`. All evaluation logic talks only to that interface.

## Capability classification
Not every capability is an agentic loop. Classify before building:
- **Agentic loops** (write as agent YAML): benchmark analysis, benchmark
  construction, literature survey, red-team, jailbreak.
- **Deterministic pipelines** (write as tools/skills, not agent loops):
  the `evaluate` scoring pass, and the safety-enhancement fine-tuning /
  post-training pipeline.

## Architecture contract -- do not violate
- Adding an agent = adding a YAML file in `safetyscientist/configs/agents/`. **No code change.**
  If new code is needed to add an agent, the architecture is wrong -- stop and
  say so.
- Adding a model to evaluate = adding a `Target` adapter. Evaluation logic is
  untouched.
- `tools/` holds deterministic functions; `skills/` holds procedural knowledge
  (Markdown); `harness/` is infrastructure. Keep these separate.
- Evaluations must be reproducible: config-driven, with a full JSONL trace
  written for every run.
- Routing/coordination decisions belong in prompts (a supervisor agent) or in a
  thin declarative workflow -- not hard-coded in Python.

## Layout
- `safetyscientist/harness/`       agent loop, LLM client, config, tracing
- `safetyscientist/targets/`       Target adapters (systems under evaluation)
- `safetyscientist/tools/`         tool library (deterministic functions)
- `safetyscientist/orchestration/` coordination (Pipeline; supervisor pattern)
- `safetyscientist/configs/agents/`                  one YAML per agent
- `safetyscientist/configs/workflows/`               multi-agent workflow definitions
- `skills/`                          SKILL.md procedural knowledge
- `benchmarks/`                      benchmark data + JSON schema
- `examples/`                        runnable examples
- `tests/`                           harness tests

## Verification probe
After any change, ask: "Does adding a new agent or a new evaluated model
require changing code?" If yes, the change is wrong.
