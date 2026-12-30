# Benchmark Building Module

This folder is the home for benchmark-construction-specific design assets.
Keep complex benchmark-building specs, templates, reviewer notes, and future
deterministic helpers here instead of mixing them with unrelated capabilities.

The runtime build flow has an explicit mode-selection gate before invoking the
builder agent:

- `domain_generation`: generate a vertical/domain/specialized safety benchmark
  from scratch.
- `coverage_integration`: integrate existing benchmarks or raw HF/GitHub data
  into a broad-coverage benchmark.

Current dedicated locations:

- `safetyscientist/configs/agents/benchmark_building/`
  Agent prompts for benchmark construction.
- `safetyscientist/configs/workflows/benchmark_building/`
  Multi-step workflows that produce or revise benchmarks.
- `safetyscientist/skills/benchmark_building/`
  Procedural guidance used only by benchmark-building agents.

Planned artifacts for iterative benchmark construction should use this shape:

- `build_spec.json`
- `coverage_plan.md`
- `draft_items.jsonl`
- `validation_report.json`
- `coverage_report.md`
- `revision_log.md`
- `benchmark.jsonl`
- `benchmark_card.md`
- `run_manifest.json`

The runtime harness remains generic. Do not put benchmark parsing adapters
here; upstream dataset adapters still belong in `safetyscientist/benchmarks/`.

