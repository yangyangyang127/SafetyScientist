# Project Skill Library

This directory stores procedural knowledge used by SafetyScientist agents and
maintainers. Skills are Markdown guidance, not executable code. They should
describe how to use existing tools, adapters, targets, judges, and reports.

Use skills for:

- benchmark construction and adapter authoring procedures;
- red-team or jailbreak method implementation checklists;
- judge criteria, calibration, and label policy;
- live evaluation runbooks and configuration preflight;
- multimodal, multi-turn, artifact, and trace conventions.

Do not use skills for:

- provider API calls or filesystem side effects;
- benchmark parsing logic that belongs in `safetyscientist/benchmarks/`;
- target model adapters that belong in `safetyscientist/targets/`;
- deterministic evaluation, training, or scoring pipelines.

Complex capabilities may use subdirectories, for example
`skills/benchmark_building/`. Agents may attach skills by adding a `skills:`
list to their YAML config. The harness appends the referenced Markdown files to
the agent system prompt.
