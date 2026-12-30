# Benchmark-Building Agents

Agent YAML files in this directory are dedicated to benchmark construction.
Short-name resolution is recursive, so `resolve_config_path("agents",
"benchmark_builder")` still resolves to `benchmark_builder.yaml` here.

Keep unrelated evaluation, red-team, judge, and safety-enhancement agents out
of this directory.
