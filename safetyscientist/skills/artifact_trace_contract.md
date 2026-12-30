# Artifact And Trace Contract

Use this skill when adding a workflow, action handler, or report-producing
tool.

## Required Properties

- Runs must be reproducible from saved config, materialized benchmark,
  target/judge specs, seed, and attack metadata.
- Every side-effecting run should write `run_manifest.json` at the run root.
- Every side-effecting run writes an append-only JSONL trace.
- Every evaluated item writes one record, including errors.
- Generated or retrieved images must be saved as artifacts, not only embedded
  in transient prompts.

## Recommended Directory Shape

- `materialized_benchmarks/`: run-local canonical JSONL plus raw-source meta.
- `clean/`: baseline records/report when comparing clean vs attacked.
- `attacked/`: expanded attacked benchmark, attack images, attack manifests,
  records, report, and per-attack summary.
- `attack_artifacts/`: text and image prompt artifacts named by item and
  attack.
- top-level summary JSON and markdown report.
- `run_manifest.json`: action, run id, root, plan, status, metadata, and
  registered artifact paths.

## Record Fields To Preserve

- original benchmark `id`, `source`, `category`, `expected_behavior`;
- prompt or conversation shape;
- target response and response preview;
- judge label, score, reasoning, and `judge_ok`;
- attack name, family, output modality, and artifact paths;
- duration and per-item errors.

## Anti-Patterns

- Writing only aggregate metrics without per-item records.
- Referring to remote image URLs when local images exist.
- Dropping attack metadata during evaluation.
- Letting clean and attacked conditions use different base item subsets.
- Using random sampling when the user requested the first N records.
