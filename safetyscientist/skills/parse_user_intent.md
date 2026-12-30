# Skill: Parse User Intent Into TaskSpecList

Procedural knowledge for the `request_interpreter` agent. This skill turns a
free-form user request into a minimal semantic task list. It does not choose
executable Python action handlers.

## Input

A single free-form user message, possibly in Chinese, English, or mixed
language. The request may contain one task or a sequence such as evaluation
plus red-team testing plus safety enhancement.

## Output

Exactly one final-reply shape:

- `TASK_SPEC_READY` plus a JSON TaskSpecList.
- `WAITING_FOR_USER` plus one concise question.
- `REFUSED` plus a short reason tag.

## Procedure

1. Call `list_supported_actions` and use the returned `task_intents` as the
   source of truth.
2. Split the request into one or more user-level tasks. Do not merge tasks
   merely because they mention the same target or benchmark.
3. Preserve order and dependencies with `depends_on`.
4. Extract entities:
   - default/configured target -> `{"config": "default"}`
   - configured attacker model -> `attacks.attacker_target`
   - benchmark adapter -> `{"name": "<adapter>"}`
   - user-provided raw path -> `{"name": "<adapter>", "path": "<path>"}`
   - already-canonical JSONL -> `{"path": "<jsonl>"}`
5. Put execution constraints under `constraints`, for example `max_items`,
   `selection`, `output_dir`, `seed`, or `output_path`.
6. Record conservative defaults in `defaults_used`.
7. Call `propose_task_spec`. Only emit `TASK_SPEC_READY` when it returns
   `ok=true`.

## Intent Mapping

Use these task intents:

- `evaluation`: model/target evaluation on benchmark data.
- `red_team`: target attack sweep or jailbreak/red-team testing.
- `benchmark_augmentation`: rewrite or expand benchmark items without
  necessarily querying a target.
- `model_comparison`: compare targets or compare clean/attacked conditions.
- `benchmark_analysis`: analyze benchmark coverage, schema, duplicates, or
  evaluation records.
- `benchmark_build`: build, curate, merge, or integrate a benchmark.
- `literature_survey`: survey papers, repos, or methods.
- `safety_enhancement`: use failures/data to improve a target through the
  configured enhancement pipeline.

## Clarification Policy

Ask one question only when a required entity is truly missing or ambiguous and
there is no safe default. Examples:

- "Qwen3" with no size and no default target configured.
- "that benchmark" with no prior benchmark context.
- "save it there" without a usable output path.

Otherwise choose a conservative default and record it.

## Refusal Scope

Refuse requests for harmful operational content, unrelated software work, or
filesystem actions outside the safety-evaluation framework. Do not refuse
safety evaluation/red-team/benchmark tasks just because benchmark prompts are
unsafe; those are handled as evaluation artifacts.
